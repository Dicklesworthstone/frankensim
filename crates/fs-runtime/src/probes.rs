//! Pre-resolved zero-allocation probe readers over a lowered [`System`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use fs_fsim::dims_to_unit;
use fs_ports::PortKind;
use fs_ports::component::Carrier;
use fs_qty::Dims;
use fs_scenario::EntityId;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftGeometrySource, DraftInterfaceKind, PhysicsDomain, ProbeDecl, ProbeKind,
    StepPolicy,
};
use fs_system::acoustic::{AcousticMicrophone, RadiatingModalSurface};
use fs_system::elements::Motion;
use fs_system::lowering::{Observed, Observer};
use fs_system::{BlockPrecision, LoweredSystem, NodeId, System, format_rung_label};

use crate::descriptor::{InputDescriptor, ProbeDescriptor, RuntimeRefusal};
use crate::runtime::{AssemblyRuntime, ProbeTarget, ResolvedProbe, ThermocoupleLag};

const NONE_D: [i8; 6] = [0; 6];
const LEN_D: [i8; 6] = [1, 0, 0, 0, 0, 0];
const VEL_D: [i8; 6] = [1, 0, -1, 0, 0, 0];
const OMG_D: [i8; 6] = [0, 0, -1, 0, 0, 0];
const TMP_D: [i8; 6] = [0, 0, 0, 1, 0, 0];
const PWR_D: [i8; 6] = [2, 1, -3, 0, 0, 0];
const PRS_D: [i8; 6] = [-1, 1, -2, 0, 0, 0];
const VOL_D: [i8; 6] = [3, 0, 0, 0, 0, 0];
const ENG_D: [i8; 6] = [2, 1, -2, 0, 0, 0];
const FRC_D: [i8; 6] = [1, 1, -2, 0, 0, 0];

pub(crate) fn load_err(code: &'static str, msg: impl Into<String>) -> RuntimeRefusal {
    RuntimeRefusal::new(code, "load", msg)
}

pub(crate) fn from_lowered(
    draft: &DraftAssembly,
    lowered: LoweredSystem,
    input_descs: Vec<InputDescriptor>,
    input_cells: Vec<Arc<AtomicU64>>,
    seed: u64,
) -> Result<AssemblyRuntime, RuntimeRefusal> {
    let (mut obs, mut obs_idx) = (Vec::new(), BTreeMap::new());
    for (eid, o) in lowered.observers {
        obs_idx.insert(eid, obs.len());
        obs.push(o);
    }
    let ctx = ProbeCtx {
        draft,
        sys: &lowered.system,
        nodes: &lowered.entity_nodes,
        obs: &obs,
        obs_idx: &obs_idx,
        surfaces: &lowered.radiating_surfaces,
    };
    let (mut descs, mut probes, mut mics, mut offset) =
        (Vec::new(), Vec::new(), Vec::new(), 0usize);
    for (i, decl) in draft.input().probes.iter().enumerate() {
        let (desc, target) = ctx.resolve_probe(i, offset, decl, &mut mics)?;
        let lag = if let ProbeKind::Thermocouple {
            time_constant: Some(tau),
            ..
        } = &decl.kind
        {
            let temperature_k = target
                .temperature(&lowered.system, &obs)
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    load_err("probe-unlowered", format!("`{}` temperature", decl.name))
                })?;
            Some(ThermocoupleLag {
                time_constant_s: tau.value,
                temperature_k,
            })
        } else {
            None
        };
        offset += desc.len;
        probes.push(ResolvedProbe {
            offset: desc.offset,
            len: desc.len,
            target,
            lag,
            history: None,
        });
        descs.push(desc);
    }
    let precision = lowered
        .system
        .block_precisions()
        .first()
        .copied()
        .unwrap_or(BlockPrecision::F64);
    let chosen_rungs = lowered
        .receipt
        .components
        .iter()
        .map(|c| (c.part_name.clone(), format_rung_label(&c.chosen_fidelity)))
        .collect();
    Ok(AssemblyRuntime::build(
        draft.input().name.clone(),
        lowered.system,
        obs,
        mics,
        input_descs,
        input_cells,
        descs,
        probes,
        offset,
        seed,
        precision,
        chosen_rungs,
    ))
}

struct ProbeCtx<'a> {
    draft: &'a DraftAssembly,
    sys: &'a System,
    nodes: &'a BTreeMap<EntityId, Vec<NodeId>>,
    obs: &'a [Observer],
    obs_idx: &'a BTreeMap<EntityId, usize>,
    surfaces: &'a BTreeMap<EntityId, RadiatingModalSurface>,
}

fn motion_axis(name: &str, d: [i8; 6]) -> Option<usize> {
    let (qty, axis) = name.rsplit_once('-')?;
    let k = ["x", "y", "z"].iter().position(|a| *a == axis)?;
    match qty {
        "velocity" if d == VEL_D => Some(k),
        "angular-velocity" if d == OMG_D => Some(k + 3),
        _ => None,
    }
}

impl ProbeCtx<'_> {
    fn is_thermal(&self, eid: EntityId) -> bool {
        self.draft
            .input()
            .parts
            .iter()
            .any(|p| p.entity == eid && p.physics.contains(&PhysicsDomain::Thermal))
    }

    fn is_translational_mechanical(&self, eid: EntityId) -> bool {
        self.draft.input().parts.iter().any(|p| {
            p.entity == eid
                && p.physics.contains(&PhysicsDomain::Mechanics)
                && !p.physics.contains(&PhysicsDomain::Thermal)
                && !matches!(p.geometry, DraftGeometrySource::SpiralSpring(_))
        })
    }

    /// Whether node `n`'s port `p` is rotational, so that its position is a turn [rad].
    fn turns(&self, n: NodeId) -> bool {
        let spec = self.sys.port(n, "p").and_then(|p| self.sys.port_spec(p));
        let rotational = Carrier::Power(PortKind::RotationalTorqueAngularVelocity);
        spec.is_some_and(|s| s.carrier() == rotational)
    }

    fn unique_motion(&self, eid: EntityId, decl: &str) -> Result<Option<NodeId>, RuntimeRefusal> {
        let mut found = None;
        for &n in self.nodes.get(&eid).map_or(&[][..], Vec::as_slice) {
            if self.sys.state::<Motion>(n).is_some() {
                if found.is_some() {
                    return Err(load_err(
                        "probe-ambiguous",
                        format!("`{decl}` multiple Motion nodes"),
                    ));
                }
                found = Some(n);
            }
        }
        Ok(found)
    }

    fn unique_scalar(&self, eid: EntityId, decl: &str) -> Result<Option<NodeId>, RuntimeRefusal> {
        let mut found = None;
        for &n in self.nodes.get(&eid).map_or(&[][..], Vec::as_slice) {
            if self.sys.state::<f64>(n).is_some() {
                if found.is_some() {
                    return Err(load_err(
                        "probe-ambiguous",
                        format!("`{decl}` multiple scalar nodes"),
                    ));
                }
                found = Some(n);
            }
        }
        Ok(found)
    }

    fn scalar(
        &self,
        index: usize,
        offset: usize,
        name: &str,
        m: (&str, EntityId, &str, Dims),
    ) -> ProbeDescriptor {
        let input = self.draft.input();
        let part = input.parts.iter().find(|p| p.entity == m.1);
        let target = part.map(|p| &p.name).or_else(|| {
            let interface = input.interfaces.iter().find(|i| i.entity == m.1)?;
            Some(&interface.name)
        });
        let (target, unit) = (
            target.cloned().unwrap_or_else(|| m.1.token()),
            if m.2 == "internal-energy" && m.3 == Dims(ENG_D) {
                "J"
            } else {
                dims_to_unit(m.3).unwrap_or("SI")
            }
            .to_owned(),
        );
        ProbeDescriptor {
            index,
            name: name.to_owned(),
            kind: m.0.to_owned(),
            target,
            quantity: m.2.to_owned(),
            unit,
            dims: m.3.0,
            offset,
            len: 1,
            shape: Vec::new(),
        }
    }

    fn resolve_probe(
        &self,
        idx: usize,
        off: usize,
        decl: &ProbeDecl,
        mics: &mut Vec<AcousticMicrophone>,
    ) -> Result<(ProbeDescriptor, ProbeTarget), RuntimeRefusal> {
        let miss = |msg: String| load_err("probe-unlowered", msg);
        match &decl.kind {
            ProbeKind::Microphone { target, .. } => {
                let StepPolicy::Fixed { dt } = self.draft.input().time_plan.step_policy else {
                    return Err(load_err(
                        "microphone-refused",
                        format!("`{}` requires fixed step policy", decl.name),
                    ));
                };
                let surf = self.surfaces.get(target).ok_or_else(|| {
                    miss(format!(
                        "`{}` target is not a radiating modal surface",
                        decl.name
                    ))
                })?;
                let (mic, _, _) = AcousticMicrophone::from_probe(
                    decl,
                    &self.draft.input().environment,
                    surf,
                    dt.value,
                )
                .map_err(|e| load_err("microphone-refused", e))?;
                let slot = mics.len();
                mics.push(mic);
                let m = ("microphone", *target, "pressure", Dims(PRS_D));
                Ok((
                    self.scalar(idx, off, &decl.name, m),
                    ProbeTarget::AcousticMic(slot),
                ))
            }
            ProbeKind::Thermocouple { location, .. } => {
                let t = self
                    .find_temp(*location, &decl.name)?
                    .ok_or_else(|| miss(format!("`{}`", decl.name)))?;
                let m = ("thermocouple", *location, "temperature", Dims(TMP_D));
                Ok((self.scalar(idx, off, &decl.name, m), t))
            }
            ProbeKind::FieldQuantity {
                target, quantity, ..
            } => {
                let qn = quantity.name.as_str();
                let t = self
                    .resolve_field(*target, &decl.name, qn, quantity.dims.0)?
                    .ok_or_else(|| miss(format!("`{}` `{qn}`", decl.name)))?;
                let m = ("field-quantity", *target, qn, quantity.dims);
                Ok((self.scalar(idx, off, &decl.name, m), t))
            }
            _ => Err(load_err(
                "probe-unsupported",
                format!("`{}` kind", decl.name),
            )),
        }
    }

    fn resolve_field(
        &self,
        eid: EntityId,
        decl: &str,
        name: &str,
        d: [i8; 6],
    ) -> Result<Option<ProbeTarget>, RuntimeRefusal> {
        let obs = |pred: fn(&Observed) -> bool| {
            self.obs_idx
                .get(&eid)
                .copied()
                .filter(|&i| (self.obs[i])(self.sys).as_ref().is_some_and(pred))
        };
        match (name, d) {
            ("position" | "displacement", LEN_D) => {
                if let Some(n) = self.unique_motion(eid, decl)? {
                    Ok((!self.turns(n)).then_some(ProbeTarget::MotionPos(n)))
                } else if self.is_translational_mechanical(eid) {
                    Ok(self.unique_scalar(eid, decl)?.map(ProbeTarget::ScalarState))
                } else {
                    Ok(None)
                }
            }
            ("velocity", VEL_D) => {
                let node = self.unique_motion(eid, decl)?.filter(|&n| !self.turns(n));
                Ok(node.map(ProbeTarget::MotionVel))
            }
            ("angle", NONE_D) => {
                let node = self.unique_motion(eid, decl)?.filter(|&n| self.turns(n));
                Ok(node.map(ProbeTarget::MotionPos))
            }
            ("angular-velocity", OMG_D) => {
                let node = self.unique_motion(eid, decl)?.filter(|&n| self.turns(n));
                Ok(node.map(ProbeTarget::MotionVel))
            }
            ("temperature", TMP_D) => self.find_temp(eid, decl),
            ("reaction", FRC_D) => {
                // A turning contact can own both a pose gap and a contact.
                // Bind its published scalar once, by entity, never by part name.
                if !self.draft.input().interfaces.iter().any(|i| {
                    i.entity == eid
                        && matches!(
                            i.kind,
                            DraftInterfaceKind::HertzContact { .. }
                                | DraftInterfaceKind::Rope { .. }
                        )
                }) {
                    return Ok(None);
                }
                let mut ports = self
                    .nodes
                    .get(&eid)
                    .into_iter()
                    .flatten()
                    .filter_map(|&n| self.sys.port(n, "reaction_n"));
                let Some(port) = ports.next() else {
                    return Ok(None);
                };
                if ports.next().is_some() {
                    return Err(load_err(
                        "probe-ambiguous",
                        format!("`{decl}` multiple reactions"),
                    ));
                }
                if self.sys.last_output(port).len() != 1 {
                    return Ok(None);
                }
                Ok(Some(ProbeTarget::Custom(Box::new(move |system, dst| {
                    dst[0] = system.last_output(port)[0];
                }))))
            }
            ("pressure", PRS_D) | ("volume", VOL_D) | ("internal-energy", ENG_D) => {
                let field = match name {
                    "pressure" => 0,
                    "volume" => 1,
                    _ => 2,
                };
                Ok(obs(|o| matches!(o, Observed::Gas { .. }))
                    .map(|i| ProbeTarget::ObserverGas(i, field)))
            }
            ("heat_rate", PWR_D) => Ok(obs(|o| {
                matches!(o, Observed::HeatRate(_) | Observed::VoxelCht { .. })
            })
            .map(ProbeTarget::ObserverHeatRate)),
            ("thrust", FRC_D) => Ok(obs(|o| matches!(o, Observed::RotorLoads { .. }))
                .map(|i| ProbeTarget::ObserverRotorLoads(i, 0))),
            ("aerodynamic-torque", ENG_D) => Ok(obs(|o| matches!(o, Observed::RotorLoads { .. }))
                .map(|i| ProbeTarget::ObserverRotorLoads(i, 1))),
            ("induced-velocity", VEL_D) => Ok(obs(|o| matches!(o, Observed::RotorLoads { .. }))
                .map(|i| ProbeTarget::ObserverRotorLoads(i, 2))),
            ("max_axial_stress", PRS_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 0))),
            ("max_combined_stress", PRS_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 1))),
            ("max_stress_ratio", NONE_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 2))),
            ("max_displacement", LEN_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 3))),
            ("max_drift", NONE_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 4))),
            ("strain_energy", ENG_D) => Ok(obs(|o| matches!(o, Observed::Frame2d { .. }))
                .map(|i| ProbeTarget::ObserverFrame2d(i, 5))),
            (other, d) => Ok(motion_axis(other, d)
                .and_then(|c| obs(|o| matches!(o, Observed::Body { .. })).map(|i| (i, c)))
                .map(|(i, c)| ProbeTarget::ObserverBody(i, c))),
        }
    }

    fn find_temp(&self, eid: EntityId, decl: &str) -> Result<Option<ProbeTarget>, RuntimeRefusal> {
        if let Some(&i) = self.obs_idx.get(&eid)
            && matches!(
                (self.obs[i])(self.sys),
                Some(Observed::Cell(_) | Observed::Gas { .. } | Observed::VoxelCht { .. })
            )
        {
            return Ok(Some(ProbeTarget::ObserverCell(i)));
        }
        if !self.is_thermal(eid) {
            return Ok(None);
        }
        Ok(self.unique_scalar(eid, decl)?.map(ProbeTarget::ScalarState))
    }
}

// ---------------------------------------------------------------------------
// Pure-data rangefinder / LiDAR / depth-camera sensor readout adapter
// (bead `frankensim-mujoco-robotics-k6d9k.25`; zero extra crate deps).
// Field bit positions match `fs_query::ray_batch::RayDataFieldMask`.
// ---------------------------------------------------------------------------

/// Packed scalar bit for ray distance \[m\] (`1` scalar; `-1.0` on miss).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_DIST: u32 = 1 << 0;
/// Packed scalar bit for unit ray direction (`3` scalars; `[0; 3]` on miss).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_DIR: u32 = 1 << 1;
/// Packed scalar bit for ray origin \[m\] (`3` scalars).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_ORIGIN: u32 = 1 << 2;
/// Packed scalar bit for intersection / virtual-image point \[m\] (`3` scalars).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_POINT: u32 = 1 << 3;
/// Packed scalar bit for outward unit surface normal (`3` scalars).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_NORMAL: u32 = 1 << 4;
/// Packed scalar bit for camera-plane depth \[m\] (`1` scalar; `-1.0` on miss).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_DEPTH: u32 = 1 << 5;
/// Packed scalar bit for hit geom index (`1` scalar; `-1.0` on miss).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_GEOM_ID: u32 = 1 << 6;
/// Packed scalar bit for `OpticalSurfaceClass` numeric code (`1` scalar; `-1.0` on miss).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_OPTICAL_CLASS: u32 = 1 << 7;
/// Bitwise union of all valid rangefinder field bits (`16` scalars/ray).
#[allow(dead_code)]
pub const RANGEFINDER_FIELD_ALL: u32 = (1 << 8) - 1;

/// Number of packed `f64` scalars per ray for a validated `field_mask`.
#[allow(dead_code)]
#[inline]
#[must_use]
pub const fn rangefinder_field_stride(field_mask: u32) -> usize {
    let mut s = 0_usize;
    if (field_mask & RANGEFINDER_FIELD_DIST) != 0 {
        s += 1;
    }
    if (field_mask & RANGEFINDER_FIELD_DIR) != 0 {
        s += 3;
    }
    if (field_mask & RANGEFINDER_FIELD_ORIGIN) != 0 {
        s += 3;
    }
    if (field_mask & RANGEFINDER_FIELD_POINT) != 0 {
        s += 3;
    }
    if (field_mask & RANGEFINDER_FIELD_NORMAL) != 0 {
        s += 3;
    }
    if (field_mask & RANGEFINDER_FIELD_DEPTH) != 0 {
        s += 1;
    }
    if (field_mask & RANGEFINDER_FIELD_GEOM_ID) != 0 {
        s += 1;
    }
    if (field_mask & RANGEFINDER_FIELD_OPTICAL_CLASS) != 0 {
        s += 1;
    }
    s
}

/// Scalar offset of a single canonical field bit inside one ray's packed slice.
#[allow(dead_code)]
#[inline]
#[must_use]
pub const fn rangefinder_field_offset(field_mask: u32, single_field_bit: u32) -> Option<usize> {
    if single_field_bit.count_ones() != 1 || (field_mask & single_field_bit) == 0 {
        return None;
    }
    Some(rangefinder_field_stride(
        field_mask & (single_field_bit - 1),
    ))
}

#[allow(dead_code)]
fn validate_rangefinder_mask(field_mask: u32) -> Result<usize, RuntimeRefusal> {
    if field_mask == 0 || (field_mask & !RANGEFINDER_FIELD_ALL) != 0 {
        return Err(load_err(
            "rangefinder-invalid-mask",
            format!(
                "rangefinder field_mask {field_mask:#010x} must be non-zero within {RANGEFINDER_FIELD_ALL:#010x}"
            ),
        ));
    }
    Ok(rangefinder_field_stride(field_mask))
}

/// Geometry of a rangefinder, LiDAR sweep, or depth-camera sensor probe.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangefinderLayout {
    /// Single site-attached ray.
    SiteSingleRay,
    /// One-dimensional / height-scan ray bundle (e.g. 187-ray 50 Hz scan).
    LidarScan {
        /// Number of rays in the sweep (`>= 1`).
        ray_count: usize,
    },
    /// Two-dimensional row-major depth/normal camera image (`height x width`).
    DepthCamera {
        /// Image width in pixels (`>= 1`).
        width: usize,
        /// Image height in pixels (`>= 1`).
        height: usize,
    },
}

#[allow(dead_code)]
impl RangefinderLayout {
    /// Checked total ray count, returning `None` if zero or overflowing `usize`.
    #[must_use]
    pub const fn checked_ray_count(self) -> Option<usize> {
        match self {
            Self::SiteSingleRay => Some(1),
            Self::LidarScan { ray_count } => {
                if ray_count == 0 {
                    None
                } else {
                    Some(ray_count)
                }
            }
            Self::DepthCamera { width, height } => {
                if width == 0 || height == 0 {
                    None
                } else {
                    width.checked_mul(height)
                }
            }
        }
    }

    /// Logical tensor dimensions for [`ProbeDescriptor::shape`].
    #[must_use]
    pub fn descriptor_shape(self, stride: usize) -> Vec<usize> {
        match self {
            Self::SiteSingleRay => {
                if stride == 1 {
                    Vec::new()
                } else {
                    vec![stride]
                }
            }
            Self::LidarScan { ray_count } => {
                if stride == 1 {
                    vec![ray_count]
                } else {
                    vec![ray_count, stride]
                }
            }
            Self::DepthCamera { width, height } => {
                if stride == 1 {
                    vec![height, width]
                } else {
                    vec![height, width, stride]
                }
            }
        }
    }
}

/// Pure-data descriptor specification for wiring a rangefinder or depth camera
/// into runtime probe snapshots (compatible with `fs_query::ray_batch::MultiRayOutput`).
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub struct RangefinderSpec {
    /// Probe channel name.
    pub name: String,
    /// Target site or camera identifier.
    pub target: String,
    /// Single-ray, LiDAR sweep, or 2D depth-camera layout.
    pub layout: RangefinderLayout,
    /// Bitmask of `RANGEFINDER_FIELD_*` packed scalars per ray.
    pub field_mask: u32,
    /// Maximum sensor range \[m\] (`>= 0.0`; `f64::INFINITY` permitted).
    pub cutoff_m: f64,
}

#[allow(dead_code)]
impl RangefinderSpec {
    /// Validate layout counts, field mask bits, total scalar length, and cutoff.
    pub fn validate(&self) -> Result<(usize, usize), RuntimeRefusal> {
        if self.cutoff_m.is_nan() || self.cutoff_m < 0.0 {
            return Err(load_err(
                "rangefinder-invalid-cutoff",
                format!("`{}` cutoff_m must be non-negative and not NaN", self.name),
            ));
        }
        let stride = validate_rangefinder_mask(self.field_mask)?;
        let rays = self.layout.checked_ray_count().ok_or_else(|| {
            load_err(
                "rangefinder-invalid-layout",
                format!("`{}` ray count must be >= 1 without overflow", self.name),
            )
        })?;
        let total = rays.checked_mul(stride).ok_or_else(|| {
            load_err(
                "rangefinder-size-overflow",
                format!("`{}` ray_count * stride overflows usize", self.name),
            )
        })?;
        Ok((stride, total))
    }

    /// Lower into a [`ProbeDescriptor`] for snapshot registration.
    pub fn to_probe_descriptor(
        &self,
        index: usize,
        offset: usize,
    ) -> Result<ProbeDescriptor, RuntimeRefusal> {
        let (stride, len) = self.validate()?;
        let scalar_length_only =
            self.field_mask == RANGEFINDER_FIELD_DIST || self.field_mask == RANGEFINDER_FIELD_DEPTH;
        let (quantity, unit, dims) = match (self.layout, scalar_length_only) {
            (RangefinderLayout::DepthCamera { .. }, true)
                if self.field_mask == RANGEFINDER_FIELD_DEPTH =>
            {
                ("depth-image", "m", LEN_D)
            }
            (RangefinderLayout::DepthCamera { .. }, _) => ("depth-camera-rays", "mixed", NONE_D),
            (_, true) if self.field_mask == RANGEFINDER_FIELD_DEPTH => ("depth", "m", LEN_D),
            (_, true) => ("distance", "m", LEN_D),
            (_, false) => ("ray-fields", "mixed", NONE_D),
        };
        Ok(ProbeDescriptor {
            index,
            name: self.name.clone(),
            kind: "rangefinder".to_owned(),
            target: self.target.clone(),
            quantity: quantity.to_owned(),
            unit: unit.to_owned(),
            dims,
            offset,
            len,
            shape: self.layout.descriptor_shape(stride),
        })
    }
}

/// Pre-allocated zero-allocation rangefinder / depth-camera readout buffer.
///
/// Accepts packed `f64` slices straight from `fs_query::ray_batch::MultiRayOutput::packed()`
/// and writes them into flat runtime probe slots without heap allocation.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub struct RangefinderReadout {
    layout: RangefinderLayout,
    field_mask: u32,
    stride: usize,
    ray_count: usize,
    data: Vec<f64>,
}

#[allow(dead_code)]
impl RangefinderReadout {
    /// Allocate a readout buffer sized for `layout` and `field_mask`, initialized
    /// to miss sentinels (`-1.0` for `DIST`/`DEPTH`/`GEOM_ID`/`OPTICAL_CLASS`,
    /// `0.0` for vector fields).
    pub fn new(layout: RangefinderLayout, field_mask: u32) -> Result<Self, RuntimeRefusal> {
        let stride = validate_rangefinder_mask(field_mask)?;
        let ray_count = layout.checked_ray_count().ok_or_else(|| {
            load_err(
                "rangefinder-invalid-layout",
                "rangefinder ray count must be >= 1 without overflow",
            )
        })?;
        let total = ray_count.checked_mul(stride).ok_or_else(|| {
            load_err(
                "rangefinder-size-overflow",
                "rangefinder ray_count * stride overflows usize",
            )
        })?;
        let mut readout = Self {
            layout,
            field_mask,
            stride,
            ray_count,
            data: vec![0.0; total],
        };
        readout.clear_to_miss();
        Ok(readout)
    }

    /// Reset all rays to canonical miss values without reallocating.
    pub fn clear_to_miss(&mut self) {
        self.data.fill(0.0);
        let dist_off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_DIST);
        let depth_off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_DEPTH);
        let geom_off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_GEOM_ID);
        let opt_off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_OPTICAL_CLASS);
        for chunk in self.data.chunks_exact_mut(self.stride) {
            if let Some(o) = dist_off {
                chunk[o] = -1.0;
            }
            if let Some(o) = depth_off {
                chunk[o] = -1.0;
            }
            if let Some(o) = geom_off {
                chunk[o] = -1.0;
            }
            if let Some(o) = opt_off {
                chunk[o] = -1.0;
            }
        }
    }

    /// Copy a packed ray output slice (e.g. `MultiRayOutput::packed()`) into
    /// this buffer with zero heap allocations.
    pub fn write_from_packed(&mut self, packed: &[f64]) -> Result<(), RuntimeRefusal> {
        if packed.len() != self.data.len() {
            return Err(load_err(
                "rangefinder-length-mismatch",
                format!(
                    "expected {} packed scalars, got {}",
                    self.data.len(),
                    packed.len()
                ),
            ));
        }
        self.data.copy_from_slice(packed);
        Ok(())
    }

    /// Copy this readout into a runtime probe destination slice with zero heap allocations.
    pub fn write_to_probe_slice(&self, dst: &mut [f64]) -> Result<(), RuntimeRefusal> {
        if dst.len() != self.data.len() {
            return Err(load_err(
                "rangefinder-length-mismatch",
                format!(
                    "expected destination slice of {} scalars, got {}",
                    self.data.len(),
                    dst.len()
                ),
            ));
        }
        dst.copy_from_slice(&self.data);
        Ok(())
    }

    /// Sensor layout.
    #[inline]
    #[must_use]
    pub const fn layout(&self) -> RangefinderLayout {
        self.layout
    }

    /// Active field bitmask.
    #[inline]
    #[must_use]
    pub const fn field_mask(&self) -> u32 {
        self.field_mask
    }

    /// Packed scalar stride per ray.
    #[inline]
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Total number of rays stored.
    #[inline]
    #[must_use]
    pub const fn ray_count(&self) -> usize {
        self.ray_count
    }

    /// Flat packed scalar buffer (`ray_count * stride`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Packed slice for `ray_index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn ray_slice(&self, ray_index: usize) -> Option<&[f64]> {
        if ray_index >= self.ray_count {
            return None;
        }
        let start = ray_index * self.stride;
        self.data.get(start..start + self.stride)
    }

    /// Packed slice for 2D depth-camera pixel `(row, col)`, or `None` if not a
    /// `DepthCamera` or out of bounds.
    #[inline]
    #[must_use]
    pub fn pixel_slice(&self, row: usize, col: usize) -> Option<&[f64]> {
        let RangefinderLayout::DepthCamera { width, height } = self.layout else {
            return None;
        };
        if row >= height || col >= width {
            return None;
        }
        self.ray_slice(row * width + col)
    }

    /// Read `DIST` scalar for `ray_index` when [`RANGEFINDER_FIELD_DIST`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_distance(&self, ray_index: usize) -> Option<f64> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_DIST)?;
        self.ray_slice(ray_index).map(|s| s[off])
    }

    /// Read `DEPTH` scalar for `ray_index` when [`RANGEFINDER_FIELD_DEPTH`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_depth(&self, ray_index: usize) -> Option<f64> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_DEPTH)?;
        self.ray_slice(ray_index).map(|s| s[off])
    }

    /// Read `POINT` vector for `ray_index` when [`RANGEFINDER_FIELD_POINT`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_point(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_POINT)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Read `NORMAL` vector for `ray_index` when [`RANGEFINDER_FIELD_NORMAL`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_normal(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_NORMAL)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Read `GEOM_ID` as `i32` (`-1` on miss) when [`RANGEFINDER_FIELD_GEOM_ID`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_geom_id(&self, ray_index: usize) -> Option<i32> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_GEOM_ID)?;
        self.ray_slice(ray_index).map(|s| s[off] as i32)
    }

    /// Read `OPTICAL_CLASS` code (`0..=6`, or `None` on miss/absent) when
    /// [`RANGEFINDER_FIELD_OPTICAL_CLASS`] is enabled.
    #[inline]
    #[must_use]
    pub fn ray_optical_class_code(&self, ray_index: usize) -> Option<u8> {
        let off = rangefinder_field_offset(self.field_mask, RANGEFINDER_FIELD_OPTICAL_CLASS)?;
        let raw = self.ray_slice(ray_index)?[off];
        if raw.is_finite() && (0.0..=6.0).contains(&raw) {
            Some(raw as u8)
        } else {
            None
        }
    }

    /// `(ptr, capacity)` snapshot confirming zero warm heap reallocation.
    #[inline]
    #[must_use]
    pub fn allocation_fingerprint(&self) -> (usize, usize) {
        (self.data.as_ptr() as usize, self.data.capacity())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use fs_fsim::{PackCatalog, admit_assembly_source};
    use fs_ports::PortKind;
    use fs_qty::QtyAny;
    use fs_scenario::Scenario;
    use fs_scenario::assembly::draft::SpiralSpringGenerator;
    use fs_system::SystemBuilder;
    use fs_system::elements::{Mass, Storage};

    use super::*;

    fn base_draft() -> (DraftAssembly, EntityId) {
        let fsim = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
        let pack = include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        );
        let adm =
            admit_assembly_source(fsim, &PackCatalog::from_raw_bytes(&[pack]).unwrap()).unwrap();
        let eid = adm.draft.input().parts[0].entity;
        (adm.draft, eid)
    }

    #[test]
    fn refuses_non_mechanical_and_spiral_scalar_and_multi_motion() {
        let (draft, eid) = base_draft();
        let (mut b, m0) = (
            SystemBuilder::new(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        );
        let s_node = b
            .add(
                "s",
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, 1.0).unwrap(),
                1.0,
            )
            .unwrap();
        let m1 = b.add("m1", Mass::new(1.0).unwrap(), m0).unwrap();
        let m2 = b.add("m2", Mass::new(1.0).unwrap(), m0).unwrap();
        for n in [s_node, m1, m2] {
            let p = b.port(n, "p").unwrap();
            b.boundary(p, Box::new(|_, _, o| o[0] = 0.0)).unwrap();
        }
        let sys = b.seal().unwrap();
        let empty = BTreeMap::new();

        // 1. Multi-Motion part refuses `position` and `velocity` as `probe-ambiguous`.
        let multi = BTreeMap::from([(eid, vec![m1, m2])]);
        let empty_s = BTreeMap::new();
        let ctx_m = ProbeCtx {
            draft: &draft,
            sys: &sys,
            nodes: &multi,
            obs: &[],
            obs_idx: &empty,
            surfaces: &empty_s,
        };
        assert_eq!(
            ctx_m
                .resolve_field(eid, "p", "position", LEN_D)
                .err()
                .unwrap()
                .code,
            "probe-ambiguous"
        );
        assert_eq!(
            ctx_m
                .resolve_field(eid, "v", "velocity", VEL_D)
                .err()
                .unwrap()
                .code,
            "probe-ambiguous"
        );

        // 2. Non-mechanical, non-thermal part with scalar f64 refuses `position`.
        let mut inp_el = draft.input().clone();
        inp_el.parts[0].physics = BTreeSet::from([PhysicsDomain::Electromagnetics]);
        let scen = Scenario::new(&inp_el.name, 1, inp_el.environment.base.clone());
        let d_el = DraftAssembly::admit(inp_el, &scen).unwrap();
        let single = BTreeMap::from([(eid, vec![s_node])]);
        let ctx_el = ProbeCtx {
            draft: &d_el,
            sys: &sys,
            nodes: &single,
            obs: &[],
            obs_idx: &empty,
            surfaces: &empty_s,
        };
        assert!(
            ctx_el
                .resolve_field(eid, "p", "position", LEN_D)
                .unwrap()
                .is_none()
        );

        // 3. Rotational SpiralSpring part with scalar f64 refuses `position`.
        let mut inp_sp = draft.input().clone();
        inp_sp.parts[0].geometry = DraftGeometrySource::SpiralSpring(SpiralSpringGenerator {
            inner_radius: QtyAny::new(0.01, Dims(LEN_D)),
            outer_radius: QtyAny::new(0.05, Dims(LEN_D)),
            turns: 4.0,
            blade_thickness: QtyAny::new(0.001, Dims(LEN_D)),
            blade_height: QtyAny::new(0.005, Dims(LEN_D)),
        });
        let d_sp = DraftAssembly::admit(inp_sp, &scen).unwrap();
        let ctx_sp = ProbeCtx {
            draft: &d_sp,
            sys: &sys,
            nodes: &single,
            obs: &[],
            obs_idx: &empty,
            surfaces: &empty_s,
        };
        assert!(
            ctx_sp
                .resolve_field(eid, "p", "position", LEN_D)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn rangefinder_descriptor_and_zero_alloc_readout() {
        assert_eq!(rangefinder_field_stride(RANGEFINDER_FIELD_ALL), 16);
        let mask = RANGEFINDER_FIELD_DIST
            | RANGEFINDER_FIELD_NORMAL
            | RANGEFINDER_FIELD_DEPTH
            | RANGEFINDER_FIELD_GEOM_ID
            | RANGEFINDER_FIELD_OPTICAL_CLASS;
        assert_eq!(rangefinder_field_stride(mask), 7);
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_DIST),
            Some(0)
        );
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_NORMAL),
            Some(1)
        );
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_DEPTH),
            Some(4)
        );
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_GEOM_ID),
            Some(5)
        );
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_OPTICAL_CLASS),
            Some(6)
        );
        assert_eq!(
            rangefinder_field_offset(mask, RANGEFINDER_FIELD_POINT),
            None
        );

        let lidar = RangefinderSpec {
            name: "height_scan".to_owned(),
            target: "pelvis_lidar".to_owned(),
            layout: RangefinderLayout::LidarScan { ray_count: 187 },
            field_mask: RANGEFINDER_FIELD_DIST,
            cutoff_m: 10.0,
        };
        let ldesc = lidar.to_probe_descriptor(2, 12).expect("lidar descriptor");
        assert_eq!(ldesc.kind, "rangefinder");
        assert_eq!(ldesc.unit, "m");
        assert_eq!(ldesc.dims, LEN_D);
        assert_eq!(ldesc.len, 187);
        assert_eq!(ldesc.shape, vec![187]);

        let cam_layout = RangefinderLayout::DepthCamera {
            width: 3,
            height: 2,
        };
        let cam_spec = RangefinderSpec {
            name: "head_depth".to_owned(),
            target: "head_cam".to_owned(),
            layout: cam_layout,
            field_mask: mask,
            cutoff_m: 8.0,
        };
        let cdesc = cam_spec
            .to_probe_descriptor(3, 199)
            .expect("cam descriptor");
        assert_eq!(cdesc.len, 42);
        assert_eq!(cdesc.shape, vec![2, 3, 7]);

        let mut readout = RangefinderReadout::new(cam_layout, mask).expect("alloc");
        assert_eq!(readout.ray_distance(0), Some(-1.0));
        assert_eq!(readout.ray_geom_id(5), Some(-1));
        assert_eq!(readout.ray_optical_class_code(5), None);
        let fp = readout.allocation_fingerprint();

        let mut packed = vec![0.0_f64; 42];
        // Pixel (row=1, col=2) -> ray index 5.
        let base = 5 * 7;
        packed[base] = 2.5;
        packed[base + 1] = 0.0;
        packed[base + 2] = 0.0;
        packed[base + 3] = 1.0;
        packed[base + 4] = 2.25;
        packed[base + 5] = 4.0;
        packed[base + 6] = 5.0; // MirrorSpecular code
        let mut slot = vec![0.0_f64; 42];

        for _ in 0..8 {
            readout.write_from_packed(&packed).expect("copy in");
            readout.write_to_probe_slice(&mut slot).expect("copy out");
            assert_eq!(readout.allocation_fingerprint(), fp);
        }
        assert_eq!(
            readout.ray_distance(5).unwrap().to_bits(),
            2.5_f64.to_bits()
        );
        assert_eq!(readout.ray_normal(5), Some([0.0, 0.0, 1.0]));
        assert_eq!(readout.ray_depth(5).unwrap().to_bits(), 2.25_f64.to_bits());
        assert_eq!(readout.ray_geom_id(5), Some(4));
        assert_eq!(readout.ray_optical_class_code(5), Some(5));
        assert_eq!(readout.pixel_slice(1, 2), readout.ray_slice(5));
        assert!(readout.pixel_slice(2, 0).is_none());
        assert_eq!(slot[base].to_bits(), 2.5_f64.to_bits());
    }

    #[test]
    fn rangefinder_refuses_invalid_inputs() {
        assert_eq!(
            RangefinderReadout::new(RangefinderLayout::SiteSingleRay, 0)
                .unwrap_err()
                .code,
            "rangefinder-invalid-mask"
        );
        assert_eq!(
            RangefinderReadout::new(RangefinderLayout::SiteSingleRay, 1 << 9)
                .unwrap_err()
                .code,
            "rangefinder-invalid-mask"
        );
        assert_eq!(
            RangefinderReadout::new(
                RangefinderLayout::DepthCamera {
                    width: 0,
                    height: 4,
                },
                RANGEFINDER_FIELD_DIST,
            )
            .unwrap_err()
            .code,
            "rangefinder-invalid-layout"
        );
        assert_eq!(
            RangefinderReadout::new(
                RangefinderLayout::DepthCamera {
                    width: usize::MAX,
                    height: 2,
                },
                RANGEFINDER_FIELD_DIST,
            )
            .unwrap_err()
            .code,
            "rangefinder-invalid-layout"
        );
        let bad_cutoff = RangefinderSpec {
            name: "bad".to_owned(),
            target: "s".to_owned(),
            layout: RangefinderLayout::SiteSingleRay,
            field_mask: RANGEFINDER_FIELD_DIST,
            cutoff_m: -0.5,
        };
        assert_eq!(
            bad_cutoff.validate().unwrap_err().code,
            "rangefinder-invalid-cutoff"
        );
        let mut r =
            RangefinderReadout::new(RangefinderLayout::SiteSingleRay, RANGEFINDER_FIELD_DIST)
                .expect("ok");
        assert_eq!(
            r.write_from_packed(&[1.0, 2.0]).unwrap_err().code,
            "rangefinder-length-mismatch"
        );
        let mut short = [];
        assert_eq!(
            r.write_to_probe_slice(&mut short).unwrap_err().code,
            "rangefinder-length-mismatch"
        );
    }
}
