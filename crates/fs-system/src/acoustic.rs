//! One-way baffled-pressure Rayleigh microphone observer for modal surfaces (`.11.9.5`).
//! Reference: `fs_couple::pcm_wav::baffled::BaffledPressure::new_multirate`.
//! No radiation backreaction and no shell/room diffraction.

/// Streaming causal Blackman-Harris cascade decimator.
pub mod decimate;

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use fs_material::gas::GasState;
use fs_modal::time::ModalAcousticState;
use fs_plate::radiation::{MAX_PATCHES, Patch, RayleighKernels, RayleighReceiver};
use fs_qty::Dims;
use fs_scenario::assembly::draft::{
    DraftAssembly, DraftAssemblyInput, DraftEnvironment, MicrophonePattern, ProbeDecl, ProbeKind,
    StepPolicy,
};
use fs_scenario::entity::EntityId;

use self::decimate::{Decimator, MAX_MODES};
use crate::lowering::{
    AcousticMemberLoweringReceipt, LoweredSystem, LoweringError, ProvenanceRecorder, VELOCITY_DIMS,
};
use crate::{NodeId, System};

const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const LENGTH_DIMS: Dims = Dims([1, 0, 0, 0, 0, 0]);
const FREQUENCY_DIMS: Dims = Dims([0, 0, -1, 0, 0, 0]);

/// One free-node planar surface quadrature element (`z = 0`).
#[derive(Debug, Clone, PartialEq)]
pub struct RadiatingPatch {
    /// Planar patch coordinates `[x, y]` [m].
    pub xy_m: [f64; 2],
    /// Lumped P1 nodal area [m^2].
    pub area_m2: f64,
    /// Outward-signed mode shapes `outward_sign * phi_k(x, y)` [1/sqrt(kg)].
    pub shapes: Vec<f64>,
}

/// Lowered radiating modal head metadata attached to [`LoweredSystem`].
#[derive(Debug, Clone, PartialEq)]
pub struct RadiatingModalSurface {
    /// Kernel `ModalStructure` node owning modal velocities.
    pub node: NodeId,
    /// Number of retained modes.
    pub mode_count: usize,
    /// Natural angular frequencies `omega_k` [rad/s] of retained modes.
    pub mode_omegas_rad_s: Vec<f64>,
    /// Outward normal sign (`+1.0` or `-1.0`, from touching `PistonFace :sign`).
    pub outward_sign: f64,
    /// Free-node surface patches (fixed rim omitted).
    pub samples: Vec<RadiatingPatch>,
}

/// Zero-allocation streaming Rayleigh baffled-pressure microphone observer.
#[derive(Clone, Debug)]
pub struct AcousticMicrophone {
    node: NodeId,
    modes: usize,
    output_rate: f64,
    mechanics_dt_s: f64,
    kernels: Vec<(usize, Vec<f64>)>,
    history: Vec<f64>,
    reactive: Option<Box<Reactive>>,
    history_frames: usize,
    head: usize,
    decimator: Decimator,
    sub_vel: Vec<f64>,
    sub_idx: usize,
    prev_vel: Vec<f64>,
    last_pa: f64,
}

/// Only a directional receiver needs the particle velocity's 1/r² term.
#[derive(Clone, Debug)]
struct Reactive {
    kernels: Vec<(usize, Vec<f64>)>,
    history: Vec<f64>,
    midpoint: Vec<f64>,
    decimator: Decimator,
}

fn pressure_fraction(pattern: MicrophonePattern) -> f64 {
    match pattern {
        MicrophonePattern::Omnidirectional => 1.,
        MicrophonePattern::Cardioid => 0.5,
        MicrophonePattern::FigureEight => 0.,
        // Same 63% directional convention as fs-aeroac's room model.
        MicrophonePattern::Supercardioid => 0.37,
    }
}

fn build_kernels(
    s: &RadiatingModalSurface,
    position_m: [f64; 3],
    rate_hz: u32,
    gas: &GasState,
    pattern: MicrophonePattern,
    aim: [f64; 3],
) -> Result<RayleighKernels, String> {
    let receiver = RayleighReceiver {
        position_m,
        rate_hz,
        density_kg_m3: gas.density,
        sound_speed_m_s: gas.sound_speed,
    };
    let patches = s.samples.iter().map(|p| Patch {
        position_m: [p.xy_m[0], p.xy_m[1], 0.0],
        area_m2: p.area_m2,
        shapes: &p.shapes,
    });
    let scale = aim.iter().map(|x| x.abs()).fold(0., f64::max);
    if !scale.is_finite() || scale == 0. || aim.iter().any(|x| !x.is_finite()) {
        return Err("microphone aim must be finite and nonzero".into());
    }
    let axis = aim.map(|x| x / scale);
    let norm = fs_math::det::sqrt(axis.iter().map(|x| x * x).sum());
    receiver.first_order_kernel(
        s.mode_count,
        patches,
        pressure_fraction(pattern),
        axis.map(|x| x / norm),
        || false,
    )
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn check_clocks(
    decl: &ProbeDecl,
    s: &RadiatingModalSurface,
    dt_s: f64,
) -> Result<(u32, usize, f64), String> {
    let (sr, r) = (decl.sample_rate.value, decl.sample_rate.value.round());
    if !(sr.is_finite() && (8_000.0..=192_000.0).contains(&r) && (sr - r).abs() <= 1e-9 * r) {
        return Err(format!("microphone sample-rate {sr} Hz outside 8..192 kHz"));
    }
    let out_rate = r as u32;
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err("positive finite mechanics dt required".into());
    }
    let rf = 1.0 / (dt_s * f64::from(out_rate));
    let rr = rf.round();
    if !(rf.is_finite() && (1.0..=16.0).contains(&rr) && (rf - rr).abs() <= 1e-9 * rr) {
        return Err(format!(
            "decimation ratio {rf:.6} must be an integer in 1..=16"
        ));
    }
    let (ratio, mech_rate) = (rr as usize, f64::from(out_rate) * rr);
    let max_hz = s.mode_omegas_rad_s.iter().copied().fold(0.0_f64, f64::max) / TAU;
    if max_hz / mech_rate >= 0.45 {
        return Err(format!(
            "max mode {max_hz:.2} Hz crosses 0.45 * {mech_rate:.2} Hz Nyquist guard"
        ));
    }
    Ok((out_rate, ratio, mech_rate))
}

impl AcousticMicrophone {
    /// Construct a cold baffled-pressure microphone from a probe declaration and radiating surface.
    /// # Errors
    /// Invalid aim, `z < 0.05 m`, clock/decimation, Nyquist, moist-air or causal-delay refusal.
    pub fn from_probe(
        decl: &ProbeDecl,
        env: &DraftEnvironment,
        s: &RadiatingModalSurface,
        dt_s: f64,
    ) -> Result<(Self, GasState, usize), String> {
        let ProbeKind::Microphone {
            position,
            pattern,
            aim_direction,
            ..
        } = &decl.kind
        else {
            return Err("expected microphone probe".into());
        };
        let pos = [position[0].value, position[1].value, position[2].value];
        if pos.iter().any(|v| !v.is_finite()) {
            return Err("microphone position must be finite".into());
        }
        if pos[2] <= 0.0 {
            return Err("microphone position z must be > 0 along target outward normal".into());
        }
        if pos[2] < 0.05 {
            return Err("microphone position z must be >= 0.05 m above baffled plane".into());
        }
        let (out_rate, ratio, mech_rate) = check_clocks(decl, s, dt_s)?;
        let m = s.mode_count;
        if !(1..=MAX_MODES).contains(&m) || s.samples.is_empty() || s.samples.len() > MAX_PATCHES {
            return Err("invalid radiating surface mode or patch count".into());
        }
        let gas = GasState::try_new_moist_air(
            env.base.ambient_temperature.value,
            env.base.ambient_pressure.value,
            env.relative_humidity,
        )
        .map_err(|e| format!("exterior air state refused: {e}"))?;
        let RayleighKernels {
            acceleration: kernels,
            velocity,
        } = build_kernels(s, pos, out_rate, &gas, *pattern, *aim_direction)?;
        let history_frames = kernels.last().ok_or("empty kernel")?.0 + 1;
        let n_hist = history_frames.checked_mul(m).ok_or("history overflow")?;
        let decimator = Decimator::new(ratio, m).map_err(str::to_owned)?;
        let reactive = (!velocity.is_empty()).then(|| {
            Box::new(Reactive {
                kernels: velocity,
                history: vec![0.0; n_hist],
                midpoint: vec![0.0; ratio * m],
                decimator: decimator.clone(),
            })
        });
        let (node, output_rate, mechanics_dt_s) = (s.node, f64::from(out_rate), 1.0 / mech_rate);
        let (history, head, sub_vel, sub_idx) = (vec![0.0; n_hist], 0, vec![0.0; ratio * m], 0);
        Ok((
            Self {
                node,
                modes: m,
                output_rate,
                mechanics_dt_s,
                kernels,
                history,
                reactive,
                history_frames,
                head,
                decimator,
                sub_vel,
                sub_idx,
                prev_vel: vec![0.0; m],
                last_pa: 0.0,
            },
            gas,
            ratio,
        ))
    }

    /// Build a microphone for a declared probe from a lowered system and step size `dt_s`.
    /// # Errors
    /// Missing/non-radiating target or [`Self::from_probe`] admission failure.
    pub fn from_draft_and_lowered(
        decl: &ProbeDecl,
        draft: &DraftAssembly,
        lowered: &LoweredSystem,
        dt_s: f64,
    ) -> Result<Self, String> {
        let ProbeKind::Microphone { target, .. } = &decl.kind else {
            return Err("expected microphone probe".into());
        };
        let surf = lowered.radiating_surfaces.get(target).ok_or_else(|| {
            format!(
                "microphone `{}` target `{}` is not a radiating modal surface",
                decl.name,
                target.token()
            )
        })?;
        Ok(Self::from_probe(decl, &draft.input().environment, surf, dt_s)?.0)
    }

    /// Advance by one accepted mechanical step with zero heap allocations.
    /// # Errors
    /// Missing modal state, non-finite velocity, or filter/pressure overflow.
    pub fn advance(&mut self, system: &System) -> Result<Option<f64>, &'static str> {
        let st = system
            .state::<Vec<ModalAcousticState>>(self.node)
            .ok_or("microphone target state missing")?;
        self.advance_modal_step(st)
    }

    fn advance_modal_step(
        &mut self,
        st: &[ModalAcousticState],
    ) -> Result<Option<f64>, &'static str> {
        if st.len() != self.modes {
            return Err("microphone target modal state length mismatch");
        }
        let base = self.sub_idx * self.modes;
        for (dst, m) in self.sub_vel[base..base + self.modes].iter_mut().zip(st) {
            if !m.velocity_m_sqrt_kg_per_s.is_finite() {
                return Err("non-finite modal velocity");
            }
            *dst = m.velocity_m_sqrt_kg_per_s;
        }
        if self.sub_idx + 1 < self.decimator.ratio() {
            self.sub_idx += 1;
            return Ok(None);
        }
        // A rejected last endpoint can be retried. Keep the accepted
        // prefix and its phase until both filter and pressure succeed.
        let p = self.eval_block()?;
        self.sub_idx = 0;
        self.last_pa = p;
        Ok(Some(p))
    }

    /// Directly advance one complete `decimation_ratio() * modes` velocity block.
    /// # Errors
    /// Partial block from [Self::advance], length mismatch, non-finite
    /// velocity, or filter/pressure overflow.
    pub fn step_velocities(&mut self, vel: &[f64]) -> Result<f64, &'static str> {
        if self.sub_idx != 0 {
            return Err("complete the pending microphone block before submitting a full trace");
        }
        if vel.len() != self.sub_vel.len() || vel.iter().any(|v| !v.is_finite()) {
            return Err("microphone needs complete finite substep velocity trace");
        }
        self.sub_vel.copy_from_slice(vel);
        let p = self.eval_block()?;
        self.last_pa = p;
        Ok(p)
    }

    #[allow(clippy::cast_precision_loss)]
    fn eval_block(&mut self) -> Result<f64, &'static str> {
        let (ratio, m) = (self.decimator.ratio(), self.modes);
        let mech_rate = self.output_rate * ratio as f64;
        self.decimator
            .preview_interval_rates(&self.prev_vel, &self.sub_vel, mech_rate)?;
        let delayed = |kernels: &[(usize, Vec<f64>)], history: &[f64]| {
            let mut p = 0.0;
            for (delay, ws) in kernels {
                let fr = if self.head >= *delay {
                    self.head - *delay
                } else {
                    self.head + self.history_frames - *delay
                };
                let off = fr * m;
                p += ws
                    .iter()
                    .zip(&history[off..off + m])
                    .map(|(w, a)| w * a)
                    .sum::<f64>();
            }
            p
        };
        let mut p = delayed(&self.kernels, &self.history);
        if let Some(v) = &mut self.reactive {
            // The difference quotient represents the interval midpoint.
            // Sample velocity there too, before the identical low-pass.
            let starts = self.prev_vel.iter().chain(&self.sub_vel);
            for ((mid, start), end) in v.midpoint.iter_mut().zip(starts).zip(&self.sub_vel) {
                *mid = f64::midpoint(*start, *end);
            }
            v.decimator.preview(&v.midpoint)?;
            p += delayed(&v.kernels, &v.history);
        }
        if !p.is_finite() {
            return Err("radiated pressure overflow");
        }
        let off = self.head * m;
        if let Some(v) = &mut self.reactive {
            v.history[off..off + m].copy_from_slice(v.decimator.pending());
            v.decimator.commit();
        }
        self.history[off..off + m].copy_from_slice(self.decimator.pending());
        self.prev_vel
            .copy_from_slice(&self.sub_vel[(ratio - 1) * m..]);
        self.decimator.commit();
        self.head = (self.head + 1) % self.history_frames;
        Ok(p)
    }

    /// Most recently emitted pressure [Pa].
    #[must_use]
    pub const fn last_pressure_pa(&self) -> f64 {
        self.last_pa
    }
    /// Mechanics substeps per emitted audio sample (`1..=16`).
    #[must_use]
    pub const fn decimation_ratio(&self) -> usize {
        self.decimator.ratio()
    }
    /// Admitted mechanical substep interval [s].
    #[must_use]
    pub const fn mechanics_dt_s(&self) -> f64 {
        self.mechanics_dt_s
    }
}

#[test]
fn g4_retry_of_a_refused_endpoint_keeps_the_microphone_phase() {
    let mut mic = AcousticMicrophone {
        node: NodeId(0),
        modes: 1,
        output_rate: 48_000.0,
        mechanics_dt_s: 1.0 / 96_000.0,
        kernels: vec![(1, vec![1.0])],
        reactive: None,
        history: vec![0.0; 2],
        history_frames: 2,
        head: 0,
        decimator: Decimator::new(2, 1).unwrap(),
        sub_vel: vec![0.0; 2],
        sub_idx: 0,
        prev_vel: vec![0.0],
        last_pa: 0.0,
    };
    let mut reference = mic.clone();
    let state = |velocity| {
        [ModalAcousticState {
            displacement_m_sqrt_kg: 0.0,
            velocity_m_sqrt_kg_per_s: velocity,
        }]
    };
    assert_eq!(mic.advance_modal_step(&state(0.01)), Ok(None));
    assert!(mic.step_velocities(&[0.1, 0.2]).is_err());
    let extreme = 0.5 * f64::MAX / 96_000.0;
    assert!(mic.advance_modal_step(&state(extreme)).is_err());
    assert_eq!(
        mic.advance_modal_step(&state(0.025)).unwrap(),
        Some(reference.step_velocities(&[0.01, 0.025]).unwrap())
    );
    for _ in 0..180 {
        let block = [0.03, 0.03];
        assert_eq!(
            mic.step_velocities(&block).unwrap().to_bits(),
            reference.step_velocities(&block).unwrap().to_bits()
        );
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn lower_microphone_receipts(
    input: &DraftAssemblyInput,
    surfaces: &BTreeMap<EntityId, RadiatingModalSurface>,
    out: &mut Vec<AcousticMemberLoweringReceipt>,
) -> Result<(), LoweringError> {
    for p in &input.probes {
        let ProbeKind::Microphone {
            target,
            position,
            pattern,
            aim_direction,
        } = &p.kind
        else {
            continue;
        };
        let scope = format!("probe:{}", p.name);
        let bad = |detail: String| LoweringError::Invalid {
            item: scope.clone(),
            detail,
        };
        let StepPolicy::Fixed { dt } = input.time_plan.step_policy else {
            return Err(bad("microphone requires fixed step policy".into()));
        };
        let surf = surfaces.get(target).ok_or_else(|| {
            bad(format!(
                "microphone target `{}` is not a radiating modal surface",
                target.token()
            ))
        })?;
        let (_, gas, ratio) =
            AcousticMicrophone::from_probe(p, &input.environment, surf, dt.value).map_err(bad)?;
        let (mut rec, src) = (
            ProvenanceRecorder::default(),
            "GasState::try_new_moist_air(environment)",
        );
        for (k, v, d, s) in [
            ("exterior_air_density", gas.density, DENSITY_DIMS, src),
            (
                "exterior_air_sound_speed",
                gas.sound_speed,
                VELOCITY_DIMS,
                src,
            ),
            ("position_x", position[0].value, LENGTH_DIMS, "position_x"),
            ("position_y", position[1].value, LENGTH_DIMS, "position_y"),
            ("position_z", position[2].value, LENGTH_DIMS, "position_z"),
            (
                "sample_rate_hz",
                p.sample_rate.value,
                FREQUENCY_DIMS,
                "sample_rate",
            ),
            (
                "decimation_ratio",
                ratio as f64,
                Dims::NONE,
                "1/(dt*sample_rate)",
            ),
        ] {
            rec.record_declared_field(k, v, d, &scope, s);
        }
        if *pattern != MicrophonePattern::Omnidirectional {
            rec.record_declared_field(
                "pressure_fraction",
                pressure_fraction(*pattern),
                Dims::NONE,
                &scope,
                "pattern",
            );
            for (name, &v) in ["aim_x", "aim_y", "aim_z"].into_iter().zip(aim_direction) {
                rec.record_declared_field(name, v, Dims::NONE, &scope, "direction");
            }
        }
        let (property_receipts, parameter_sources) = rec.finish();
        out.push(AcousticMemberLoweringReceipt {
            member_name: scope,
            family: "baffled-pressure-microphone".to_owned(),
            created_nodes: Vec::new(),
            property_receipts,
            parameter_sources,
        });
    }
    Ok(())
}
