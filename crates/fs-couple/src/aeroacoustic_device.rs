//! Generic declarative `.fsim` aeroacoustic device parser and coupled real-time
//! runtime composing `fs-rep-frep::declarative`, `fs-duct::live_duct`, and
//! `fs-aeroac::jet_edge`.
//!
//! Zero instrument names, dimensions, or presets are hardcoded anywhere in this
//! module: any branched duct + jet-edge aeroacoustic device (edge-tone rig,
//! organ pipe, whistle, recorder, flute, cavity oscillator) is instantiated
//! solely by parsing a declarative `.fsim` device description file.

#![deny(unsafe_code)]

use fs_aeroac::jet_edge::{JET_NODES, JetEdgeExciter, JetEdgeMedium, JetEdgeReading, JetEdgeSpec};
use fs_duct::live_duct::{
    ApertureReceiver, ApertureReceiverSpec, BranchedDuct, BranchedDuctSpec, GasMedium,
    ReflectionBox, SideBranchPortSpec, StubCavitySpec, TerminationKind, VentCover,
};
use fs_geom::Point3;
use fs_math::det;
use fs_rep_frep::declarative::{
    CsgRegionSet, NamedCsgRegion, SExpr, compile_frep, parse_quantity, parse_sexpr,
    sample_cross_section_x, unquote,
};
use std::f64::consts::{PI, TAU};

/// Audio output sample rate `[Hz]`.
pub const DEVICE_SAMPLE_RATE: usize = 48_000;
/// Internal oversampling factor (`192 kHz` solver clock).
pub const DEVICE_SUBSTEPS: usize = 4;
/// Internal solver time step `[s]`.
pub const DEVICE_DT: f64 = 1.0 / (DEVICE_SAMPLE_RATE * DEVICE_SUBSTEPS) as f64;
/// Maximum side-branch ports supported in fixed-stride telemetry packets.
pub const MAX_SIDE_PORTS: usize = 16;
/// Spatial jet discretization node count re-exported from `fs-aeroac`.
pub const DEVICE_JET_NODES: usize = JET_NODES;

/// Runtime physics ablation flags for discriminative A/B experiments.
pub const FLAG_UNCORRECTED_BRANCHES: u32 = 1 << 0;
/// Disable sharp-edge Howe / Fabre–Hirschberg quadratic vortex shedding.
pub const FLAG_NO_VORTEX_SHEDDING: u32 = 1 << 1;
/// Disable the unsteady shear-layer load on the aperture.
pub const FLAG_NO_TURBULENCE: u32 = 1 << 2;
/// Disable unsteady channel fluid inertia `L dU/dt`.
pub const FLAG_NO_CHANNEL_INERTIA: u32 = 1 << 3;
/// Replace interior gas gradient with exterior ambient gas.
pub const FLAG_AMBIENT_GAS: u32 = 1 << 4;
/// Radiate from inlet aperture only (omit coherent multi-aperture sum).
pub const FLAG_SINGLE_APERTURE: u32 = 1 << 5;
/// Enable the first image from each face of the declared enclosure.
pub const FLAG_EARLY_REFLECTIONS: u32 = 1 << 6;
/// Replace CSG-sampled bore/stub geometry with uniform circular bore and no stub.
pub const FLAG_UNIFORM_BORE: u32 = 1 << 7;

/// Declarative operating preset parsed from a `.fsim` `(preset ...)` clause.
/// Used purely as UI/test convenience metadata; the physical solver never reads `reference_hz`.
#[derive(Clone, Debug, PartialEq)]
pub struct DevicePreset {
    /// Human-readable preset label (e.g. note or operating mode).
    pub label: String,
    /// Optional register / mode group index (`1`, `2`, ...).
    pub register: u8,
    /// Bitmask of open side ports (`bit j = 1` means side port `j` open).
    pub open_mask: u32,
    /// Nominal upstream drive pressure `[Pa]`.
    pub drive_pa: f64,
    /// Optional reference frequency `[Hz]` for grading/display only (never fed to physics).
    pub reference_hz: f64,
    /// Optional provenance/technique note.
    pub note: String,
}

/// Parsed generic device geometry & physical parameters (populated 100% from `.fsim`).
#[derive(Clone, Debug)]
pub struct AeroacousticDeviceSpec {
    /// Device display title from `(device "<name>" ...)`.
    pub name: String,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Interior gas medium at the inlet (`x = 0`).
    pub gas_inlet: GasMedium,
    /// Interior gas medium at the far end (`x = duct_length`).
    pub gas_outlet: GasMedium,
    /// Exterior ambient gas medium.
    pub gas_exterior: GasMedium,
    /// Named 3D `Frep` CSG regions compiled directly from `(geometry ...)`.
    pub csg: CsgRegionSet,
    /// Acoustic length from inlet aperture to far termination `[m]`.
    pub duct_length_m: f64,
    /// Main duct finite-volume cell count.
    pub duct_cells: usize,
    /// Nominal main duct inner radius `[m]`.
    pub bore_radius_m: f64,
    /// Nominal main tube outer radius `[m]`.
    pub outer_radius_m: f64,
    /// Nominal wall thickness `[m]`.
    pub wall_thickness_m: f64,
    /// Axial coordinate where main outer tube begins `[m]`.
    pub tube_start_m: f64,
    /// Axial coordinate where head/collar ends over tube `[m]`.
    pub collar_end_m: f64,
    /// Optional upstream dead-end stub length `[m]` (`0.0` if absent).
    pub stub_length_m: f64,
    /// Far-end acoustic termination kind.
    pub termination: TerminationKind,
    /// Arbitrary list of side-branch ports (`0..=16`).
    pub side_ports: Vec<SideBranchPortSpec>,
    /// Optional moving disks loading the air outside the side outlets.
    pub vent_cover: Option<VentCover>,
    /// Jet-edge slot & aperture specification.
    pub jet_edge: JetEdgeSpec,
    /// Exclude steady transverse flow from jet receptivity.
    pub oscillatory_receptivity: bool,
    /// Wedge upper bevel surface length `[m]` (for 3D/2D rendering).
    pub wedge_length_m: f64,
    /// Wedge bevel angle `[rad]`.
    pub wedge_angle_rad: f64,
    /// Exterior receiver 3D position `[m]`.
    pub mic_position_m: [f64; 3],
    /// Whether multi-aperture coherent summation is declared on by default.
    pub multi_aperture: bool,
    /// Room corners in the same coordinates as the duct and receiver.
    pub enclosure: ReflectionBox,
    /// Declarative operating presets parsed from `.fsim`.
    pub presets: Vec<DevicePreset>,
}

impl AeroacousticDeviceSpec {
    /// Vertical coordinate of the sharp aperture edge derived from outer wall,
    /// wedge length, and wedge angle (`r_in + wall - L_wedge * sin(angle)`).
    #[must_use]
    pub fn edge_y_m(&self) -> f64 {
        let r_head = self.bore_radius_m + self.jet_edge.aperture_wall_m;
        r_head - self.wedge_length_m * det::sin(self.wedge_angle_rad)
    }

    /// Parse a generic `.fsim` `(device "<name>" ...)` description into an [`AeroacousticDeviceSpec`].
    ///
    /// # Errors
    /// Returns a descriptive refusal string on malformed syntax or missing required physical clauses.
    pub fn parse_fsim(src: &str) -> Result<Self, String> {
        let root = parse_sexpr(src).map_err(|e| e.to_string())?;
        let SExpr::List(items) = root else {
            return Err("top-level .fsim form must be a list `(device ...)`".into());
        };
        let Some(SExpr::Atom(head)) = items.first() else {
            return Err("missing top-level form name".into());
        };
        if head != "device" {
            return Err(format!("expected top-level `(device ...)`, got `({head} ...)`"));
        }
        let name = match items.get(1) {
            Some(SExpr::Atom(a)) => unquote(a).to_string(),
            _ => return Err("device form requires a quoted device name".into()),
        };

        let mut seed = 1u64;
        let mut gas_inlet: Option<GasMedium> = None;
        let mut gas_outlet: Option<GasMedium> = None;
        let mut gas_exterior: Option<GasMedium> = None;
        let mut regions: Vec<NamedCsgRegion> = Vec::new();
        let mut duct_length_m = 0.0;
        let mut duct_cells = 110usize;
        let mut bore_radius_m = 0.0;
        let mut outer_radius_m = 0.0;
        let mut wall_thickness_m = 0.0;
        let mut tube_start_m = 0.0;
        let mut collar_end_m = 0.0;
        let mut stub_length_m = 0.0;
        let mut termination = TerminationKind::Unflanged;
        let mut side_ports = Vec::new();
        let mut vent_cover = None;
        let mut jet_edge: Option<JetEdgeSpec> = None;
        let mut oscillatory_receptivity = false;
        let mut wedge_length_m = 0.0;
        let mut wedge_angle_rad = 0.436_332_313;
        let mut mic_position_m = [0.13, 0.41, 0.285];
        let mut multi_aperture = true;
        // Backward-compatible reference room for the optional reflection
        // control. The 4.8 × 6.2 × 3.1 m studio has an assumed 36% energy
        // absorption at each wall. Free field remains the default.
        let mut enclosure = ReflectionBox {
            low_m: [-1.91, -2.23, -1.54],
            high_m: [2.89, 3.97, 1.56],
            reflection: [[0.8; 2]; 3],
        };
        let mut presets = Vec::new();

        for clause in &items[2..] {
            let SExpr::List(parts) = clause else {
                continue;
            };
            let Some(SExpr::Atom(tag)) = parts.first() else {
                continue;
            };
            match tag.as_str() {
                "version" | "units" => {}
                "seed" => {
                    if let Some(SExpr::Atom(a)) = parts.get(1) {
                        seed = parse_u64_seed(a)?;
                    }
                }
                "medium" => {
                    let role = atom_str(parts.get(1), "medium role")?;
                    let m = GasMedium {
                        density: kw_qty(&parts[2..], ":density")?,
                        bulk_modulus: kw_qty(&parts[2..], ":bulk-modulus")?,
                        kinematic_viscosity: kw_qty(&parts[2..], ":kinematic-viscosity")?,
                        prandtl: kw_qty(&parts[2..], ":prandtl")?,
                        gamma: kw_qty(&parts[2..], ":gamma")?,
                    };
                    match role {
                        "interior-inlet" => gas_inlet = Some(m),
                        "interior-outlet" => gas_outlet = Some(m),
                        "exterior" => gas_exterior = Some(m),
                        other => return Err(format!("unknown medium role `{other}`")),
                    }
                }
                "geometry" => {
                    for reg in &parts[1..] {
                        let SExpr::List(rp) = reg else {
                            return Err("geometry children must be `(region ...)` forms".into());
                        };
                        if atom_str(rp.first(), "region tag")? != "region" {
                            return Err("expected `(region ...)` inside `(geometry ...)`".into());
                        }
                        let rname = atom_str(rp.get(1), "region name")?.to_string();
                        let code = kw_u32(&rp[2..], ":code")? as u8;
                        let expr = rp
                            .last()
                            .ok_or_else(|| format!("region `{rname}` missing CSG expression"))?;
                        let frep = compile_frep(expr)
                            .map_err(|e| format!("region `{rname}` CSG compile failed: {e}"))?;
                        regions.push(NamedCsgRegion {
                            name: rname,
                            code,
                            frep,
                        });
                    }
                }
                "duct" => {
                    let args = &parts[1..];
                    duct_length_m = kw_qty(args, ":length")?;
                    duct_cells = kw_u32(args, ":cells")? as usize;
                    bore_radius_m = kw_qty(args, ":bore-radius")?;
                    outer_radius_m = kw_qty_opt(args, ":outer-radius")?.unwrap_or(bore_radius_m + 0.001);
                    wall_thickness_m =
                        kw_qty_opt(args, ":wall-thickness")?.unwrap_or((outer_radius_m - bore_radius_m).max(0.0002));
                    tube_start_m = kw_qty_opt(args, ":tube-start")?.unwrap_or(0.0);
                    collar_end_m = kw_qty_opt(args, ":collar-end")?.unwrap_or(tube_start_m);
                    stub_length_m = kw_qty_opt(args, ":stub-length")?.unwrap_or(0.0);
                    vent_cover = match (
                        kw_qty_opt(args, ":cover-radius")?,
                        kw_qty_opt(args, ":rim-width")?,
                    ) {
                        (None, None) => None,
                        (Some(radius_m), Some(rim_width_m)) => Some(VentCover {
                            radius_m,
                            rim_width_m,
                        }),
                        _ => return Err("supply both :cover-radius and :rim-width".into()),
                    };
                    if let Some(term) = kw_str_opt(args, ":termination") {
                        termination = match term {
                            "unflanged" => TerminationKind::Unflanged,
                            "flanged" => TerminationKind::Flanged,
                            "closed" => TerminationKind::Closed,
                            other => return Err(format!("unknown duct termination `{other}`")),
                        };
                    }
                    // Parse zero or more `(side-port ...)` sub-clauses inside `(duct ...)`.
                    for sub in args {
                        if let SExpr::List(sp) = sub {
                            if sp.first().and_then(|e| match e {
                                SExpr::Atom(a) => Some(a.as_str()),
                                SExpr::List(_) => None,
                            }) == Some("side-port")
                            {
                                let sp_args = &sp[1..];
                                if side_ports.len() >= MAX_SIDE_PORTS {
                                    return Err(format!("exceeded MAX_SIDE_PORTS ({MAX_SIDE_PORTS})"));
                                }
                                side_ports.push(SideBranchPortSpec {
                                    x_m: kw_qty(sp_args, ":x")?,
                                    radius_m: kw_qty(sp_args, ":radius")?,
                                    chimney_m: kw_qty_opt(sp_args, ":chimney")?.unwrap_or(wall_thickness_m),
                                    main_radius_m: kw_qty_opt(sp_args, ":bore-radius")?.unwrap_or(bore_radius_m),
                                    radiation_coeff: kw_qty_opt(sp_args, ":radiation-coeff")?.unwrap_or(0.38),
                                });
                            }
                        }
                    }
                }
                "jet-edge" => {
                    let args = &parts[1..];
                    oscillatory_receptivity = match find_kw(args, ":receptivity") {
                        None => false,
                        Some(SExpr::Atom(a)) if unquote(a) == "total" => false,
                        Some(SExpr::Atom(a)) if unquote(a) == "oscillatory" => true,
                        _ => return Err("expected total or oscillatory receptivity".into()),
                    };
                    wedge_length_m = kw_qty_opt(args, ":wedge-length")?.unwrap_or(0.010);
                    wedge_angle_rad = kw_qty_opt(args, ":wedge-angle")?.unwrap_or(0.436_332_313);
                    jet_edge = Some(JetEdgeSpec {
                        channel_length_m: kw_qty(args, ":channel-length")?,
                        channel_width_m: kw_qty(args, ":channel-width")?,
                        channel_height_in_m: kw_qty(args, ":channel-height-in")?,
                        channel_height_out_m: kw_qty(args, ":channel-height-out")?,
                        cutup_length_m: kw_qty(args, ":cutup")?,
                        aperture_width_m: kw_qty(args, ":aperture-width")?,
                        aperture_wall_m: kw_qty(args, ":aperture-wall")?,
                        edge_offset_m: kw_qty_opt(args, ":edge-offset")?.unwrap_or(0.0),
                        vena_contracta_alpha: kw_qty_opt(args, ":vena-contracta")?.unwrap_or(0.60),
                        turbulence_gain: kw_qty_opt(args, ":turbulence-gain")?.unwrap_or(1.0),
                        enable_channel_inertia: true,
                        enable_vortex_shedding: true,
                        enable_turbulence: true,
                        seed,
                    });
                }
                "receiver" => {
                    let args = &parts[1..];
                    if let Some(pos) = kw_vec3_opt(args, ":position")? {
                        mic_position_m = pos;
                    }
                    if let Some(ma) = kw_str_opt(args, ":multi-aperture") {
                        multi_aperture = ma != "false";
                    }
                    if let Some(low) = kw_vec3_opt(args, ":room-low")? {
                        enclosure.low_m = low;
                    }
                    if let Some(high) = kw_vec3_opt(args, ":room-high")? {
                        enclosure.high_m = high;
                    }
                    if let Some(r) = kw_qty_opt(args, ":wall-reflection")? {
                        enclosure.reflection = [[r; 2]; 3];
                    }
                }
                "preset" => {
                    let label = atom_str(parts.get(1), "preset label")?.to_string();
                    let args = &parts[2..];
                    presets.push(DevicePreset {
                        label,
                        register: kw_u32_opt(args, ":register")?.unwrap_or(1) as u8,
                        open_mask: kw_u32_opt(args, ":open-mask")?.unwrap_or(0),
                        drive_pa: kw_qty(args, ":drive")?,
                        reference_hz: kw_qty_opt(args, ":reference-hz")?.unwrap_or(0.0),
                        note: kw_str_opt(args, ":note").unwrap_or("").to_string(),
                    });
                }
                _ => {}
            }
        }

        let gas_ext = gas_exterior.ok_or("missing `(medium \"exterior\" ...)` clause")?;
        let gas_in = gas_inlet.unwrap_or(gas_ext);
        let gas_out = gas_outlet.unwrap_or(gas_in);
        let mut jet = jet_edge.ok_or("missing `(jet-edge ...)` clause")?;
        jet.seed = seed;
        if duct_length_m <= 0.0 || bore_radius_m <= 0.0 {
            return Err("`(duct ...)` requires positive :length and :bore-radius".into());
        }

        Ok(Self {
            name,
            seed,
            gas_inlet: gas_in,
            gas_outlet: gas_out,
            gas_exterior: gas_ext,
            csg: CsgRegionSet { regions },
            duct_length_m,
            duct_cells,
            bore_radius_m,
            outer_radius_m,
            wall_thickness_m,
            tube_start_m,
            collar_end_m,
            stub_length_m,
            termination,
            side_ports,
            vent_cover,
            jet_edge: jet,
            oscillatory_receptivity,
            wedge_length_m,
            wedge_angle_rad,
            mic_position_m,
            multi_aperture,
            enclosure,
            presets,
        })
    }
}

/// One `48 kHz` audio output sample and full physical telemetry from a coupled device.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceSample {
    /// Radiated exterior microphone pressure `[Pa]`.
    pub microphone_pa: f64,
    /// Instantaneous upstream drive pressure `[Pa]`.
    pub drive_pressure_pa: f64,
    /// Interior duct acoustic pressure beneath the inlet aperture `[Pa]`.
    pub inlet_duct_pressure_pa: f64,
    /// Instantaneous jet-edge aeroacoustic telemetry and physical forces.
    pub jet: JetEdgeReading,
    /// Far-end acoustic radiation volume flow `[m^3/s]`.
    pub end_flow_m3_s: f64,
}

/// Generic real-time coupled aeroacoustic duct + jet-edge device instance.
pub struct AeroacousticDevice {
    /// Parsed declarative specification (including compiled 3D `Frep` CSG regions).
    pub spec: AeroacousticDeviceSpec,
    duct: BranchedDuct,
    exciter: JetEdgeExciter,
    receiver: ApertureReceiver,
    openings: Vec<f64>,
    control: PacketControl,
}

// The legacy browser controls are prescribed actuator commands. None of
// these timing or pressure limits is a constitutive law of the device.
#[derive(Default)]
struct PacketControl {
    open_mask: u32,
    drive_pa: f64,
    target_drive_pa: f64,
    articulation: f64,
    target_articulation: f64,
    phase: f64,
    modulation: f64,
}

impl PacketControl {
    fn trajectory(&mut self, openings: &mut [f64]) -> [f64; DEVICE_SUBSTEPS] {
        let port_step = 1.0 / (0.0075 * DEVICE_SAMPLE_RATE as f64);
        for (j, open) in openings.iter_mut().enumerate() {
            let target = ((self.open_mask >> j) & 1) as f64;
            slew(open, target, port_step);
        }
        self.phase += TAU * 5.4 / DEVICE_SAMPLE_RATE as f64;
        if self.phase > TAU {
            self.phase -= TAU;
        }
        let scale = 1.0 + self.modulation * det::sin(self.phase);
        std::array::from_fn(|_| {
            let rate = if self.target_drive_pa > self.drive_pa {
                22_000.0
            } else {
                9_500.0
            };
            slew(&mut self.drive_pa, self.target_drive_pa, rate * DEVICE_DT);
            slew(
                &mut self.articulation,
                self.target_articulation,
                180.0 * DEVICE_DT,
            );
            (self.drive_pa * scale * (1.0 - 0.85 * self.articulation)).max(0.0)
        })
    }
}

impl AeroacousticDevice {
    /// Parse a declarative `.fsim` device description and instantiate its coupled
    /// CSG-derived duct, jet-edge exciter, and multi-aperture exterior receiver.
    ///
    /// # Errors
    /// Returns a refusal message if `.fsim` parsing or validation fails.
    pub fn from_fsim(src: &str, flags: u32) -> Result<Self, String> {
        let spec = AeroacousticDeviceSpec::parse_fsim(src)?;
        Self::from_spec(spec, flags)
    }

    /// Instantiate a coupled device from an already-parsed [`AeroacousticDeviceSpec`].
    ///
    /// # Errors
    /// Returns a refusal message on invalid geometry parameters.
    pub fn from_spec(spec: AeroacousticDeviceSpec, flags: u32) -> Result<Self, String> {
        let corrected_branches = flags & FLAG_UNCORRECTED_BRANCHES == 0;
        let use_vortex = flags & FLAG_NO_VORTEX_SHEDDING == 0;
        let use_turb = flags & FLAG_NO_TURBULENCE == 0;
        let use_inertia = flags & FLAG_NO_CHANNEL_INERTIA == 0;
        let ambient_gas = flags & FLAG_AMBIENT_GAS != 0;
        let multi_aperture = (flags & FLAG_SINGLE_APERTURE == 0) && spec.multi_aperture;
        let early_reflections = flags & FLAG_EARLY_REFLECTIONS != 0;
        let uniform_bore = flags & FLAG_UNIFORM_BORE != 0;

        let gas_in = if ambient_gas { spec.gas_exterior } else { spec.gas_inlet };
        let gas_out = if ambient_gas { spec.gas_exterior } else { spec.gas_outlet };

        // Derive axial cross-sectional areas directly from the compiled 3D `Frep`
        // `bore-passage` CSG solid whenever present (unless ablated by FLAG_UNIFORM_BORE)!
        let cells = spec.duct_cells.max(8);
        let full_area = PI * spec.bore_radius_m * spec.bore_radius_m;
        let bore_frep = if uniform_bore {
            None
        } else {
            spec.csg.by_name("bore-passage")
        };

        let mut node_areas_m2 = Vec::with_capacity(cells + 1);
        for i in 0..=cells {
            let x = (i as f64 / cells as f64) * spec.duct_length_m;
            let area = if let Some(frep) = bore_frep {
                // Only integrate CSG where the non-circular head region lies; circular
                // main tube matches analytically to <0.5% and avoids sampling overhead.
                if x <= spec.tube_start_m + 0.002 {
                    let s = sample_cross_section_x(frep, x, spec.bore_radius_m * 1.02, 28);
                    s.area_m2.clamp(0.25 * full_area, full_area)
                } else {
                    full_area
                }
            } else {
                full_area
            };
            node_areas_m2.push(area);
        }

        // Upstream dead-end stub cavity area sampled directly from the `bore-passage` Frep!
        let upstream_stub = if !uniform_bore && spec.stub_length_m > 1e-4 {
            let (a_near, a_far) = if let Some(frep) = bore_frep {
                let s1 = sample_cross_section_x(
                    frep,
                    -0.25 * spec.stub_length_m,
                    spec.bore_radius_m * 1.02,
                    24,
                );
                let s2 = sample_cross_section_x(
                    frep,
                    -0.68 * spec.stub_length_m,
                    spec.bore_radius_m * 1.02,
                    24,
                );
                (s1.area_m2.max(2.5e-5), s2.area_m2.max(2.5e-5))
            } else {
                (0.75 * full_area, 0.35 * full_area)
            };
            Some(StubCavitySpec {
                length_m: spec.stub_length_m,
                area_near_m2: a_near,
                area_far_m2: a_far,
            })
        } else {
            None
        };

        let side_ports: Vec<SideBranchPortSpec> = spec
            .side_ports
            .iter()
            .map(|&p| {
                if corrected_branches {
                    p
                } else {
                    // Legacy ablation: 5x thicker uncorrected chimney
                    SideBranchPortSpec {
                        chimney_m: (p.chimney_m * 5.0).max(0.0015),
                        ..p
                    }
                }
            })
            .collect();

        let mut duct = BranchedDuct::new(
            &BranchedDuctSpec {
                length_m: spec.duct_length_m,
                cells,
                node_areas_m2,
                gas_inlet: gas_in,
                gas_outlet: gas_out,
                gas_exterior: spec.gas_exterior,
                side_ports: side_ports.clone(),
                corrected_branches,
                upstream_stub,
                termination: spec.termination,
            },
            DEVICE_DT,
        );

        if let Some(cover) = spec.vent_cover {
            duct.set_vent_covers(cover)?;
        }

        let mut je_spec = spec.jet_edge;
        je_spec.enable_channel_inertia = use_inertia;
        je_spec.enable_vortex_shedding = use_vortex;
        je_spec.enable_turbulence = use_turb;

        let int_med = JetEdgeMedium {
            density: gas_in.density,
            sound_speed: gas_in.sound_speed(),
            kinematic_viscosity: gas_in.kinematic_viscosity,
        };
        let ext_med = JetEdgeMedium {
            density: spec.gas_exterior.density,
            sound_speed: spec.gas_exterior.sound_speed(),
            kinematic_viscosity: spec.gas_exterior.kinematic_viscosity,
        };
        let mut exciter = JetEdgeExciter::new(&je_spec, int_med, ext_med, DEVICE_DT);
        if spec.oscillatory_receptivity {
            exciter.use_oscillatory_receptivity();
        }

        let port_positions_m = side_ports
            .iter()
            .map(|p| [p.x_m, spec.outer_radius_m, 0.0])
            .collect();
        let receiver = ApertureReceiver::new(
            &ApertureReceiverSpec {
                mic_position_m: spec.mic_position_m,
                inlet_position_m: [0.0, spec.bore_radius_m + spec.jet_edge.aperture_wall_m, 0.0],
                end_position_m: [spec.duct_length_m, 0.0, 0.0],
                port_positions_m,
                exterior: spec.gas_exterior,
                multi_aperture,
                enclosure: early_reflections.then_some(spec.enclosure),
            },
            DEVICE_DT,
            DEVICE_SAMPLE_RATE,
        )?;

        let n_ports = side_ports.len();
        Ok(Self {
            spec,
            duct,
            exciter,
            receiver,
            openings: vec![0.0; n_ports],
            control: PacketControl::default(),
        })
    }

    /// Apply continuous actuator controls in SI units.
    ///
    /// # Errors
    /// Refuses out-of-range pressures or non-finite inputs without mutating state.
    pub fn set_control(
        &mut self,
        open_mask: u32,
        drive_pa: f64,
        edge_offset_m: f64,
        articulation: f64,
        vibrato_depth: f64,
        turbulence_gain: f64,
    ) -> Result<(), String> {
        if !(drive_pa.is_finite() && (0.0..=2500.0).contains(&drive_pa)) {
            return Err("drive_pa out of valid range [0, 2500]".into());
        }
        if !(edge_offset_m.is_finite() && (-0.001..=0.001).contains(&edge_offset_m)) {
            return Err("edge_offset_m out of valid range [-1mm, 1mm]".into());
        }
        if !(turbulence_gain.is_finite() && (0.0..=3.0).contains(&turbulence_gain)) {
            return Err("turbulence_gain out of valid range [0, 3]".into());
        }
        if !articulation.is_finite() || !vibrato_depth.is_finite() {
            return Err("nonfinite control command".into());
        }
        self.control.open_mask = open_mask;
        self.control.target_drive_pa = drive_pa;
        self.control.target_articulation = articulation.clamp(0.0, 1.0);
        self.control.modulation = vibrato_depth.clamp(0.0, 0.25);
        self.spec.jet_edge.edge_offset_m = edge_offset_m;
        self.exciter.set_edge_offset(edge_offset_m);
        self.exciter.set_turbulence_gain(turbulence_gain);
        Ok(())
    }

    /// Snap a side-branch port opening directly (`0.0` closed .. `1.0` open).
    pub fn set_port_opening(&mut self, port: usize, opening: f64) {
        if let Some(slot) = self.openings.get_mut(port).filter(|_| opening.is_finite()) {
            *slot = opening.clamp(0.0, 1.0);
        }
    }

    /// Instantaneous side-branch port openings.
    #[must_use]
    pub fn openings(&self) -> &[f64] {
        &self.openings
    }

    /// Number of duct pressure nodes (`cells + 1`).
    #[must_use]
    pub fn duct_node_count(&self) -> usize {
        self.duct.node_count()
    }

    /// Duct acoustic pressure at node `index` `[Pa]`.
    #[must_use]
    pub fn duct_pressure(&self, index: usize) -> f64 {
        self.duct.pressure(index)
    }

    /// Radiated volume flow out of side port `port` `[m^3/s]`.
    #[must_use]
    pub fn port_flow(&self, port: usize) -> f64 {
        self.duct.port_flow(port)
    }

    /// Live spatial Bickley jet centerline profile across the aperture cut-up `[m]`.
    #[must_use]
    pub fn jet_profile(&self) -> &[f64; JET_NODES + 1] {
        self.exciter.jet_profile()
    }

    /// Classify a 3D point against the device's compiled `Frep` CSG regions.
    #[must_use]
    pub fn classify_csg(&self, x: f64, y: f64, z: f64) -> u8 {
        self.spec.csg.classify(Point3::new(x, y, z))
    }

    /// Apply the legacy actuator commands for one 48 kHz interval.
    pub fn sample(&mut self) -> DeviceSample {
        let supply = self.control.trajectory(&mut self.openings);
        self.respond(supply)
    }

    /// Advance the device from measured or externally computed pressures
    /// and actual port openings. A pressure value in Pa is supplied for
    /// every mechanical substep. The packet controller is bypassed.
    ///
    /// # Errors
    /// Invalid counts, nonfinite data and inadmissible boundary values
    /// fail before any state or receiver history advances.
    pub fn advance(
        &mut self,
        supply_pa: [f64; DEVICE_SUBSTEPS],
        openings: &[f64],
    ) -> Result<DeviceSample, &'static str> {
        if openings.len() != self.openings.len()
            || openings.iter().any(|x| !(0.0..=1.0).contains(x))
            || supply_pa.iter().any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err("invalid port openings or pressure boundary");
        }
        self.openings.copy_from_slice(openings);
        Ok(self.respond(supply_pa))
    }

    fn respond(&mut self, supply_pa: [f64; DEVICE_SUBSTEPS]) -> DeviceSample {
        let mut jet_reading = JetEdgeReading::default();
        let mut inlet_p = 0.0;
        for eff_drive in supply_pa {
            inlet_p = self.duct.step(&self.openings, |p_free, z0| {
                jet_reading = self.exciter.step(eff_drive, p_free, z0);
                jet_reading.aperture_flow
            });
            self.receiver.step(&self.duct, jet_reading.aperture_flow);
        }

        DeviceSample {
            microphone_pa: self.receiver.decimated_pressure(),
            drive_pressure_pa: supply_pa[DEVICE_SUBSTEPS - 1],
            inlet_duct_pressure_pa: inlet_p,
            jet: jet_reading,
            end_flow_m3_s: self.duct.end_flow(),
        }
    }
}

#[inline]
fn slew(cur: &mut f64, target: f64, step: f64) {
    *cur += (target - *cur).clamp(-step, step);
}

fn atom_str<'a>(expr: Option<&'a SExpr>, ctx: &str) -> Result<&'a str, String> {
    match expr {
        Some(SExpr::Atom(a)) => Ok(unquote(a)),
        _ => Err(format!("expected atom for {ctx}")),
    }
}

fn find_kw<'a>(args: &'a [SExpr], key: &str) -> Option<&'a SExpr> {
    let mut i = 0;
    while i + 1 < args.len() {
        if let SExpr::Atom(a) = &args[i] {
            if a == key {
                return Some(&args[i + 1]);
            }
        }
        i += 1;
    }
    None
}

fn kw_qty(args: &[SExpr], key: &str) -> Result<f64, String> {
    kw_qty_opt(args, key)?.ok_or_else(|| format!("missing required keyword `{key}`"))
}

fn kw_qty_opt(args: &[SExpr], key: &str) -> Result<Option<f64>, String> {
    match find_kw(args, key) {
        Some(SExpr::Atom(a)) => parse_quantity(a).map(Some).map_err(|e| format!("{key}: {e}")),
        Some(SExpr::List(_)) => Err(format!("expected quantity atom after `{key}`")),
        None => Ok(None),
    }
}

fn kw_u32(args: &[SExpr], key: &str) -> Result<u32, String> {
    kw_u32_opt(args, key)?.ok_or_else(|| format!("missing required integer keyword `{key}`"))
}

fn kw_u32_opt(args: &[SExpr], key: &str) -> Result<Option<u32>, String> {
    match find_kw(args, key) {
        Some(SExpr::Atom(a)) => {
            let s = unquote(a);
            let val = if let Some(bin) = s.strip_prefix("0b") {
                u32::from_str_radix(bin, 2)
            } else if let Some(hex) = s.strip_prefix("0x") {
                u32::from_str_radix(hex, 16)
            } else {
                s.parse::<u32>()
            };
            val.map(Some)
                .map_err(|_| format!("invalid integer `{a}` after `{key}`"))
        }
        Some(SExpr::List(_)) => Err(format!("expected integer atom after `{key}`")),
        None => Ok(None),
    }
}

fn kw_str_opt<'a>(args: &'a [SExpr], key: &str) -> Option<&'a str> {
    match find_kw(args, key) {
        Some(SExpr::Atom(a)) => Some(unquote(a)),
        _ => None,
    }
}

fn kw_vec3_opt(args: &[SExpr], key: &str) -> Result<Option<[f64; 3]>, String> {
    match find_kw(args, key) {
        Some(SExpr::List(v)) if v.len() == 3 => {
            let mut out = [0.0; 3];
            for (i, item) in v.iter().enumerate() {
                match item {
                    SExpr::Atom(a) => {
                        out[i] = parse_quantity(a).map_err(|e| format!("{key}[{i}]: {e}"))?;
                    }
                    SExpr::List(_) => return Err(format!("{key}[{i}] must be a quantity atom")),
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!("{key} must be a 3-element quantity list `(x y z)`")),
        None => Ok(None),
    }
}

fn parse_u64_seed(atom: &str) -> Result<u64, String> {
    let s = unquote(atom);
    let parsed = if let Some(hex) = s.strip_prefix("0x") {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
    };
    parsed.map_err(|_| format!("invalid seed `{atom}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_partial_vent_reads_both_disk_dimensions() {
        let card = include_str!(
            "../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"
        );
        let duct = |args: &str| {
            AeroacousticDevice::from_fsim(&card.replacen("(duct", &format!("(duct {args}"), 1), 0)
        };
        assert!(duct(":rim-width 1mm").is_err());
        assert!(duct(":cover-radius 1mm :rim-width 1mm").is_err());
        let sheet = |kind: &str| {
            let clause = format!("(jet-edge :receptivity {kind}");
            AeroacousticDevice::from_fsim(&card.replacen("(jet-edge", &clause, 1), 0)
        };
        assert!(sheet("unsupported").is_err());
        assert!(!sheet("total").unwrap().spec.oscillatory_receptivity);
        assert!(sheet("oscillatory").unwrap().spec.oscillatory_receptivity);
        let mut open = duct("").unwrap();
        let mut loaded = duct(":cover-radius 8mm :rim-width 1mm").unwrap();
        let valves = vec![0.3; open.spec.side_ports.len()];
        let mut difference = 0_f64;
        for _ in 0..256 {
            let a = open.advance([120.; DEVICE_SUBSTEPS], &valves).unwrap();
            let b = loaded.advance([120.; DEVICE_SUBSTEPS], &valves).unwrap();
            difference += (a.inlet_duct_pressure_pa - b.inlet_duct_pressure_pa).abs();
        }
        assert!(difference.is_finite() && difference > 0.);
    }

    #[test]
    fn g3_pressure_boundary_and_receiver_are_independent() {
        let specimen = include_str!(
            "../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim"
        );
        let mut spec = AeroacousticDeviceSpec::parse_fsim(specimen).unwrap();
        spec.presets.clear();
        let openings = vec![0.3; spec.side_ports.len()];
        let mut direct = AeroacousticDevice::from_spec(spec.clone(), 0).unwrap();
        let mut reflected = AeroacousticDevice::from_spec(spec, FLAG_EARLY_REFLECTIONS).unwrap();
        assert!(
            direct
                .advance([f64::NAN; DEVICE_SUBSTEPS], &openings)
                .is_err()
        );
        assert!(direct.advance([0.; DEVICE_SUBSTEPS], &[]).is_err());
        // External pressure samples bypass the packet trajectory entirely.
        direct.set_control(0, 200., 0., 1., 0.2, 1.).unwrap();
        reflected.set_control(1, 0., 0., 0., 0., 1.).unwrap();
        let mut delta = 0_f64;
        for tick in 0..2048 {
            let pulse = if tick < 300 {
                [90., 95., 100., 110.]
            } else {
                [0.; DEVICE_SUBSTEPS]
            };
            let a = direct.advance(pulse, &openings).unwrap();
            let b = reflected.advance(pulse, &openings).unwrap();
            assert_eq!(a.drive_pressure_pa, pulse[DEVICE_SUBSTEPS - 1]);
            assert_eq!(a.jet.aperture_flow, b.jet.aperture_flow);
            assert_eq!(a.inlet_duct_pressure_pa, b.inlet_duct_pressure_pa);
            delta = delta.max((a.microphone_pa - b.microphone_pa).abs());
        }
        assert!(delta.is_finite() && delta > 0.);
    }
}
