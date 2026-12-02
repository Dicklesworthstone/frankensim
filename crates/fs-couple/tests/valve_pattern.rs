//! Bitwise traces of the three original valve owners through contact and release.

use fs_couple::acoustic_realize::AcousticRealizeError;
use fs_couple::bernoulli_aperture::BernoulliAperture;
use fs_couple::bernoulli_aperture::dynamic::{
    ApertureDrive, ApertureFrame, ApertureState, DynamicAperture, DynamicApertureSpec,
};
use fs_couple::bernoulli_aperture::modal::{ApertureMode, ModalAperture, ModalApertureSpec};
use fs_couple::bernoulli_aperture::paired::{
    ApertureBlade, BladeState, PairedAperture, PairedApertureLimits, PairedApertureSpec,
};
use fs_dcontact::Obstacle;
use fs_phs::SolveCertificate;

const STEPS: u64 = 4096;
const DT: f64 = 2e-6;
const REST: f64 = 4e-4;
const WIDTH: f64 = 0.013;
const RHO: f64 = 1.2;
const Z: f64 = 1e6;
// Direct-owner captures from committed 243bedd667, locked nightly-2026-07-06.
// The single owner now uses the actual landing velocity and loss. Against the
// original 47e466c06cce trace, only the two stopped landings changed numerically.
// The other changed records are signed zeros in swept flow and mechanical work.
const SINGLE: &str = "f22ffa615d59f661a66603176e6e2907822a4e7e8ee57812e6899d40ad2e6352";
const PAIRED: &str = "eb7db96c22ee7d0bf40f43c86f48f87555098d16768f88a88719e7bd268c231d";
const MODAL: &str = "3d79b6c22a882417cd4e43715aeea41f53ed61445798a5e9edb10e12ce16ab15";

fn obstacle() -> Obstacle {
    Obstacle::new(
        vec![-1.0],
        1,
        1,
        vec![0.0],
        vec![1.0],
        1e8,
        2.0,
        "synthetic common gap contact".into(),
    )
    .unwrap()
}

fn limits() -> PairedApertureLimits {
    PairedApertureLimits {
        maximum_abs_displacement_m: 0.01,
        maximum_abs_velocity_m_s: 100.0,
        maximum_energy_j: 1.0,
        max_evaluations: 256,
        velocity_tolerance_m_s: 1e-13,
        relative_tolerance: 1e-11,
    }
}

fn drive(step: u64) -> ApertureDrive {
    let level = match step {
        0..=1023 => step as f64 / 1024.0,
        1024..=2047 => 1.0,
        2048..=3071 => (3072 - step) as f64 / 1024.0,
        _ => 0.0,
    };
    ApertureDrive {
        upstream_pressure_pa: 2500.0 * level,
        incoming_pressure_pa: 3.0 * (step % 19) as f64,
        body_flow_m3_s: if step % 31 < 12 { 1e-7 } else { -1e-7 },
    }
}

#[derive(Default)]
struct Trace(Vec<u8>);

impl Trace {
    fn int(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    fn floats(&mut self, values: impl IntoIterator<Item = f64>) {
        for value in values {
            self.int(value.to_bits());
        }
    }

    fn aperture(&mut self, frame: ApertureFrame) {
        self.int(frame.step);
        self.floats([
            frame.time_s,
            frame.state.opening_m,
            frame.state.opening_velocity_m_s,
            frame.midpoint_opening_m,
            frame.outgoing_pressure_pa,
            frame.bore_pressure_pa,
            frame.jet_flow_m3_s,
            frame.swept_flow_m3_s,
            frame.bore_flow_m3_s,
            frame.flow_residual_m3_s,
            frame.stored_energy_j,
            frame.storage_change_j,
            frame.dissipated_energy_j,
            frame.pressure_work_j,
            frame.mechanical_work_j,
            frame.relaxation_energy_j,
            frame.relaxation_loss_j,
        ]);
    }

    fn blade(&mut self, state: BladeState) {
        self.floats([state.displacement_m, state.velocity_m_s]);
    }

    fn certificate(&mut self, c: SolveCertificate) {
        self.int(c.site as u64);
        self.floats([
            c.residual,
            c.requested_budget,
            c.effective_budget,
            c.scale,
            c.rounding_floor,
        ]);
        self.int(u64::from(c.floor_raised));
        self.int(c.iterations as u64);
        self.int(c.stagnant_iterations as u64);
    }
}

fn capture(
    name: &str,
    expected: &str,
    mut step: impl FnMut(
        ApertureDrive,
        [f64; 2],
        &mut Trace,
    ) -> Result<ApertureFrame, AcousticRealizeError>,
) {
    let mut trace = Trace::default();
    let mut closed = false;
    let mut reopened = false;
    let mut least_opening = f64::INFINITY;
    for n in 0..STEPS {
        let forces = if n % 96 < 50 {
            [5e-4, -2e-4]
        } else {
            [-3e-4, 1e-4]
        };
        if n == 1800 {
            let refused = ApertureDrive {
                upstream_pressure_pa: f64::NAN,
                ..drive(n)
            };
            let mut discarded = Trace::default();
            let error = step(refused, forces, &mut discarded).unwrap_err();
            let diagnostic = format!("{error:?}");
            trace.int(diagnostic.len() as u64);
            trace.0.extend(diagnostic.bytes());
        }
        let candidate = step(drive(n), forces, &mut trace);
        assert!(candidate.is_ok(), "{name} step {n}: {candidate:?}");
        let frame = candidate.unwrap();
        assert_eq!(frame.step, n + 1, "{name} accepted an extra step");
        reopened |= closed && n > 3072 && frame.midpoint_opening_m > REST / 2.0;
        least_opening = least_opening.min(frame.state.opening_m);
        closed |= frame.state.opening_m <= 0.0;
        trace.aperture(frame);
    }
    assert!(
        closed && reopened,
        "{name} must close and reopen (closed={closed}, reopened={reopened}, least_opening={least_opening:e})"
    );
    let digest = fs_blake3::hash_bytes(&trace.0).to_hex();
    assert_eq!(digest, expected, "{name} frame bits diverged");
}

#[test]
fn single_host_reproduces_direct_dynamic_aperture_frame_bits() {
    let mut wall = DynamicAperture::new(
        DynamicApertureSpec {
            aperture: BernoulliAperture {
                rest_opening_m: REST,
                width_m: WIDTH,
                closing_pressure_pa: 900.0,
            },
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            damping_ratio: 0.35,
            density_kg_m3: RHO,
            impedance_pa_s_m3: Z,
            time_step_s: DT,
            max_steps: STEPS,
        },
        ApertureState {
            opening_m: REST,
            opening_velocity_m_s: 0.0,
        },
        obstacle(),
    )
    .unwrap();
    capture("single", SINGLE, |drive, forces, _| {
        wall.step_with_force(drive, forces[0])
    });
}

fn blades() -> [ApertureBlade; 2] {
    [
        ApertureBlade {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            damping_n_s_m: 0.03,
            pressure_area_m2: 1.25e-4,
        },
        ApertureBlade {
            mass_kg: 8e-6,
            stiffness_n_m: 720.0,
            damping_n_s_m: 0.02,
            pressure_area_m2: 8e-5,
        },
    ]
}

#[test]
fn paired_host_reproduces_direct_paired_frame_bits() {
    let mut wall = PairedAperture::new(
        PairedApertureSpec {
            rest_opening_m: REST,
            width_m: WIDTH,
            blades: blades(),
            density_kg_m3: RHO,
            impedance_pa_s_m3: Z,
            time_step_s: DT,
            max_steps: STEPS,
            limits: limits(),
        },
        [BladeState::default(); 2],
        obstacle(),
    )
    .unwrap();
    capture("paired", PAIRED, |drive, forces, trace| {
        let frame = wall.step_with_forces(drive, forces)?;
        for blade in frame.blades {
            trace.blade(blade);
        }
        trace.floats([frame.pressure_drop_pa, frame.contact_force_n]);
        trace.floats(frame.blade_contact_forces_n);
        trace.floats(frame.momentum_residual_n);
        Ok(frame.aperture)
    });
}

#[test]
fn modal_host_reproduces_direct_modal_frame_bits() {
    let [a, b] = blades();
    let mode = |blade: ApertureBlade, force_projection| ApertureMode {
        mass_kg: blade.mass_kg,
        stiffness_n_m: blade.stiffness_n_m,
        damping_n_s_m: blade.damping_n_s_m,
        pressure_area_m2: blade.pressure_area_m2,
        gap_projection: 1.0,
        force_projection,
    };
    let mut wall = ModalAperture::new(
        ModalApertureSpec {
            rest_opening_m: REST,
            width_m: WIDTH,
            modes: vec![
                mode(a, [1.0, 0.0]),
                mode(b, [0.0, 1.0]),
                ApertureMode {
                    mass_kg: 8e-6,
                    stiffness_n_m: 1800.0,
                    damping_n_s_m: 0.02,
                    pressure_area_m2: -2e-5,
                    gap_projection: -0.2,
                    force_projection: [-0.3, 0.7],
                },
            ],
            density_kg_m3: RHO,
            impedance_pa_s_m3: Z,
            time_step_s: DT,
            max_steps: STEPS,
            limits: limits(),
        },
        vec![BladeState::default(); 3],
        obstacle(),
    )
    .unwrap();
    capture("modal", MODAL, |drive, forces, trace| {
        let frame = wall.step(drive, forces)?;
        for mode in frame.modes {
            trace.blade(mode);
        }
        trace.floats([frame.pressure_drop_pa, frame.contact_force_n]);
        trace.floats(frame.momentum_residual_n);
        trace.certificate(frame.work_certificate);
        trace.certificate(frame.flow_certificate);
        for pressure in frame.spatial_pressure {
            trace.floats([pressure.amplitude_pa, pressure.flow_m3_s, pressure.work_j]);
        }
        Ok(frame.aperture)
    });
}
