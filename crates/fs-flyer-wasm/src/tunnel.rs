//! The aircraft in a wind tunnel: the same wings, canard, rudders and strut drag that fly on the page
//! ([`crate::system`]), held at an angle in a steady stream, away from the ground and with the propellers off.
//!
//! It exists to be compared with `data/wright-flyer/tunnel-measurements-v1.tsv`, measurements of the 1903 Flyer in
//! real tunnels: [`crate::comparison`] sets the two side by side.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_flyer::aircraft::OpenLoopDesign;
use fs_ports::component::Component;
use fs_wing::component::{LOAD_DRAG_N, LOAD_LIFT_N, LiftingSurfaceComponent, LiftingSurfaceState};

use crate::system::{
    AirframeParasiteDrag, FLYER_SECTION, FlyerDynamicCard, FlyerSection, FlyerSectionMux,
    FlyerSystemError, SlipstreamCoupling, build_surfaces_with, design_of,
};

/// The area the measured coefficients refer to: both wings of the Flyer, 510 ft^2 [m^2] (AIAA 2004-0211). The
/// lattice's two plain rectangles have 48.7 m^2.
pub const REFERENCE_AREA_M2: f64 = 47.38;

/// The angle of the wing chord to the skid rail of the 1903 Flyer [deg] (Culick and Jex 1984, Fig. 11). Tunnel
/// angles are measured from the skid rail; the engine's body axis lies along the wing chord.
pub const FLYER_CHORD_TO_SKIDS_DEG: f64 = 4.07;

/// Lift, drag and pitching moment as coefficients on [`REFERENCE_AREA_M2`] and the wing chord.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TunnelLoads {
    /// Lift coefficient.
    pub cl: f64,
    /// Drag coefficient: wings, canard, rudders, struts, wires, engine and pilot.
    pub cd: f64,
    /// Pitching moment coefficient about the design's centre of gravity, nose up positive.
    pub cm_cg: f64,
}

/// The aircraft on its balance.
pub struct Tunnel {
    surfaces: LiftingSurfaceComponent<FlyerSectionMux>,
    state: LiftingSurfaceState,
    design: OpenLoopDesign,
    airframe_cda_m2: f64,
    rho_kg_m3: f64,
    temperature_k: f64,
    controls: usize,
    pool: ArenaPool,
    gate: CancelGate,
}

impl Tunnel {
    /// Mount the aircraft `card` describes.
    ///
    /// # Errors
    /// [`FlyerSystemError`] when the card's air or wings are refused.
    pub fn new(card: &FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        Self::with_section(card, FLYER_SECTION)
    }

    fn with_section(
        card: &FlyerDynamicCard,
        section: FlyerSection,
    ) -> Result<Self, FlyerSystemError> {
        let mut card = card.clone();
        card.ground_effect = false;
        let design = design_of(&card);
        let (surfaces, ..) =
            build_surfaces_with(&card, &design, SlipstreamCoupling::Disabled, section)?;
        let state = surfaces
            .initial_state([0.0, 0.0, -100.0], [1.0, 0.0, 0.0, 0.0], None)
            .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))?;
        let rho_kg_m3 = card.air_state()?.density;
        Ok(Self {
            surfaces,
            state,
            airframe_cda_m2: AirframeParasiteDrag::from_design(&design, rho_kg_m3).cda_m2(),
            rho_kg_m3,
            temperature_k: card.ambient_temp_k,
            // The canard, one warp channel a wing strip, and the rudder.
            controls: 2 * design.n_span_wing + 2,
            design,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
        })
    }

    /// The loads with the wing chord at `chord_deg` to a stream of `speed_mps` and the canard at `canard_deg` to the
    /// wing chord. The flow starts from the last angle asked for, as a tunnel's does when the model is turned.
    ///
    /// # Errors
    /// [`FlyerSystemError::AeroRefusal`] when the lift solve refuses.
    pub fn loads(
        &mut self,
        speed_mps: f64,
        chord_deg: f64,
        canard_deg: f64,
    ) -> Result<TunnelLoads, FlyerSystemError> {
        let alpha = chord_deg.to_radians();
        let mut inputs = vec![0.0; 10 + self.controls];
        // The component takes minus the velocity of the aircraft; the body and world axes coincide.
        inputs[0] = -speed_mps * alpha.cos();
        inputs[2] = -speed_mps * alpha.sin();
        inputs[9] = self.temperature_k;
        inputs[10] = canard_deg.to_radians();
        let mut next = self.state.clone();
        let mut out = vec![0.0; 14];
        let (surfaces, state, gate) = (&self.surfaces, &self.state, &self.gate);
        self.pool
            .scope(|arena| {
                let key = StreamKey {
                    seed: 0,
                    kernel_id: 0x5455_4E4C,
                    tile: 0,
                    iteration: 0,
                };
                let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                surfaces.propose(state, 1.0e-6, &inputs, &mut next, &mut out, &cx)
            })
            .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))?;
        self.state = next;
        // The state carries the pose along; the model stays where it is mounted.
        self.state.position_world = [0.0, 0.0, -100.0];
        self.state.orientation = [1.0, 0.0, 0.0, 0.0];
        let q_s = 0.5 * self.rho_kg_m3 * speed_mps * speed_mps * REFERENCE_AREA_M2;
        Ok(TunnelLoads {
            cl: out[10 + LOAD_LIFT_N] / q_s,
            cd: out[10 + LOAD_DRAG_N] / q_s + self.airframe_cda_m2 / REFERENCE_AREA_M2,
            cm_cg: out[4] / (q_s * self.design.wing_chord_m),
        })
    }
}

const DATA: &str = include_str!("../../../data/wright-flyer/tunnel-measurements-v1.tsv");
/// Near the Flyer's own airspeed; the coefficients do not depend on it.
pub(crate) const SPEED_MPS: f64 = 13.0;
pub(crate) const FULL: &str = "full-scale";
pub(crate) const STEEL: &str = "steel-1/8";

/// Measured `(x, cl)`: `x` is the angle, the drag or the moment, as the plot has it.
pub(crate) fn measured(model: &str, plot: &str, canard_deg: f64) -> Vec<(f64, f64)> {
    DATA.lines()
        .filter(|line| !line.starts_with('#') && !line.starts_with("model"))
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|f| f[0] == model && f[1] == plot && f[2].parse() == Ok(canard_deg))
        .filter_map(|f| Some((f[3].parse().ok()?, f[4].parse().ok()?)))
        .collect()
}

fn chord_to_skids(model: &str) -> f64 {
    match model {
        FULL => FLYER_CHORD_TO_SKIDS_DEG,
        STEEL => 4.60,
        _ => 3.5,
    }
}

pub(crate) type Sweep = Vec<(f64, TunnelLoads)>;

/// Our loads for `model` from -12 to 20 deg of the skid rail in half degrees, turned upward from the lowest.
pub(crate) fn sweep(
    section: FlyerSection,
    model: &str,
    canard_deg: f64,
) -> Result<Sweep, FlyerSystemError> {
    let mount = chord_to_skids(model);
    let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
    let mut tunnel = Tunnel::with_section(&card, section)?;
    (-24..=40)
        .map(|k| {
            let skids = 0.5 * f64::from(k);
            Ok((
                skids,
                tunnel.loads(SPEED_MPS, skids + mount, canard_deg - mount)?,
            ))
        })
        .collect()
}

/// The load at a measured angle, between the two neighbouring half degrees.
pub(crate) fn at_angle(sweep: &Sweep, deg: f64, of: fn(&TunnelLoads) -> f64) -> f64 {
    let i = sweep
        .partition_point(|(a, _)| *a < deg)
        .clamp(1, sweep.len() - 1);
    let ((a0, l0), (a1, l1)) = (&sweep[i - 1], &sweep[i]);
    of(l0) + (of(l1) - of(l0)) * (deg - a0) / (a1 - a0)
}

/// The load where the lift, on its way up, passes the measured one.
pub(crate) fn at_lift(sweep: &Sweep, cl: f64, of: fn(&TunnelLoads) -> f64) -> Option<f64> {
    sweep
        .windows(2)
        .find(|w| w[0].1.cl <= cl && w[1].1.cl > cl)
        .map(|w| {
            let t = (cl - w[0].1.cl) / (w[1].1.cl - w[0].1.cl);
            of(&w[0].1) + t * (of(&w[1].1) - of(&w[0].1))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::UNLISTED_DRAG_AREA_M2;

    /// Root mean square difference of the lift at the measured angles.
    fn lift_error(section: FlyerSection, model: &str) -> f64 {
        let s = sweep(section, model, 0.0).unwrap();
        let points = measured(model, "lift", 0.0);
        (points
            .iter()
            .map(|&(deg, cl)| (at_angle(&s, deg, |l| l.cl) - cl).powi(2))
            .sum::<f64>()
            / points.len() as f64)
            .sqrt()
    }

    /// The greatest lift the steel model reaches, and ours over the same angles.
    fn greatest_lift(section: FlyerSection) -> (f64, f64) {
        let points = measured(STEEL, "lift", 0.0);
        let last = points.iter().map(|p| p.0).fold(f64::MIN, f64::max);
        let ours = sweep(section, STEEL, 0.0).unwrap();
        (
            points.iter().map(|p| p.1).fold(f64::MIN, f64::max),
            ours.iter()
                .filter(|s| s.0 <= last)
                .map(|s| s.1.cl)
                .fold(f64::MIN, f64::max),
        )
    }

    /// Where [`FLYER_SECTION`] and [`crate::system::UNLISTED_DRAG_AREA_M2`] come from:
    /// `cargo test --release --manifest-path crates/fs-flyer-wasm/Cargo.toml --lib find_the_section -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints the fit; a few seconds"]
    fn find_the_section() {
        let mut section = FLYER_SECTION;
        for round in 0..5 {
            // The camber's deepest point from the full-scale lift.
            section.crest = (10..=50)
                .map(|k| 0.01 * f64::from(k))
                .min_by(|a, b| {
                    let error = |crest| lift_error(FlyerSection { crest, ..section }, FULL);
                    error(*a).total_cmp(&error(*b))
                })
                .unwrap();
            // The stall from the greatest lift of the steel model, the one model measured past it.
            let (mut low, mut high) = (0.10, 0.40);
            for _ in 0..20 {
                section.stall_turn_rad = 0.5 * (low + high);
                let (tunnel, ours) = greatest_lift(section);
                if ours < tunnel {
                    low = section.stall_turn_rad
                } else {
                    high = section.stall_turn_rad
                }
            }
            // The airframe's further drag from the full-scale drag.
            let s = sweep(section, FULL, 0.0).unwrap();
            let points = measured(FULL, "drag", 0.0);
            let short = points
                .iter()
                .map(|&(cd, cl)| cd - at_lift(&s, cl, |l| l.cd).unwrap())
                .sum::<f64>()
                / points.len() as f64;
            let unlisted_m2 = UNLISTED_DRAG_AREA_M2 + short * REFERENCE_AREA_M2;
            println!(
                "round {round}: {section:?}, {unlisted_m2:.3} m^2 unlisted drag area; lift error full-scale {:.4}, steel {:.4}",
                lift_error(section, FULL),
                lift_error(section, STEEL)
            );
        }
    }
}
