//! Reference sampling and accelerator export for an admitted spatial model.
//! Every channel is a pressure in Pa on the solver's own clock.
#![deny(unsafe_code)]

use fs_vkplate::{Instrument, InstrumentImage};

pub mod plan;

// Device APIs require host buffer pointers. Only the bindings may cross
// this boundary. Their input is a sealed batch, never caller-mutated
// offsets or unpaired state arrays.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
#[allow(unsafe_code)]
pub mod cuda;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[allow(unsafe_code)]
pub mod metal;

/// Step from the supplied state. A failed step stops the sequence and reports
/// its index. A live model may continue across several successful calls.
pub fn pressure_history(model: &mut Instrument, steps: usize) -> Result<Vec<Vec<f64>>, String> {
    let channels = model.mics.len();
    if channels == 0 {
        return Err("pressure history requires at least one receiver".into());
    }
    let mut traces = vec![Vec::new(); channels];
    for row in &mut traces {
        row.try_reserve_exact(steps).map_err(|e| e.to_string())?;
    }
    let mut frame = vec![0.0; channels];
    for _ in 0..steps {
        model
            .try_step(&mut frame)
            .map_err(|e| format!("step {}: {e:?}", model.step_index))?;
        for (row, &value) in traces.iter_mut().zip(&frame) {
            if !value.is_finite() {
                return Err(format!("non-finite pressure at step {}", model.step_index));
            }
            row.push(value);
        }
    }
    Ok(traces)
}

/// Packed spatial operators shared by independent states. A state owns the
/// initial displacements, velocities, internal variables and scheduled
/// impacts. Cosmetic body names have no effect. Material bindings must match.
pub struct Batch {
    plan: plan::Plan,
    states: Vec<plan::SimState>,
}

impl Batch {
    pub fn plan(&self) -> &plan::Plan {
        &self.plan
    }

    pub fn states(&self) -> &[plan::SimState] {
        &self.states
    }

    /// Export unstepped models from the CPU owner. Each needs physical
    /// admission by fs-vkplate before this step. Preparing receiver taps
    /// fixes their positions but does not advance the clock.
    ///
    /// `item` is the number of nodes grouped per device work item.
    /// The host uses at most `workers` threads to invert Airy operators.
    pub fn prepare(
        assemblies: &mut [&mut Instrument],
        workers: usize,
        item: usize,
        exact_friction: bool,
    ) -> Result<Self, String> {
        let Some((first, rest)) = assemblies.split_first_mut() else {
            return Err("a surface batch cannot be empty".into());
        };
        if workers == 0 || item == 0 {
            return Err("the worker and item budgets must be positive".into());
        }
        if first.bodies.is_empty() || first.mics.is_empty() {
            return Err("device sampling needs moving bodies and pressure receivers".into());
        }
        plan::validate_assembly(first)?;
        let reference = first.try_image()?;
        let plan = plan::Plan::new(&reference, first, workers, item, exact_friction)?;
        let mut states = Vec::with_capacity(rest.len() + 1);
        states.push(plan.state(&reference)?);
        for (index, next) in rest.iter_mut().enumerate() {
            plan::validate_assembly(next)?;
            let image = next.try_image()?;
            let state = plan.state(&image)?;
            if !same_operators(&reference, &image) {
                return Err(format!("member {} needs different operators", index + 1));
            }
            states.push(state);
        }
        Ok(Self { plan, states })
    }
}

/// Plan::state checks dimensions, clock, gas, materials, contact and annular
/// coupling rows. Check the remaining immutable operators here while the
/// original image is still available. No second dense inverse is needed.
fn same_operators(first: &InstrumentImage, next: &InstrumentImage) -> bool {
    for (a, b) in first.bodies.iter().zip(&next.bodies) {
        if a.h != b.h
            || a.mass != b.mass
            || a.s0 != b.s0
            || a.s1 != b.s1
            || a.cf != b.cf
            || a.lap != b.lap
            || a.stiff != b.stiff
            || a.viscous != b.viscous
            || a.viscous_root != b.viscous_root
            || a.tension != b.tension
            || a.berger != b.berger
            || a.bias != b.bias
            || a.area != b.area
            || a.air_mass != b.air_mass
        {
            return false;
        }
        let geometry = |v: &fs_vkplate::VonKarmanImage| (v.eh, v.f.len());
        if a.vk.as_ref().map(geometry) != b.vk.as_ref().map(geometry) {
            return false;
        }
        if let (Some(x), Some(y)) = (&a.vk, &b.vk) {
            if x.nb != y.nb || x.l0 != y.l0 || x.rest_curv != y.rest_curv || x.z0 != y.z0 {
                return false;
            }
        }
    }
    let port = |p: &fs_vkplate::Port| (p.area, p.length, p.resistance);
    first.cavities.iter().zip(&next.cavities).all(|(a, b)| {
        a.heads == b.heads
            && a.volume == b.volume
            && a.port.as_ref().map(port) == b.port.as_ref().map(port)
    }) && first.mics.iter().zip(&next.mics).all(|(a, b)| {
        a.taps == b.taps
            && a.ptaps == b.ptaps
            && a.unbaffled == b.unbaffled
            && a.ring_len == b.ring_len
    }) && first.rads.len() == next.rads.len()
        && first
            .rads
            .iter()
            .zip(&next.rads)
            .all(|(a, b)| a.bodies == b.bodies && a.resistance == b.resistance)
        && first.links.len() == next.links.len()
        && first
            .links
            .iter()
            .zip(&next.links)
            .all(|(a, b)| (a.a, a.b, a.k, a.c) == (b.a, b.b, b.k, b.c))
        && first.drives.len() == next.drives.len()
        && first
            .drives
            .iter()
            .zip(&next.drives)
            .all(|(a, b)| a.body == b.body && a.node == b.node && a.knots == b.knots)
        && first.frictions.len() == next.frictions.len()
        && first
            .frictions
            .iter()
            .zip(&next.frictions)
            .all(|(a, b)| a.contact == b.contact && a.sx == b.sx && a.sy == b.sy && a.mu == b.mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_vkplate::{Body, Drive, Mic};
    use std::f64::consts::TAU;

    fn piston(mass: f64, force: f64) -> Instrument {
        let mut cell = Instrument::new(48_000.0);
        let mut piston = Body::point("accelerometer calibration piston", mass);
        piston.radiates = true;
        piston.h = 0.01;
        cell.add(piston);
        cell.drives.push(Drive {
            body: 0,
            node: 0,
            knots: vec![(0.0, force), (0.01, force)],
        });
        cell.mics.push(Mic::new([0.0, 0.0, 0.2]));
        cell
    }

    #[test]
    fn g1_piston_pressure_and_packed_drive_use_the_same_mechanical_clock() {
        let mut cell = piston(0.2, 1.5);
        let mut offset = cell.clone();
        offset.bodies[0].w[0] = 1.0e-5;
        let prepared = Batch::prepare(&mut [&mut cell, &mut offset], 1, 64, true).unwrap();
        assert_eq!(prepared.plan.dv_node, [0]);
        assert_eq!(prepared.plan.dv_v, [1.5, 1.5]);
        assert_eq!(prepared.states[1].w[0], 1.0e-5);
        assert_eq!(cell.step_index, 0);
        let expected = cell.gas().density * 0.01_f64.powi(2) / (TAU * 0.2) * (1.5 / 0.2);
        let start = pressure_history(&mut cell, 16).unwrap();
        assert_eq!(start[0], [0.0; 16]);
        let rest = pressure_history(&mut cell, 48).unwrap();
        assert!((rest[0][47] / expected - 1.0).abs() < 1e-9);
        assert_eq!(cell.step_index, 64);
    }

    #[test]
    fn g3_like_sized_models_cannot_share_different_physics() {
        let mut base = piston(0.2, 1.5);
        let mut other_mic = base.clone();
        other_mic.mics[0] = Mic::new([0.0, 0.0, 0.5]);
        let mut velocity = base.clone();
        velocity.mics[0] = Mic::first_order([0.0, 0.0, 0.2], 0.5, [0.0, 0.0, -1.0]).unwrap();
        for mut other in [piston(0.3, 1.5), piston(0.2, -1.5), other_mic, velocity] {
            assert!(Batch::prepare(&mut [&mut base, &mut other], 1, 64, true).is_err());
            assert_eq!(other.step_index, 0);
        }
        assert_eq!(base.step_index, 0);
        assert!(Batch::prepare(&mut [&mut base], 1, 64, true).is_ok());
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires an Apple Metal device"]
    fn g1_device_piston_reports_absolute_pascals_across_launches() {
        let mut cell = piston(0.2, 1.5);
        let batch = Batch::prepare(&mut [&mut cell], 1, 64, true).unwrap();
        let mut output = Vec::new();
        metal::run(
            &batch,
            64,
            true,
            metal::MetalStateMode::DoubleFloat,
            16,
            |first, samples| {
                assert_eq!(first, output.len());
                output.extend_from_slice(samples);
            },
        )
        .unwrap();
        assert_eq!(output.len(), 64);
        let cpu = pressure_history(&mut cell, 64).unwrap();
        let expected = cell.gas().density * 0.01_f64.powi(2) / (TAU * 0.2) * (1.5 / 0.2);
        assert!((output[63] / expected - 1.0).abs() < 1e-6);
        for (&p, &reference) in output.iter().zip(&cpu[0]) {
            assert!((p - reference).abs() < 1e-6 * expected);
        }
    }
}
