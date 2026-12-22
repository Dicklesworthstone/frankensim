//! Passive reduction of the finite pressure band above the live cavity modes.
use super::Error;
use fs_couple::{render::plate::impact::radiation::{MAX_JOINT_STATES, Model, Pole}, vibroacoustic::CavityModes};
use fs_exec::CancelGate;
use fs_modal::{added_inertia::Projection, residual_flexibility::{self, BandResolution, PortMode}};
use fs_plate::{ModePair, PlateModel};
use std::f64::consts::{PI, TAU};

pub(super) struct PreparedTail {
    pub modes: Vec<ModePair>,
    /// Each row is one new mode expressed in the original exterior basis.
    pub axes: Vec<Vec<f64>>,
    pub load: Option<Model>,
}

fn poll(gate: &CancelGate) -> Result<(), Error> {
    if gate.is_requested() { Err("cavity tail preparation cancelled".into()) } else { Ok(()) }
}

fn ritz_poles(
    pressure: &CavityModes, overlaps: &[f64], n: usize, cutoff_hz: f64, gate: &CancelGate,
) -> Result<Vec<PortMode>, Error> {
    let count = pressure.omegas.len();
    let omitted: Vec<_> = (0..count).filter(|&i| pressure.omegas[i] > TAU * cutoff_hz).collect();
    let stiffness: Vec<_> = omitted.iter().map(|&i| pressure.omegas[i].powi(2)).collect();
    let pressure_scale: Vec<_> = omitted.iter().map(|&i|
        (pressure.rho0 * pressure.c0.powi(2) / pressure.lambdas[i]).sqrt()).collect();
    let drives: Vec<Vec<f64>> = (0..n).map(|row| omitted.iter().zip(&pressure_scale)
        .map(|(&i, &scale)| overlaps[(row + 1) * count + i] * scale).collect()).collect();

    Ok(residual_flexibility::reduce(&stiffness, &drives, gate)?)
}

pub(super) fn prepare(
    model: &mut PlateModel, dry: &[ModePair], pressure: &CavityModes, overlaps: &[f64],
    cutoff_hz: f64, clock_hz: u32, exterior: Option<Model>, gate: &CancelGate,
) -> Result<PreparedTail, Error> {
    let n = dry.len();
    let pressures = pressure.omegas.len();
    if model.free == 0 || model.free > 2048 || !(1..=32).contains(&n)
        || pressure.lambdas.len() != pressures || overlaps.len() != (n + 1) * pressures
    { return Err("cavity tail exceeds its head mass or pressure interface bounds".into()); }
    if let Some(load) = &exterior {
        load.validate()?;
        if load.ports != n { return Err("exterior load is missing dry head ports".into()); }
    }
    let mut exterior = exterior.map_or_else(Vec::new, |load| load.poles);
    if exterior.len() > MAX_JOINT_STATES / 2 { return Err("exterior load exceeds the impact pole budget".into()); }
    let poles = ritz_poles(pressure, overlaps, n, cutoff_hz, gate)?;
    let space = Projection::new(&model.k, &model.m, dry, gate)?;
    // Exterior poles retain their damping and must all remain dynamic.
    let fixed: Vec<_> = exterior.iter().map(|pole| PortMode {
        omega_rad_s: pole.omega,
        coupling: pole.coupling.clone(),
    }).collect();
    let band = BandResolution {
        clock_hz: f64::from(clock_hz),
        phase_limit_rad: 0.9 * PI,
        coupling_limit: 0.25,
        relative_group_gap: 0.001,
    }.resolve(&space, &fixed, &poles, gate)?;
    for (pole, row) in exterior.iter_mut().zip(band.fixed_rows) {
        pole.coupling = row;
    }
    exterior.extend(band.dynamic.into_iter().map(|mode| Pole {
        omega: mode.omega_rad_s,
        zeta: 0.0,
        coupling: mode.coupling,
    }));
    let load = (!exterior.is_empty()).then_some(Model { ports: n, poles: exterior });
    if let Some(mapped) = &load { mapped.validate()?; }
    poll(gate)?;
    model.m = band.structure.mass;
    Ok(PreparedTail { modes: band.structure.modes, axes: band.structure.axes, load })
}
