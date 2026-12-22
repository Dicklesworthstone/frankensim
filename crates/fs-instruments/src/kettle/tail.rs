//! Passive reduction of the finite pressure band above the live cavity modes.
use super::Error;
use fs_couple::{render::plate::impact::radiation::{MAX_JOINT_STATES, Model, Pole}, vibroacoustic::CavityModes};
use fs_exec::CancelGate;
use fs_modal::{added_inertia::Projection, residual_flexibility};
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn ritz_poles(
    pressure: &CavityModes, overlaps: &[f64], n: usize, cutoff_hz: f64, gate: &CancelGate,
) -> Result<Vec<Pole>, Error> {
    let count = pressure.omegas.len();
    let omitted: Vec<_> = (0..count).filter(|&i| pressure.omegas[i] > TAU * cutoff_hz).collect();
    let stiffness: Vec<_> = omitted.iter().map(|&i| pressure.omegas[i].powi(2)).collect();
    let pressure_scale: Vec<_> = omitted.iter().map(|&i|
        (pressure.rho0 * pressure.c0.powi(2) / pressure.lambdas[i]).sqrt()).collect();
    let drives: Vec<Vec<f64>> = (0..n).map(|row| omitted.iter().zip(&pressure_scale)
        .map(|(&i, &scale)| overlaps[(row + 1) * count + i] * scale).collect()).collect();

    let modes = residual_flexibility::reduce(&stiffness, &drives, gate)?;
    Ok(modes.into_iter().map(|mode| Pole {
        omega: mode.omega_rad_s,
        zeta: 0.0,
        coupling: mode.coupling,
    }).collect())
}

fn coupling_norm(rows: &[Vec<f64>], n: usize) -> f64 {
    rows.iter().map(|row| row.iter().map(|entry| entry.abs()).sum::<f64>())
        .chain((0..n).map(|j| rows.iter().map(|row| row[j].abs()).sum()))
        .fold(0.0, f64::max)
}

fn orient(axes: &mut [Vec<f64>], values: &[f64], poles: &[Pole], gate: &CancelGate)
    -> Result<(), Error>
{
    let n = axes.len();
    let mut rows: Vec<Vec<_>> = poles.iter().map(|pole|
        axes.iter().map(|axis| dot(axis, &pole.coupling)).collect()).collect();
    for _ in 0..4 {
        for j in 0..n {
            for i in 0..j {
                if (values[j] - values[i]).abs() > 1e-8 * values[j].max(values[i]) { continue; }
                poll(gate)?;
                let mut other_columns = vec![0.0; n];
                let mut other_rows = Vec::with_capacity(rows.len());
                for row in &rows {
                    let mut sum = 0.0;
                    for (column, value) in row.iter().enumerate() {
                        if column != i && column != j {
                            sum += value.abs();
                            other_columns[column] += value.abs();
                        }
                    }
                    other_rows.push(sum);
                }
                let unchanged = other_columns.into_iter().fold(0.0, f64::max);
                let mut best = (coupling_norm(&rows, n), 0.0, 1.0);
                for angle in 1..64 {
                    let (sin, cos) = (f64::from(angle) * (PI / 128.0)).sin_cos();
                    let (mut left, mut right, mut maximum) = (0.0, 0.0, unchanged);
                    for (row, &other) in rows.iter().zip(&other_rows) {
                        let a = (cos * row[i] - sin * row[j]).abs();
                        let b = (sin * row[i] + cos * row[j]).abs();
                        left += a;
                        right += b;
                        maximum = maximum.max(other + a + b);
                    }
                    let bound = maximum.max(left).max(right);
                    if bound < best.0 { best = (bound, sin, cos); }
                }
                let (_, sin, cos) = best;
                if sin != 0.0 {
                    for index in 0..n {
                        let (a, b) = (axes[i][index], axes[j][index]);
                        axes[i][index] = cos * a - sin * b;
                        axes[j][index] = sin * a + cos * b;
                    }
                    for row in &mut rows {
                        let (a, b) = (row[i], row[j]);
                        row[i] = cos * a - sin * b;
                        row[j] = sin * a + cos * b;
                    }
                }
            }
        }
    }
    Ok(())
}

struct Selection {
    axes: Vec<Vec<f64>>,
    static_roots: Vec<Vec<f64>>,
    load: Vec<Pole>,
    clock_floor: f64,
}

fn candidate(
    space: &Projection<'_>, exterior: &[Pole], poles: &[Pole], active: &[bool], gate: &CancelGate,
) -> Result<Selection, Error> {
    let static_roots: Vec<Vec<_>> = poles.iter().zip(active).filter(|(_, retain)| !**retain)
        .map(|(pole, _)| pole.coupling.iter().map(|value| value / pole.omega).collect()).collect();
    let modes = space.trial(&static_roots, gate)?;
    let n = modes.len();
    let values: Vec<_> = modes.iter().map(|mode| mode.lambda).collect();
    let mut axes: Vec<_> = modes.into_iter().map(|mode| mode.phi).collect();
    let load: Vec<_> = exterior.iter().cloned().chain(
        poles.iter().zip(active).filter(|(_, retain)| **retain).map(|(pole, _)| pole.clone())).collect();
    orient(&mut axes, &values, &load, gate)?;
    let mapped: Vec<_> = load.iter().map(|pole|
        axes.iter().map(|axis| dot(axis, &pole.coupling)).collect()).collect();
    let frequency_floor = load.iter().map(|pole| pole.omega / (0.9 * PI)).fold(0.0, f64::max);
    let clock_floor = frequency_floor.max(coupling_norm(&mapped, n) / 0.25);
    Ok(Selection { axes, static_roots, load, clock_floor })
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
    let exterior = exterior.map_or_else(Vec::new, |load| load.poles);
    if exterior.len() > MAX_JOINT_STATES / 2 { return Err("exterior load exceeds the impact pole budget".into()); }
    let poles = ritz_poles(pressure, overlaps, n, cutoff_hz, gate)?;
    let space = Projection::new(&model.k, &model.m, dry, gate)?;
    let mut groups = Vec::new();
    for (i, pole) in poles.iter().enumerate() {
        if i == 0 || pole.omega - poles[i - 1].omega > 0.001 * poles[i - 1].omega {
            groups.push(Vec::new());
        }
        groups.last_mut().expect("a frequency group exists").push(i);
    }
    let score = |group: &[usize]| -> f64 {
        group.iter().map(|&i| dot(&poles[i].coupling, &poles[i].coupling) / poles[i].omega.powi(4)).sum()
    };
    groups.sort_by(|a, b| score(b).total_cmp(&score(a)));
    let mut active = vec![false; poles.len()];
    for group in &groups {
        poll(gate)?;
        for &i in group { active[i] = true; }
        if candidate(&space, &exterior, &poles, &active, gate)?.clock_floor >= f64::from(clock_hz) {
            for &i in group { active[i] = false; }
        }
    }
    let mut selection = candidate(&space, &exterior, &poles, &active, gate)?;
    if selection.clock_floor >= f64::from(clock_hz) {
        return Err("finite cavity tail exceeds the radiation clock guard".into());
    }
    let loaded = space.lift(&selection.static_roots, selection.axes, gate)?;
    for pole in &mut selection.load {
        pole.coupling = loaded.axes.iter().map(|axis| dot(axis, &pole.coupling)).collect();
    }
    let load = (!selection.load.is_empty()).then_some(Model { ports: n, poles: selection.load });
    if let Some(mapped) = &load { mapped.validate()?; }
    poll(gate)?;
    model.m = loaded.mass;
    Ok(PreparedTail { modes: loaded.modes, axes: loaded.axes, load })
}
