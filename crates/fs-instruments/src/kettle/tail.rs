//! Passive reduction of the finite pressure band above the live cavity modes.
use super::Error;
use fs_couple::{render::plate::impact::radiation::{MAX_JOINT_STATES, Model, Pole}, vibroacoustic::CavityModes};
use fs_exec::CancelGate;
use fs_la::{eigen::householder_eigh, factor::cholesky_cancellable};
use fs_plate::{ModePair, PlateModel};
use fs_sparse::Csr;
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

fn norm(column: &[f64]) -> f64 {
    column.iter().fold(0.0_f64, |size, value| size.hypot(*value))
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

    // The trial space contains K^-1 B. A congruence on that space preserves
    // the complete static compliance B^T K^-1 B of the omitted oscillators.
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n);
    for drive in &drives {
        poll(gate)?;
        let mut column: Vec<_> = drive.iter().zip(&stiffness).map(|(b, k)| b / k).collect();
        let size = norm(&column);
        if !size.is_finite() { return Err("nonfinite cavity tail trial vector".into()); }
        if size == 0.0 { continue; }
        for value in &mut column { *value /= size; }
        for _ in 0..2 {
            for prior in &basis {
                let overlap = dot(prior, &column);
                for (value, prior) in column.iter_mut().zip(prior) { *value -= overlap * prior; }
            }
        }
        let size = norm(&column);
        if size <= 8.0 * f64::EPSILON * omitted.len() as f64 { continue; }
        for value in &mut column { *value /= size; }
        basis.push(column);
    }
    let rank = basis.len();
    if rank == 0 { return Ok(Vec::new()); }
    let mut matrix = vec![0.0; rank * rank];
    for i in 0..rank {
        poll(gate)?;
        for j in 0..=i {
            let value = (0..omitted.len()).map(|k| basis[i][k] * stiffness[k] * basis[j][k]).sum();
            matrix[i * rank + j] = value;
            matrix[j * rank + i] = value;
        }
    }
    if matrix.iter().any(|value| !value.is_finite()) { return Err("cavity tail stiffness overflow".into()); }
    let (values, vectors) = householder_eigh(&matrix, rank);
    if values.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err("cavity tail failed positive stiffness admission".into());
    }
    let projected: Vec<Vec<_>> = drives.iter()
        .map(|drive| basis.iter().map(|column| dot(drive, column)).collect()).collect();
    let poles: Vec<_> = values.into_iter().enumerate().map(|(j, value)| Pole {
        omega: value.sqrt(),
        zeta: 0.0,
        coupling: projected.iter().map(|row|
            (0..rank).map(|i| row[i] * vectors[i * rank + j]).sum()).collect(),
    }).collect();
    let mut scale = 0.0_f64;
    let mut defect = 0.0_f64;
    for i in 0..n {
        for j in 0..=i {
            let original: f64 = (0..omitted.len()).map(|k| drives[i][k] * drives[j][k] / stiffness[k]).sum();
            let reduced: f64 = poles.iter().map(|p| (p.coupling[i] / p.omega) * (p.coupling[j] / p.omega)).sum();
            if !original.is_finite() || !reduced.is_finite() { return Err("cavity tail static work overflow".into()); }
            scale = scale.max(original.abs());
            defect = defect.max((original - reduced).abs());
        }
    }
    if defect > 1e-10 * scale { return Err("reduced cavity tail lost static pressure work".into()); }
    Ok(poles)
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
    k: &[f64], n: usize, exterior: &[Pole], poles: &[Pole], active: &[bool], gate: &CancelGate,
) -> Result<Selection, Error> {
    let static_roots: Vec<Vec<_>> = poles.iter().zip(active).filter(|(_, retain)| !**retain)
        .map(|(pole, _)| pole.coupling.iter().map(|value| value / pole.omega).collect()).collect();
    let mut mass = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let addition: f64 = static_roots.iter().map(|root| root[i] * root[j]).sum();
            let value = if i == j { 1.0 + addition } else { addition };
            mass[i * n + j] = value;
            mass[j * n + i] = value;
        }
    }
    if k.iter().chain(&mass).any(|value| !value.is_finite()) {
        return Err("nonfinite cavity-loaded head pencil".into());
    }
    poll(gate)?;
    let modes = fs_modal::eigh_gen_dense(k, &mass, n)?;
    if modes.iter().any(|mode| !mode.lambda.is_finite() || mode.lambda <= 0.0
        || !mode.residual.is_finite() || mode.residual > 1e-8 * mode.lambda) {
        return Err("cavity-loaded head has invalid modal stiffness".into());
    }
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

fn enrich_head(
    model: &mut PlateModel, dry: &[ModePair], mass_modes: &[Vec<f64>], selection: &mut Selection,
    gate: &CancelGate,
) -> Result<Vec<ModePair>, Error> {
    let dofs = model.free;
    let physical_roots: Vec<Vec<f64>> = selection.static_roots.iter().map(|weights|
        (0..dofs).map(|i| mass_modes.iter().zip(weights)
            .map(|(column, weight)| column[i] * weight).sum()).collect()).collect();
    let mut mass = model.m.to_dense();
    for i in 0..dofs {
        poll(gate)?;
        for j in 0..=i {
            let value = mass[i * dofs + j] + physical_roots.iter().map(|root| root[i] * root[j]).sum::<f64>();
            if !value.is_finite() || mass[i * dofs + j] != mass[j * dofs + i] {
                return Err("invalid augmented head mass".into());
            }
            mass[i * dofs + j] = value;
            mass[j * dofs + i] = value;
        }
    }
    let factor = cholesky_cancellable(&mass, dofs, &mut || gate.is_requested())
        .map_err(|error| format!("cavity-loaded head mass factorization failed: {error:?}"))?;
    let (mut starts, mut columns, mut coefficients) = (vec![0], Vec::new(), Vec::new());
    for row in mass.chunks_exact(dofs) {
        poll(gate)?;
        for (i, &value) in row.iter().enumerate() {
            if value != 0.0 { columns.push(i); coefficients.push(value); }
        }
        starts.push(columns.len());
    }
    let mass = Csr::from_parts(dofs, dofs, starts, columns, coefficients);
    let mut modes: Vec<ModePair> = Vec::with_capacity(dry.len());
    for axis in &mut selection.axes {
        poll(gate)?;
        let mut phi: Vec<f64> = (0..dofs).map(|i|
            dry.iter().zip(&*axis).map(|(mode, &value)| mode.phi[i] * value).sum()).collect();
        let (mut m_phi, mut k_phi) = (vec![0.0; dofs], vec![0.0; dofs]);
        mass.spmv(&phi, &mut m_phi);
        let scale = dot(&phi, &m_phi).sqrt();
        if !scale.is_finite() || scale <= 0.0 { return Err("cavity head mode has invalid mass".into()); }
        for value in &mut phi { *value /= scale; }
        for value in axis { *value /= scale; }
        mass.spmv(&phi, &mut m_phi);
        model.k.spmv(&phi, &mut k_phi);
        let lambda = dot(&phi, &k_phi);
        let residual: Vec<_> = k_phi.iter().zip(&m_phi).map(|(&k, &m)| lambda.mul_add(-m, k)).collect();
        let mut weighted = residual.clone();
        factor.solve(&mut weighted);
        let bound = dot(&residual, &weighted).sqrt();
        if !lambda.is_finite() || lambda <= 0.0 || !bound.is_finite() || bound > 1e-6 * lambda
            || modes.iter().any(|mode| dot(&mode.phi, &m_phi).abs() > 1e-8)
        { return Err("cavity-loaded head failed its original pencil check".into()); }
        modes.push(ModePair { lambda, phi, residual: bound, interval: (lambda - bound, lambda + bound) });
    }
    model.m = mass;
    Ok(modes)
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
    let mut k = vec![0.0; n * n];
    let mut mass_modes = Vec::with_capacity(n);
    for (i, mode) in dry.iter().enumerate() {
        poll(gate)?;
        let mut physical_mass = vec![0.0; model.free];
        let mut physical_stiffness = vec![0.0; model.free];
        model.m.spmv(&mode.phi, &mut physical_mass);
        model.k.spmv(&mode.phi, &mut physical_stiffness);
        for j in 0..=i {
            let value = dot(&dry[j].phi, &physical_stiffness);
            k[i * n + j] = value;
            k[j * n + i] = value;
        }
        mass_modes.push(physical_mass);
    }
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
        if candidate(&k, n, &exterior, &poles, &active, gate)?.clock_floor >= f64::from(clock_hz) {
            for &i in group { active[i] = false; }
        }
    }
    let mut selection = candidate(&k, n, &exterior, &poles, &active, gate)?;
    if selection.clock_floor >= f64::from(clock_hz) {
        return Err("finite cavity tail exceeds the radiation clock guard".into());
    }
    let modes = enrich_head(model, dry, &mass_modes, &mut selection, gate)?;
    for pole in &mut selection.load {
        pole.coupling = selection.axes.iter().map(|axis| dot(axis, &pole.coupling)).collect();
    }
    let load = (!selection.load.is_empty()).then_some(Model { ports: n, poles: selection.load });
    poll(gate)?;
    Ok(PreparedTail { modes, axes: selection.axes, load })
}
