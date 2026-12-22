//! Reduction for impacts on a flexible support. Examples include a drop
//! test on a floor, wheel loads on a bridge deck, or rivets in sheet metal.
//! All inputs are mass-normalized FE modes and colocated force/velocity rows.
//! A unit impulse at one port at a time gives the initial modal velocities.
//! We rank directions by their share of the integrated dissipated power.
//! This is a cold projection. No time-domain fit or receiver enters it.

use crate::refmods::{board_geometry::PreparedBoard, linear::BoardMode};
use fs_math::det;
use std::f64::consts::TAU;

/// For mode i with stiffness k_i [s^-2], damping c_i [s^-1] and unit
/// initial velocity, let u_i(t) be its free velocity. Integrating the
/// derivatives of x_i x_j, x_i u_j, u_i x_j and u_i u_j eliminates the
/// displacements. It gives this exact integral of
/// sqrt(c_i) u_i(t) sqrt(c_j) u_j(t) from zero to infinity. The diagonal
/// is 1/2 regardless of decay time. An undamped mode has no finite velocity Gramian.
pub fn dissipation_overlap(k: [f64; 2], c: [f64; 2]) -> Result<f64, String> {
    if k.iter().chain(&c).any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("impact covariance requires positive stiffness and loss".into());
    }
    let mixed = k[0] * c[1] + k[1] * c[0];
    let detuning = (k[0] - k[1]).powi(2) / mixed;
    let value = det::sqrt(c[0]) * det::sqrt(c[1]) / (c[0] + c[1] + detuning);
    if !mixed.is_finite() || mixed == 0.0 || !value.is_finite() || value <= 0.0 {
        return Err("impact covariance outside numerical range".into());
    }
    Ok(value)
}

fn eigen(
    n: usize,
    mut entry: impl FnMut(usize, usize) -> Result<f64, String>,
) -> Result<Vec<fs_modal::ModePair>, String> {
    let mut a = vec![0.0; n * n];
    let mut identity = vec![0.0; n * n];
    for i in 0..n {
        identity[i * n + i] = 1.0;
        for j in 0..=i {
            let value = entry(i, j)?;
            if !value.is_finite() {
                return Err("nonfinite impact projection".into());
            }
            a[i * n + j] = value;
            a[j * n + i] = value;
        }
    }
    fs_modal::eigh_gen_dense(&a, &identity, n).map_err(|e| e.to_string())
}

struct Column {
    start: usize,
    shape: Vec<f64>,
    hz: f64,
}

impl Column {
    fn project(&self, mut value: impl FnMut(usize) -> f64) -> f64 {
        self.shape
            .iter()
            .enumerate()
            .map(|(i, x)| x * value(i + self.start))
            .sum()
    }
}

/// Complete retained support, with one common basis for displacement,
/// force, damping and surface quadrature. The off-diagonal losses matter.
pub struct Projection {
    pub modes: Vec<BoardMode>,
    pub damping: Vec<f64>,
    pub exact: usize,
    pub surface: Vec<crate::refmods::board_geometry::SurfaceSample>,
}

/// Third-octave subspaces keep distant resonances from collapsing onto
/// their stiffness centroid. Give every driven band at least one direction,
/// and allocate the remaining budget by dissipated power over all ports.
/// The low prefix is protected even if it would lose that competition.
pub fn project(source: &PreparedBoard, budget: usize, keep: usize) -> Result<Projection, String> {
    let modes = &source.modes;
    let n = modes.len();
    if !(1..=1024).contains(&n)
        || !(1..=128).contains(&budget)
        || keep > n.min(budget)
        || source.physical_damping.is_some()
        || source.reduction.is_some()
        || modes
            .windows(2)
            .any(|p| p[1].frequency_hz < p[0].frequency_hz)
        || modes.iter().any(|m| {
            !m.frequency_hz.is_finite()
                || m.frequency_hz <= 0.0
                || !m.damping_ratio.is_finite()
                || m.damping_ratio < 0.0
                || !m.volume.is_finite()
                || m.bridge.iter().any(|x| !x.is_finite())
        })
        || source.surface.len() > 120_000
        || source
            .surface
            .iter()
            .any(|p| p.mode_shape.len() != n || p.mode_shape.iter().any(|x| !x.is_finite()))
    {
        return Err(
            "expected a sorted unreduced FE slice, 1..=128 coordinates and an admitted prefix"
                .into(),
        );
    }
    let k: Vec<_> = modes
        .iter()
        .map(|m| (TAU * m.frequency_hz).powi(2))
        .collect();
    let c: Vec<_> = modes
        .iter()
        .map(|m| 2.0 * m.damping_ratio * (TAU * m.frequency_hz))
        .collect();
    if k.iter().any(|v| !v.is_finite() || *v <= 0.0) || c.iter().any(|v| !v.is_finite()) {
        return Err("support rates outside numerical range".into());
    }
    let mut start = keep;
    let mut bands = Vec::new();
    let mut order = Vec::new();
    let ratio = det::pow(2.0, 1.0 / 3.0);
    while start < n {
        let top = modes[start].frequency_hz * ratio;
        let size = modes[start..].partition_point(|m| m.frequency_hz < top);
        if !(1..=256).contains(&size) {
            return Err("third-octave block outside 1..=256".into());
        }
        let mut basis = eigen(size, |a, b| {
            let (i, j) = (start + a, start + b);
            let ports: f64 = modes[i]
                .bridge
                .iter()
                .zip(&modes[j].bridge)
                .map(|(x, y)| x * y)
                .sum();
            Ok(ports * dissipation_overlap([k[i], k[j]], [c[i], c[j]])?)
        })?;
        basis.reverse();
        let floor = basis[0].lambda * size as f64 * 64.0 * f64::EPSILON;
        for (index, pair) in basis
            .iter()
            .enumerate()
            .take_while(|(_, v)| v.lambda > floor)
        {
            order.push((index == 0, pair.lambda, bands.len()));
        }
        bands.push((start, size, basis, 0usize));
        start += size;
    }
    if order.iter().filter(|v| v.0).count() > budget - keep {
        return Err("insufficient impact coordinates to represent every driven band".into());
    }
    order.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    for (_, _, band) in order.into_iter().take(budget - keep) {
        bands[band].3 += 1;
    }

    // Rotate only within each subspace to diagonalize projected K. Never
    // substitute an eigenvalue of the covariance for a physical frequency.
    let mut columns: Vec<_> = modes[..keep]
        .iter()
        .enumerate()
        .map(|(i, m)| Column {
            start: i,
            shape: vec![1.0],
            hz: m.frequency_hz,
        })
        .collect();
    for (start, size, basis, count) in bands {
        if count == size {
            for (i, m) in modes.iter().enumerate().skip(start).take(size) {
                columns.push(Column {
                    start: i,
                    shape: vec![1.0],
                    hz: m.frequency_hz,
                });
            }
            continue;
        }
        let ritz = eigen(count, |a, b| {
            Ok((0..size)
                .map(|i| k[start + i] * basis[a].phi[i] * basis[b].phi[i])
                .sum())
        })?;
        for mode in ritz {
            if !mode.lambda.is_finite() || mode.lambda <= 0.0 {
                return Err("invalid projected stiffness".into());
            }
            let shape = (0..size)
                .map(|i| (0..count).map(|j| basis[j].phi[i] * mode.phi[j]).sum())
                .collect();
            columns.push(Column {
                start,
                shape,
                hz: det::sqrt(mode.lambda) / TAU,
            });
        }
    }
    let r = columns.len();
    if r == 0 {
        return Err("no driven support modes".into());
    }
    let mut damping = vec![0.0; r * r];
    let mut reduced = Vec::with_capacity(r);
    for (i, a) in columns.iter().enumerate() {
        for (j, b) in columns[..=i].iter().enumerate() {
            if a.start == b.start {
                let value = a.project(|p| c[p] * b.shape[p - b.start]);
                damping[i * r + j] = value;
                damping[j * r + i] = value;
            }
        }
        reduced.push(if a.shape.len() == 1 {
            modes[a.start].clone()
        } else {
            BoardMode {
                frequency_hz: a.hz,
                damping_ratio: damping[i * r + i] / (2.0 * TAU * a.hz),
                volume: a.project(|p| modes[p].volume),
                bridge: std::array::from_fn(|b| a.project(|p| modes[p].bridge[b])),
            }
        });
    }
    let surface = source
        .surface
        .iter()
        .map(|s| crate::refmods::board_geometry::SurfaceSample {
            position_m: s.position_m,
            area_m2: s.area_m2,
            mode_shape: columns
                .iter()
                .map(|col| col.project(|p| s.mode_shape[p]))
                .collect(),
        })
        .collect();
    Ok(Projection {
        modes: reduced,
        damping,
        exact: keep,
        surface,
    })
}

/// Parse the explicit cold preparation request shared by the generator and
/// the source-vs-reduced transfer comparison.
pub fn request(spec: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(tail) = spec.strip_prefix("impulse-pod,") else {
        return Ok(None);
    };
    let (r, k) = tail
        .split_once(',')
        .ok_or("expected impulse-pod,max_modes,keep_low_modes")?;
    let budget = r.parse::<usize>().map_err(|_| "invalid mode count")?;
    let keep = k.parse::<usize>().map_err(|_| "invalid protected prefix")?;
    if !(1..=128).contains(&budget) || keep > budget {
        return Err("invalid impact basis budget".into());
    }
    Ok(Some((budget, keep)))
}
