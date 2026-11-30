//! Content-addressed BLAKE3 field envelope cache, turntable rotation averaging,
//! and 3D-vs-1D corner-focusing error-band extraction (`KM3.2` -> `KM9.3`).

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use fs_exec::Cx;
use fs_math::{c64::C64, det};

use super::blake3::{Blake3Digest, Blake3Hasher};
use super::mesh::{
    CavityBoxSpec, CavityError, CavityMesh3d, CellDielectric, EPS_0_F_PER_M,
    MIN_EDGE_TO_PENETRATION_RATIO, MU_0_H_PER_M, SPEED_OF_LIGHT_M_PER_S, WaveguidePortSpec,
    WaveguidePortWall,
};
use super::solver::{CavitySolveConfig, solve_time_harmonic_cavity};

/// Axis-aligned food tray placement inside a rectangular cavity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodOccupancyBox {
    /// Minimum X coordinate [m].
    pub x_min_m: f64,
    /// Maximum X coordinate [m].
    pub x_max_m: f64,
    /// Minimum Y coordinate [m].
    pub y_min_m: f64,
    /// Maximum Y coordinate [m].
    pub y_max_m: f64,
    /// Minimum Z coordinate [m].
    pub z_min_m: f64,
    /// Maximum Z coordinate [m].
    pub z_max_m: f64,
}

impl FoodOccupancyBox {
    /// Populate a cell dielectric array with `food` inside this box and `air` outside.
    #[must_use]
    pub fn rasterize(&self, box_spec: &CavityBoxSpec, food: CellDielectric) -> Vec<CellDielectric> {
        let mut cells = vec![CellDielectric::air(); box_spec.cell_count()];
        for ix in 0..box_spec.nx {
            for iy in 0..box_spec.ny {
                for iz in 0..box_spec.nz {
                    let [x, y, z] = box_spec.cell_center(ix, iy, iz);
                    if (self.x_min_m..=self.x_max_m).contains(&x)
                        && (self.y_min_m..=self.y_max_m).contains(&y)
                        && (self.z_min_m..=self.z_max_m).contains(&z)
                    {
                        cells[box_spec.cell_index(ix, iy, iz)] = food;
                    }
                }
            }
        }
        cells
    }
}

/// Quantization bucket widths governing when thermal evolution invalidates a
/// cached 3D Maxwell field envelope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpsBucketSpec {
    /// Quantization step for real relative permittivity `eps'`.
    pub eps_prime_step: f64,
    /// Quantization step for dipolar loss factor `eps''_dipolar`.
    pub eps_double_prime_step: f64,
    /// Quantization step for ionic conductivity `sigma` [S/m].
    pub sigma_step_s_m: f64,
}

impl Default for EpsBucketSpec {
    fn default() -> Self {
        Self {
            eps_prime_step: 0.5,
            eps_double_prime_step: 0.25,
            sigma_step_s_m: 0.05,
        }
    }
}

impl EpsBucketSpec {
    fn validate(&self) -> Result<(), CavityError> {
        if !(self.eps_prime_step.is_finite()
            && self.eps_prime_step > 0.0
            && self.eps_double_prime_step.is_finite()
            && self.eps_double_prime_step > 0.0
            && self.sigma_step_s_m.is_finite()
            && self.sigma_step_s_m > 0.0)
        {
            return Err(CavityError::InvalidGeometry(
                "EpsBucketSpec quantization steps must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Content-addressed BLAKE3 key for one 3D cavity field envelope:
/// `digest = BLAKE3(cavity_geom_hash || food_geom_hash || eps_bucket_hash)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FieldEnvelopeKey {
    /// Digest of cavity box dimensions, mesh resolution/order, port, and frequency.
    pub cavity_geom_hash: Blake3Digest,
    /// Digest of the discrete food-cell occupancy footprint.
    pub food_geom_hash: Blake3Digest,
    /// Digest of quantized per-cell complex permittivity buckets.
    pub eps_bucket_hash: Blake3Digest,
    /// Composite content key `BLAKE3(cavity_geom, food_geom, eps_bucket_hash)`.
    pub digest: Blake3Digest,
}

impl FieldEnvelopeKey {
    /// Compute the deterministic BLAKE3 envelope key for `(mesh, cells, frequency_hz, buckets)`.
    pub fn compute(
        mesh: &CavityMesh3d,
        cells: &[CellDielectric],
        frequency_hz: f64,
        buckets: &EpsBucketSpec,
    ) -> Result<Self, CavityError> {
        buckets.validate()?;
        if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
            return Err(CavityError::InvalidFrequency(frequency_hz));
        }
        if cells.len() != mesh.cell_count() {
            return Err(CavityError::InvalidGeometry(
                "cell material slice length does not match mesh cell_count",
            ));
        }
        for (idx, mat) in cells.iter().enumerate() {
            mat.validate(idx)?;
        }
        let cavity_geom_hash = hash_cavity_geometry(mesh, frequency_hz);
        let food_geom_hash = hash_food_geometry(mesh.box_spec(), cells);
        let eps_bucket_hash = hash_eps_buckets(cells, buckets);

        let mut envelope_hasher = Blake3Hasher::new();
        envelope_hasher.update(b"fs-em.cavity.field-envelope.v1");
        envelope_hasher.update(cavity_geom_hash.as_bytes());
        envelope_hasher.update(food_geom_hash.as_bytes());
        envelope_hasher.update(eps_bucket_hash.as_bytes());
        let digest = envelope_hasher.finalize();

        Ok(Self {
            cavity_geom_hash,
            food_geom_hash,
            eps_bucket_hash,
            digest,
        })
    }
}

fn hash_cavity_geometry(mesh: &CavityMesh3d, frequency_hz: f64) -> Blake3Digest {
    let bx = mesh.box_spec();
    let mut h = Blake3Hasher::new();
    h.update(b"cavity_geom.v1");
    h.update_f64(bx.lx_m);
    h.update_f64(bx.ly_m);
    h.update_f64(bx.lz_m);
    h.update_u64(bx.nx as u64);
    h.update_u64(bx.ny as u64);
    h.update_u64(bx.nz as u64);
    h.update_u64(bx.order as u64);
    h.update_f64(frequency_hz);
    if let Some(p) = mesh.port() {
        h.update_u64(1);
        let wall_tag = match p.wall {
            WaveguidePortWall::XMin => 1u64,
            WaveguidePortWall::ZMax => 2u64,
        };
        h.update_u64(wall_tag);
        h.update_u64(p.broad_cell_start as u64);
        h.update_u64(p.broad_cell_end as u64);
        h.update_u64(p.narrow_cell_start as u64);
        h.update_u64(p.narrow_cell_end as u64);
    } else {
        h.update_u64(0);
    }
    h.finalize()
}

fn hash_food_geometry(box_spec: &CavityBoxSpec, cells: &[CellDielectric]) -> Blake3Digest {
    let mut h = Blake3Hasher::new();
    h.update(b"food_geom.v1");
    h.update_u64(box_spec.nx as u64);
    h.update_u64(box_spec.ny as u64);
    h.update_u64(box_spec.nz as u64);
    for (idx, cell) in cells.iter().enumerate() {
        if cell.is_load() {
            h.update_u64(idx as u64);
        }
    }
    h.finalize()
}

fn hash_eps_buckets(cells: &[CellDielectric], buckets: &EpsBucketSpec) -> Blake3Digest {
    let mut h = Blake3Hasher::new();
    h.update(b"eps_bucket.v1");
    h.update_f64(buckets.eps_prime_step);
    h.update_f64(buckets.eps_double_prime_step);
    h.update_f64(buckets.sigma_step_s_m);
    for cell in cells {
        let q_re = (cell.eps_prime / buckets.eps_prime_step).round() as i64;
        let q_dp = (cell.eps_double_prime_dipolar / buckets.eps_double_prime_step).round() as i64;
        let q_sig = (cell.sigma_ionic_s_m / buckets.sigma_step_s_m).round() as i64;
        let q_mu = (cell.mu_r * 1_000.0).round() as i64;
        h.update_i64(q_re);
        h.update_i64(q_dp);
        h.update_i64(q_sig);
        h.update_i64(q_mu);
    }
    h.finalize()
}

/// Cached normalized electromagnetic power distribution for one quantized
/// cavity + food dielectric state.
#[derive(Debug, Clone)]
pub struct CavityFieldEnvelope {
    /// Content-addressed BLAKE3 key of this envelope.
    pub key: FieldEnvelopeKey,
    /// Normalized per-cell absorbed power fractions `w_e = P_e / P_abs` (`sum w_e = 1` when `P_abs > 0`).
    pub cell_power_weights: Vec<f64>,
    /// Total cavity absorption fraction `P_abs / P_inc` in `[0, 1]`.
    pub abs_fraction: f64,
    /// Total port reflection fraction `P_ref / P_inc` in `[0, 1]`.
    pub ref_fraction: f64,
    /// Fundamental TE10 port reflection coefficient `S_11`.
    pub s11: C64,
    /// Poynting power-balance defect observed when solving this envelope.
    pub poynting_defect: f64,
    /// Reference incident power [W] used during the cached Maxwell solve.
    pub reference_incident_power_w: f64,
}

impl CavityFieldEnvelope {
    /// Scale cached normalized weights to cell-integrated Watts for any commanded
    /// incident power `incident_power_w` [W] without re-solving Maxwell.
    #[must_use]
    pub fn scale_cell_powers_w(&self, incident_power_w: f64) -> Vec<f64> {
        let total_abs = self.abs_fraction * incident_power_w;
        self.cell_power_weights
            .iter()
            .map(|&w| w * total_abs)
            .collect()
    }
}

/// Deterministic content-addressed cache of 3D Maxwell field envelopes keyed by
/// [`Blake3Digest`].
#[derive(Debug, Default, Clone)]
pub struct FieldEnvelopeCache {
    entries: BTreeMap<Blake3Digest, CavityFieldEnvelope>,
    hits: u64,
    misses: u64,
}

impl FieldEnvelopeCache {
    /// Create an empty deterministic envelope cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached field envelopes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no envelopes have been cached yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total cache hits recorded.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Total cache misses (fresh 3D Maxwell solves) recorded.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Look up a cached envelope by its BLAKE3 key, or run a fresh 3D Maxwell
    /// solve on miss and insert the normalized envelope.
    ///
    /// Returns `(envelope_ref, was_cache_hit)`.
    pub fn get_or_solve(
        &mut self,
        mesh: &CavityMesh3d,
        cells: &[CellDielectric],
        buckets: &EpsBucketSpec,
        config: &CavitySolveConfig,
        cx: &Cx<'_>,
    ) -> Result<(&CavityFieldEnvelope, bool), CavityError> {
        let key = FieldEnvelopeKey::compute(mesh, cells, config.frequency_hz, buckets)?;
        match self.entries.entry(key.digest) {
            Entry::Occupied(occupied) => {
                self.hits += 1;
                Ok((occupied.into_mut(), true))
            }
            Entry::Vacant(vacant) => {
                let sol = solve_time_harmonic_cavity(mesh, cells, config, cx)?;
                let cell_power_weights = if sol.p_abs_w > 0.0 {
                    sol.cell_power_w.iter().map(|&p| p / sol.p_abs_w).collect()
                } else {
                    vec![0.0_f64; sol.cell_power_w.len()]
                };
                let env = CavityFieldEnvelope {
                    key,
                    cell_power_weights,
                    abs_fraction: sol.p_abs_w / sol.p_inc_w,
                    ref_fraction: sol.p_ref_w / sol.p_inc_w,
                    s11: sol.s11,
                    poynting_defect: sol.poynting_defect,
                    reference_incident_power_w: sol.p_inc_w,
                };
                self.misses += 1;
                Ok((vacant.insert(env), false))
            }
        }
    }
}

/// Spatial heating uniformity metrics over all lossy food cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatingUniformityMetrics {
    /// Count of lossy food cells included in the spatial statistics.
    pub food_cell_count: usize,
    /// Total power absorbed in food cells [W].
    pub total_food_power_w: f64,
    /// Mean volumetric power density in food [W/m^3].
    pub mean_q_w_m3: f64,
    /// Minimum volumetric power density in food [W/m^3].
    pub min_q_w_m3: f64,
    /// Maximum volumetric power density in food [W/m^3].
    pub max_q_w_m3: f64,
    /// Spatial standard deviation of volumetric power density [W/m^3].
    pub std_q_w_m3: f64,
    /// Peak-to-mean hot-spot ratio `max_q / mean_q`.
    pub peak_to_mean: f64,
    /// Cold-spot ratio `min_q / mean_q`.
    pub min_to_mean: f64,
    /// Coefficient of variation `std_q / mean_q`.
    pub coeff_of_variation: f64,
}

/// Compute spatial heating uniformity metrics over all lossy food cells.
pub fn compute_heating_uniformity(
    box_spec: &CavityBoxSpec,
    cells: &[CellDielectric],
    q_w_m3: &[f64],
) -> Result<HeatingUniformityMetrics, CavityError> {
    if cells.len() != box_spec.cell_count() || q_w_m3.len() != box_spec.cell_count() {
        return Err(CavityError::InvalidGeometry(
            "cell arrays do not match cavity grid cell count",
        ));
    }
    let mut food_vals = Vec::new();
    for (mat, &q) in cells.iter().zip(q_w_m3) {
        if mat.is_load() && (mat.eps_double_prime_dipolar > 0.0 || mat.sigma_ionic_s_m > 0.0) {
            if !(q.is_finite() && q >= 0.0) {
                return Err(CavityError::InvalidGeometry(
                    "food cell power density must be finite and non-negative",
                ));
            }
            food_vals.push(q);
        }
    }
    if food_vals.is_empty() {
        return Err(CavityError::InvalidGeometry(
            "no lossy food cells present for uniformity evaluation",
        ));
    }
    let count = food_vals.len();
    let sum: f64 = food_vals.iter().copied().sum();
    let mean = sum / (count as f64);
    let mut min_q = f64::INFINITY;
    let mut max_q = 0.0_f64;
    let mut var_sum = 0.0_f64;
    for &q in &food_vals {
        min_q = min_q.min(q);
        max_q = max_q.max(q);
        let d = q - mean;
        var_sum += d * d;
    }
    let std_q = det::sqrt(var_sum / (count as f64));
    let safe_mean = mean.max(1e-30);
    Ok(HeatingUniformityMetrics {
        food_cell_count: count,
        total_food_power_w: sum * box_spec.cell_volume(),
        mean_q_w_m3: mean,
        min_q_w_m3: min_q,
        max_q_w_m3: max_q,
        std_q_w_m3: std_q,
        peak_to_mean: max_q / safe_mean,
        min_to_mean: min_q / safe_mean,
        coeff_of_variation: std_q / safe_mean,
    })
}

/// Configuration for discrete turntable / mode-stirrer rotation averaging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurntableConfig {
    /// Number of equally spaced turntable rotation angles `N_theta` (`>= 1`).
    pub num_angles: usize,
    /// Horizontal turntable rotation center X [m].
    pub center_x_m: f64,
    /// Horizontal turntable rotation center Y [m].
    pub center_y_m: f64,
}

impl TurntableConfig {
    /// Center the turntable on the cavity horizontal midpoint with `num_angles` angles.
    #[must_use]
    pub fn centered(box_spec: &CavityBoxSpec, num_angles: usize) -> Self {
        Self {
            num_angles,
            center_x_m: 0.5 * box_spec.lx_m,
            center_y_m: 0.5 * box_spec.ly_m,
        }
    }
}

/// Cycle-averaged volumetric heating result across `N_theta` turntable angles.
#[derive(Debug, Clone)]
pub struct TurntableAveragedResult {
    /// Number of discrete rotation angles averaged.
    pub num_angles: usize,
    /// Evaluated rotation angles [rad].
    pub angles_rad: Vec<f64>,
    /// Stationary (`theta = 0`) volumetric power density in food-body coordinates [W/m^3].
    pub stationary_q_w_m3: Vec<f64>,
    /// Cycle-averaged volumetric power density in food-body coordinates [W/m^3].
    pub averaged_q_w_m3: Vec<f64>,
    /// Stationary spatial heating uniformity metrics.
    pub stationary_metrics: HeatingUniformityMetrics,
    /// Rotation-averaged spatial heating uniformity metrics.
    pub averaged_metrics: HeatingUniformityMetrics,
    /// Ratio `stationary.peak_to_mean / averaged.peak_to_mean` (`> 1` indicates improvement).
    pub peak_to_mean_reduction_ratio: f64,
    /// Ratio `stationary.coeff_of_variation / averaged.coeff_of_variation` (`> 1` indicates improvement).
    pub cv_reduction_ratio: f64,
    /// Worst Poynting power-balance defect observed across all turntable angles.
    pub max_poynting_defect: f64,
    /// Mean absorption fraction `P_abs / P_inc` across all turntable angles.
    pub mean_abs_fraction: f64,
}

/// Average 3D Maxwell volumetric heating over `turntable.num_angles` discrete
/// turntable positions, mapping rotated cavity solutions back to the food-body
/// coordinate frame.
pub fn run_turntable_averaged_heating(
    mesh: &CavityMesh3d,
    food_frame_cells: &[CellDielectric],
    turntable: &TurntableConfig,
    solve_config: &CavitySolveConfig,
    cx: &Cx<'_>,
) -> Result<TurntableAveragedResult, CavityError> {
    if turntable.num_angles == 0 {
        return Err(CavityError::InvalidGeometry(
            "turntable num_angles must be >= 1",
        ));
    }
    if !(turntable.center_x_m.is_finite() && turntable.center_y_m.is_finite()) {
        return Err(CavityError::InvalidGeometry(
            "turntable center coordinates must be finite",
        ));
    }
    let bx = mesh.box_spec();
    if food_frame_cells.len() != bx.cell_count() {
        return Err(CavityError::InvalidGeometry(
            "food_frame_cells length does not match mesh cell_count",
        ));
    }
    for (idx, mat) in food_frame_cells.iter().enumerate() {
        mat.validate(idx)?;
    }

    let n_cells = bx.cell_count();
    let mut angles_rad = Vec::with_capacity(turntable.num_angles);
    let mut stationary_q = Vec::new();
    let mut accum_q = vec![0.0_f64; n_cells];
    let mut max_poynting_defect = 0.0_f64;
    let mut abs_frac_sum = 0.0_f64;

    for k in 0..turntable.num_angles {
        cx.checkpoint().map_err(|_| CavityError::Cancelled)?;
        let theta = 2.0 * PI * (k as f64) / (turntable.num_angles as f64);
        angles_rad.push(theta);

        let rotated_cells = rotate_cells_to_cavity_frame(bx, food_frame_cells, turntable, theta);
        let sol = solve_time_harmonic_cavity(mesh, &rotated_cells, solve_config, cx)?;
        max_poynting_defect = max_poynting_defect.max(sol.poynting_defect);
        abs_frac_sum += sol.p_abs_w / sol.p_inc_w;

        let mapped_q =
            map_cavity_q_to_food_frame(bx, &sol.cell_power_density_w_m3, turntable, theta);
        if k == 0 {
            stationary_q.clone_from(&mapped_q);
        }
        for (acc, &q) in accum_q.iter_mut().zip(&mapped_q) {
            *acc += q;
        }
    }

    let inv_n = 1.0 / (turntable.num_angles as f64);
    for q in &mut accum_q {
        *q *= inv_n;
    }

    let stationary_metrics = compute_heating_uniformity(bx, food_frame_cells, &stationary_q)?;
    let averaged_metrics = compute_heating_uniformity(bx, food_frame_cells, &accum_q)?;
    let peak_to_mean_reduction_ratio =
        stationary_metrics.peak_to_mean / averaged_metrics.peak_to_mean.max(1e-30);
    let cv_reduction_ratio =
        stationary_metrics.coeff_of_variation / averaged_metrics.coeff_of_variation.max(1e-30);

    Ok(TurntableAveragedResult {
        num_angles: turntable.num_angles,
        angles_rad,
        stationary_q_w_m3: stationary_q,
        averaged_q_w_m3: accum_q,
        stationary_metrics,
        averaged_metrics,
        peak_to_mean_reduction_ratio,
        cv_reduction_ratio,
        max_poynting_defect,
        mean_abs_fraction: abs_frac_sum * inv_n,
    })
}

fn rotate_cells_to_cavity_frame(
    bx: &CavityBoxSpec,
    food_cells: &[CellDielectric],
    turntable: &TurntableConfig,
    theta_rad: f64,
) -> Vec<CellDielectric> {
    let mut cav = vec![CellDielectric::air(); bx.cell_count()];
    let c = det::cos(theta_rad);
    let s = det::sin(theta_rad);
    for ix in 0..bx.nx {
        for iy in 0..bx.ny {
            let [x_cav, y_cav, _] = bx.cell_center(ix, iy, 0);
            let dx = x_cav - turntable.center_x_m;
            let dy = y_cav - turntable.center_y_m;
            // Inverse rotation R(-theta) from cavity frame back into food frame.
            let x_food = turntable.center_x_m + c * dx + s * dy;
            let y_food = turntable.center_y_m - s * dx + c * dy;
            if let Some((fx, fy)) = locate_xy_cell(bx, x_food, y_food) {
                for iz in 0..bx.nz {
                    cav[bx.cell_index(ix, iy, iz)] = food_cells[bx.cell_index(fx, fy, iz)];
                }
            }
        }
    }
    cav
}

fn map_cavity_q_to_food_frame(
    bx: &CavityBoxSpec,
    cav_q: &[f64],
    turntable: &TurntableConfig,
    theta_rad: f64,
) -> Vec<f64> {
    let mut food_q = vec![0.0_f64; bx.cell_count()];
    let c = det::cos(theta_rad);
    let s = det::sin(theta_rad);
    for fx in 0..bx.nx {
        for fy in 0..bx.ny {
            let [x_food, y_food, _] = bx.cell_center(fx, fy, 0);
            let dx = x_food - turntable.center_x_m;
            let dy = y_food - turntable.center_y_m;
            // Forward rotation R(+theta) from food frame into cavity frame.
            let x_cav = turntable.center_x_m + c * dx - s * dy;
            let y_cav = turntable.center_y_m + s * dx + c * dy;
            if let Some((cx_idx, cy_idx)) = locate_xy_cell(bx, x_cav, y_cav) {
                for iz in 0..bx.nz {
                    food_q[bx.cell_index(fx, fy, iz)] = cav_q[bx.cell_index(cx_idx, cy_idx, iz)];
                }
            }
        }
    }
    food_q
}

fn locate_xy_cell(bx: &CavityBoxSpec, x: f64, y: f64) -> Option<(usize, usize)> {
    if !(0.0..bx.lx_m).contains(&x) || !(0.0..bx.ly_m).contains(&y) {
        return None;
    }
    let ix = ((x / bx.hx()).floor() as usize).min(bx.nx - 1);
    let iy = ((y / bx.hy()).floor() as usize).min(bx.ny - 1);
    Some((ix, iy))
}

/// Exact electromagnetic field attenuation constant `alpha` [1/m] and power
/// penetration depth `D_p = 1 / (2 alpha)` [m] matching `KM3.1`.
pub fn penetration_depth_m(
    frequency_hz: f64,
    eps_prime: f64,
    eps_double_prime_total: f64,
) -> Result<(f64, f64), CavityError> {
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(CavityError::InvalidFrequency(frequency_hz));
    }
    if !(eps_prime.is_finite() && eps_prime >= 1.0) {
        return Err(CavityError::InvalidMaterial {
            cell: 0,
            reason: "eps_prime must be finite and >= 1.0",
        });
    }
    if !(eps_double_prime_total.is_finite() && eps_double_prime_total >= 0.0) {
        return Err(CavityError::InvalidMaterial {
            cell: 0,
            reason: "eps_double_prime_total must be finite and >= 0.0",
        });
    }
    if eps_double_prime_total == 0.0 {
        return Ok((0.0, f64::INFINITY));
    }
    let omega = 2.0 * PI * frequency_hz;
    let loss_tan = eps_double_prime_total / eps_prime;
    let root = det::hypot(1.0, loss_tan);
    let alpha =
        (omega / SPEED_OF_LIGHT_M_PER_S) * loss_tan * det::sqrt(0.5 * eps_prime / (root + 1.0));
    Ok((alpha, 1.0 / (2.0 * alpha)))
}

/// Exact 1D normal-incidence plane-wave mean volumetric power density [W/m^3]
/// inside a PEC-backed dielectric slab of thickness `thickness_m` [m] under
/// incident intensity `incident_intensity_w_m2` [W/m^2].
pub fn exact_1d_pec_backed_slab_mean_q(
    frequency_hz: f64,
    material: CellDielectric,
    thickness_m: f64,
    incident_intensity_w_m2: f64,
) -> Result<f64, CavityError> {
    material.validate(0)?;
    if !(frequency_hz.is_finite() && frequency_hz > 0.0) {
        return Err(CavityError::InvalidFrequency(frequency_hz));
    }
    if !(thickness_m.is_finite() && thickness_m > 0.0) {
        return Err(CavityError::InvalidGeometry(
            "1D slab thickness must be finite and positive",
        ));
    }
    if !(incident_intensity_w_m2.is_finite() && incident_intensity_w_m2 > 0.0) {
        return Err(CavityError::InvalidGeometry(
            "1D incident intensity must be finite and positive",
        ));
    }
    let omega = 2.0 * PI * frequency_hz;
    let k0 = omega / SPEED_OF_LIGHT_M_PER_S;
    let eps_loss = material.effective_loss_factor(omega);
    let eps_c = C64::new(material.eps_prime, -eps_loss);
    // Principal square root gives Re(n_c) > 0, Im(n_c) <= 0.
    let n_c = eps_c.sqrt();
    let eta_0 = det::sqrt(MU_0_H_PER_M / EPS_0_F_PER_M);
    let eta_1 = C64::from_re(eta_0) / n_c;
    let gamma_0 = (eta_1 - C64::from_re(eta_0)) / (eta_1 + C64::from_re(eta_0));

    // Round-trip propagation factor exp(-2 j k_1 d) with k_1 = k_0 * n_c = beta - j alpha.
    let beta_1 = k0 * n_c.re;
    let alpha_1 = -k0 * n_c.im;
    let decay = det::exp(-2.0 * alpha_1 * thickness_m);
    let phase = -2.0 * beta_1 * thickness_m;
    let tau_2 = C64::new(decay * det::cos(phase), decay * det::sin(phase));

    // PEC bottom wall reflection Gamma_pec = -1.
    let gamma_in = (gamma_0 - tau_2) / (C64::ONE - gamma_0 * tau_2);
    let absorbed_fraction = (1.0 - gamma_in.norm_sq()).clamp(0.0, 1.0);
    Ok(absorbed_fraction * incident_intensity_w_m2 / thickness_m)
}

/// Configuration for the 3D-vs-1D corner-focusing refusal-band sweep.
#[derive(Debug, Clone)]
pub struct CornerFocusingBandConfig {
    /// Cavity box specification (top-fed `ZMax` waveguide recommended for symmetric trays).
    pub box_spec: CavityBoxSpec,
    /// Waveguide feed port specification.
    pub port: WaveguidePortSpec,
    /// Food dielectric properties.
    pub food_material: CellDielectric,
    /// Food thickness in vertical Z-cells starting from the cavity floor (`iz = 0..z_cells`).
    pub food_z_cells: usize,
    /// Sequence of square lateral food edge lengths in X/Y cells to sweep.
    pub lateral_edge_cell_counts: Vec<usize>,
    /// Underlying 3D Maxwell solver configuration.
    pub solve_config: CavitySolveConfig,
}

/// One lateral-size sample comparing 3D H(curl) Maxwell against the 1D reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornerFocusingSample {
    /// Lateral food tray edge length `L_edge` [m].
    pub edge_length_m: f64,
    /// Food penetration depth `D_p` [m].
    pub penetration_depth_m: f64,
    /// Dimensionless ratio `L_edge / D_p`.
    pub edge_over_dp: f64,
    /// Whether `KM3.1`'s `L_edge / D_p < 4.0` refusal boundary triggers escalation to 3D.
    pub km3_1_escalates_to_3d: bool,
    /// 3D mean volumetric power density in food [W/m^3].
    pub q_mean_3d_w_m3: f64,
    /// 3D peak volumetric power density in food [W/m^3].
    pub q_peak_3d_w_m3: f64,
    /// Matched-intensity 1D PEC-backed slab mean volumetric power density [W/m^3].
    pub q_mean_1d_w_m3: f64,
    /// Ratio `q_peak_3d / q_mean_1d` measuring 3D corner/edge intensity focusing vs 1D.
    pub peak_over_1d_ratio: f64,
    /// Ratio `q_mean_3d / q_mean_1d`.
    pub mean_over_1d_ratio: f64,
    /// Internal 3D spatial peak-to-mean hot-spot ratio.
    pub peak_to_mean_3d: f64,
    /// Poynting power-balance defect for this 3D solve.
    pub poynting_defect: f64,
}

/// Quantitative 3D-vs-1D corner-focusing error-band report confirming `KM3.1`'s
/// `L_edge / D_p < 4.0` refusal boundary for downstream claim verification (`KM9.3`).
#[derive(Debug, Clone)]
pub struct CornerFocusingBandReport {
    /// Operating frequency [Hz].
    pub frequency_hz: f64,
    /// Power penetration depth `D_p` [m].
    pub penetration_depth_m: f64,
    /// Mandatory 1D refusal ratio threshold (`4.0`).
    pub refusal_boundary_ratio: f64,
    /// Per-size sweep samples ordered as requested.
    pub samples: Vec<CornerFocusingSample>,
    /// Maximum `peak_over_1d_ratio` observed in the small-food regime (`L_edge / D_p < 4.0`).
    pub max_peak_over_1d_below_boundary: f64,
    /// Maximum `peak_over_1d_ratio` observed in the wide-tray regime (`L_edge / D_p >= 4.0`).
    pub max_peak_over_1d_at_or_above_boundary: f64,
    /// Worst Poynting power-balance defect across the entire sweep.
    pub max_poynting_defect: f64,
}

fn build_centered_food_cells(
    box_spec: &CavityBoxSpec,
    n_edge: usize,
    food_z_cells: usize,
    food_material: CellDielectric,
) -> Result<Vec<CellDielectric>, CavityError> {
    if n_edge == 0 || n_edge > box_spec.nx || n_edge > box_spec.ny {
        return Err(CavityError::InvalidGeometry(
            "lateral food edge cell count must lie in 1..=min(nx, ny)",
        ));
    }
    let ix0 = (box_spec.nx - n_edge) / 2;
    let iy0 = (box_spec.ny - n_edge) / 2;
    let mut cells = vec![CellDielectric::air(); box_spec.cell_count()];
    for ix in ix0..(ix0 + n_edge) {
        for iy in iy0..(iy0 + n_edge) {
            for iz in 0..food_z_cells {
                cells[box_spec.cell_index(ix, iy, iz)] = food_material;
            }
        }
    }
    Ok(cells)
}

/// Extract quantitative 3D-vs-1D corner-focusing error bands across food lateral
/// dimensions spanning `L_edge / D_p < 4.0` and `L_edge / D_p >= 4.0`.
pub fn extract_corner_focusing_refusal_bands(
    config: &CornerFocusingBandConfig,
    cx: &Cx<'_>,
) -> Result<CornerFocusingBandReport, CavityError> {
    config.food_material.validate(0)?;
    if config.food_z_cells == 0 || config.food_z_cells > config.box_spec.nz {
        return Err(CavityError::InvalidGeometry(
            "food_z_cells must lie in 1..=nz",
        ));
    }
    if config.lateral_edge_cell_counts.is_empty() {
        return Err(CavityError::InvalidGeometry(
            "lateral_edge_cell_counts must be non-empty",
        ));
    }

    let mesh = CavityMesh3d::new_with_waveguide_port(config.box_spec, config.port)?;
    let freq = config.solve_config.frequency_hz;
    let omega = 2.0 * PI * freq;
    let eps_loss = config.food_material.effective_loss_factor(omega);
    let (_, d_p) = penetration_depth_m(freq, config.food_material.eps_prime, eps_loss)?;

    let food_thickness_m = (config.food_z_cells as f64) * config.box_spec.hz();
    let incident_intensity =
        config.port.incident_power_w / (config.box_spec.lx_m * config.box_spec.ly_m);
    let q_mean_1d = exact_1d_pec_backed_slab_mean_q(
        freq,
        config.food_material,
        food_thickness_m,
        incident_intensity,
    )?;

    let mut samples = Vec::with_capacity(config.lateral_edge_cell_counts.len());
    let mut max_below = 0.0_f64;
    let mut max_above = 0.0_f64;
    let mut max_defect = 0.0_f64;

    for &n_edge in &config.lateral_edge_cell_counts {
        cx.checkpoint().map_err(|_| CavityError::Cancelled)?;
        let cells = build_centered_food_cells(
            &config.box_spec,
            n_edge,
            config.food_z_cells,
            config.food_material,
        )?;
        let sol = solve_time_harmonic_cavity(&mesh, &cells, &config.solve_config, cx)?;
        let metrics =
            compute_heating_uniformity(&config.box_spec, &cells, &sol.cell_power_density_w_m3)?;
        let edge_length_m =
            ((n_edge as f64) * config.box_spec.hx()).min((n_edge as f64) * config.box_spec.hy());
        let edge_over_dp = edge_length_m / d_p;
        let escalates = edge_over_dp < MIN_EDGE_TO_PENETRATION_RATIO;
        let peak_over_1d = metrics.max_q_w_m3 / q_mean_1d.max(1e-30);
        let mean_over_1d = metrics.mean_q_w_m3 / q_mean_1d.max(1e-30);

        if escalates {
            max_below = max_below.max(peak_over_1d);
        } else {
            max_above = max_above.max(peak_over_1d);
        }
        max_defect = max_defect.max(sol.poynting_defect);

        samples.push(CornerFocusingSample {
            edge_length_m,
            penetration_depth_m: d_p,
            edge_over_dp,
            km3_1_escalates_to_3d: escalates,
            q_mean_3d_w_m3: metrics.mean_q_w_m3,
            q_peak_3d_w_m3: metrics.max_q_w_m3,
            q_mean_1d_w_m3: q_mean_1d,
            peak_over_1d_ratio: peak_over_1d,
            mean_over_1d_ratio: mean_over_1d,
            peak_to_mean_3d: metrics.peak_to_mean,
            poynting_defect: sol.poynting_defect,
        });
    }

    Ok(CornerFocusingBandReport {
        frequency_hz: freq,
        penetration_depth_m: d_p,
        refusal_boundary_ratio: MIN_EDGE_TO_PENETRATION_RATIO,
        samples,
        max_peak_over_1d_below_boundary: max_below,
        max_peak_over_1d_at_or_above_boundary: max_above,
        max_poynting_defect: max_defect,
    })
}
