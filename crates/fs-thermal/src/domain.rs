//! Thermal-domain solver lanes: primary-enthalpy Stefan phase change vs
//! explicitly labeled regularized apparent-heat-capacity, port-thermodynamic
//! lumped RC networks (storage / lossless junctions / dissipative conductances /
//! reservoirs with First & Second Law receipts), nonlinear `T^4` gray-diffuse
//! radiative enclosures with view-factor reciprocity enforcement, Parker
//! laser-flash diffusivity recovery, and PO-2 `LossOwnershipReceipt` thermal
//! source-intake reconciliation (`frankensim-ext-thermal-domain-je8y`,
//! `e4.thermal_domain`).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeSet;
use std::f64::consts::PI;

use fs_math::det;

use crate::diffusion::STEFAN_BOLTZMANN_W_M2_K4;

/// Maximum cells allowed in a 1-D Stefan or conduction domain solve.
pub const MAX_THERMAL_CELLS: usize = 4_096;

/// Maximum surfaces allowed in a gray-diffuse radiative enclosure solve.
pub const MAX_RADIATION_SURFACES: usize = 64;

/// Maximum storage nodes / junctions allowed in a lumped RC thermal network.
pub const MAX_NETWORK_NODES: usize = 128;

/// Maximum Fourier series terms admitted by [`parker_laser_flash_response`].
pub const MAX_PARKER_TERMS: usize = 10_000;

/// Typed refusal surface for thermal-domain phase change, networks, radiation, and loss intake.
#[derive(Debug, Clone, PartialEq)]
pub enum ThermalDomainError {
    /// Invalid, non-finite, non-physical, or out-of-budget parameter.
    InvalidInput(&'static str),
    /// Non-positive thermodynamic temperature (`T <= 0 K`).
    NonPositiveTemperature {
        /// Node or cell index.
        index: usize,
        /// Observed temperature [K].
        temperature_k: f64,
    },
    /// View-factor reciprocity `A_i F_ij == A_j F_ji` violated beyond tolerance.
    ReciprocityViolated {
        /// First surface index.
        i: usize,
        /// Second surface index.
        j: usize,
        /// Absolute defect `|A_i F_ij - A_j F_ji|` [m^2].
        defect_m2: f64,
    },
    /// View-factor enclosure closure `sum_j F_ij == 1` violated beyond tolerance.
    EnclosureViolated {
        /// Surface index.
        surface: usize,
        /// Observed row sum `sum_j F_ij`.
        row_sum: f64,
    },
    /// PO-2 double-counting refusal: duplicate `loss_ledger_id` submitted to thermal intake.
    DuplicateLossOwnership {
        /// Conflicting loss-ledger identifier.
        loss_ledger_id: String,
    },
    /// PO-2 credit-vs-debit conservation refusal.
    LossCreditMismatch {
        /// Sum of upstream loss debits [W].
        upstream_debit_w: f64,
        /// Sum of thermal credits booked [W].
        thermal_credit_w: f64,
    },
    /// Singular or ill-conditioned linear system in network or radiosity solve.
    SingularSystem(&'static str),
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for ThermalDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "thermal domain error: {self:?}")
    }
}

impl std::error::Error for ThermalDomainError {}

/// Small dense Gaussian elimination with partial pivoting (`n x n` row-major).
fn solve_dense_linear(
    mut a: Vec<f64>,
    mut b: Vec<f64>,
    n: usize,
    label: &'static str,
) -> Result<Vec<f64>, ThermalDomainError> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(ThermalDomainError::InvalidInput(label));
    }
    let mut scale_max = 0.0_f64;
    for &v in &a {
        if !v.is_finite() {
            return Err(ThermalDomainError::SingularSystem(label));
        }
        scale_max = scale_max.max(v.abs());
    }
    if scale_max == 0.0 {
        return Err(ThermalDomainError::SingularSystem(label));
    }
    let piv_tol = 1.0e-14 * scale_max;
    for col in 0..n {
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= piv_tol {
            return Err(ThermalDomainError::SingularSystem(label));
        }
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            if factor == 0.0 {
                continue;
            }
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let xi = sum / a[i * n + i];
        if !xi.is_finite() {
            return Err(ThermalDomainError::SingularSystem(label));
        }
        x[i] = xi;
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// 1. Primary-Enthalpy Stefan Phase Change vs Explicitly Labeled Regularized Lane
// ---------------------------------------------------------------------------

/// Phase-change formulation lane (strictly separating sharp enthalpy inclusion from regularized C_app).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PhaseChangeLane {
    /// Exact primary-enthalpy inclusion with sharp isothermal latent plateau `[0, rho * L]` at `T_melt`.
    PrimaryEnthalpyInclusion,
    /// Explicitly labeled regularized apparent-heat-capacity lane spreading latent heat linearly
    /// across the mushy band `[T_melt, T_melt + 2 * half_width_k]` (width `2 * half_width_k` so
    /// `H = 0` remains exact solid `T_melt` with clean energy-balance comparability).
    ApparentHeatCapacityRegularized {
        /// Half of the mushy-band width `2 * half_width_k` above `T_melt` [K] (`> 0`).
        half_width_k: f64,
    },
}

/// One-dimensional melting Stefan benchmark specification on `[0, length_m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StefanProblem1d {
    /// Slab length [m] (`> 0`).
    pub length_m: f64,
    /// Number of uniform finite-volume cells (`4..=MAX_THERMAL_CELLS`).
    pub n_cells: usize,
    /// Density `rho` [kg/m^3] (`> 0`).
    pub density_kg_m3: f64,
    /// Specific heat capacity `c_p` [J/(kg K)] (`> 0`).
    pub specific_heat_j_kg_k: f64,
    /// Thermal conductivity `k` [W/(m K)] (`> 0`).
    pub conductivity_w_m_k: f64,
    /// Latent heat of fusion `L` [J/kg] (`> 0`).
    pub latent_heat_j_kg: f64,
    /// Melting temperature `T_melt` [K] (`> 0`).
    pub t_melt_k: f64,
    /// Prescribed hot left-wall temperature `T_wall > T_melt` [K].
    pub t_wall_k: f64,
    /// Total integration duration [s] (`> 0`).
    pub duration_s: f64,
    /// Number of time steps (`>= 1`).
    pub n_steps: usize,
    /// Formulation lane (`PrimaryEnthalpyInclusion` vs `ApparentHeatCapacityRegularized`).
    pub lane: PhaseChangeLane,
}

/// Receipt emitted by [`solve_stefan_1d`] including analytical Neumann reference and enthalpy balance.
#[derive(Debug, Clone, PartialEq)]
pub struct StefanEnthalpyReceipt {
    /// Lane executed.
    pub lane: PhaseChangeLane,
    /// Stefan number `Ste = c_p (T_wall - T_melt) / L`.
    pub stefan_number: f64,
    /// Exact transcendental Neumann similarity root `lambda`.
    pub neumann_lambda: f64,
    /// Exact analytical melting front position `s_exact(t) = 2 lambda sqrt(alpha t)` [m].
    pub analytic_front_m: f64,
    /// Discrete enthalpy-based melting front position `sum_i liquid_frac_i * dx` [m].
    pub numerical_front_m: f64,
    /// Relative front position error `|s_num - s_exact| / s_exact`.
    pub relative_front_error: f64,
    /// Total sensible thermal energy stored above `T_melt` per unit cross-section [J/m^2].
    pub sensible_energy_j_m2: f64,
    /// Total latent energy stored per unit cross-section [J/m^2].
    pub latent_energy_j_m2: f64,
    /// Cumulative net heat flux delivered through the left wall [J/m^2].
    pub cumulative_wall_heat_in_j_m2: f64,
    /// Exact discrete enthalpy balance defect `|(E_sens + E_lat) - Q_in|` [J/m^2].
    pub energy_balance_defect_j_m2: f64,
    /// Final cell temperatures [K].
    pub temperatures_k: Vec<f64>,
    /// Final cell liquid fractions in `[0, 1]`.
    pub liquid_fractions: Vec<f64>,
}

/// Deterministic Abramowitz-Stegun 7.1.26 error function `erf(x)` (`|err| < 1.5e-7`).
fn det_erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let val = 1.0 - poly * det::exp(-ax * ax);
    if x < 0.0 { -val } else { val }
}

/// Exact Neumann transcendental root solving `lambda * exp(lambda^2) * erf(lambda) = ste / sqrt(pi)`.
pub fn solve_neumann_stefan_root(stefan_number: f64) -> Result<f64, ThermalDomainError> {
    if !stefan_number.is_finite() || stefan_number <= 0.0 {
        return Err(ThermalDomainError::InvalidInput(
            "stefan_number must be finite positive",
        ));
    }
    let rhs = stefan_number / det::sqrt(PI);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while hi * det::exp(hi * hi) * det_erf(hi) < rhs {
        hi *= 2.0;
        if hi > 12.0 {
            return Err(ThermalDomainError::InvalidInput(
                "stefan_number out of representable Neumann root range",
            ));
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let f = mid * det::exp(mid * mid) * det_erf(mid);
        if f < rhs {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn invert_enthalpy_to_temp_and_frac(
    h_vol: f64,
    rho_cp: f64,
    rho_l: f64,
    t_melt: f64,
    lane: PhaseChangeLane,
) -> (f64, f64) {
    match lane {
        PhaseChangeLane::PrimaryEnthalpyInclusion => {
            if h_vol <= 0.0 {
                (t_melt + h_vol / rho_cp, 0.0)
            } else if h_vol < rho_l {
                (t_melt, h_vol / rho_l)
            } else {
                (t_melt + (h_vol - rho_l) / rho_cp, 1.0)
            }
        }
        PhaseChangeLane::ApparentHeatCapacityRegularized { half_width_k } => {
            // Smooth linear mushy band over [T_melt, T_melt + 2*half_width_k] so H = 0 is solid T_melt:
            let width = 2.0 * half_width_k;
            let h_hi = rho_cp * width + rho_l;
            if h_vol <= 0.0 {
                (t_melt + h_vol / rho_cp, 0.0)
            } else if h_vol >= h_hi {
                (t_melt + (h_vol - rho_l) / rho_cp, 1.0)
            } else {
                let c_eff = rho_cp + rho_l / width;
                let dt = h_vol / c_eff;
                (t_melt + dt, (dt / width).clamp(0.0, 1.0))
            }
        }
    }
}

/// Solve the 1-D melting Stefan problem conservatively in primary volumetric enthalpy `H`
/// (implicit backward-Euler Gauss-Seidel nonlinear solver on `H_i^{n+1}`) and verify against
/// the exact analytical Neumann front position `s(t) = 2 lambda sqrt(alpha t)`.
pub fn solve_stefan_1d(
    spec: &StefanProblem1d,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<StefanEnthalpyReceipt, ThermalDomainError> {
    if cancelled() {
        return Err(ThermalDomainError::Cancelled);
    }
    if !(4..=MAX_THERMAL_CELLS).contains(&spec.n_cells)
        || spec.n_steps == 0
        || spec.n_steps > 20_000
        || !spec.length_m.is_finite()
        || spec.length_m <= 0.0
        || !spec.density_kg_m3.is_finite()
        || spec.density_kg_m3 <= 0.0
        || !spec.specific_heat_j_kg_k.is_finite()
        || spec.specific_heat_j_kg_k <= 0.0
        || !spec.conductivity_w_m_k.is_finite()
        || spec.conductivity_w_m_k <= 0.0
        || !spec.latent_heat_j_kg.is_finite()
        || spec.latent_heat_j_kg <= 0.0
        || !spec.t_melt_k.is_finite()
        || spec.t_melt_k <= 0.0
        || !spec.t_wall_k.is_finite()
        || spec.t_wall_k <= spec.t_melt_k
        || !spec.duration_s.is_finite()
        || spec.duration_s <= 0.0
    {
        return Err(ThermalDomainError::InvalidInput(
            "invalid StefanProblem1d parameters",
        ));
    }
    if let PhaseChangeLane::ApparentHeatCapacityRegularized { half_width_k } = spec.lane
        && (!half_width_k.is_finite() || half_width_k <= 0.0)
    {
        return Err(ThermalDomainError::InvalidInput(
            "ApparentHeatCapacityRegularized requires finite positive half_width_k",
        ));
    }

    let n = spec.n_cells;
    let dx = spec.length_m / (n as f64);
    let dt = spec.duration_s / (spec.n_steps as f64);
    let rho_cp = spec.density_kg_m3 * spec.specific_heat_j_kg_k;
    let rho_l = spec.density_kg_m3 * spec.latent_heat_j_kg;
    let k_cond = spec.conductivity_w_m_k;
    let alpha = k_cond / rho_cp;
    let ste = spec.specific_heat_j_kg_k * (spec.t_wall_k - spec.t_melt_k) / spec.latent_heat_j_kg;
    if !rho_cp.is_finite()
        || rho_cp <= 0.0
        || !rho_l.is_finite()
        || rho_l <= 0.0
        || !alpha.is_finite()
        || alpha <= 0.0
        || !ste.is_finite()
        || ste <= 0.0
    {
        return Err(ThermalDomainError::InvalidInput(
            "StefanProblem1d derived thermal properties overflowed finite positive range",
        ));
    }
    let neumann_lambda = solve_neumann_stefan_root(ste)?;
    let analytic_front_m = 2.0 * neumann_lambda * det::sqrt(alpha * spec.duration_s);

    // Initial state: solid at T_melt (H = 0 for both PrimaryEnthalpyInclusion and the
    // regularized mushy-band [T_melt, T_melt + 2*half_width_k] lane so enthalpy balance is exact).
    let mut h_vol = vec![0.0_f64; n];
    let mut temp = vec![spec.t_melt_k; n];
    let mut liq = vec![0.0_f64; n];
    for i in 0..n {
        let (ti, fi) = invert_enthalpy_to_temp_and_frac(h_vol[i], rho_cp, rho_l, spec.t_melt_k, spec.lane);
        temp[i] = ti;
        liq[i] = fi;
    }
    let initial_total_h_j_m2: f64 = h_vol.iter().sum::<f64>() * dx;

    let g_wall = 2.0 * k_cond / dx; // half-cell conductance to left Dirichlet wall
    let g_int = k_cond / dx;
    if !g_wall.is_finite() || !g_int.is_finite() {
        return Err(ThermalDomainError::InvalidInput(
            "StefanProblem1d cell conductance overflowed finite range",
        ));
    }
    let mut cumulative_wall_heat_in = 0.0_f64;

    for _step in 0..spec.n_steps {
        if cancelled() {
            return Err(ThermalDomainError::Cancelled);
        }
        let h_old = h_vol.clone();
        // Monotone Gauss-Seidel implicit solve for H^{n+1} and T^{n+1} = T(H^{n+1}),
        // gated on BOTH iterate change and true discrete cell flux-conservation residual:
        let mut converged = false;
        let h_scale = rho_l.max(rho_cp * (spec.t_wall_k - spec.t_melt_k)).max(1.0);
        for _iter in 0..4_000 {
            if cancelled() {
                return Err(ThermalDomainError::Cancelled);
            }
            let mut max_delta = 0.0_f64;
            for i in 0..n {
                let g_l = if i == 0 { g_wall } else { g_int };
                let t_l = if i == 0 { spec.t_wall_k } else { temp[i - 1] };
                let g_r = if i + 1 < n { g_int } else { 0.0 }; // adiabatic right boundary
                let t_r = if i + 1 < n { temp[i + 1] } else { temp[i] };

                // Solve exact 1-cell implicit equation:
                // dx * (H_i - H_old_i) / dt + g_l * (T(H_i) - t_l) + g_r * (T(H_i) - t_r) = 0
                // => H_i + (dt / dx) * (g_l + g_r) * T(H_i) = H_old_i + (dt / dx) * (g_l * t_l + g_r * t_r)
                let coeff = (dt / dx) * (g_l + g_r);
                let rhs = h_old[i] + (dt / dx) * (g_l * t_l + g_r * t_r);
                let h_new = solve_single_cell_enthalpy(rhs, coeff, rho_cp, rho_l, spec.t_melt_k, spec.lane);
                let (t_new, f_new) =
                    invert_enthalpy_to_temp_and_frac(h_new, rho_cp, rho_l, spec.t_melt_k, spec.lane);
                max_delta = max_delta.max((h_new - h_vol[i]).abs());
                h_vol[i] = h_new;
                temp[i] = t_new;
                liq[i] = f_new;
            }
            if max_delta <= 1.0e-13 * h_scale {
                // Verify true discrete flux-balance residual across all cells (iterate diff
                // alone can mask O(n^2 * max_delta) global conservation drift in Gauss-Seidel).
                let mut max_eq_res = 0.0_f64;
                for i in 0..n {
                    let g_l = if i == 0 { g_wall } else { g_int };
                    let t_l = if i == 0 { spec.t_wall_k } else { temp[i - 1] };
                    let g_r = if i + 1 < n { g_int } else { 0.0 };
                    let t_r = if i + 1 < n { temp[i + 1] } else { temp[i] };
                    let eq_res = ((h_vol[i] - h_old[i])
                        + (dt / dx) * (g_l * (temp[i] - t_l) + g_r * (temp[i] - t_r)))
                        .abs();
                    max_eq_res = max_eq_res.max(eq_res);
                }
                if max_eq_res <= 1.0e-12 * h_scale {
                    converged = true;
                    break;
                }
            }
        }
        if !converged {
            return Err(ThermalDomainError::SingularSystem(
                "Stefan nonlinear enthalpy step failed to converge within iteration budget",
            ));
        }
        // Exact discrete wall heat flux for this implicit step:
        let q_wall = g_wall * (spec.t_wall_k - temp[0]);
        cumulative_wall_heat_in += q_wall * dt;
    }

    let final_total_h_j_m2: f64 = h_vol.iter().sum::<f64>() * dx;
    let latent_energy_j_m2: f64 = liq.iter().sum::<f64>() * rho_l * dx;
    let sensible_energy_j_m2 = final_total_h_j_m2 - latent_energy_j_m2;
    let numerical_front_m = liq.iter().sum::<f64>() * dx;
    let energy_balance_defect_j_m2 =
        ((final_total_h_j_m2 - initial_total_h_j_m2) - cumulative_wall_heat_in).abs();
    if !final_total_h_j_m2.is_finite()
        || !cumulative_wall_heat_in.is_finite()
        || !energy_balance_defect_j_m2.is_finite()
    {
        return Err(ThermalDomainError::InvalidInput(
            "Stefan enthalpy accounting overflowed finite range",
        ));
    }
    let relative_front_error = (numerical_front_m - analytic_front_m).abs() / analytic_front_m.max(1.0e-12);

    Ok(StefanEnthalpyReceipt {
        lane: spec.lane,
        stefan_number: ste,
        neumann_lambda,
        analytic_front_m,
        numerical_front_m,
        relative_front_error,
        sensible_energy_j_m2,
        latent_energy_j_m2,
        cumulative_wall_heat_in_j_m2: cumulative_wall_heat_in,
        energy_balance_defect_j_m2,
        temperatures_k: temp,
        liquid_fractions: liq,
    })
}

/// Exact closed-form inversion of `H + coeff * T(H) = rhs` for both piecewise-linear enthalpy lanes!
fn solve_single_cell_enthalpy(
    rhs: f64,
    coeff: f64,
    rho_cp: f64,
    rho_l: f64,
    t_melt: f64,
    lane: PhaseChangeLane,
) -> f64 {
    match lane {
        PhaseChangeLane::PrimaryEnthalpyInclusion => {
            let r_lo = coeff * t_melt; // H = 0, T = T_melt
            let r_hi = rho_l + coeff * t_melt; // H = rho_l, T = T_melt
            if rhs < r_lo {
                (rhs - coeff * t_melt) / (1.0 + coeff / rho_cp)
            } else if rhs <= r_hi {
                rhs - coeff * t_melt
            } else {
                (rhs - coeff * (t_melt - rho_l / rho_cp)) / (1.0 + coeff / rho_cp)
            }
        }
        PhaseChangeLane::ApparentHeatCapacityRegularized { half_width_k } => {
            let width = 2.0 * half_width_k;
            let h_hi = rho_cp * width + rho_l;
            let r_lo = coeff * t_melt;
            let r_hi = h_hi + coeff * (t_melt + width);
            if rhs <= r_lo {
                (rhs - coeff * t_melt) / (1.0 + coeff / rho_cp)
            } else if rhs >= r_hi {
                (rhs - coeff * (t_melt - rho_l / rho_cp)) / (1.0 + coeff / rho_cp)
            } else {
                let c_eff = rho_cp + rho_l / width;
                (rhs - coeff * t_melt) / (1.0 + coeff / c_eff)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Port-Thermodynamic Lumped RC Thermal Network (Storage / Junctions / Conductances / Reservoirs)
// ---------------------------------------------------------------------------

/// Node kind in a port-thermodynamic thermal network (strictly separating storage from junctions).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalNodeKind {
    /// Finite thermal storage node with heat capacity `C > 0` [J/K].
    Storage {
        /// Heat capacity `C` [J/K] (`> 0`).
        capacitance_j_k: f64,
    },
    /// Zero-storage algebraic Kirchhoff junction (`sum q_k = 0`).
    LosslessJunction,
}

/// Dissipative thermal conductance link between two internal network nodes (`a`, `b`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalConductanceLink {
    /// First node index.
    pub node_a: usize,
    /// Second node index.
    pub node_b: usize,
    /// Conductance `G >= 0` [W/K] (`q_{a->b} = G * (T_a - T_b)`).
    pub conductance_w_k: f64,
}

/// Connection from an internal network node to an isothermal thermal reservoir.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalReservoirLink {
    /// Internal node index.
    pub node: usize,
    /// Reservoir boundary conductance `G >= 0` [W/K].
    pub conductance_w_k: f64,
    /// Fixed reservoir temperature `T_res > 0` [K].
    pub reservoir_temp_k: f64,
}

/// Port-thermodynamic lumped thermal RC network.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalNetwork {
    /// Node definitions (`Storage` vs `LosslessJunction`).
    pub nodes: Vec<ThermalNodeKind>,
    /// Internal dissipative conductances.
    pub conductances: Vec<ThermalConductanceLink>,
    /// Isothermal reservoir connections.
    pub reservoirs: Vec<ThermalReservoirLink>,
}

/// Audited backward-Euler step receipt for [`ThermalNetwork`].
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalNetworkStepReceipt {
    /// Post-step temperatures at every node [K].
    pub temperatures_k: Vec<f64>,
    /// Change in stored thermal energy across all storage nodes [J].
    pub delta_storage_j: f64,
    /// Total heat delivered by external sources `sum q_src * dt` [J].
    pub external_source_heat_j: f64,
    /// Net heat entering from isothermal reservoirs [J].
    pub reservoir_heat_in_j: f64,
    /// First-Law global energy balance defect `|Delta E - Q_src - Q_res|` [J].
    pub energy_balance_defect_j: f64,
    /// Second-Law irreversible entropy production across internal & reservoir conductances [J/K] (`>= 0`).
    pub entropy_production_j_k: f64,
}

impl ThermalNetwork {
    /// Validate nodes, conductances, and reservoirs.
    pub fn validate(&self) -> Result<(), ThermalDomainError> {
        let n = self.nodes.len();
        if n == 0 || n > MAX_NETWORK_NODES {
            return Err(ThermalDomainError::InvalidInput(
                "ThermalNetwork node count must lie in 1..=MAX_NETWORK_NODES",
            ));
        }
        for node in &self.nodes {
            if let ThermalNodeKind::Storage { capacitance_j_k } = *node
                && (!capacitance_j_k.is_finite() || capacitance_j_k <= 0.0)
            {
                return Err(ThermalDomainError::InvalidInput(
                    "Storage node capacitance_j_k must be finite positive",
                ));
            }
        }
        for link in &self.conductances {
            if link.node_a >= n
                || link.node_b >= n
                || link.node_a == link.node_b
                || !link.conductance_w_k.is_finite()
                || link.conductance_w_k < 0.0
            {
                return Err(ThermalDomainError::InvalidInput(
                    "invalid ThermalConductanceLink",
                ));
            }
        }
        for r in &self.reservoirs {
            if r.node >= n
                || !r.conductance_w_k.is_finite()
                || r.conductance_w_k < 0.0
                || !r.reservoir_temp_k.is_finite()
                || r.reservoir_temp_k <= 0.0
            {
                return Err(ThermalDomainError::InvalidInput(
                    "invalid ThermalReservoirLink",
                ));
            }
        }
        Ok(())
    }

    /// Advance the network by one implicit backward-Euler step `dt_s` with external heat sources `q_sources_w`,
    /// emitting exact First-Law energy balance and Second-Law entropy production receipts.
    pub fn step_implicit(
        &self,
        temps_before_k: &[f64],
        q_sources_w: &[f64],
        dt_s: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<ThermalNetworkStepReceipt, ThermalDomainError> {
        if cancelled() {
            return Err(ThermalDomainError::Cancelled);
        }
        self.validate()?;
        let n = self.nodes.len();
        if temps_before_k.len() != n
            || q_sources_w.len() != n
            || !dt_s.is_finite()
            || dt_s <= 0.0
            || q_sources_w.iter().any(|v| !v.is_finite())
        {
            return Err(ThermalDomainError::InvalidInput(
                "mismatched node vectors or non-positive dt_s",
            ));
        }
        for (i, &t) in temps_before_k.iter().enumerate() {
            if !t.is_finite() || t <= 0.0 {
                return Err(ThermalDomainError::NonPositiveTemperature {
                    index: i,
                    temperature_k: t,
                });
            }
        }

        let mut a = vec![0.0_f64; n * n];
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            rhs[i] += q_sources_w[i];
            if let ThermalNodeKind::Storage { capacitance_j_k } = self.nodes[i] {
                let c_dt = capacitance_j_k / dt_s;
                a[i * n + i] += c_dt;
                rhs[i] += c_dt * temps_before_k[i];
            }
        }
        for link in &self.conductances {
            let g = link.conductance_w_k;
            a[link.node_a * n + link.node_a] += g;
            a[link.node_b * n + link.node_b] += g;
            a[link.node_a * n + link.node_b] -= g;
            a[link.node_b * n + link.node_a] -= g;
        }
        for r in &self.reservoirs {
            a[r.node * n + r.node] += r.conductance_w_k;
            rhs[r.node] += r.conductance_w_k * r.reservoir_temp_k;
        }

        let t_next = solve_dense_linear(a, rhs, n, "thermal_network_implicit_step")?;
        for (i, &t) in t_next.iter().enumerate() {
            if t <= 0.0 {
                return Err(ThermalDomainError::NonPositiveTemperature {
                    index: i,
                    temperature_k: t,
                });
            }
        }

        let mut delta_e = 0.0_f64;
        for i in 0..n {
            if let ThermalNodeKind::Storage { capacitance_j_k } = self.nodes[i] {
                delta_e += capacitance_j_k * (t_next[i] - temps_before_k[i]);
            }
        }
        let q_src_j: f64 = q_sources_w.iter().sum::<f64>() * dt_s;
        let mut q_res_j = 0.0_f64;
        let mut s_gen = 0.0_f64;
        for link in &self.conductances {
            let dt_ab = t_next[link.node_a] - t_next[link.node_b];
            s_gen += link.conductance_w_k * (dt_ab * dt_ab) / (t_next[link.node_a] * t_next[link.node_b]) * dt_s;
        }
        for r in &self.reservoirs {
            let q_in = r.conductance_w_k * (r.reservoir_temp_k - t_next[r.node]);
            q_res_j += q_in * dt_s;
            let dt_rn = r.reservoir_temp_k - t_next[r.node];
            s_gen += r.conductance_w_k * (dt_rn * dt_rn) / (r.reservoir_temp_k * t_next[r.node]) * dt_s;
        }
        let energy_balance_defect_j = (delta_e - (q_src_j + q_res_j)).abs();
        if !delta_e.is_finite()
            || !q_src_j.is_finite()
            || !q_res_j.is_finite()
            || !energy_balance_defect_j.is_finite()
            || !s_gen.is_finite()
        {
            return Err(ThermalDomainError::InvalidInput(
                "thermal network energy or entropy balance overflowed finite range",
            ));
        }

        Ok(ThermalNetworkStepReceipt {
            temperatures_k: t_next,
            delta_storage_j: delta_e,
            external_source_heat_j: q_src_j,
            reservoir_heat_in_j: q_res_j,
            energy_balance_defect_j,
            entropy_production_j_k: s_gen,
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Nonlinear T^4 Gray-Diffuse Radiative Enclosure & View-Factor Reciprocity
// ---------------------------------------------------------------------------

/// Gray-diffuse radiative enclosure validated for view-factor reciprocity and closure.
#[derive(Debug, Clone, PartialEq)]
pub struct RadiativeEnclosure {
    /// Surface areas `A_i > 0` [m^2].
    pub areas_m2: Vec<f64>,
    /// Surface emissivities `eps_i in (0, 1]`.
    pub emissivities: Vec<f64>,
    /// Row-major view-factor matrix `F_ij >= 0` (`n x n`).
    pub view_factors: Vec<f64>,
}

/// Audited gray-diffuse radiosity solution receipt (`T^4` nonlinear radiation).
#[derive(Debug, Clone, PartialEq)]
pub struct RadiosityReceipt {
    /// Surface radiosities `J_i` [W/m^2].
    pub radiosities_w_m2: Vec<f64>,
    /// Net radiative heat leaving each surface `Q_i` [W].
    pub net_heat_leaving_w: Vec<f64>,
    /// Maximum reciprocity defect `max |A_i F_ij - A_j F_ji|` [m^2].
    pub max_reciprocity_defect_m2: f64,
    /// Maximum enclosure row-sum defect `max |sum_j F_ij - 1|`.
    pub max_enclosure_defect: f64,
    /// Global radiative enclosure heat conservation defect `|sum_i Q_i|` [W].
    pub global_heat_balance_defect_w: f64,
}

impl RadiativeEnclosure {
    /// Validate surface areas, emissivities, reciprocity (`A_i F_ij == A_j F_ji`),
    /// and enclosure closure (`sum_j F_ij == 1`).
    pub fn validate(
        &self,
        reciprocity_tol_m2: f64,
        enclosure_tol: f64,
    ) -> Result<(f64, f64), ThermalDomainError> {
        let n = self.areas_m2.len();
        if !(2..=MAX_RADIATION_SURFACES).contains(&n)
            || self.emissivities.len() != n
            || self.view_factors.len() != n * n
            || !reciprocity_tol_m2.is_finite()
            || reciprocity_tol_m2 < 0.0
            || !enclosure_tol.is_finite()
            || enclosure_tol < 0.0
        {
            return Err(ThermalDomainError::InvalidInput(
                "invalid RadiativeEnclosure dimensions or tolerances",
            ));
        }
        for i in 0..n {
            if !self.areas_m2[i].is_finite() || self.areas_m2[i] <= 0.0 {
                return Err(ThermalDomainError::InvalidInput(
                    "surface areas must be finite positive",
                ));
            }
            let e = self.emissivities[i];
            if !e.is_finite() || e <= 0.0 || e > 1.0 {
                return Err(ThermalDomainError::InvalidInput(
                    "emissivities must lie in (0, 1]",
                ));
            }
        }
        let mut max_encl = 0.0_f64;
        for i in 0..n {
            let mut sum = 0.0_f64;
            for j in 0..n {
                let fij = self.view_factors[i * n + j];
                if !fij.is_finite() || fij < 0.0 {
                    return Err(ThermalDomainError::InvalidInput(
                        "view factors must be finite non-negative",
                    ));
                }
                sum += fij;
            }
            let encl_def = (sum - 1.0).abs();
            max_encl = max_encl.max(encl_def);
            if encl_def > enclosure_tol {
                return Err(ThermalDomainError::EnclosureViolated {
                    surface: i,
                    row_sum: sum,
                });
            }
        }
        let mut max_recip = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let def = (self.areas_m2[i] * self.view_factors[i * n + j]
                    - self.areas_m2[j] * self.view_factors[j * n + i])
                    .abs();
                max_recip = max_recip.max(def);
                if def > reciprocity_tol_m2 {
                    return Err(ThermalDomainError::ReciprocityViolated {
                        i,
                        j,
                        defect_m2: def,
                    });
                }
            }
        }
        Ok((max_recip, max_encl))
    }

    /// Solve exact gray-diffuse `T^4` radiosity equations for prescribed surface temperatures `temps_k`.
    pub fn solve_radiosity(
        &self,
        temps_k: &[f64],
        reciprocity_tol_m2: f64,
        enclosure_tol: f64,
    ) -> Result<RadiosityReceipt, ThermalDomainError> {
        let (max_recip, max_encl) = self.validate(reciprocity_tol_m2, enclosure_tol)?;
        let n = self.areas_m2.len();
        if temps_k.len() != n {
            return Err(ThermalDomainError::InvalidInput(
                "temps_k length must match enclosure surface count",
            ));
        }
        let mut eb = vec![0.0_f64; n];
        for (i, &t) in temps_k.iter().enumerate() {
            if !t.is_finite() || t <= 0.0 {
                return Err(ThermalDomainError::NonPositiveTemperature {
                    index: i,
                    temperature_k: t,
                });
            }
            let t2 = t * t;
            eb[i] = STEFAN_BOLTZMANN_W_M2_K4 * t2 * t2;
            if !eb[i].is_finite() {
                return Err(ThermalDomainError::InvalidInput(
                    "blackbody emissive power overflowed finite range",
                ));
            }
        }

        // J_i - (1 - eps_i) * sum_j F_ij J_j = eps_i * E_b,i
        let mut a = vec![0.0_f64; n * n];
        let mut rhs = vec![0.0_f64; n];
        for i in 0..n {
            let eps = self.emissivities[i];
            rhs[i] = eps * eb[i];
            for j in 0..n {
                let delta = if i == j { 1.0 } else { 0.0 };
                a[i * n + j] = delta - (1.0 - eps) * self.view_factors[i * n + j];
            }
        }
        let radiosities = solve_dense_linear(a, rhs, n, "radiosity_enclosure_solve")?;
        let mut net_q = vec![0.0_f64; n];
        for i in 0..n {
            // Q_i = A_i * (J_i - G_i) where G_i = sum_j F_ij J_j (valid for ALL eps in (0, 1], incl. eps == 1!):
            let mut g_i = 0.0_f64;
            for j in 0..n {
                g_i += self.view_factors[i * n + j] * radiosities[j];
            }
            net_q[i] = self.areas_m2[i] * (radiosities[i] - g_i);
        }
        let global_bal = net_q.iter().sum::<f64>().abs();
        if net_q.iter().any(|v| !v.is_finite()) || !global_bal.is_finite() {
            return Err(ThermalDomainError::InvalidInput(
                "radiosity net heat balance overflowed finite range",
            ));
        }
        Ok(RadiosityReceipt {
            radiosities_w_m2: radiosities,
            net_heat_leaving_w: net_q,
            max_reciprocity_defect_m2: max_recip,
            max_enclosure_defect: max_encl,
            global_heat_balance_defect_w: global_bal,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Parker Laser-Flash Thermal Diffusivity Forward Model & Parameter Recovery
// ---------------------------------------------------------------------------

/// Evaluate exact Parker laser-flash dimensionless rear-face temperature rise `T(L, t) / T_max`
/// (`1 + 2 sum_{n=1}^{n_terms} (-1)^n exp(-n^2 pi^2 alpha t / L^2)`).
pub fn parker_laser_flash_response(
    thickness_m: f64,
    diffusivity_m2_s: f64,
    time_s: f64,
    n_terms: usize,
) -> Result<f64, ThermalDomainError> {
    if !thickness_m.is_finite()
        || thickness_m <= 0.0
        || !diffusivity_m2_s.is_finite()
        || diffusivity_m2_s <= 0.0
        || !time_s.is_finite()
        || time_s < 0.0
        || n_terms == 0
        || n_terms > MAX_PARKER_TERMS
    {
        return Err(ThermalDomainError::InvalidInput(
            "invalid Parker laser-flash inputs",
        ));
    }
    if time_s == 0.0 {
        return Ok(0.0);
    }
    let fo = diffusivity_m2_s * time_s / (thickness_m * thickness_m);
    if !fo.is_finite() {
        return Err(ThermalDomainError::InvalidInput(
            "Parker Fourier number overflowed finite range",
        ));
    }
    // For small Fourier numbers (Fo < 0.05), the alternating eigenfunction series
    // converges very slowly and finite truncation can oscillate to +/- 1 (clamping
    // erroneously to 1.0 as t -> 0+). Use the exact Poisson-summed / Jacobi-theta
    // short-time mirror-image expansion:
    //   T(L,t)/T_max = (2 / sqrt(pi * Fo)) * sum_{m=0}^inf exp(-(2m+1)^2 / (4 * Fo)),
    // which reaches < 1e-16 accuracy in 2 terms for all 0 < Fo < 0.05.
    if fo < 0.05 {
        if fo <= 1.0e-6 {
            // For Fo <= 1e-6, exp(-1 / (4 Fo)) <= exp(-250_000) == 0.0 in IEEE-754 f64;
            // short-circuiting avoids +inf * 0.0 = NaN when Fo underflows to 0.0.
            return Ok(0.0);
        }
        let pref = 2.0 / det::sqrt(PI * fo);
        let mut sum = 0.0_f64;
        for m in 0..n_terms {
            let odd = (2 * m + 1) as f64;
            let term = pref * det::exp(-(odd * odd) / (4.0 * fo));
            sum += term;
            if term <= 1.0e-16 * sum.max(1.0) {
                break;
            }
        }
        return Ok(sum.clamp(0.0, 1.0));
    }
    let mut sum = 1.0_f64;
    for k in 1..=n_terms {
        let kf = k as f64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let term = 2.0 * sign * det::exp(-kf * kf * PI * PI * fo);
        sum += term;
        if k >= 2 && term.abs() <= 1.0e-16 {
            break;
        }
    }
    Ok(sum.clamp(0.0, 1.0))
}

/// Exact Parker dimensionless half-rise Fourier number `Fo_{1/2}` solving
/// `1 + 2 sum_{n=1}^\infty (-1)^n exp(-n^2 pi^2 Fo_{1/2}) = 0.5`.
const PARKER_FO_HALF: f64 = 0.138_785_051_431;

/// Recover thermal diffusivity `alpha` [m^2/s] from a sampled laser-flash rear-face rise trace
/// `(times_s, normalized_temps)` via exact half-rise interpolation `alpha = Fo_{1/2} * L^2 / t_{1/2}`.
pub fn recover_laser_flash_diffusivity(
    thickness_m: f64,
    times_s: &[f64],
    normalized_temps: &[f64],
) -> Result<(f64, f64), ThermalDomainError> {
    if !thickness_m.is_finite()
        || thickness_m <= 0.0
        || times_s.len() < 2
        || times_s.len() != normalized_temps.len()
        || times_s.iter().any(|v| !v.is_finite() || *v < 0.0)
        || normalized_temps.iter().any(|v| !v.is_finite())
    {
        return Err(ThermalDomainError::InvalidInput(
            "invalid laser-flash recovery trace",
        ));
    }
    for i in 1..times_s.len() {
        if times_s[i] <= times_s[i - 1] {
            return Err(ThermalDomainError::InvalidInput(
                "laser-flash times must be strictly increasing",
            ));
        }
    }
    for i in 1..times_s.len() {
        let y0 = normalized_temps[i - 1];
        let y1 = normalized_temps[i];
        if y0 == 0.5 && times_s[i - 1] > 0.0 {
            let t_half = times_s[i - 1];
            let alpha = PARKER_FO_HALF * thickness_m * thickness_m / t_half;
            if !alpha.is_finite() {
                return Err(ThermalDomainError::InvalidInput(
                    "recovered diffusivity overflowed finite range",
                ));
            }
            return Ok((alpha, t_half));
        }
        if y0 <= 0.5 && y1 >= 0.5 && y1 > y0 {
            let frac = (0.5 - y0) / (y1 - y0);
            let t_half = times_s[i - 1] + frac * (times_s[i] - times_s[i - 1]);
            if t_half <= 0.0 {
                return Err(ThermalDomainError::InvalidInput("non-positive t_half"));
            }
            let alpha = PARKER_FO_HALF * thickness_m * thickness_m / t_half;
            if !alpha.is_finite() {
                return Err(ThermalDomainError::InvalidInput(
                    "recovered diffusivity overflowed finite range",
                ));
            }
            return Ok((alpha, t_half));
        }
    }
    Err(ThermalDomainError::InvalidInput(
        "laser-flash trace never crossed normalized half-rise 0.5",
    ))
}

// ---------------------------------------------------------------------------
// 5. PO-2 LossOwnershipReceipt Thermal Source Intake & Double-Count Refusal
// ---------------------------------------------------------------------------

/// Upstream physics domain originating a thermal loss debit (PO-2 single-ownership discipline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossOriginDomain {
    /// Stationary or conductor-frame Ohmic Joule dissipation from `fs-em`.
    EmOhmic,
    /// Core iron hysteresis / eddy dissipation from `fs-em`.
    EmCoreIron,
    /// Power semiconductor switching loss from `fs-power`.
    PowerSwitching,
    /// Power semiconductor conduction loss from `fs-power`.
    PowerConduction,
    /// Mechanical contact / tribology friction heat partition from `fs-tribo`.
    TribologyFriction,
    /// Combustion or chemical heat release from `fs-gas`.
    GasCombustion,
}

/// One upstream loss debit bound to a unique `loss_ledger_id` and target thermal node.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalLossCreditEntry {
    /// Globally unique loss-ledger identifier preventing double counting (PO-2).
    pub loss_ledger_id: String,
    /// Originating physics domain.
    pub origin: LossOriginDomain,
    /// Target thermal network node index receiving this heat credit.
    pub target_node: usize,
    /// Upstream loss debit recorded by the source domain [W] (`>= 0`).
    pub upstream_debit_w: f64,
    /// Thermal heat credit booked at the thermal node [W] (`>= 0`).
    pub thermal_credit_w: f64,
}

/// Audited PO-2 thermal loss-intake reconciliation receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct LossIntakeReconciliationReceipt {
    /// Number of unique loss entries admitted.
    pub entry_count: usize,
    /// Sum of upstream debits [W].
    pub total_upstream_debit_w: f64,
    /// Sum of thermal credits booked [W].
    pub total_thermal_credit_w: f64,
    /// Absolute credit-minus-debit defect [W].
    pub balance_defect_w: f64,
    /// Aggregated heat source vector `q_sources_w` per thermal node [W].
    pub node_sources_w: Vec<f64>,
}

/// Reconcile upstream loss debits into thermal network node heat credits, strictly refusing
/// duplicate `loss_ledger_id` double counting or credit/debit mismatches (PO-2).
pub fn reconcile_thermal_loss_intake(
    node_count: usize,
    entries: &[ThermalLossCreditEntry],
    balance_tolerance_w: f64,
) -> Result<LossIntakeReconciliationReceipt, ThermalDomainError> {
    if node_count == 0
        || node_count > MAX_NETWORK_NODES
        || !balance_tolerance_w.is_finite()
        || balance_tolerance_w < 0.0
    {
        return Err(ThermalDomainError::InvalidInput(
            "invalid node_count or balance_tolerance_w",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut node_sources = vec![0.0_f64; node_count];
    let mut total_debit = 0.0_f64;
    let mut total_credit = 0.0_f64;

    for e in entries {
        let key = e.loss_ledger_id.trim();
        if key.is_empty()
            || e.target_node >= node_count
            || !e.upstream_debit_w.is_finite()
            || e.upstream_debit_w < 0.0
            || !e.thermal_credit_w.is_finite()
            || e.thermal_credit_w < 0.0
        {
            return Err(ThermalDomainError::InvalidInput(
                "invalid ThermalLossCreditEntry",
            ));
        }
        if !seen.insert(key.to_string()) {
            return Err(ThermalDomainError::DuplicateLossOwnership {
                loss_ledger_id: key.to_string(),
            });
        }
        if (e.thermal_credit_w - e.upstream_debit_w).abs() > balance_tolerance_w {
            return Err(ThermalDomainError::LossCreditMismatch {
                upstream_debit_w: e.upstream_debit_w,
                thermal_credit_w: e.thermal_credit_w,
            });
        }
        node_sources[e.target_node] += e.thermal_credit_w;
        total_debit += e.upstream_debit_w;
        total_credit += e.thermal_credit_w;
    }
    if !total_debit.is_finite()
        || !total_credit.is_finite()
        || node_sources.iter().any(|v| !v.is_finite())
    {
        return Err(ThermalDomainError::InvalidInput(
            "reconcile_thermal_loss_intake totals overflowed finite range",
        ));
    }
    let balance_defect_w = (total_credit - total_debit).abs();
    if !balance_defect_w.is_finite() || balance_defect_w > balance_tolerance_w {
        return Err(ThermalDomainError::LossCreditMismatch {
            upstream_debit_w: total_debit,
            thermal_credit_w: total_credit,
        });
    }
    Ok(LossIntakeReconciliationReceipt {
        entry_count: entries.len(),
        total_upstream_debit_w: total_debit,
        total_thermal_credit_w: total_credit,
        balance_defect_w,
        node_sources_w: node_sources,
    })
}
