//! Level 2 of the acoustics formulation ladder: interior frequency-domain
//! Helmholtz FEM with complex impedance boundaries and time-domain staggered
//! first-order pressure–velocity acoustics with exact discrete energy ledger.

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_la::eigen_complex::lu_complex;
use fs_math::c64::C64;

use crate::qoi::PhasorConvention;
use crate::{
    ACOUSTICS_RECEIPT_DOMAIN, AcousticError, AcousticMedium, MAX_INTERIOR_CELLS, MAX_TIME_STEPS,
    c_i,
};

/// Complex boundary condition on one end of a 1-D interior acoustic domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InteriorBoundaryBc {
    /// Acoustically rigid wall (`v_n = 0`, admittance `beta = 0`).
    Rigid,
    /// Anechoic / perfectly matched boundary (`Z = rho * c`, `beta = 1`).
    Anechoic,
    /// Passive complex specific acoustic impedance `Z` [Pa·s/m] (`Re(Z) >= 0`).
    SpecificImpedance(C64),
}

impl InteriorBoundaryBc {
    /// Dimensionless normalized admittance `beta = (rho * c) / Z` (`Re(beta) >= 0`).
    pub fn normalized_admittance(self, medium: AcousticMedium) -> Result<C64, AcousticError> {
        let z0 = medium.specific_impedance();
        match self {
            Self::Rigid => Ok(C64::ZERO),
            Self::Anechoic => Ok(C64::ONE),
            Self::SpecificImpedance(z) => {
                if !z.re.is_finite() || !z.im.is_finite() {
                    return Err(AcousticError::NonFinite("boundary specific impedance"));
                }
                if z.re < 0.0 {
                    return Err(AcousticError::StabilityRefusal(
                        "interior boundary impedance must be passive (Re(Z) >= 0)",
                    ));
                }
                if z.norm_sq() <= 1.0e-30 {
                    return Err(AcousticError::InvalidInput(
                        "specific impedance magnitude must be non-zero",
                    ));
                }
                Ok(C64::from_re(z0) * z.recip())
            }
        }
    }
}

/// Result of a 1-D interior frequency-domain Helmholtz FEM solve.
#[derive(Debug, Clone, PartialEq)]
pub struct InteriorHelmholtzReport {
    /// Node coordinates `x_0..x_N` [m].
    pub x_m: Vec<f64>,
    /// Complex nodal pressure phasors [Pa].
    pub pressure: Vec<C64>,
    /// Active power injected by the nodal volume-velocity source [W].
    pub power_injected_w: f64,
    /// Active power absorbed at the `x = 0` boundary [W].
    pub power_absorbed_left_w: f64,
    /// Active power absorbed at the `x = L` boundary [W].
    pub power_absorbed_right_w: f64,
    /// Relative active-power closure defect `|P_in - P_abs| / max(|P_in|, 1e-30)`.
    pub power_closure_defect: f64,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Solve 1-D interior Helmholtz P1 FEM on `[0, length_m]` with cross-section
/// `area_m2`, complex boundary conditions at `x = 0` and `x = L`, and a
/// prescribed nodal volume-velocity injection `source_volume_velocity` [m^3/s]
/// at `source_node`.
#[allow(clippy::too_many_arguments)]
pub fn solve_helmholtz_1d(
    length_m: f64,
    area_m2: f64,
    num_elements: usize,
    medium: AcousticMedium,
    freq_hz: f64,
    bc_left: InteriorBoundaryBc,
    bc_right: InteriorBoundaryBc,
    source_node: usize,
    source_volume_velocity: C64,
    convention: PhasorConvention,
    gate: &CancelGate,
) -> Result<InteriorHelmholtzReport, AcousticError> {
    if gate.is_requested() {
        return Err(AcousticError::Cancelled);
    }
    if !length_m.is_finite() || length_m <= 0.0 || !area_m2.is_finite() || area_m2 <= 0.0 {
        return Err(AcousticError::InvalidInput(
            "interior length and area must be finite and positive",
        ));
    }
    if num_elements == 0 || num_elements > MAX_INTERIOR_CELLS {
        return Err(AcousticError::BudgetExceeded(
            "interior element count must be in 1..=MAX_INTERIOR_CELLS",
        ));
    }
    let n = num_elements + 1;
    if source_node >= n {
        return Err(AcousticError::InvalidInput("source_node out of bounds"));
    }
    if !source_volume_velocity.re.is_finite() || !source_volume_velocity.im.is_finite() {
        return Err(AcousticError::NonFinite("source volume velocity"));
    }
    let (omega, k) = medium.omega_and_k(freq_hz)?;
    let beta_l = bc_left.normalized_admittance(medium)?;
    let beta_r = bc_right.normalized_admittance(medium)?;
    let h = length_m / (num_elements as f64);

    // Sign of boundary & source terms matches declared convention:
    // e^{-i omega t}: (K - k^2 M - i k beta B) p = -i omega rho (U_src / area)
    // e^{+i omega t}: (K - k^2 M + i k beta B) p = +i omega rho (U_src / area)
    let sign_t = if convention.is_exp_minus_iwt() {
        -1.0
    } else {
        1.0
    };

    // Assemble tridiagonal system directly (O(N) Thomas solve in complex arithmetic!).
    let mut lower = vec![C64::ZERO; n];
    let mut diag = vec![C64::ZERO; n];
    let mut upper = vec![C64::ZERO; n];
    let mut rhs = vec![C64::ZERO; n];

    let k2 = k * k;
    let ke_diag = 1.0 / h;
    let ke_off = -1.0 / h;
    let me_diag = h / 3.0;
    let me_off = h / 6.0;
    let a_diag = C64::from_re(ke_diag - k2 * me_diag);
    let a_off = C64::from_re(ke_off - k2 * me_off);

    for e in 0..num_elements {
        if e % 256 == 0 && gate.is_requested() {
            return Err(AcousticError::Cancelled);
        }
        diag[e] = diag[e] + a_diag;
        diag[e + 1] = diag[e + 1] + a_diag;
        upper[e] = upper[e] + a_off;
        lower[e + 1] = lower[e + 1] + a_off;
    }

    // Complex impedance boundary terms: `sign_t * i * k * beta`.
    let ik_signed = c_i().scale(sign_t * k);
    diag[0] = diag[0] + ik_signed * beta_l;
    diag[n - 1] = diag[n - 1] + ik_signed * beta_r;

    // Source RHS: `sign_t * i * omega * rho * (U_src / area)`.
    rhs[source_node] = c_i().scale(sign_t * omega * medium.density_kg_m3 / area_m2)
        * source_volume_velocity;

    let pressure = solve_tridiagonal_c64(&lower, &diag, &upper, &rhs)?;

    let pf = convention.power_factor();
    let z0 = medium.specific_impedance();
    let power_injected_w = pf * (pressure[source_node] * source_volume_velocity.conj()).re;
    let power_absorbed_left_w = pf * (area_m2 / z0) * beta_l.re * pressure[0].norm_sq();
    let power_absorbed_right_w = pf * (area_m2 / z0) * beta_r.re * pressure[n - 1].norm_sq();
    let total_abs = power_absorbed_left_w + power_absorbed_right_w;
    let power_closure_defect =
        (power_injected_w - total_abs).abs() / power_injected_w.abs().max(total_abs.abs()).max(1.0e-30);

    let x_m: Vec<f64> = (0..n).map(|i| (i as f64) * h).collect();
    let mut payload = Vec::with_capacity(64 + n * 16);
    payload.extend_from_slice(b"HELM1D");
    payload.extend_from_slice(&freq_hz.to_bits().to_le_bytes());
    payload.extend_from_slice(&(n as u64).to_le_bytes());
    for &p in &pressure {
        payload.extend_from_slice(&p.re.to_bits().to_le_bytes());
        payload.extend_from_slice(&p.im.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

    Ok(InteriorHelmholtzReport {
        x_m,
        pressure,
        power_injected_w,
        power_absorbed_left_w,
        power_absorbed_right_w,
        power_closure_defect,
        convention,
        color: Color::Estimated {
            estimator: "fs-acoustics:interior-helmholtz-p1:v1".into(),
            dispersion: 0.0,
        },
        receipt_digest,
    })
}

/// Complex tridiagonal Thomas solver (falls back to dense pivoted `lu_complex`
/// if a diagonal pivot becomes tiny near an undamped interior eigenfrequency).
pub(crate) fn solve_tridiagonal_c64(
    lower: &[C64],
    diag: &[C64],
    upper: &[C64],
    rhs: &[C64],
) -> Result<Vec<C64>, AcousticError> {
    let n = diag.len();
    if n == 0 {
        return Err(AcousticError::InvalidInput("empty linear system"));
    }
    let mut c_prime = vec![C64::ZERO; n];
    let mut d_prime = vec![C64::ZERO; n];
    let mut pivot_ok = diag[0].norm_sq() > 1.0e-24;
    if pivot_ok {
        let inv0 = diag[0].recip();
        c_prime[0] = upper[0] * inv0;
        d_prime[0] = rhs[0] * inv0;
        for i in 1..n {
            let denom = diag[i] - lower[i] * c_prime[i - 1];
            if denom.norm_sq() <= 1.0e-24 {
                pivot_ok = false;
                break;
            }
            let inv = denom.recip();
            c_prime[i] = if i + 1 < n { upper[i] * inv } else { C64::ZERO };
            d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) * inv;
        }
    }
    if pivot_ok {
        let mut x = vec![C64::ZERO; n];
        x[n - 1] = d_prime[n - 1];
        for i in (0..(n - 1)).rev() {
            x[i] = d_prime[i] - c_prime[i] * x[i + 1];
        }
        return Ok(x);
    }

    // Fallback to dense pivoted LU if small and near-resonant.
    if n > 512 {
        return Err(AcousticError::SingularSystem(
            "Helmholtz tridiagonal system is singular or near-resonant",
        ));
    }
    let mut dense = vec![C64::ZERO; n * n];
    for i in 0..n {
        dense[i * n + i] = diag[i];
        if i > 0 {
            dense[i * n + (i - 1)] = lower[i];
        }
        if i + 1 < n {
            dense[i * n + (i + 1)] = upper[i];
        }
    }
    let lu = lu_complex(&dense, n)
        .map_err(|_| AcousticError::SingularSystem("Helmholtz system is singular"))?;
    let mut x = rhs.to_vec();
    lu.solve(&mut x);
    Ok(x)
}

/// Passive resistive boundary termination for time-domain 1-D cavity acoustics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeDomainWallBc {
    /// Rigid wall (`v_n = 0`, lossless reflection).
    Rigid,
    /// Passive resistive boundary `v_out = p / Z_r` (`Z_r > 0` [Pa·s/m];
    /// `Z_r = rho * c` is an exact 1-D plane-wave anechoic absorber).
    Resistive {
        /// Positive specific acoustic resistance `Z_r > 0` [Pa·s/m].
        specific_resistance: f64,
    },
}

impl TimeDomainWallBc {
    /// Specific admittance `Y_s = 1 / Z_r >= 0` [m/(Pa·s)].
    pub fn admittance(self) -> Result<f64, AcousticError> {
        match self {
            Self::Rigid => Ok(0.0),
            Self::Resistive {
                specific_resistance,
            } => {
                if !specific_resistance.is_finite() || specific_resistance <= 0.0 {
                    return Err(AcousticError::StabilityRefusal(
                        "time-domain wall resistance must be finite and strictly positive",
                    ));
                }
                Ok(1.0 / specific_resistance)
            }
        }
    }
}

/// Time-domain first-order staggered pressure–velocity 1-D acoustic cavity
/// stepped via energy-exact implicit midpoint (Crank–Nicolson) in `O(N)` per step.
///
/// Conserves the exact discrete acoustic energy
/// `E = 0.5 * area * dx * (sum p_i^2 / (rho c^2) + sum_{j=1}^{N-1} rho v_j^2)`
/// to floating-point round-off on rigid cavities, and closes
/// `E_n + W_diss = E_0` identically under passive resistive terminations.
#[derive(Debug, Clone)]
pub struct AcousticCavity1dTd {
    /// Medium properties.
    pub medium: AcousticMedium,
    /// Cavity length `L` [m].
    pub length_m: f64,
    /// Cross-sectional area `A` [m^2].
    pub area_m2: f64,
    /// Cell width `dx = L / N` [m].
    pub dx_m: f64,
    /// Cell-centered acoustic pressures `p[0..N]` [Pa].
    pub pressure: Vec<f64>,
    /// Interior face particle velocities `v[0..N-1]` at faces `1..N` [m/s].
    pub interior_velocity: Vec<f64>,
    /// Boundary condition at `x = 0`.
    pub bc_left: TimeDomainWallBc,
    /// Boundary condition at `x = L`.
    pub bc_right: TimeDomainWallBc,
    /// Cumulative acoustic energy dissipated at resistive boundaries [J].
    pub cumulative_dissipated_j: f64,
    /// Completed time steps.
    pub completed_steps: usize,
}

impl AcousticCavity1dTd {
    /// Construct a staggered 1-D cavity initialized to rest (`p = 0, v = 0`).
    pub fn new(
        medium: AcousticMedium,
        length_m: f64,
        area_m2: f64,
        num_cells: usize,
        bc_left: TimeDomainWallBc,
        bc_right: TimeDomainWallBc,
    ) -> Result<Self, AcousticError> {
        if !length_m.is_finite() || length_m <= 0.0 || !area_m2.is_finite() || area_m2 <= 0.0 {
            return Err(AcousticError::InvalidInput(
                "cavity length and area must be positive",
            ));
        }
        if num_cells < 2 || num_cells > MAX_INTERIOR_CELLS {
            return Err(AcousticError::BudgetExceeded(
                "cavity cells must be in 2..=MAX_INTERIOR_CELLS",
            ));
        }
        let _ = bc_left.admittance()?;
        let _ = bc_right.admittance()?;
        let dx_m = length_m / (num_cells as f64);
        Ok(Self {
            medium,
            length_m,
            area_m2,
            dx_m,
            pressure: vec![0.0; num_cells],
            interior_velocity: vec![0.0; num_cells - 1],
            bc_left,
            bc_right,
            cumulative_dissipated_j: 0.0,
            completed_steps: 0,
        })
    }

    /// Exact discrete acoustic potential + kinetic energy [J].
    #[must_use]
    pub fn acoustic_energy_j(&self) -> f64 {
        let rho = self.medium.density_kg_m3;
        let c = self.medium.sound_speed_m_s;
        let inv_bulk = 1.0 / (rho * c * c);
        let pot: f64 = self.pressure.iter().map(|&p| 0.5 * inv_bulk * p * p).sum();
        let kin: f64 = self
            .interior_velocity
            .iter()
            .map(|&v| 0.5 * rho * v * v)
            .sum();
        self.area_m2 * self.dx_m * (pot + kin)
    }

    /// Advance `steps` time steps of size `dt_s`, enforcing explicit CFL quality
    /// admission `c * dt / dx <= max_cfl` (default `<= 1.0` for dispersion control)
    /// and cooperative cancellation.
    pub fn advance(
        &mut self,
        dt_s: f64,
        steps: usize,
        gate: &CancelGate,
    ) -> Result<(), AcousticError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(AcousticError::InvalidInput("dt_s must be positive"));
        }
        if steps > MAX_TIME_STEPS {
            return Err(AcousticError::BudgetExceeded(
                "time steps exceed MAX_TIME_STEPS",
            ));
        }
        let cfl = self.medium.sound_speed_m_s * dt_s / self.dx_m;
        if cfl > 1.0 + 1.0e-12 {
            return Err(AcousticError::StabilityRefusal(
                "time step exceeds acoustic CFL <= 1.0 dispersion envelope",
            ));
        }
        let y_left = self.bc_left.admittance()?;
        let y_right = self.bc_right.admittance()?;
        let n = self.pressure.len();
        let rho = self.medium.density_kg_m3;
        let c = self.medium.sound_speed_m_s;
        let bulk = rho * c * c;
        let dx = self.dx_m;

        // Implicit midpoint:
        // (p^{n+1} - p^n)/dt = -(bulk/dx) * (v_mid_{i+1} - v_mid_i)
        // (v^{n+1}_j - v^n_j)/dt = -(1/(rho*dx)) * (p_mid_{j+1} - p_mid_j)
        // Substituting `v_mid_j = v^n_j - (dt / (2 rho dx)) (p_mid_{j+1} - p_mid_j)`
        // and boundary fluxes `v_mid_left = -y_left * p_mid[0]`, `v_mid_right = +y_right * p_mid[n-1]`
        // yields an SPD tridiagonal system for `p_mid = 0.5*(p^{n+1} + p^n)`:
        //   (2 / (bulk * dt)) p_mid_i + (dt / (2 rho dx^2)) (2 p_mid_i - p_mid_{i-1} - p_mid_{i+1})
        //     + (y_b / dx) p_mid_b = (2 / (bulk * dt)) p^n_i - (1/dx)(v^n_{i+1} - v^n_i).
        let a_mass = 2.0 / (bulk * dt_s);
        let a_lap = dt_s / (2.0 * rho * dx * dx);
        let mut diag = vec![0.0_f64; n];
        let mut off = vec![0.0_f64; n];
        for i in 0..n {
            let mut d = a_mass;
            if i > 0 {
                d += a_lap;
                off[i] = -a_lap;
            }
            if i + 1 < n {
                d += a_lap;
            }
            diag[i] = d;
        }
        diag[0] += y_left / dx;
        diag[n - 1] += y_right / dx;

        let mut rhs = vec![0.0_f64; n];
        let mut p_mid = vec![0.0_f64; n];

        for step in 0..steps {
            if step % 64 == 0 && gate.is_requested() {
                return Err(AcousticError::Cancelled);
            }
            for i in 0..n {
                let v_right = if i + 1 < n {
                    self.interior_velocity[i]
                } else {
                    0.0
                };
                let v_left = if i > 0 {
                    self.interior_velocity[i - 1]
                } else {
                    0.0
                };
                rhs[i] = a_mass * self.pressure[i] - (v_right - v_left) / dx;
            }

            solve_spd_tridiagonal(&off, &diag, &rhs, &mut p_mid)?;

            // Update pressures and interior velocities symmetrically.
            for i in 0..n {
                self.pressure[i] = 2.0 * p_mid[i] - self.pressure[i];
            }
            let dv_coeff = dt_s / (rho * dx);
            for j in 0..(n - 1) {
                self.interior_velocity[j] -= dv_coeff * (p_mid[j + 1] - p_mid[j]);
            }
            // Exact boundary dissipation in this midpoint step: `A * dt * (y_L * p_mid[0]^2 + y_R * p_mid[n-1]^2)`.
            self.cumulative_dissipated_j += self.area_m2
                * dt_s
                * (y_left * p_mid[0] * p_mid[0] + y_right * p_mid[n - 1] * p_mid[n - 1]);
            self.completed_steps += 1;
        }
        Ok(())
    }
}

/// Real SPD tridiagonal Thomas solver (exact for symmetric positive-definite matrices).
pub(crate) fn solve_spd_tridiagonal(
    lower: &[f64],
    diag: &[f64],
    rhs: &[f64],
    out: &mut [f64],
) -> Result<(), AcousticError> {
    let n = diag.len();
    let mut c_p = vec![0.0_f64; n];
    let mut d_p = vec![0.0_f64; n];
    if diag[0] <= 0.0 || !diag[0].is_finite() {
        return Err(AcousticError::SingularSystem("non-positive SPD pivot"));
    }
    let inv0 = 1.0 / diag[0];
    c_p[0] = if n > 1 { lower[1] * inv0 } else { 0.0 };
    d_p[0] = rhs[0] * inv0;
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_p[i - 1];
        if denom <= 0.0 || !denom.is_finite() {
            return Err(AcousticError::SingularSystem("non-positive SPD pivot"));
        }
        let inv = 1.0 / denom;
        c_p[i] = if i + 1 < n { lower[i + 1] * inv } else { 0.0 };
        d_p[i] = (rhs[i] - lower[i] * d_p[i - 1]) * inv;
    }
    out[n - 1] = d_p[n - 1];
    for i in (0..(n - 1)).rev() {
        out[i] = d_p[i] - c_p[i] * out[i + 1];
    }
    Ok(())
}
