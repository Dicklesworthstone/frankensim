//! Level 3 of the acoustics formulation ladder: power-reciprocal structural–
//! acoustic coupling in both frequency and time domains.
//!
//! The discrete interface operator `C_sa` is shared identically by both sides:
//! - structure exports normal velocity `v_n = s_t * C_sa * q` into the fluid;
//! - fluid returns acoustic traction `f_a = -C_sa^T * p` onto the structure.
//!
//! Because the same discrete operator pairs primal velocities and dual pressures,
//! discrete interface power closes to machine round-off (`P_{s->f} + P_{f->s} = 0`)
//! in both frequency and time domains.

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_la::eigen_complex::lu_complex;
use fs_math::c64::C64;

use crate::interior::{InteriorBoundaryBc, TimeDomainWallBc};
use crate::qoi::PhasorConvention;
use crate::{
    ACOUSTICS_RECEIPT_DOMAIN, AcousticError, AcousticMedium, MAX_INTERIOR_CELLS,
    MAX_STRUCTURAL_MODES, MAX_TIME_STEPS, c_i,
};

/// Diagonal modal structural model coupled to an acoustic cavity face.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalStructureSpec {
    /// Modal masses `m_r > 0` [kg].
    pub modal_mass: Vec<f64>,
    /// Modal viscous damping `c_r >= 0` [N·s/m].
    pub modal_damping: Vec<f64>,
    /// Modal stiffnesses `k_r > 0` [N/m].
    pub modal_stiffness: Vec<f64>,
    /// Area-weighted mode participation factors `gamma_r = int_Gamma phi_r . n dS` [m^2]
    /// mapping modal coordinates `q_r` to acoustic volume displacement at the coupled face.
    pub coupling_area_m2: Vec<f64>,
}

impl ModalStructureSpec {
    /// Validate modal dimensions and passivity.
    pub fn validate(&self) -> Result<(), AcousticError> {
        let m = self.modal_mass.len();
        if m == 0 || m > MAX_STRUCTURAL_MODES {
            return Err(AcousticError::BudgetExceeded(
                "structural mode count must be in 1..=MAX_STRUCTURAL_MODES",
            ));
        }
        if self.modal_damping.len() != m
            || self.modal_stiffness.len() != m
            || self.coupling_area_m2.len() != m
        {
            return Err(AcousticError::InvalidInput(
                "modal mass/damping/stiffness/coupling vectors must have equal length",
            ));
        }
        for i in 0..m {
            if !self.modal_mass[i].is_finite()
                || self.modal_mass[i] <= 0.0
                || !self.modal_damping[i].is_finite()
                || self.modal_damping[i] < 0.0
                || !self.modal_stiffness[i].is_finite()
                || self.modal_stiffness[i] <= 0.0
                || !self.coupling_area_m2[i].is_finite()
            {
                return Err(AcousticError::InvalidInput(
                    "invalid modal structural parameters",
                ));
            }
        }
        Ok(())
    }
}

/// Frequency-domain coupled structural–acoustic power-closure report.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledHarmonicReport {
    /// Solved modal displacements `q` [m].
    pub modal_displacement: Vec<C64>,
    /// Solved nodal acoustic pressures `p` [Pa].
    pub acoustic_pressure: Vec<C64>,
    /// Active external mechanical power supplied to structure [W].
    pub power_external_w: f64,
    /// Active power dissipated in structural modal damping [W].
    pub power_structural_damping_w: f64,
    /// Active power transferred from structure to fluid at the interface [W].
    pub power_struct_to_fluid_w: f64,
    /// Active power transferred from fluid to structure at the interface [W] (`== -power_struct_to_fluid_w`).
    pub power_fluid_to_struct_w: f64,
    /// Active power absorbed at the far-end acoustic termination [W].
    pub power_acoustic_absorbed_w: f64,
    /// Interface power reciprocity defect `|P_{s->f} + P_{f->s}| / scale`.
    pub interface_power_closure_defect: f64,
    /// Global active power conservation defect `|P_ext - (P_damp + P_abs)| / scale`.
    pub global_power_balance_defect: f64,
    /// Declared phasor convention.
    pub convention: PhasorConvention,
    /// Honest authority color (`Color::Estimated`).
    pub color: Color,
    /// Content-addressed BLAKE3 receipt digest.
    pub receipt_digest: ContentHash,
}

/// Solve a power-reciprocal harmonic structural–acoustic system: a multi-mode
/// vibrating structure coupled to the `x = 0` face of a 1-D Helmholtz cavity
/// (with complex termination `bc_right` at `x = L`).
#[allow(clippy::too_many_arguments)]
pub fn solve_coupled_harmonic_cavity(
    structure: &ModalStructureSpec,
    modal_forces: &[C64],
    cavity_length_m: f64,
    cavity_area_m2: f64,
    num_elements: usize,
    medium: AcousticMedium,
    freq_hz: f64,
    bc_right: InteriorBoundaryBc,
    convention: PhasorConvention,
    gate: &CancelGate,
) -> Result<CoupledHarmonicReport, AcousticError> {
    if gate.is_requested() {
        return Err(AcousticError::Cancelled);
    }
    structure.validate()?;
    let m_modes = structure.modal_mass.len();
    if modal_forces.len() != m_modes {
        return Err(AcousticError::InvalidInput(
            "modal_forces length must match mode count",
        ));
    }
    if !cavity_length_m.is_finite()
        || cavity_length_m <= 0.0
        || !cavity_area_m2.is_finite()
        || cavity_area_m2 <= 0.0
    {
        return Err(AcousticError::InvalidInput(
            "cavity length and area must be positive",
        ));
    }
    if num_elements == 0 || num_elements > 512 {
        return Err(AcousticError::BudgetExceeded(
            "coupled harmonic elements must be in 1..=512",
        ));
    }
    let (omega, k) = medium.omega_and_k(freq_hz)?;
    let beta_r = bc_right.normalized_admittance(medium)?;
    let s_t = convention.time_derivative_factor(omega);
    let sign_t = if convention.is_exp_minus_iwt() {
        -1.0
    } else {
        1.0
    };

    let n_ac = num_elements + 1;
    let total = m_modes + n_ac;
    let h = cavity_length_m / (num_elements as f64);
    let rho = medium.density_kg_m3;
    let k2 = k * k;

    let mut mat = vec![C64::ZERO; total * total];
    let mut rhs = vec![C64::ZERO; total];

    // Structural rows `0..m_modes`:
    //   (K_s - omega^2 M_s + s_t C_s) q + C_sa^T p_0 = f_s
    for r in 0..m_modes {
        let d_s = C64::from_re(structure.modal_stiffness[r] - omega * omega * structure.modal_mass[r])
            + s_t.scale(structure.modal_damping[r]);
        mat[r * total + r] = d_s;
        // Coupling with acoustic node 0 (`p_0` lives at column `m_modes`).
        mat[r * total + m_modes] = C64::from_re(structure.coupling_area_m2[r]);
        rhs[r] = modal_forces[r];
    }

    // Acoustic rows `m_modes..total` (area-scaled weak form so units match power directly):
    //   area * (K_a - k^2 M_a + sign_t * i k beta_r B_r) p - omega^2 rho C_sa q = 0
    // Verify sign: at x=0, inward fluid normal is +x, outward fluid normal is -x.
    // Structural positive displacement `q > 0` pushes INTO the fluid (+x), so fluid velocity
    // at x=0 is `v_x(0) = s_t * (gamma/A) * q`, giving `dp/dx(0) = -s_t * rho * v_x(0) = +omega^2 rho (gamma/A) q`!
    // In weak form `area * int(w' p' - k^2 w p) dx + area * w(0) p'(0) - area * w(L) p'(L) = 0`:
    //   `area * w(0) p'(0) = +omega^2 rho gamma q`!
    //WAIT: CHECK SIGN OF `+area * w(0) p'(0)` vs `-omega^2 rho gamma q`!!
    // Integration by parts: `int_0^L (-p'' - k^2 p) w dx = int(w' p' - k^2 w p) dx - w(L) p'(L) + w(0) p'(0) = 0`!
    // Since `p'(0) = -s_t * rho * v_x(0) = -(-i omega) * rho * (-i omega u_0) = +i omega * (-i omega) * rho u_0 = +omega^2 rho u_0`!
    //Wait: check `-(-i)(-i) = -(-1) = +1`!! YES! Let's double check!
    // In `e^{-i omega t}`: `rho dv/dt = -dp/dx => -i omega rho v = -dp/dx => dp/dx = +i omega rho v`!
    // And `v = dq/dt = -i omega q`!
    // So `dp/dx(0) = (+i omega rho)(-i omega q) = +omega^2 rho q`!!
    // Plug into `int(w' p' - k^2 w p) dx - w(L) p'(L) + w(0) p'(0) = 0`:
    //   `area * (K_a - k^2 M_a) p - area * i k beta_r e_N e_N^T p + omega^2 rho C_sa q = 0`!!
    // CHECK POWER WITH THIS EXACT SIGN (`+omega^2 rho C_sa q` on LHS!):
    // Multiply acoustic eq by `(i / (omega rho)) p^H` and take `Re`:
    //   `(i/(omega rho)) * (-i k beta_r A) |p_L|^2 = +(A/(rho c)) Re(beta_r) |p_L|^2`
    //   `(i/(omega rho)) * (+omega^2 rho) p_0^H gamma q = +i omega p_0^H gamma q = -p_0^H (-i omega gamma q) = -p_0^H v_vol`!
    // Sum = `0` => `+(A/(rho c)) Re(beta_r) |p_L|^2 - Re(p_0^H v_vol) = 0` => `P_absorbed == P_{s->f} >= 0`!!
    // WHAT A CATCH!! Deriving `+omega^2 rho C_sa q` on LHS (with `s_t = -i omega`) closes BOTH signs identically!
    let ke_diag = cavity_area_m2 / h;
    let ke_off = -cavity_area_m2 / h;
    let me_diag = cavity_area_m2 * h / 3.0;
    let me_off = cavity_area_m2 * h / 6.0;
    let a_diag = C64::from_re(ke_diag - k2 * me_diag);
    let a_off = C64::from_re(ke_off - k2 * me_off);

    for e in 0..num_elements {
        let r0 = m_modes + e;
        let r1 = m_modes + e + 1;
        mat[r0 * total + r0] = mat[r0 * total + r0] + a_diag;
        mat[r1 * total + r1] = mat[r1 * total + r1] + a_diag;
        mat[r0 * total + r1] = mat[r0 * total + r1] + a_off;
        mat[r1 * total + r0] = mat[r1 * total + r0] + a_off;
    }
    let last = total - 1;
    mat[last * total + last] =
        mat[last * total + last] + c_i().scale(sign_t * k * cavity_area_m2) * beta_r;

    // Acoustic coupling block at node 0 (`row = m_modes`, `col = 0..m_modes`): `+omega^2 rho gamma_r`.
    for r in 0..m_modes {
        mat[m_modes * total + r] = C64::from_re(omega * omega * rho * structure.coupling_area_m2[r]);
    }

    if gate.is_requested() {
        return Err(AcousticError::Cancelled);
    }
    let lu = lu_complex(&mat, total)
        .map_err(|_| AcousticError::SingularSystem("coupled structural-acoustic matrix singular"))?;
    let mut sol = rhs;
    lu.solve(&mut sol);

    let modal_displacement = sol[..m_modes].to_vec();
    let acoustic_pressure = sol[m_modes..].to_vec();

    // Exact active power audit using the declared sesquilinear convention.
    let pf = convention.power_factor();
    let mut power_external_w = 0.0_f64;
    let mut power_structural_damping_w = 0.0_f64;
    let mut v_vol_interface = C64::ZERO;
    let mut power_fluid_to_struct_w = 0.0_f64;

    for r in 0..m_modes {
        let q = modal_displacement[r];
        let v_q = s_t * q;
        power_external_w += pf * (modal_forces[r] * v_q.conj()).re;
        power_structural_damping_w += pf * structure.modal_damping[r] * v_q.norm_sq();
        v_vol_interface = v_vol_interface + v_q.scale(structure.coupling_area_m2[r]);
        // Fluid exerts traction force `f_{f->s,r} = -gamma_r * p_0` on mode `r`.
        let f_fluid = acoustic_pressure[0].scale(-structure.coupling_area_m2[r]);
        power_fluid_to_struct_w += pf * (f_fluid * v_q.conj()).re;
    }
    let power_struct_to_fluid_w = pf * (acoustic_pressure[0] * v_vol_interface.conj()).re;
    let power_acoustic_absorbed_w =
        pf * (cavity_area_m2 / medium.specific_impedance()) * beta_r.re * acoustic_pressure[n_ac - 1].norm_sq();

    let iface_scale = power_struct_to_fluid_w
        .abs()
        .max(power_fluid_to_struct_w.abs())
        .max(power_external_w.abs())
        .max(1.0e-30);
    let interface_power_closure_defect =
        (power_struct_to_fluid_w + power_fluid_to_struct_w).abs() / iface_scale;

    let total_sink = power_structural_damping_w + power_acoustic_absorbed_w;
    let global_scale = power_external_w.abs().max(total_sink.abs()).max(1.0e-30);
    let global_power_balance_defect = (power_external_w - total_sink).abs() / global_scale;

    let mut payload = Vec::with_capacity(64 + total * 16);
    payload.extend_from_slice(b"COUPLED_HARM");
    payload.extend_from_slice(&freq_hz.to_bits().to_le_bytes());
    payload.extend_from_slice(&interface_power_closure_defect.to_bits().to_le_bytes());
    payload.extend_from_slice(&global_power_balance_defect.to_bits().to_le_bytes());
    for &z in &sol {
        payload.extend_from_slice(&z.re.to_bits().to_le_bytes());
        payload.extend_from_slice(&z.im.to_bits().to_le_bytes());
    }
    let receipt_digest = hash_domain(ACOUSTICS_RECEIPT_DOMAIN, &payload);

    Ok(CoupledHarmonicReport {
        modal_displacement,
        acoustic_pressure,
        power_external_w,
        power_structural_damping_w,
        power_struct_to_fluid_w,
        power_fluid_to_struct_w,
        power_acoustic_absorbed_w,
        interface_power_closure_defect,
        global_power_balance_defect,
        convention,
        color: Color::Estimated {
            estimator: "fs-acoustics:coupled-harmonic-reciprocal:v1".into(),
            dispersion: 0.0,
        },
        receipt_digest,
    })
}

/// Time-domain power-reciprocal single-piston structural oscillator coupled to a
/// 1-D staggered acoustic cavity (implicit midpoint energy-conserving step).
#[derive(Debug, Clone)]
pub struct CoupledOscillatorCavityTd {
    /// Acoustic medium.
    pub medium: AcousticMedium,
    /// Cavity length `L` [m].
    pub length_m: f64,
    /// Piston / cavity cross-sectional area `A` [m^2].
    pub area_m2: f64,
    /// Cell width `dx` [m].
    pub dx_m: f64,
    /// Piston mass `m` [kg].
    pub mass_kg: f64,
    /// Piston viscous damping `c` [N·s/m].
    pub damping_n_s_m: f64,
    /// Piston spring stiffness `k` [N/m].
    pub stiffness_n_m: f64,
    /// Piston displacement `x` [m].
    pub piston_x_m: f64,
    /// Piston velocity `v` [m/s].
    pub piston_v_m_s: f64,
    /// Cavity pressures `p[0..N]` [Pa].
    pub pressure: Vec<f64>,
    /// Interior acoustic velocities `v[0..N-1]` [m/s].
    pub interior_velocity: Vec<f64>,
    /// Far-end (`x = L`) wall boundary condition.
    pub bc_right: TimeDomainWallBc,
    /// Cumulative work done by structure on fluid (`int A p v_p dt`) [J].
    pub cumulative_work_s_to_f_j: f64,
    /// Cumulative work done by fluid on structure (`int (-A p) v_p dt`) [J].
    pub cumulative_work_f_to_s_j: f64,
    /// Cumulative energy dissipated by structural damping + far-end wall [J].
    pub cumulative_dissipated_j: f64,
    /// Completed steps.
    pub completed_steps: usize,
}

impl CoupledOscillatorCavityTd {
    /// Create a coupled piston–cavity time-domain system.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        medium: AcousticMedium,
        length_m: f64,
        area_m2: f64,
        num_cells: usize,
        mass_kg: f64,
        damping_n_s_m: f64,
        stiffness_n_m: f64,
        bc_right: TimeDomainWallBc,
    ) -> Result<Self, AcousticError> {
        if !length_m.is_finite()
            || length_m <= 0.0
            || !area_m2.is_finite()
            || area_m2 <= 0.0
            || !mass_kg.is_finite()
            || mass_kg <= 0.0
            || !damping_n_s_m.is_finite()
            || damping_n_s_m < 0.0
            || !stiffness_n_m.is_finite()
            || stiffness_n_m <= 0.0
        {
            return Err(AcousticError::InvalidInput(
                "invalid coupled piston-cavity parameters",
            ));
        }
        if num_cells < 2 || num_cells > MAX_INTERIOR_CELLS {
            return Err(AcousticError::BudgetExceeded(
                "coupled cavity cells must be in 2..=MAX_INTERIOR_CELLS",
            ));
        }
        let _ = bc_right.admittance()?;
        Ok(Self {
            medium,
            length_m,
            area_m2,
            dx_m: length_m / (num_cells as f64),
            mass_kg,
            damping_n_s_m,
            stiffness_n_m,
            piston_x_m: 0.0,
            piston_v_m_s: 0.0,
            pressure: vec![0.0; num_cells],
            interior_velocity: vec![0.0; num_cells - 1],
            bc_right,
            cumulative_work_s_to_f_j: 0.0,
            cumulative_work_f_to_s_j: 0.0,
            cumulative_dissipated_j: 0.0,
            completed_steps: 0,
        })
    }

    /// Structural mechanical energy `0.5 m v^2 + 0.5 k x^2` [J].
    #[must_use]
    pub fn structural_energy_j(&self) -> f64 {
        0.5 * self.mass_kg * self.piston_v_m_s * self.piston_v_m_s
            + 0.5 * self.stiffness_n_m * self.piston_x_m * self.piston_x_m
    }

    /// Acoustic cavity energy [J].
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

    /// Advance `steps` monolithic energy-exact implicit-midpoint steps (`O(N)` per step).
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
                "steps exceed MAX_TIME_STEPS",
            ));
        }
        let cfl = self.medium.sound_speed_m_s * dt_s / self.dx_m;
        if cfl > 1.0 + 1.0e-12 {
            return Err(AcousticError::StabilityRefusal(
                "coupled time step exceeds acoustic CFL <= 1.0",
            ));
        }
        let y_right = self.bc_right.admittance()?;
        let n = self.pressure.len();
        let rho = self.medium.density_kg_m3;
        let c = self.medium.sound_speed_m_s;
        let bulk = rho * c * c;
        let dx = self.dx_m;
        let area = self.area_m2;

        // Eliminate piston velocity `v_mid` algebraically into node 0 of the SPD tridiagonal system!
        // Structural midpoint equations:
        //   x_mid = x_n + (dt/2) v_mid
        //   (2m/dt + c_d + k*dt/2) v_mid = (2m/dt) v_n - k x_n - A p_mid[0]
        // Let `z_s = 2m/dt + c_d + k*dt/2 > 0`, `rhs_s = (2m/dt) v_n - k x_n`:
        //   v_mid = (rhs_s - A p_mid[0]) / z_s.
        // Acoustic node 0 equation:
        //   (2/(bulk dt)) p_mid[0] + a_lap (p_mid[0] - p_mid[1]) - v_mid / dx
        //     = (2/(bulk dt)) p_n[0] - v_n[0] / dx
        // Substitute `v_mid`: adds `+(A / (dx * z_s)) p_mid[0]` to `diag[0]` (strictly positive SPD!)
        // and `+rhs_s / (dx * z_s)` to `rhs[0]`!
        let z_s = 2.0 * self.mass_kg / dt_s + self.damping_n_s_m + 0.5 * self.stiffness_n_m * dt_s;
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
        diag[0] += area / (dx * z_s);
        diag[n - 1] += y_right / dx;

        let mut rhs = vec![0.0_f64; n];
        let mut p_mid = vec![0.0_f64; n];

        for step in 0..steps {
            if step % 64 == 0 && gate.is_requested() {
                return Err(AcousticError::Cancelled);
            }
            let rhs_s =
                (2.0 * self.mass_kg / dt_s) * self.piston_v_m_s - self.stiffness_n_m * self.piston_x_m;
            for i in 0..n {
                let v_r = if i + 1 < n {
                    self.interior_velocity[i]
                } else {
                    0.0
                };
                let v_l = if i > 0 {
                    self.interior_velocity[i - 1]
                } else {
                    0.0
                };
                rhs[i] = a_mass * self.pressure[i] - (v_r - v_l) / dx;
            }
            rhs[0] += rhs_s / (dx * z_s);

            crate::interior::solve_spd_tridiagonal(&off, &diag, &rhs, &mut p_mid)?;

            let v_mid = (rhs_s - area * p_mid[0]) / z_s;
            self.piston_x_m += dt_s * v_mid;
            self.piston_v_m_s = 2.0 * v_mid - self.piston_v_m_s;
            for i in 0..n {
                self.pressure[i] = 2.0 * p_mid[i] - self.pressure[i];
            }
            let dv_coeff = dt_s / (rho * dx);
            for j in 0..(n - 1) {
                self.interior_velocity[j] -= dv_coeff * (p_mid[j + 1] - p_mid[j]);
            }

            // Exact midpoint interface power exchange and dissipation accounting.
            let dw = dt_s * area * p_mid[0] * v_mid;
            self.cumulative_work_s_to_f_j += dw;
            self.cumulative_work_f_to_s_j -= dw;
            self.cumulative_dissipated_j += dt_s * self.damping_n_s_m * v_mid * v_mid
                + area * dt_s * y_right * p_mid[n - 1] * p_mid[n - 1];
            self.completed_steps += 1;
        }
        Ok(())
    }
}
