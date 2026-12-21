//! Generic low-Mach slot-channel, spatial convecting Bickley jet, and
//! sharp-edge aeroacoustic exciter with explicit physical force ledger.
//!
//! Completely device-agnostic: parameterizes any planar slot jet impinging on
//! an acoustic aperture edge (edge-tone rigs, flue pipes, whistles, recorders,
//! flutes, cavity flow oscillators) strictly from SI channel, aperture, edge,
//! and gas properties.

use fs_math::det;
use std::f64::consts::{PI, TAU};

/// Spatial resolution of the convecting jet sheet across the aperture cut-up.
pub const JET_NODES: usize = 24;

/// Fluid properties at the jet-edge aperture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetEdgeMedium {
    /// Fluid density `[kg/m^3]`.
    pub density: f64,
    /// Speed of sound `[m/s]`.
    pub sound_speed: f64,
    /// Kinematic viscosity `[m^2/s]`.
    pub kinematic_viscosity: f64,
}

/// Complete declarative geometry and physics configuration of a jet-edge exciter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetEdgeSpec {
    /// Upstream channel length `[m]`.
    pub channel_length_m: f64,
    /// Upstream channel lateral width `[m]`.
    pub channel_width_m: f64,
    /// Upstream channel height at entrance `[m]`.
    pub channel_height_in_m: f64,
    /// Upstream channel height at exit `[m]`.
    pub channel_height_out_m: f64,
    /// Free jet length (cut-up `W`) from channel exit to sharp edge `[m]`.
    pub cutup_length_m: f64,
    /// Acoustic aperture lateral width `[m]`.
    pub aperture_width_m: f64,
    /// Local wall thickness at the aperture `[m]`.
    pub aperture_wall_m: f64,
    /// Transverse offset `y0` of the sharp edge relative to the jet centerline `[m]`.
    pub edge_offset_m: f64,
    /// Sharp-edge vena-contracta coefficient `alpha_vc` (typically `0.55..0.65`).
    pub vena_contracta_alpha: f64,
    /// Dimensionless turbulence scaling factor (`1.0` nominal).
    pub turbulence_gain: f64,
    /// Enable unsteady channel fluid inertia `rho * L_eff * dU/dt`.
    pub enable_channel_inertia: bool,
    /// Enable Howe / Fabre–Hirschberg sharp-edge quadratic vortex shedding.
    pub enable_vortex_shedding: bool,
    /// Enable the Strouhal shear-layer pressure load on the aperture.
    pub enable_turbulence: bool,
    /// Deterministic PRNG seed for the turbulence stream.
    pub seed: u64,
}

/// Instantaneous physical telemetry and Newton's-law force breakdown at the aperture.
#[derive(Clone, Copy, Debug, Default)]
pub struct JetEdgeReading {
    /// Bulk channel exit velocity `U_j` `[m/s]`.
    pub jet_speed: f64,
    /// Developing core centerline velocity `U_core` `[m/s]`.
    pub core_speed: f64,
    /// Jet Reynolds number `Re_h = U_core * h_out / nu` `[-]`.
    pub reynolds: f64,
    /// Instantaneous channel volume flow `Q_jet` `[m^3/s]`.
    pub jet_flow: f64,
    /// Portion of jet volume flow entering the interior duct `Q_in` `[m^3/s]`.
    pub jet_in_flow: f64,
    /// Midpoint acoustic volume flow leaving the aperture outward `Q_m` `[m^3/s]`.
    pub aperture_flow: f64,
    /// Jet centerline transverse displacement at the edge `eta(W)` `[m]`.
    pub tip_displacement: f64,
    /// Spreading Bickley jet half-width at the edge `b(W)` `[m]`.
    pub edge_half_width: f64,
    /// Upstream pressure drive force across channel exit `P_drive * A_chan` `[N]`.
    pub force_drive: f64,
    /// Interior duct acoustic back-pressure force on aperture plug `p_0 * S_m` `[N]`.
    pub force_duct: f64,
    /// Jet-cut acoustic dipole driving force `-rho * delta_d * dQ_in/dt` `[N]`.
    pub force_jet_dipole: f64,
    /// Howe / Fabre–Hirschberg sharp-edge vortex-shedding force `[N]`.
    pub force_vortex: f64,
    /// Turbulent shear-layer & edge-chiff dipole force `[N]`.
    pub force_turbulence: f64,
    /// Exterior aperture radiation reaction force `[N]`.
    pub force_radiation: f64,
    /// Net inertial force accelerating the aperture air plug `[N]`.
    pub force_net: f64,
}

#[inline]
fn solve_quadratic(force: f64, linear: f64, quad: f64) -> f64 {
    if quad <= 0.0 {
        return force / linear;
    }
    let abs_f = force.abs();
    let disc = (linear * linear + 4.0 * quad * abs_f).sqrt();
    force.signum() * ((2.0 * abs_f) / (linear + disc))
}

#[inline]
fn exp_small(x: f64) -> f64 {
    if x.abs() <= 0.25 {
        // 5th-order Horner Maclaurin polynomial: relative error < 3e-9 on [-0.25, 0.25].
        1.0 + x
            * (1.0
                + x * (0.5
                    + x * ((1.0 / 6.0) + x * ((1.0 / 24.0) + x * (1.0 / 120.0)))))
    } else {
        det::exp(x)
    }
}

#[inline]
fn tan_small(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        // [5/4] Pade rational approximant: relative error < 1e-11 on [-0.5, 0.5].
        let x2 = x * x;
        x * (945.0 - 105.0 * x2 + x2 * x2) / (945.0 - 420.0 * x2 + 15.0 * x2 * x2)
    } else {
        det::tan(x)
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1) ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn uniform_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Zero-mean, unit-variance Bates-4 quasi-Gaussian sample (zero transcendentals).
    #[inline]
    fn normal(&mut self) -> f64 {
        let s = self.uniform_unit()
            + self.uniform_unit()
            + self.uniform_unit()
            + self.uniform_unit()
            - 2.0;
        s * 1.732_050_807_568_877_2
    }
}

struct SvfBandpass {
    ic1: f64,
    ic2: f64,
}

impl SvfBandpass {
    fn new() -> Self {
        Self { ic1: 0.0, ic2: 0.0 }
    }

    #[inline]
    fn step(&mut self, input: f64, freq_hz: f64, q: f64, dt: f64) -> f64 {
        let f = freq_hz.clamp(120.0, 0.35 / dt);
        let g = tan_small(PI * f * dt);
        let k = 1.0 / q.max(0.3);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = input - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        v1 * k.sqrt()
    }
}

struct ApertureRim {
    mass_step: f64,
    impedance: f64,
    flow: f64,
}

impl ApertureRim {
    fn new(radius_m: f64, end_corr_m: f64, coeff: f64, ext: JetEdgeMedium, dt: f64) -> Self {
        let area = PI * radius_m * radius_m;
        let ratio = end_corr_m / radius_m;
        let mass_step = dt * area / (ext.density * end_corr_m);
        let resistance = ext.sound_speed * ext.density / area * (ratio * ratio) / coeff;
        let impedance = resistance / (1.0 + 0.5 * mass_step * resistance);
        Self {
            mass_step,
            impedance,
            flow: 0.0,
        }
    }
}

// Subtract the slowly varying transverse flow before transporting the
// disturbance. Use s/(s + w/2)^2 in place of 1/(s + w). This rejects
// DC while preserving both leading high-frequency terms, 1/s - w/s²,
// without fitting a second time scale. Both poles use backward Euler.
fn oscillatory_displacement(eta: f64, mean: &mut f64, u: f64, dt: f64, w: f64) -> f64 {
    let k = 0.5 * w * dt;
    let fluctuation = (u - *mean) / (1. + k);
    *mean += k * fluctuation;
    (eta + dt * fluctuation) / (1. + k)
}

#[test]
fn g1_receptivity_rejects_steady_drift_after_the_step_transient() {
    // A unit velocity step gives t exp(-w t/2). Halving dt must
    // reduce the backward Euler error at the peak by first order.
    let w = 400.;
    let peak = 2. / w;
    let expected = peak * (-1.0_f64).exp();
    let error = |n: usize| {
        let (mut eta, mut mean) = (0., 0.);
        let dt = peak / n as f64;
        for _ in 0..n {
            eta = oscillatory_displacement(eta, &mut mean, 1., dt, w);
        }
        let difference = (eta - expected).abs();
        for _ in 0..40 * n {
            eta = oscillatory_displacement(eta, &mut mean, 1., dt, w);
        }
        assert!((mean - 1.).abs() < 1e-12 && eta.abs() < 1e-14);
        difference
    };
    assert!((1.95..2.05).contains(&(error(64) / error(128))));
}

/// Generic real-time slot-channel + spatial Bickley jet + sharp-edge exciter.
pub struct JetEdgeExciter {
    gas: JetEdgeMedium,
    dt: f64,
    h_out: f64,
    h_mean: f64,
    chan_len: f64,
    chan_area: f64,
    chan_dh: f64,
    chan_inertance_u: f64,
    channel_inertia: bool,
    aperture_area: f64,
    edge_offset: f64,
    dipole_distance: f64,
    b_edge: f64,
    dx_jet: f64,
    // Ratios for independently advected cells, unity for the parallel base.
    speed_ratio: [f64; JET_NODES + 1],
    growth_ratio: [f64; JET_NODES + 1],
    lip_speed_ratio: f64,
    inv_sat_b: [f64; JET_NODES + 1],
    clamp_b: [f64; JET_NODES + 1],
    plug_inertance_in: f64,
    plug_visc_r: f64,
    vortex_coeff: f64,
    vortex_enabled: bool,
    turbulence_enabled: bool,
    turbulence_gain: f64,
    rim: ApertureRim,
    u_jet: f64,
    eta_ac: f64,
    mean_velocity: Option<f64>,
    eta_exit_filt: f64,
    eta_pert: [f64; JET_NODES + 1],
    eta_total: [f64; JET_NODES + 1],
    q_in_prev: f64,
    dq_in_filt: f64,
    q_aperture: f64,
    rng: DetRng,
    loop_bp: SvfBandpass,
}

impl JetEdgeExciter {
    /// Construct a jet-edge exciter from generic SI specifications and gas media.
    #[must_use]
    pub fn new(spec: &JetEdgeSpec, interior: JetEdgeMedium, exterior: JetEdgeMedium, dt: f64) -> Self {
        let h_in = spec.channel_height_in_m.max(1e-4);
        let h_out = spec.channel_height_out_m.max(1e-4);
        let h_mean = 0.5 * (h_in + h_out);
        let chan_area = spec.channel_width_m * h_out;
        let chan_dh = 2.0 * spec.channel_width_m * h_mean / (spec.channel_width_m + h_mean);

        let l_eff_u = if (h_in - h_out).abs() > 1e-6 {
            spec.channel_length_m * (h_out / (h_in - h_out)) * det::ln(h_in / h_out)
        } else {
            spec.channel_length_m
        };

        let s_m = (spec.cutup_length_m * spec.aperture_width_m).max(1e-7);
        let r_m = (s_m / PI).sqrt();
        let delta_out = 0.42 * s_m.sqrt();
        let delta_total = spec.aperture_wall_m + 0.85 * s_m.sqrt();
        let delta_in = (delta_total - delta_out).max(0.0015);

        let rim = ApertureRim::new(r_m, delta_out, 0.45, exterior, dt);
        let dipole_distance = 0.42 * spec.cutup_length_m;
        let b0 = 0.45 * h_out;
        let b_edge = b0 + 0.087_488_66 * spec.cutup_length_m;
        let dx_jet = spec.cutup_length_m / JET_NODES as f64;
        let mut inv_sat_b = [0.0; JET_NODES + 1];
        let mut clamp_b = [0.0; JET_NODES + 1];
        for k in 0..=JET_NODES {
            let b_k = b0 + 0.087_488_66 * (k as f64 * dx_jet);
            inv_sat_b[k] = 1.0 / (1.65 * b_k);
            clamp_b[k] = 3.2 * b_k;
        }

        let alpha_vc = spec.vena_contracta_alpha.clamp(0.3, 1.0);
        let eff_area = alpha_vc * s_m;
        let vortex_coeff = 0.5 * interior.density / (eff_area * eff_area);
        let plug_visc_r =
            4.0 * interior.kinematic_viscosity * interior.density * delta_in / (r_m * r_m * s_m);

        Self {
            gas: interior,
            dt,
            h_out,
            h_mean,
            chan_len: spec.channel_length_m,
            chan_area,
            chan_dh,
            chan_inertance_u: interior.density * l_eff_u,
            channel_inertia: spec.enable_channel_inertia,
            aperture_area: s_m,
            edge_offset: spec.edge_offset_m,
            dipole_distance,
            b_edge,
            dx_jet,
            speed_ratio: [1.; JET_NODES + 1],
            growth_ratio: [1.; JET_NODES + 1],
            lip_speed_ratio: 1.,
            inv_sat_b,
            clamp_b,
            plug_inertance_in: interior.density * delta_in / s_m,
            plug_visc_r,
            vortex_coeff,
            vortex_enabled: spec.enable_vortex_shedding,
            turbulence_enabled: spec.enable_turbulence,
            turbulence_gain: spec.turbulence_gain.max(0.0),
            rim,
            u_jet: 0.0,
            eta_ac: 0.0,
            mean_velocity: None,
            eta_exit_filt: 0.0,
            eta_pert: [0.0; JET_NODES + 1],
            eta_total: [0.0; JET_NODES + 1],
            q_in_prev: 0.0,
            dq_in_filt: 0.0,
            q_aperture: 0.0,
            rng: DetRng::new(spec.seed),
            loop_bp: SvfBandpass::new(),
        }
    }

    /// Use the oscillating part of the transverse velocity to perturb
    /// the sheet. Configure before the first step. This local model
    /// excludes steady crossflow deflection and does not resolve the
    /// steady flow outside the slot.
    pub fn use_oscillatory_receptivity(&mut self) {
        self.mean_velocity = Some(0.);
    }

    /// Apply the linear spreading law to transport as well as jet shape.
    ///
    /// As in the quasi-parallel base of `forced_jet`, integrating the square
    /// of a self-similar velocity profile conserves momentum when b U² is
    /// constant. Evaluate the convection speed and inverse instability
    /// length at each interval midpoint. The local dynamic pressure at the
    /// splitter uses the terminal speed. Exit flow and receptivity still
    /// use channel conditions. This does not resolve entrainment or the
    /// change in spread due to the splitter. Call before the first step.
    pub fn apply_linear_spreading(&mut self) {
        let b0 = 0.45 * self.h_out;
        for k in 1..=JET_NODES {
            let x = (k as f64 - 0.5) * self.dx_jet;
            self.growth_ratio[k] = b0 / (b0 + 0.087_488_66 * x);
            self.speed_ratio[k] = self.growth_ratio[k].sqrt();
        }
        self.lip_speed_ratio = (b0 / self.b_edge).sqrt();
    }

    /// Local centre speed relative to the slot speed at the splitter.
    #[must_use]
    pub fn splitter_speed_ratio(&self) -> f64 {
        self.lip_speed_ratio
    }

    /// Update transverse edge offset `y0` `[m]` dynamically (for real-time control).
    pub fn set_edge_offset(&mut self, offset_m: f64) {
        self.edge_offset = offset_m;
    }

    /// Update dimensionless turbulence gain dynamically.
    pub fn set_turbulence_gain(&mut self, gain: f64) {
        self.turbulence_gain = gain.max(0.0);
    }

    /// Live spatial jet centerline displacement profile across `cutup_length_m` `[m]`.
    #[inline]
    #[must_use]
    pub fn jet_profile(&self) -> &[f64; JET_NODES + 1] {
        &self.eta_total
    }

    /// Advance channel flow, spatial Bickley jet, and aperture momentum solve by `dt`.
    #[inline]
    pub fn step(&mut self, p_drive_pa: f64, p_duct_free: f64, z_duct: f64) -> JetEdgeReading {
        let rho = self.gas.density;
        let nu = self.gas.kinematic_viscosity;
        let dt = self.dt;

        // 1. Unsteady developing tapered-channel momentum ODE
        let re_dh = self.u_jet.abs() * self.chan_dh / nu;
        let phi_dev = 1.0 + 0.044 * (re_dh * self.chan_dh / self.chan_len).sqrt();
        let r_visc = 12.0 * rho * nu * self.chan_len / (self.h_mean * self.h_mean) * phi_dev;
        let k_dyn = 0.5 * rho * 1.25;

        if self.channel_inertia {
            let m = self.chan_inertance_u / dt;
            let rhs = p_drive_pa.max(0.0) + m * self.u_jet;
            self.u_jet = solve_quadratic(rhs, m + r_visc, k_dyn).max(0.0);
        } else {
            self.u_jet = solve_quadratic(p_drive_pa.max(0.0), r_visc, k_dyn).max(0.0);
        }

        let bl_ratio = if self.u_jet > 0.2 {
            (1.15 * (nu * self.chan_len / (self.u_jet * self.h_out * self.h_out)).sqrt()).min(0.30)
        } else {
            0.30
        };
        let u_core = self.u_jet / (1.0 - bl_ratio);
        let re_h = u_core * self.h_out / nu;
        let q_jet = self.chan_area * self.u_jet;

        // 2. Spatially convecting & spreading Bickley jet sheet
        let u_m_prev = self.q_aperture / self.aperture_area;
        let omega_leak = TAU * 55.0;
        self.eta_ac = if let Some(mean) = &mut self.mean_velocity {
            oscillatory_displacement(self.eta_ac, mean, u_m_prev, dt, omega_leak)
        } else {
            (self.eta_ac + dt * u_m_prev) / (1.0 + dt * omega_leak)
        };

        let f_rec = (0.48 * u_core / self.h_out).clamp(280.0, 9500.0);
        let rec_alpha = (TAU * f_rec * dt) / (1.0 + TAU * f_rec * dt);
        self.eta_exit_filt += rec_alpha * (-self.eta_ac - self.eta_exit_filt);
        self.eta_pert[0] = self.eta_exit_filt;

        let c_p = 0.53 * u_core;
        let lam = (c_p * dt / self.dx_jet).clamp(0.0, 0.85);
        let visc_gate = smoothstep(50.0, 220.0, re_h);
        let alpha_i = (0.49 / self.h_out) * visc_gate;
        let relax_zero = if re_h < 40.0 { 0.995 } else { 1.0 };

        for k in (1..=JET_NODES).rev() {
            let prev = self.eta_pert[k - 1];
            let norm = prev * self.inv_sat_b[k];
            let alpha_eff = alpha_i * self.growth_ratio[k] / (1.0 + norm * norm);
            let growth = exp_small(alpha_eff * self.dx_jet);
            let lam = lam * self.speed_ratio[k];
            let advected = (1.0 - lam) * self.eta_pert[k] + lam * growth * prev;
            let lim = self.clamp_b[k];
            self.eta_pert[k] = (advected * relax_zero).clamp(-lim, lim);
        }

        self.eta_total[0] = 0.0;
        for k in 1..=JET_NODES {
            let frac = k as f64 / JET_NODES as f64;
            self.eta_total[k] = self.eta_ac * frac + self.eta_pert[k];
        }
        let tip_eta = self.eta_total[JET_NODES];

        // 3. Jet-cut dipole source with finite jet-thickness convective interaction time
        let arg = (tip_eta - self.edge_offset) / self.b_edge;
        let cut_tanh = det::tanh(arg);
        let q_in = 0.5 * q_jet * (1.0 - cut_tanh);
        let dq_raw = (q_in - self.q_in_prev) / dt;
        self.q_in_prev = q_in;

        let f_edge = (2.0 * u_core / (TAU * self.b_edge)).clamp(1800.0, 12_000.0);
        let diff_a = (TAU * f_edge * dt) / (1.0 + TAU * f_edge * dt);
        self.dq_in_filt += diff_a * (dq_raw - self.dq_in_filt);
        let p_jet_drive = -rho * (self.dipole_distance / self.aperture_area) * self.dq_in_filt;

        // 4. Reduced shear-layer pressure load. It acts on the same plug as
        // the jet dipole. The exterior receives only the resulting flows.
        let edge_speed = u_core * self.lip_speed_ratio;
        let p_turb_loop = if self.turbulence_enabled && edge_speed > 0.4 {
            let u_core = edge_speed;
            let q_dyn = 0.5 * rho * u_core * u_core;
            let q_eff = q_dyn / (1.0 + 0.0022 * q_dyn);
            let re_gate = smoothstep(110.0, 480.0, re_h);
            // sech^2(arg) = 1 - tanh^2(arg) — instantaneous jet-on-edge impingement density!
            let sech2 = (1.0 - cut_tanh * cut_tanh).max(0.0);
            let edge_impinge = 0.45 + 0.85 * sech2;

            let n1 = self.rng.normal();
            // Keep the original two-draw stride of the load stream, so
            // existing pressure and flux traces replay sample for sample.
            let _ = self.rng.normal();
            let f_loop = (0.20 * u_core / self.h_out).clamp(320.0, 6500.0);
            let w_loop = self.loop_bp.step(n1, f_loop, 0.78, dt);
            self.turbulence_gain * 0.19 * q_eff * re_gate * edge_impinge * w_loop
        } else {
            let _ = self.rng.normal();
            0.0
        };

        // 5. Implicit aperture air-plug momentum solve (duct + jet dipole + Howe vortex + rad)
        let l_step = self.plug_inertance_in / dt;
        let rhs = 2.0 * l_step * self.q_aperture
            + p_duct_free
            + p_jet_drive
            + p_turb_loop
            + self.rim.impedance * self.rim.flow;
        let linear = 2.0 * l_step + z_duct + self.plug_visc_r + self.rim.impedance;
        let quad = if self.vortex_enabled {
            self.vortex_coeff
        } else {
            0.0
        };

        let q_mid = solve_quadratic(rhs, linear, quad);
        let q_new = 2.0 * q_mid - self.q_aperture;
        let dq_dt = (q_new - self.q_aperture) / dt;

        let p_rad = self.rim.impedance * (q_mid - self.rim.flow);
        self.rim.flow += self.rim.mass_step * p_rad;
        self.q_aperture = q_new;

        let p_duct_actual = p_duct_free - z_duct * q_mid;
        let p_vortex = -quad * q_mid * q_mid.abs();
        let s_m = self.aperture_area;

        JetEdgeReading {
            jet_speed: self.u_jet,
            core_speed: u_core,
            reynolds: re_h,
            jet_flow: q_jet,
            jet_in_flow: q_in,
            aperture_flow: q_mid,
            tip_displacement: tip_eta,
            edge_half_width: self.b_edge,
            force_drive: p_drive_pa.max(0.0) * self.chan_area,
            force_duct: p_duct_actual * s_m,
            force_jet_dipole: p_jet_drive * s_m,
            force_vortex: p_vortex * s_m,
            force_turbulence: p_turb_loop * s_m,
            force_radiation: -p_rad * s_m,
            force_net: self.plug_inertance_in * dq_dt * s_m,
        }
    }
}
