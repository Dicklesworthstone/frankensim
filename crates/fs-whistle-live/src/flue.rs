//! Unsteady developing tapered-windway momentum ODE, 24-node spatial convecting
//! & spreading Bickley jet sheet across the 5.30 mm window, and dual-source
//! labium aeroacoustic coupling (jet-cut dipole + Howe sharp-edge vortex shedding
//! + dual-path Strouhal shear-layer / impingement turbulence).

use crate::bore::{solve_quadratic_flow, RadiationRim};
use crate::geometry::{Gas, WhistleGeometry};
use std::f64::consts::{PI, TAU};

/// Spatial resolution of the convecting jet sheet across the `5.30 mm` cut-up.
pub const JET_NODES: usize = 24;

/// Instantaneous physical telemetry & force decomposition at the fipple & window.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlueReading {
    /// Instantaneous bulk jet exit velocity `U_j` `[m/s]`.
    pub jet_speed: f64,
    /// Developing core jet centerline velocity `U_core` `[m/s]`.
    pub core_speed: f64,
    /// Jet Reynolds number `Re_h = U_core * h_exit / nu` `[-]`.
    pub reynolds: f64,
    /// Instantaneous windway volume flow `Q_jet` `[m^3/s]`.
    pub jet_flow: f64,
    /// Portion of jet volume flow entering the bore `Q_in` `[m^3/s]`.
    pub jet_in_flow: f64,
    /// Acoustic volume flow leaving the window outward `Q_m` `[m^3/s]` (midpoint value).
    pub window_flow: f64,
    /// Jet centerline displacement at the sharp labium tip `eta(W)` `[m]`.
    pub tip_displacement: f64,
    /// Spreading Bickley jet half-width at the labium `b(W)` `[m]`.
    pub labium_half_width: f64,
    /// Direct exterior labium-impingement turbulence pressure at 1 m `[Pa*m]`.
    pub direct_noise_source: f64,

    // --- Explicit live physical forces [N] (positive = outward +y through window) ---
    /// Breath driving force on the tapered windway air column `P_mouth * A_flue` `[N]`.
    pub force_breath: f64,
    /// Bore acoustic back-pressure force on the window air plug `p_0 * S_m` `[N]`.
    pub force_bore: f64,
    /// Jet-cut acoustic dipole driving force `-rho * delta_d * dQ_in/dt` `[N]`.
    pub force_jet_dipole: f64,
    /// Howe / Fabre-Hirschberg sharp-edge vortex-shedding force `[N]`.
    pub force_vortex: f64,
    /// Turbulent shear-layer & edge-chiff dipole force `[N]`.
    pub force_turbulence: f64,
    /// Exterior window radiation reaction force `[N]`.
    pub force_radiation: f64,
    /// Net accelerating force on the window air plug (`m_plug * a_plug`) `[N]`.
    pub force_net: f64,
}

/// Deterministic `xorshift64*` PRNG + Box–Muller normal generator (no external deps).
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1) ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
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
    fn uniform_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.uniform_open();
        let u2 = self.uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Velocity-tracking 2-pole SVF bandpass for Strouhal shear-layer noise.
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
        let g = (PI * f * dt).tan();
        let k = 1.0 / q.max(0.3);
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = input - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        // Gain normalized so RMS stays roughly invariant across Q and center frequency.
        v1 * k.sqrt()
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Complete coupled windway + spatial Bickley jet + labium mouth aeroacoustic solver.
pub(crate) struct FlueMouth {
    gas: Gas,
    dt: f64,
    // Windway geometry
    flue_height_exit: f64,
    flue_height_mean: f64,
    flue_length: f64,
    flue_area: f64,
    flue_dh: f64,
    windway_inertance_u: f64, // rho * L_eff_u [Pa*s^2/m]
    windway_inertia: bool,
    // Window & labium geometry
    window_area: f64,
    labium_offset: f64,
    dipole_distance: f64,
    b0: f64,
    b_labium: f64,
    dx_jet: f64,
    // Window air-plug & exterior radiation
    mouth_inertance_in: f64, // L_m_in = rho * Delta_m_in / S_m
    mouth_visc_r: f64,
    vortex_coeff: f64, // 0.5 * rho / (alpha_vc * S_m)^2
    vortex_enabled: bool,
    turbulence_enabled: bool,
    window_rim: RadiationRim,
    window_imp: f64,
    // Dynamic states
    u_jet: f64,
    eta_ac: f64,
    eta_exit_filt: f64,
    eta_pert: [f64; JET_NODES + 1],
    eta_total: [f64; JET_NODES + 1],
    q_in_prev: f64,
    dq_in_filt: f64,
    q_mouth: f64,
    // Turbulence generators (dual-path: in-loop + direct labium impingement)
    rng: Rng,
    loop_bp: SvfBandpass,
    direct_bp_lo: SvfBandpass,
    direct_bp_hi: SvfBandpass,
    breath_gain: f64,
}

impl FlueMouth {
    pub fn new(
        geom: &WhistleGeometry,
        gas: Gas,
        dt: f64,
        windway_inertia: bool,
        vortex_enabled: bool,
        turbulence_enabled: bool,
        breath_gain: f64,
    ) -> Self {
        let h_in = geom.flue_depth_entry;
        let h_out = geom.flue_depth_exit;
        let h_mean = 0.5 * (h_in + h_out);
        let flue_area = geom.flue_exit_area();
        let flue_dh = 2.0 * geom.flue_width * h_mean / (geom.flue_width + h_mean);

        // Exact inertance of a linearly tapering rectangular channel in terms of exit speed U_j.
        let l_eff_u = if (h_in - h_out).abs() > 1e-6 {
            geom.flue_length * (h_out / (h_in - h_out)) * (h_in / h_out).ln()
        } else {
            geom.flue_length
        };

        let s_m = geom.window_area();
        let r_m = (s_m / PI).sqrt();
        // Total acoustic thickness of the window air plug (Verge 1995 eq. 2.25):
        //   Delta_m = t_win + 0.85 * sqrt(S_m) ≈ 2.40 + 5.53 = 7.93 mm.
        // Split cleanly into outer radiation end correction + inner & wall inertance.
        let delta_out = 0.42 * s_m.sqrt();
        let delta_total = geom.window_wall + 0.85 * s_m.sqrt();
        let delta_in = (delta_total - delta_out).max(0.002);

        let window_rim = RadiationRim::new(r_m, delta_out, 0.45, dt);
        let window_imp =
            window_rim.resistance / (1.0 + 0.5 * window_rim.mass_step * window_rim.resistance);

        // Jet dipole separation distance delta_d (Verge 1995 eq. 2.30 / Auvray 2014).
        let dipole_distance = 0.42 * geom.window_length;
        // Fletcher (1976) spreading half-width b(x) = b0 + x * tan(5 deg).
        let b0 = 0.45 * h_out;
        let b_labium = b0 + 0.087_488_66 * geom.window_length;

        // Sharp 25 deg labium vena-contracta coefficient alpha_vc = 0.60 (Auvray 2014 Table I).
        let alpha_vc = 0.60;
        let eff_area = alpha_vc * s_m;
        let vortex_coeff = 0.5 * gas.density / (eff_area * eff_area);
        let mouth_visc_r =
            4.0 * gas.nu * gas.density * delta_in / (r_m * r_m * s_m);

        Self {
            gas,
            dt,
            flue_height_exit: h_out,
            flue_height_mean: h_mean,
            flue_length: geom.flue_length,
            flue_area,
            flue_dh,
            windway_inertance_u: gas.density * l_eff_u,
            windway_inertia,
            window_area: s_m,
            labium_offset: geom.labium_offset,
            dipole_distance,
            b0,
            b_labium,
            dx_jet: geom.window_length / JET_NODES as f64,
            mouth_inertance_in: gas.density * delta_in / s_m,
            mouth_visc_r,
            vortex_coeff,
            vortex_enabled,
            turbulence_enabled,
            window_rim,
            window_imp,
            u_jet: 0.0,
            eta_ac: 0.0,
            eta_exit_filt: 0.0,
            eta_pert: [0.0; JET_NODES + 1],
            eta_total: [0.0; JET_NODES + 1],
            q_in_prev: 0.0,
            dq_in_filt: 0.0,
            q_mouth: 0.0,
            rng: Rng::new(0x0043_4C41_5245_4435), // "CLARED5" deterministic seed
            loop_bp: SvfBandpass::new(),
            direct_bp_lo: SvfBandpass::new(),
            direct_bp_hi: SvfBandpass::new(),
            breath_gain,
        }
    }

    pub fn set_labium_offset(&mut self, offset_m: f64) {
        self.labium_offset = offset_m;
    }

    pub fn set_breath_gain(&mut self, gain: f64) {
        self.breath_gain = gain;
    }

    /// Read the live 24-node jet centerline displacement profile across the `5.30 mm` window `[m]`.
    #[inline]
    pub fn jet_profile(&self) -> &[f64; JET_NODES + 1] {
        &self.eta_total
    }

    /// Advance the windway, spatial jet sheet, and window mouth momentum solve by `dt`.
    ///
    /// `p_mouth_pa`: player blowing pressure upstream of the tapered windway `[Pa]`.
    /// `p_bore_free`: bore node-0 free pressure before subtracting `z_bore * q_mouth`.
    /// `z_bore`: effective single-step acoustic impedance of bore node 0 `[Pa*s/m^3]`.
    #[inline]
    pub fn step(&mut self, p_mouth_pa: f64, p_bore_free: f64, z_bore: f64) -> FlueReading {
        let rho = self.gas.density;
        let nu = self.gas.nu;
        let dt = self.dt;

        // ------------------------------------------------------------------
        // 1. Unsteady developing tapered-windway momentum ODE
        //    rho * L_eff_u * dU/dt + R_visc(U)*U + 0.5*rho*(1+K)*U*|U| = P_mouth
        // ------------------------------------------------------------------
        let re_dh = self.u_jet.abs() * self.flue_dh / nu;
        let phi_dev = 1.0 + 0.044 * (re_dh * self.flue_dh / self.flue_length).sqrt();
        let r_visc = 12.0 * rho * nu * self.flue_length
            / (self.flue_height_mean * self.flue_height_mean)
            * phi_dev;
        let k_dyn = 0.5 * rho * 1.25; // kinetic head + sharp entrance K_entry = 0.25

        if self.windway_inertia {
            // Semi-implicit trapezoidal step on U_j: unconditionally stable at any P_mouth >= 0.
            let m = self.windway_inertance_u / dt;
            let rhs = p_mouth_pa.max(0.0) + m * self.u_jet;
            self.u_jet = solve_quadratic_flow(rhs, m + r_visc, k_dyn).max(0.0);
        } else {
            self.u_jet = solve_quadratic_flow(p_mouth_pa.max(0.0), r_visc, k_dyn).max(0.0);
        }

        // Developing wall boundary layer narrows the inviscid Bernoulli core slightly
        // while conserving exact bulk volume flow Q_jet = A_flue * U_j.
        let bl_ratio = if self.u_jet > 0.2 {
            let bl = 1.15
                * (nu * self.flue_length / (self.u_jet * self.flue_height_exit * self.flue_height_exit))
                    .sqrt();
            bl.min(0.30)
        } else {
            0.30
        };
        let u_core = self.u_jet / (1.0 - bl_ratio);
        let re_h = u_core * self.flue_height_exit / nu;
        let q_jet = self.flue_area * self.u_jet;

        // ------------------------------------------------------------------
        // 2. Spatially convecting & spreading Bickley jet across W = 5.30 mm
        // ------------------------------------------------------------------
        let u_m_prev = self.q_mouth / self.window_area;
        // Leaky integral of outward acoustic velocity gives transverse acoustic displacement eta_ac.
        let omega_leak = TAU * 55.0;
        self.eta_ac = (self.eta_ac + dt * u_m_prev) / (1.0 + dt * omega_leak);

        // Clamped-exit boundary launches opposite-phase perturbation `-eta_ac` into
        // the jet shear layer, band-limited to the Rayleigh–Bickley instability band.
        let f_rec = (0.48 * u_core / self.flue_height_exit).clamp(280.0, 9500.0);
        let rec_alpha = (TAU * f_rec * dt) / (1.0 + TAU * f_rec * dt);
        self.eta_exit_filt += rec_alpha * (-self.eta_ac - self.eta_exit_filt);
        self.eta_pert[0] = self.eta_exit_filt;

        // Convective wave phase speed c_p ≈ 0.53 * U_core (Coltman 1976 / Verge 1995 / Auvray 2012).
        // Gives tau/T ≈ 0.50 at D5 (92 Pa) and crosses mode-1 cutoff (tau/T < 0.25) cleanly around ~320 Pa!
        let c_p = 0.53 * u_core;
        let lam = (c_p * dt / self.dx_jet).clamp(0.0, 0.85);
        // Smooth viscous cutoff at very low Reynolds numbers (stops self-oscillation below blow threshold).
        let visc_gate = smoothstep(50.0, 220.0, re_h);
        // Spatial Rayleigh-Bickley instability growth rate alpha_i (gives G ~ 5.2 across 5.3 mm).
        let alpha_i = (0.49 / self.flue_height_exit) * visc_gate;
        let relax_zero = if re_h < 40.0 { 0.995 } else { 1.0 };

        // Sweep backward (k = N_JET down to 1) so each cell reads `k-1` from the current step.
        for k in (1..=JET_NODES).rev() {
            let x_k = k as f64 * self.dx_jet;
            let b_k = self.b0 + 0.087_488_66 * x_k;
            let prev = self.eta_pert[k - 1];
            // Nonlinear Fletcher/Auvray saturation limits deflection smoothly near 1.65*b(x).
            let norm = prev / (1.65 * b_k);
            let alpha_eff = alpha_i / (1.0 + norm * norm);
            let growth = (alpha_eff * self.dx_jet).exp();
            let advected = (1.0 - lam) * self.eta_pert[k] + lam * growth * prev;
            self.eta_pert[k] = (advected * relax_zero).clamp(-3.2 * b_k, 3.2 * b_k);
        }

        // Total lab-frame jet centerline displacement (exact Verge eq. 4.10: eta(0) = 0).
        self.eta_total[0] = 0.0;
        for k in 1..=JET_NODES {
            let frac = k as f64 / JET_NODES as f64;
            self.eta_total[k] = self.eta_ac * frac + self.eta_pert[k];
        }
        let tip_eta = self.eta_total[JET_NODES];

        // ------------------------------------------------------------------
        // 3. Jet-cut volume flow Q_in & jet-drive acoustic dipole p_jet
        // ------------------------------------------------------------------
        let arg = (tip_eta - self.labium_offset) / self.b_labium;
        let cut_tanh = arg.tanh();
        let q_in = 0.5 * q_jet * (1.0 - cut_tanh);
        let dq_raw = (q_in - self.q_in_prev) / dt;
        self.q_in_prev = q_in;
        // Physical finite-thickness jet-edge interaction time tau_edge = 0.5 * b(W) / U_core:
        // a spreading jet sheet of half-width b(W) cannot switch sides across the 25 deg
        // bevel faster than its half-width convective transit time, rounding sharp square-wave
        // H3/H5 spikes while keeping <12 deg phase lag across both octaves.
        let f_edge = (2.0 * u_core / (TAU * self.b_labium)).clamp(1800.0, 12_000.0);
        let diff_a = (TAU * f_edge * dt) / (1.0 + TAU * f_edge * dt);
        self.dq_in_filt += diff_a * (dq_raw - self.dq_in_filt);

        // Verified sign: positive p_jet_drive pushes outward Q_m in phase with Q_m at resonance.
        let p_jet_drive = -rho * (self.dipole_distance / self.window_area) * self.dq_in_filt;

        // ------------------------------------------------------------------
        // 4. Dual-path Strouhal jet-edge & shear-layer turbulence (breath + chiff)
        // ------------------------------------------------------------------
        let (p_turb_loop, direct_noise_src) = if self.turbulence_enabled && u_core > 0.4 {
            let q_dyn = 0.5 * rho * u_core * u_core;
            let re_gate = smoothstep(110.0, 480.0, re_h);
            // Instantaneous shear-layer impingement density on the sharp 25 deg edge:
            // peaks twice per cycle whenever the jet core sweeps across the labium tip!
            let sech = 1.0 / arg.cosh().max(1.0);
            let edge_impinge = 0.45 + 0.85 * sech * sech;

            let n1 = self.rng.normal();
            let n2 = self.rng.normal();
            // In-loop mouth dipole (filtered naturally by bore impedance -> airy formant & attack chiff).
            // Verge (1995) §5.5: turbulent dipole scales with dynamic head q_dyn = 0.5 * rho * U^2
            // (sub-linearized slightly at very high second-octave Re as shear layer thins).
            let q_eff = q_dyn / (1.0 + 0.0022 * q_dyn);
            let f_loop = (0.20 * u_core / self.flue_height_exit).clamp(320.0, 6500.0);
            let w_loop = self.loop_bp.step(n1, f_loop, 0.78, dt);
            let p_loop = self.breath_gain * 0.19 * q_eff * re_gate * edge_impinge * w_loop;

            // Direct exterior edge-impingement dipole (crisp whistle airiness 1.2–6.5 kHz),
            // scaling with compact-edge wall-pressure fluctuations q_eff * sqrt(S_m) / (4 pi).
            let f_dir_lo = (0.24 * u_core / self.flue_height_exit).clamp(600.0, 5500.0);
            let f_dir_hi = (0.48 * u_core / self.flue_height_exit).clamp(1400.0, 9500.0);
            let w_dir = 0.65 * self.direct_bp_lo.step(n2, f_dir_lo, 0.85, dt)
                + 0.45 * self.direct_bp_hi.step(n1, f_dir_hi, 1.05, dt);
            let p_dir = self.breath_gain
                * 0.14
                * q_eff
                * self.window_area.sqrt()
                / (4.0 * PI)
                * re_gate
                * edge_impinge
                * w_dir;
            (p_loop, p_dir)
        } else {
            // Keep RNG advancing deterministically even when toggled off.
            let _ = self.rng.normal();
            (0.0, 0.0)
        };

        // ------------------------------------------------------------------
        // 5. Implicit window air-plug momentum solve (bore + jet + Howe vortex + rad)
        //    L_in * (Q_new - Q_old)/dt + R_visc * Q_mid + Z_rad*(Q_mid - Q_rim)
        //      + R_vortex * Q_mid * |Q_mid| = (p_bore_free - z_bore * Q_mid) + p_jet + p_turb
        // ------------------------------------------------------------------
        let l_step = self.mouth_inertance_in / dt;
        let rhs = 2.0 * l_step * self.q_mouth
            + p_bore_free
            + p_jet_drive
            + p_turb_loop
            + self.window_imp * self.window_rim.flow;
        let linear = 2.0 * l_step + z_bore + self.mouth_visc_r + self.window_imp;
        let quad = if self.vortex_enabled {
            self.vortex_coeff
        } else {
            0.0
        };

        let q_mid = solve_quadratic_flow(rhs, linear, quad);
        let q_new = 2.0 * q_mid - self.q_mouth;
        let dq_dt = (q_new - self.q_mouth) / dt;

        // Advance parallel-RL exterior window radiation state.
        let p_rad_win = self.window_imp * (q_mid - self.window_rim.flow);
        self.window_rim.flow += self.window_rim.mass_step * p_rad_win;
        self.q_mouth = q_new;

        // Exact instantaneous bore pressure under the window & physical force ledger [N].
        let p_bore_actual = p_bore_free - z_bore * q_mid;
        let p_vortex = -quad * q_mid * q_mid.abs();
        let s_m = self.window_area;

        let force_breath = p_mouth_pa.max(0.0) * self.flue_area;
        let force_bore = p_bore_actual * s_m;
        let force_jet_dipole = p_jet_drive * s_m;
        let force_vortex = p_vortex * s_m;
        let force_turbulence = p_turb_loop * s_m;
        let force_radiation = -p_rad_win * s_m;
        let force_net = self.mouth_inertance_in * dq_dt * s_m;

        FlueReading {
            jet_speed: self.u_jet,
            core_speed: u_core,
            reynolds: re_h,
            jet_flow: q_jet,
            jet_in_flow: q_in,
            window_flow: q_mid,
            tip_displacement: tip_eta,
            labium_half_width: self.b_labium,
            direct_noise_source: direct_noise_src,
            force_breath,
            force_bore,
            force_jet_dipole,
            force_vortex,
            force_turbulence,
            force_radiation,
            force_net,
        }
    }
}
