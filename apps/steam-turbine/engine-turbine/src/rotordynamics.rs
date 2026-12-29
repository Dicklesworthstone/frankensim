//! 8-DOF Craig-Bampton reduced flexible Timoshenko beam rotordynamics (from a 13-node, 52-DOF
//! axisymmetric shaft finite-element model built directly from `AxisymmetricChart` radii and
//! the 17 rotor `BladeRowSpec` rows), Campbell diagram, oil-whip / Alford steam-whirl
//! eigenvalue stability, and Stribeck labyrinth rub contact for the model turbine rotor.
//!
//! Powered directly by:
//! - [`fs_mbd::rotordynamics::RotorBearingModel`] (`M q'' + (C + Ω G) q' + K q = f` with full
//!   nonsymmetric/cross-coupled bearing & Alford matrices, quadratic complex poles, and Campbell sweeps)
//! - Exact geometry-derived beam `(EI(z), GA_s(z), ρA(z), ρI_d(z), ρJ_p(z))` from
//!   [`crate::geometry::build_rotor_chart`] (`AxisymmetricChart::segments`) + all 17 rotor blade rows
//! - Finite-length 2D incompressible Elrod--Adams cavitating Reynolds hydrodynamic 8-coefficient
//!   `(K_ij, C_ij)` Sommerfeld tables solved via `fs_tribo::resistive_film::cavitation::CavitatingFilm`
//!   at each bearing's exact `L/D`, paired with `fs_tribo::journal::JournalGeometry` and
//!   `shell-heat-transfer-oil-s2-2011` viscosity curves
//! - Stribeck velocity-dependent dry/boundary rub friction on labyrinth seal contact
//! - [`fs_eproc::BettingEProcess`] anytime-valid ISO 7919 shaft vibration compliance e-value

use core::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

use fs_eproc::BettingEProcess;
use fs_mbd::rotordynamics::{RotorBearingModel, RotorPoleReport};
use fs_rep_frep::{AxisymmetricChart, MeridianSegment};
use fs_tribo::journal::JournalGeometry;
use fs_tribo::resistive_film::cavitation::{
    CavitatingFilm, CavitatingFilmState, CavitationLiquid, CavitationSolveConfig,
};
use fs_tribo::resistive_film::{FilmCell, FilmChannel, FilmLimits, GapPort, ResistiveFilm};

use crate::geometry::{
    BladeRowSpec, FRONT_BEARING_Z_M, REAR_BEARING_Z_M, RotorGeometryProps, build_blade_rows,
    build_rotor_chart, rotor_blade_row_inertia,
};
use crate::materials::{G0_M_S2, library};

/// Nominal radial clearance of the front and rear journal bearings [m] (220 µm).
pub const BEARING_CLEARANCE_M: f64 = 2.20e-4;
/// Nominal HP balance-piston labyrinth seal radial clearance [m] (175 µm, tighter than 220 µm journal bearing).
pub const LABYRINTH_CLEARANCE_M: f64 = 1.75e-4;
/// ISO 7919-2 relative shaft vibration zone boundaries for a large land-based steam turbine
/// whose rated speed is 3,000 rpm (the standard's table values; they follow 4.8, 9.0 and
/// 13.2 mm divided by the square root of the rated speed in rpm), in µm peak-to-peak.
/// Zone A/B: newly commissioned machines normally fall below it.
pub const ISO_7919_ZONE_AB_UM_PP: f64 = 90.0;
/// Zone B/C: the alarm boundary.
pub const ISO_7919_ALARM_UM_PP: f64 = 165.0;
/// Zone C/D: the trip boundary.
pub const ISO_7919_TRIP_UM_PP: f64 = 240.0;
/// Number of front-journal orbit samples kept for the orbit plot.
pub const ORBIT_RING_LEN: usize = 256;
/// Orbit samples per revolution (at speeds where the 0.5 ms sub-step allows it).
const ORBIT_SAMPLES_PER_REV: f64 = 48.0;

/// Peak-to-peak displacement over one shaft revolution, as two proximity probes at 90° read it
/// (ISO 7919 `S(p-p)`: the larger of the two probes' peak-to-peak values).
#[derive(Debug, Clone, Copy, Default)]
struct RevolutionPeakToPeak {
    lo: [f64; 2],
    hi: [f64; 2],
    elapsed_s: f64,
    open: bool,
}

impl RevolutionPeakToPeak {
    /// Add one journal displacement sample `(x, y)` [m] held for `h` seconds; returns the
    /// window's peak-to-peak [m] when a window of `period_s` completes.
    fn push(&mut self, x: f64, y: f64, h: f64, period_s: f64) -> Option<f64> {
        if self.open {
            self.lo = [self.lo[0].min(x), self.lo[1].min(y)];
            self.hi = [self.hi[0].max(x), self.hi[1].max(y)];
        } else {
            self.lo = [x, y];
            self.hi = [x, y];
            self.elapsed_s = 0.0;
            self.open = true;
        }
        self.elapsed_s += h;
        if self.elapsed_s + 0.5 * h >= period_s {
            self.open = false;
            Some((self.hi[0] - self.lo[0]).max(self.hi[1] - self.lo[1]))
        } else {
            None
        }
    }
}

/// One shaft revolution at `omega` [s], bounded to 20 ms .. 0.5 s so a stopped or barely
/// turning shaft still reports a level.
fn revolution_window_s(omega_rad_s: f64) -> f64 {
    if omega_rad_s.abs() > 1.0e-6 {
        (2.0 * PI / omega_rad_s.abs()).clamp(0.02, 0.5)
    } else {
        0.5
    }
}

/// Instantaneous hydrodynamic operating point and 8 linearized dynamic coefficients
/// of one cylindrical journal bearing.
#[derive(Debug, Clone, Copy)]
pub struct BearingDynamicState {
    pub geometry: JournalGeometry,
    pub oil_temp_k: f64,
    pub viscosity_pa_s: f64,
    pub static_load_n: f64,
    pub sommerfeld: f64,
    pub eccentricity: f64,
    pub attitude_angle_rad: f64,
    pub min_film_thickness_m: f64,
    /// `[k_xx, k_xy, k_yx, k_yy]` [N/m]
    pub k_n_per_m: [[f64; 2]; 2],
    /// `[c_xx, c_xy, c_yx, c_yy]` [N·s/m]
    pub c_ns_per_m: [[f64; 2]; 2],
    /// Hydrodynamic viscous shear power loss [W] (from `JournalGeometry::resistance_factor_m3`).
    pub shear_loss_w: f64,
    /// Viscous drag torque magnitude [N·m].
    pub drag_torque_nm: f64,
}

/// One dimensionless operating point of a finite-length 360° journal bearing solved via
/// `fs_tribo::resistive_film::cavitation::CavitatingFilm` (Elrod--Adams mass-conserving JFO).
#[derive(Debug, Clone, Copy)]
pub struct ReynoldsTableEntry {
    /// Eccentricity ratio `ε = e / c ∈ (0, 1)`.
    pub eps: f64,
    /// `ln(S)` where `S = (μ N / P) (R / c)²` is the classical Sommerfeld number.
    pub ln_sommerfeld: f64,
    /// Attitude angle `φ` between the static load line and line of centers [rad].
    pub attitude_angle_rad: f64,
    /// Dimensionless viscous torque ratio `T_f / (factor_petroff * μ * Ω)` (`→ 1` as `ε → 0`).
    pub friction_ratio: f64,
    /// Dimensionless stiffness `K̄ = K c / W` in the load-aligned right-handed `(X, Y)` frame.
    pub k_bar: [[f64; 2]; 2],
    /// Dimensionless damping `C̄ = C c Ω / W` in the load-aligned right-handed `(X, Y)` frame.
    pub c_bar: [[f64; 2]; 2],
}

/// Precomputed finite-Reynolds Sommerfeld lookup table for one bearing `L/D` aspect ratio.
/// Entries are ordered by increasing `eps` (monotonically decreasing `ln_sommerfeld`).
#[derive(Debug, Clone)]
pub struct ReynoldsBearingTable {
    pub l_over_d: f64,
    pub entries: Vec<ReynoldsTableEntry>,
}

const REYNOLDS_N_THETA: usize = 21;
const REYNOLDS_N_Z_HALF: usize = 3;
const REYNOLDS_EPS_GRID: [f64; 18] = [
    0.05, 0.10, 0.15, 0.20, 0.27, 0.34, 0.42, 0.50, 0.57, 0.64, 0.70, 0.75, 0.80, 0.84, 0.88,
    0.91, 0.94, 0.96,
];

/// Build a finite-Reynolds Elrod--Adams table at aspect ratio `l_over_d = L / D` directly from
/// `fs_tribo::resistive_film::cavitation::CavitatingFilm` on a half-bearing symmetry mesh
/// (`21 × 3 = 63 ≤ 64` cells, `129 ≤ 256` channels, cosine-clustered around `h_min` at `θ = π`).
pub fn build_finite_reynolds_table(l_over_d: f64) -> ReynoldsBearingTable {
    let l_over_d = l_over_d.clamp(0.15, 4.0);
    // Unit dimensionalization (results are stored strictly dimensionless so R, c, μ, Ω cancel):
    let r_m = 1.0_f64;
    let d_m = 2.0 * r_m;
    let l_m = l_over_d * d_m;
    let l_half = 0.5 * l_m;
    let c_m = 1.0e-3_f64;
    let mu = 1.0_f64;
    let omega = 2.0 * PI; // N = 1 rev/s
    let u_surf = r_m * omega;
    let p_amb = 1.0e5_f64;
    let dz = l_half / REYNOLDS_N_Z_HALF as f64;

    // Smooth monotonic circumferential clustering around θ = π (minimum film thickness):
    // dθ/ds = 2π (1 + α cos(2π s)) > 0 everywhere; α = 0.45 gives ~2.6x refinement at θ = π.
    let alpha = 0.45_f64;
    let mut theta_e = [0.0_f64; REYNOLDS_N_THETA + 1];
    for (i, slot) in theta_e.iter_mut().enumerate() {
        let s = i as f64 / REYNOLDS_N_THETA as f64;
        *slot = 2.0 * PI * s + alpha * (2.0 * PI * s).sin();
    }
    let mut theta_c = [0.0_f64; REYNOLDS_N_THETA];
    let mut dtheta = [0.0_f64; REYNOLDS_N_THETA];
    for it in 0..REYNOLDS_N_THETA {
        theta_c[it] = 0.5 * (theta_e[it] + theta_e[it + 1]);
        dtheta[it] = theta_e[it + 1] - theta_e[it];
    }

    let cell_idx = |it: usize, iz: usize| iz * REYNOLDS_N_THETA + it;
    let closure_at = |th: f64| vec![-th.cos(), -th.sin()];

    let mut cells = Vec::with_capacity(REYNOLDS_N_THETA * REYNOLDS_N_Z_HALF);
    for _iz in 0..REYNOLDS_N_Z_HALF {
        for it in 0..REYNOLDS_N_THETA {
            cells.push(FilmCell {
                area_m2: r_m * dtheta[it] * dz,
                gap: GapPort {
                    reference_m: c_m,
                    closure: closure_at(theta_c[it]),
                },
            });
        }
    }

    // Track circumferential channel geometry for exact Couette entrainment updates per `q`.
    struct ChanMeta {
        theta_face: f64,
        sign: f64, // +1 toward +θ, -1 for inlet groove boundary (outward = -θ), 0 for axial
    }
    let mut channels = Vec::with_capacity(REYNOLDS_N_Z_HALF * (2 * REYNOLDS_N_THETA + 1));
    let mut meta = Vec::with_capacity(channels.capacity());

    // 1. Circumferential channels (axial oil-supply groove at θ = 0 / 2π at p = p_amb, θ_liq = 1).
    for iz in 0..REYNOLDS_N_Z_HALF {
        // Inlet groove face θ = 0 (outward normal points along -θ -> entrainment into cell is negative).
        channels.push(FilmChannel {
            from: cell_idx(0, iz),
            to: None,
            width_m: dz,
            length_m: 0.5 * r_m * dtheta[0],
            gap: GapPort {
                reference_m: c_m,
                closure: closure_at(0.0),
            },
        });
        meta.push(ChanMeta {
            theta_face: 0.0,
            sign: -1.0,
        });
        for it in 0..(REYNOLDS_N_THETA - 1) {
            let th_f = theta_e[it + 1];
            channels.push(FilmChannel {
                from: cell_idx(it, iz),
                to: Some(cell_idx(it + 1, iz)),
                width_m: dz,
                length_m: r_m * (theta_c[it + 1] - theta_c[it]),
                gap: GapPort {
                    reference_m: c_m,
                    closure: closure_at(th_f),
                },
            });
            meta.push(ChanMeta {
                theta_face: th_f,
                sign: 1.0,
            });
        }
        // Outlet groove face θ = 2π (outward normal points along +θ).
        channels.push(FilmChannel {
            from: cell_idx(REYNOLDS_N_THETA - 1, iz),
            to: None,
            width_m: dz,
            length_m: 0.5 * r_m * dtheta[REYNOLDS_N_THETA - 1],
            gap: GapPort {
                reference_m: c_m,
                closure: closure_at(2.0 * PI),
            },
        });
        meta.push(ChanMeta {
            theta_face: 2.0 * PI,
            sign: 1.0,
        });
    }

    // 2. Axial channels (zero-flux symmetry at z = 0; ambient end leakage at z = L/2).
    for iz in 0..REYNOLDS_N_Z_HALF {
        let to_cell = if iz + 1 < REYNOLDS_N_Z_HALF {
            Some(iz + 1)
        } else {
            None
        };
        let len_z = if to_cell.is_some() { dz } else { 0.5 * dz };
        for it in 0..REYNOLDS_N_THETA {
            channels.push(FilmChannel {
                from: cell_idx(it, iz),
                to: to_cell.map(|nz| cell_idx(it, nz)),
                width_m: r_m * dtheta[it],
                length_m: len_z,
                gap: GapPort {
                    reference_m: c_m,
                    closure: closure_at(theta_c[it]),
                },
            });
            meta.push(ChanMeta {
                theta_face: theta_c[it],
                sign: 0.0,
            });
        }
    }

    let rfilm = ResistiveFilm::new(
        cells,
        channels,
        2,
        mu,
        FilmLimits {
            minimum_cell_gap_m: 1.0e-7,
            maximum_gap_m: 1.0e-2,
            maximum_pressure_pa: 1.0e13,
        },
    )
    .expect("valid finite-Reynolds bearing ResistiveFilm");
    let cfilm = CavitatingFilm::new(
        rfilm,
        CavitationLiquid {
            density_kg_m3: 1.0,
            cavitation_pressure_pa: p_amb,
            ambient_pressure_pa: p_amb,
            ambient_liquid_fraction: 1.0,
        },
        CavitationSolveConfig {
            maximum_iterations: 256,
            absolute_mass_tolerance_kg: 1.0e-18,
            relative_mass_tolerance: 1.0e-12,
        },
    )
    .expect("valid CavitatingFilm");

    let fill_entrainment = |q: [f64; 2], buf: &mut [f64]| {
        for (slot, m) in buf.iter_mut().zip(&meta) {
            if m.sign == 0.0 {
                *slot = 0.0;
            } else {
                let h = c_m + q[0] * m.theta_face.cos() + q[1] * m.theta_face.sin();
                *slot = m.sign * 0.5 * u_surf * dz * h;
            }
        }
    };

    let mut ent = vec![0.0_f64; meta.len()];
    let solve_steady = |seed: Option<&CavitatingFilmState>, q: [f64; 2], ent: &mut [f64]| {
        let mut st = match seed {
            Some(prev) => prev.clone(),
            None => cfilm.initial_state(&q).expect("init cavitating film"),
        };
        fill_entrainment(q, ent);
        // Large backward-Euler dt drives storage term (V*θ - V_old*θ_old)/dt → 0 for exact steady JFO.
        let mut last_f = [0.0_f64; 2];
        for &dt in &[1.0e3_f64, 1.0e6, 1.0e6] {
            let step = cfilm
                .advance(&st, &q, ent, dt, || false)
                .expect("steady Reynolds active-set step");
            let dp = step
                .state
                .pressure_pa()
                .iter()
                .zip(st.pressure_pa())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            last_f = [2.0 * step.generalized_force[0], 2.0 * step.generalized_force[1]];
            st = step.state;
            if dp <= 1.0e-9 * (step.report.maximum_pressure_pa - p_amb).max(1.0) {
                break;
            }
        }
        (st, last_f)
    };

    let petroff_geom = JournalGeometry {
        inner_radius_m: r_m,
        outer_radius_m: r_m + c_m,
        length_m: l_m,
    };
    let petroff_torque = petroff_geom.resistance_factor_m3().unwrap_or(1.0) * mu * omega;

    let mut entries = Vec::with_capacity(REYNOLDS_EPS_GRID.len());
    let mut prev_state: Option<CavitatingFilmState> = None;

    for &eps in &REYNOLDS_EPS_GRID {
        let e = eps * c_m;
        let q0 = [e, 0.0];
        let (st0, w_vec) = solve_steady(prev_state.as_ref(), q0, &mut ent);
        let w_mag = w_vec[0].hypot(w_vec[1]).max(1.0e-12);
        let p_proj = w_mag / (l_m * d_m);
        let s_num = (mu * (omega / (2.0 * PI)) / p_proj) * (r_m / c_m) * (r_m / c_m);
        let phi = (-w_vec[1]).atan2(w_vec[0]);

        // Viscous shear torque: Couette drag weighted by liquid fraction θ_liq in cavitated zone
        // plus exact integrated Poiseuille wall shear 0.5 * e * W * sin(φ).
        let mut couette_half = 0.0_f64;
        let liq = st0.liquid_fraction();
        for iz in 0..REYNOLDS_N_Z_HALF {
            for it in 0..REYNOLDS_N_THETA {
                let h = c_m + e * theta_c[it].cos();
                let area = r_m * dtheta[it] * dz;
                couette_half += r_m * (mu * u_surf / h) * liq[cell_idx(it, iz)] * area;
            }
        }
        let torque_total = 2.0 * couette_half + 0.5 * e * w_mag * phi.sin();
        let friction_ratio = torque_total / petroff_torque;

        // Linearized stiffness K_body = ∂W / ∂q by central difference of steady Elrod--Adams force.
        let dq = (1.0e-4 * (1.0 - eps).max(0.02)) * c_m;
        let (_, f_xp) = solve_steady(Some(&st0), [e + dq, 0.0], &mut ent);
        let (_, f_xm) = solve_steady(Some(&st0), [e - dq, 0.0], &mut ent);
        let (_, f_yp) = solve_steady(Some(&st0), [e, dq], &mut ent);
        let (_, f_ym) = solve_steady(Some(&st0), [e, -dq], &mut ent);
        let k_body = [
            [(f_xp[0] - f_xm[0]) / (2.0 * dq), (f_yp[0] - f_ym[0]) / (2.0 * dq)],
            [(f_xp[1] - f_xm[1]) / (2.0 * dq), (f_yp[1] - f_ym[1]) / (2.0 * dq)],
        ];

        // Linearized squeeze damping C_body = ∂W / ∂q̇ via tiny backward-Euler squeeze steps from st0.
        let v_eps = (1.0e-4 * (1.0 - eps).max(0.02)) * c_m * omega;
        let dt_sq = 1.0e-5_f64;
        let mut c_body = [[0.0_f64; 2]; 2];
        for col in 0..2 {
            let mut qp = q0;
            let mut qm = q0;
            qp[col] += v_eps * dt_sq;
            qm[col] -= v_eps * dt_sq;
            fill_entrainment(qp, &mut ent);
            let sp = cfilm
                .advance(&st0, &qp, &ent, dt_sq, || false)
                .expect("squeeze +v Reynolds step");
            fill_entrainment(qm, &mut ent);
            let sm = cfilm
                .advance(&st0, &qm, &ent, dt_sq, || false)
                .expect("squeeze -v Reynolds step");
            for row in 0..2 {
                let df_dv = (2.0 * (sp.generalized_force[row] - sm.generalized_force[row]))
                    / (2.0 * v_eps);
                c_body[row][col] = df_dv - k_body[row][col] * dt_sq;
            }
        }

        // Rotate K_body and C_body into the load-aligned right-handed frame (X horizontal, Y upward,
        // gravity/load along -Y, CCW spin +z): basis in q = -[u,v] is b_X = [sin φ, cos φ],
        // b_Y = [-cos φ, sin φ] (det = sin²φ + cos²φ = +1).
        let (sp, cp) = phi.sin_cos();
        let basis = [[sp, cp], [-cp, sp]];
        let rotate = |m: [[f64; 2]; 2], scale: f64| -> [[f64; 2]; 2] {
            let mut out = [[0.0_f64; 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    let mut sum = 0.0;
                    for a in 0..2 {
                        for b in 0..2 {
                            sum += basis[i][a] * m[a][b] * basis[j][b];
                        }
                    }
                    out[i][j] = sum * scale;
                }
            }
            out
        };
        let k_bar = rotate(k_body, c_m / w_mag);
        let c_bar = rotate(c_body, c_m * omega / w_mag);

        entries.push(ReynoldsTableEntry {
            eps,
            ln_sommerfeld: s_num.ln(),
            attitude_angle_rad: phi,
            friction_ratio,
            k_bar,
            c_bar,
        });
        prev_state = Some(st0);
    }

    ReynoldsBearingTable { l_over_d, entries }
}

impl ReynoldsBearingTable {
    /// Interpolate dimensionless operating point `(ε, φ, friction_ratio, K̄, C̄)` in `ln(S)`.
    #[must_use]
    pub fn lookup(&self, sommerfeld: f64) -> ReynoldsTableEntry {
        let ln_s = sommerfeld.max(1.0e-12).ln();
        let e = &self.entries;
        if ln_s >= e[0].ln_sommerfeld {
            return e[0];
        }
        let last = e.len() - 1;
        if ln_s <= e[last].ln_sommerfeld {
            return e[last];
        }
        // `ln_sommerfeld` decreases strictly as `eps` increases.
        let mut lo = 0usize;
        let mut hi = last;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if e[mid].ln_sommerfeld >= ln_s {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let a = &e[lo];
        let b = &e[hi];
        let span = (b.ln_sommerfeld - a.ln_sommerfeld).abs().max(1.0e-15);
        let t = ((a.ln_sommerfeld - ln_s) / span).clamp(0.0, 1.0);
        let lerp = |u: f64, v: f64| u + t * (v - u);
        ReynoldsTableEntry {
            eps: lerp(a.eps, b.eps),
            ln_sommerfeld: ln_s,
            attitude_angle_rad: lerp(a.attitude_angle_rad, b.attitude_angle_rad),
            friction_ratio: lerp(a.friction_ratio, b.friction_ratio),
            k_bar: [
                [lerp(a.k_bar[0][0], b.k_bar[0][0]), lerp(a.k_bar[0][1], b.k_bar[0][1])],
                [lerp(a.k_bar[1][0], b.k_bar[1][0]), lerp(a.k_bar[1][1], b.k_bar[1][1])],
            ],
            c_bar: [
                [lerp(a.c_bar[0][0], b.c_bar[0][0]), lerp(a.c_bar[0][1], b.c_bar[0][1])],
                [lerp(a.c_bar[1][0], b.c_bar[1][0]), lerp(a.c_bar[1][1], b.c_bar[1][1])],
            ],
        }
    }
}

fn lookup_cached_reynolds(l_over_d: f64, sommerfeld: f64) -> ReynoldsTableEntry {
    static CACHE: OnceLock<Mutex<Vec<(u64, ReynoldsBearingTable)>>> = OnceLock::new();
    // Quantize L/D to 1e-4 so front (0.9375) and rear (0.9848) bearings hit once and reuse forever.
    let key = (l_over_d.clamp(0.15, 4.0) * 1.0e4).round() as u64;
    let lock = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = lock.lock().expect("reynolds bearing cache lock");
    if let Some((_, table)) = guard.iter().find(|(k, _)| *k == key) {
        return table.lookup(sommerfeld);
    }
    let table = build_finite_reynolds_table(key as f64 * 1.0e-4);
    let entry = table.lookup(sommerfeld);
    guard.push((key, table));
    entry
}

/// Evaluate finite-length Reynolds hydrodynamic equilibrium + linearized 8-coefficient
/// `(K_ij, C_ij)` matrices + cavitating Couette/Poiseuille shear loss interpolated from a
/// cached Sommerfeld table solved via `fs_tribo::resistive_film::cavitation::CavitatingFilm`
/// at the bearing's exact `L/D` aspect ratio.
///
/// Preserves the genuine nonsymmetric cross-coupled stiffness `(K_xy != K_yx)` that physically
/// causes **sub-synchronous ~0.46× oil whirl / oil whip** when bearing Sommerfeld number rises
/// (low load, high speed, tighter clearance, high viscosity, or lost pad preload / oil pressure).
#[must_use]
pub fn evaluate_journal_bearing(
    radius_m: f64,
    length_m: f64,
    clearance_m: f64,
    static_load_n: f64,
    omega_rad_s: f64,
    oil_temp_k: f64,
    oil_pressure_frac: f64,
    oil_whip_destabilize: f64,
) -> BearingDynamicState {
    let lib = library();
    let mu = lib.lube_oil.dynamic_viscosity(oil_temp_k);
    let geom = JournalGeometry {
        inner_radius_m: radius_m,
        outer_radius_m: radius_m + clearance_m,
        length_m,
    };
    let factor_m3 = geom.resistance_factor_m3().unwrap_or(1.0);

    let speed = omega_rad_s.abs();
    let rev_per_s = speed / (2.0 * PI);
    let d_m = 2.0 * radius_m;
    let p_proj = (static_load_n / (length_m * d_m)).max(1.0e4);
    let r_over_c = radius_m / clearance_m;
    // Classic Sommerfeld number S = (μ N / P) (R / c)²; oil starvation scales effective film supply.
    let sommerfeld = ((mu * rev_per_s / p_proj) * r_over_c * r_over_c).max(1.0e-5);
    let s_eff = sommerfeld * oil_pressure_frac.clamp(0.15, 1.5);
    let l_over_d = length_m / d_m;

    let entry = lookup_cached_reynolds(l_over_d, s_eff);
    let eps = entry.eps;
    let min_film = clearance_m * (1.0 - eps);
    let att_angle = entry.attitude_angle_rad;

    // Healthy uses 5-pad tilting-pad / elliptical bearings that suppress plain-sleeve
    // cross-coupled stiffness to ~12%; pad lockup, wear, or low preload (`oil_whip_destabilize > 0`)
    // restores plain-sleeve fluid-circulation cross-coupling and lowers film damping, crossing
    // the Hopf oil-whip bifurcation (`max Re(lambda) > 0` at ~0.46x whirl frequency).
    let w_over_c = static_load_n / clearance_m;
    let destab = oil_whip_destabilize.clamp(0.0, 2.5);
    let cross_scale = 0.12 + 0.85 * destab;
    let damp_scale = oil_pressure_frac.clamp(0.25, 1.2) / (1.0 + 0.65 * destab);
    let w_eff = speed.max(25.0);

    let k_n_per_m = [
        [
            (entry.k_bar[0][0] * w_over_c).clamp(2.0e7, 2.5e9),
            (entry.k_bar[0][1] * w_over_c * cross_scale).clamp(-3.5e9, 3.5e9),
        ],
        [
            (entry.k_bar[1][0] * w_over_c * cross_scale).clamp(-3.5e9, 3.5e9),
            (entry.k_bar[1][1] * w_over_c).clamp(2.0e7, 2.5e9),
        ],
    ];
    // Symmetrize off-diagonal damping C_xy = C_yx (exact Reynolds squeeze reciprocity).
    let c_xy_bar = 0.5 * (entry.c_bar[0][1] + entry.c_bar[1][0]);
    let c_ns_per_m = [
        [
            (entry.c_bar[0][0] * w_over_c / w_eff * damp_scale).clamp(2.0e4, 2.0e7),
            (c_xy_bar * w_over_c / w_eff * damp_scale).clamp(-5.0e6, 5.0e6),
        ],
        [
            (c_xy_bar * w_over_c / w_eff * damp_scale).clamp(-5.0e6, 5.0e6),
            (entry.c_bar[1][1] * w_over_c / w_eff * damp_scale).clamp(2.0e4, 2.0e7),
        ],
    ];

    // Cavitating finite-Reynolds Couette + Poiseuille shear loss anchored to `JournalGeometry`.
    // Add C^1-smooth thin-film mixed/boundary Stribeck drag boost if oil film drops below 12 µm
    // (starved bearing / Babbitt wipe onset — smoothly zero value & zero slope at 12 µm).
    let boundary_drag = if min_film < 12.0e-6 {
        let ratio = ((12.0e-6 - min_film) / 12.0e-6).clamp(0.0, 1.0);
        let mu_b = 0.14 * ratio * ratio;
        mu_b * static_load_n * radius_m
    } else {
        0.0
    };
    let viscous_torque = factor_m3 * mu * speed * entry.friction_ratio;
    let drag_torque_nm = viscous_torque + boundary_drag;
    let shear_loss_w = drag_torque_nm * speed;

    BearingDynamicState {
        geometry: geom,
        oil_temp_k,
        viscosity_pa_s: mu,
        static_load_n,
        sommerfeld,
        eccentricity: eps,
        attitude_angle_rad: att_angle,
        min_film_thickness_m: min_film,
        k_n_per_m,
        c_ns_per_m,
        shear_loss_w,
        drag_torque_nm,
    }
}

/// Number of axial stations in the full Timoshenko shaft FE mesh (12 elements, 26 planar DOFs,
/// 52 coupled 3D lateral DOFs).
const BEAM_NODES: usize = 13;
const PLANAR_DOFS: usize = 2 * BEAM_NODES;
const INTERIOR_DOFS: usize = PLANAR_DOFS - 2;
/// Number of kept fixed-interface flexible bending modes per plane in the Craig-Bampton basis.
const CB_MODES: usize = 2;
/// Planar Craig-Bampton coordinates: `[u_front_brg, u_rear_brg, eta_1, eta_2]`.
const CB_PLANAR: usize = 2 + CB_MODES;
/// Coupled 3D gyroscopic DOFs: `[x_f, y_f, x_r, y_r, eta_x1, eta_y1, eta_x2, eta_y2]`.
pub const ROTOR_DOFS: usize = 2 * CB_PLANAR;

const NODE_FRONT_BRG: usize = 2;
const NODE_SEAL: usize = 3;
const NODE_ALFORD: usize = 6;
const NODE_UNBAL: usize = 8;
const NODE_REAR_BRG: usize = 11;

const BEAM_STATIONS_M: [f64; BEAM_NODES] = [
    0.00,
    0.31,
    FRONT_BEARING_Z_M, // 0.50 m
    0.92,              // HP balance-piston labyrinth seal
    1.29,              // Curtis control wheel
    1.71,              // HP reaction drum center
    2.14,              // Extraction 1 recess / HP-IP Alford center
    2.51,              // IP1 reaction drum center
    2.85,              // IP/LP unbalance plane
    3.30,              // IP2/LP flared drum
    3.77,              // Giant LP last-stage integral disc
    REAR_BEARING_Z_M,  // 4.44 m
    4.78,              // Rear stub end
];

/// Warm-running reference temperature for shaft elastic modulus `E(T)` [K] (~307 °C mean).
const ROTOR_BEAM_REF_TEMP_K: f64 = 580.0;
/// Internal CrMoV forged-steel modal hysteresis damping ratio `ζ` on pinned-pinned bending modes.
const SHAFT_MODAL_DAMPING_RATIO: f64 = 0.004;

/// Exact outer meridian radius `r(z)` [m] sampled directly from the `AxisymmetricChart` line and
/// circular-arc segments at axial coordinate `z`.
fn rotor_outer_radius_from_chart(chart: &AxisymmetricChart, z: f64) -> f64 {
    let mut r_max = 0.0_f64;
    for seg in chart.segments() {
        match *seg {
            MeridianSegment::Line { start, end } => {
                let z0 = start.axial;
                let z1 = end.axial;
                let dz = z1 - z0;
                if dz.abs() < 1.0e-12 {
                    if (z - z0).abs() < 1.0e-12 {
                        r_max = r_max.max(start.radius.max(end.radius));
                    }
                } else if (z >= z0.min(z1) - 1.0e-12) && (z <= z0.max(z1) + 1.0e-12) {
                    let t = ((z - z0) / dz).clamp(0.0, 1.0);
                    r_max = r_max.max(start.radius + t * (end.radius - start.radius));
                }
            }
            MeridianSegment::Arc {
                start,
                end,
                center,
                clockwise,
            } => {
                let rad = (start.radius - center.radius).hypot(start.axial - center.axial);
                let dz = z - center.axial;
                if rad > 1.0e-12 && dz.abs() <= rad + 1.0e-12 {
                    let dr = (rad * rad - dz * dz).max(0.0).sqrt();
                    let a0 = (start.axial - center.axial).atan2(start.radius - center.radius);
                    let a1 = (end.axial - center.axial).atan2(end.radius - center.radius);
                    let tau = 2.0 * PI;
                    let sweep = if clockwise {
                        (a0 - a1).rem_euclid(tau)
                    } else {
                        (a1 - a0).rem_euclid(tau)
                    };
                    for &cand_r in &[center.radius + dr, center.radius - dr] {
                        if cand_r < 0.0 {
                            continue;
                        }
                        let ac = dz.atan2(cand_r - center.radius);
                        let off = if clockwise {
                            (a0 - ac).rem_euclid(tau)
                        } else {
                            (ac - a0).rem_euclid(tau)
                        };
                        if off <= sweep + 1.0e-9 || (tau - off) <= 1.0e-9 {
                            r_max = r_max.max(cand_r);
                        }
                    }
                }
            }
        }
    }
    r_max.max(0.05)
}

/// Full 26-DOF planar axisymmetric Timoshenko beam matrices (`M_p, K_p, G_p`) assembled directly
/// from `AxisymmetricChart` radii and rotor `BladeRowSpec` lumped disks.
struct PlanarTimoshenkoBeam {
    mass: Vec<f64>,
    stiffness: Vec<f64>,
    gyro: Vec<f64>,
    total_mass_kg: f64,
    total_jp_kg_m2: f64,
    total_jd_com_kg_m2: f64,
    com_z_m: f64,
}

fn assemble_planar_timoshenko_beam(
    chart: &AxisymmetricChart,
    blade_rows: &[BladeRowSpec],
) -> PlanarTimoshenkoBeam {
    let lib = library();
    let e_mod = lib.rotor_steel.young_modulus_at(ROTOR_BEAM_REF_TEMP_K);
    let nu = lib.rotor_steel.poisson_ratio;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let rho = lib.rotor_steel.rho_kg_m3;
    // Cowper (1966) exact Timoshenko shear coefficient for a solid circular cross-section.
    let kappa_shear = 6.0 * (1.0 + nu) / (7.0 + 6.0 * nu);

    // Collect every axial vertex from the chart so stepped shoulders are integrated piecewise exactly.
    let mut knots: Vec<f64> = Vec::with_capacity(96);
    for seg in chart.segments() {
        match *seg {
            MeridianSegment::Line { start, end } => {
                knots.push(start.axial);
                knots.push(end.axial);
            }
            MeridianSegment::Arc { start, end, .. } => {
                knots.push(start.axial);
                knots.push(end.axial);
            }
        }
    }
    knots.sort_by(|a, b| a.total_cmp(b));
    knots.dedup_by(|a, b| (*a - *b).abs() < 1.0e-9);

    // 4-point Gauss-Legendre nodes/weights on [0, 1].
    const GL_X: [f64; 4] = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_2,
    ];
    const GL_W: [f64; 4] = [
        0.173_927_422_568_726_92,
        0.326_072_577_431_273_1,
        0.326_072_577_431_273_1,
        0.173_927_422_568_726_92,
    ];

    let mut mass = vec![0.0_f64; PLANAR_DOFS * PLANAR_DOFS];
    let mut stiffness = vec![0.0_f64; PLANAR_DOFS * PLANAR_DOFS];
    let mut gyro = vec![0.0_f64; PLANAR_DOFS * PLANAR_DOFS];

    let mut sum_m = 0.0_f64;
    let mut sum_mz = 0.0_f64;
    let mut sum_jp = 0.0_f64;

    for el in 0..(BEAM_NODES - 1) {
        let za = BEAM_STATIONS_M[el];
        let zb = BEAM_STATIONS_M[el + 1];
        let len = zb - za;

        let mut subs = Vec::with_capacity(16);
        subs.push(za);
        for &zk in &knots {
            if zk > za + 1.0e-9 && zk < zb - 1.0e-9 {
                subs.push(zk);
            }
        }
        subs.push(zb);

        let mut int_a = 0.0_f64;
        let mut int_az = 0.0_f64;
        let mut int_i = 0.0_f64;
        let mut int_inv_ei = 0.0_f64;
        let mut int_inv_ga = 0.0_f64;
        for w in subs.windows(2) {
            let s0 = w[0];
            let ds = w[1] - s0;
            for (&gx, &gw) in GL_X.iter().zip(&GL_W) {
                let z = s0 + gx * ds;
                let r = rotor_outer_radius_from_chart(chart, z);
                let r2 = r * r;
                let area = PI * r2;
                let i_d = 0.25 * PI * r2 * r2;
                let wt = gw * ds;
                int_a += area * wt;
                int_az += area * z * wt;
                int_i += i_d * wt;
                // Castigliano complementary energy compliance (harmonic mean preserves flexible necks).
                int_inv_ei += wt / (e_mod * i_d);
                int_inv_ga += wt / (kappa_shear * g_mod * area);
            }
        }

        let m_el = rho * int_a;
        let rho_a = m_el / len;
        let rho_i = rho * int_i / len;
        let ei_eff = len / int_inv_ei;
        let ga_eff = len / int_inv_ga;
        sum_m += m_el;
        sum_mz += rho * int_az;
        sum_jp += 2.0 * rho * int_i;

        // Nelson (1980) exact 2-node Timoshenko beam element matrices (4 planar DOFs [u1, α1, u2, α2]).
        let phi = 12.0 * ei_eff / (ga_eff * len * len);
        let op = 1.0 + phi;
        let op2 = op * op;
        let phi2 = phi * phi;
        let l2 = len * len;
        let l3 = l2 * len;

        let ks = ei_eff / (op * l3);
        let ke = [
            [12.0 * ks, 6.0 * len * ks, -12.0 * ks, 6.0 * len * ks],
            [6.0 * len * ks, (4.0 + phi) * l2 * ks, -6.0 * len * ks, (2.0 - phi) * l2 * ks],
            [-12.0 * ks, -6.0 * len * ks, 12.0 * ks, -6.0 * len * ks],
            [6.0 * len * ks, (2.0 - phi) * l2 * ks, -6.0 * len * ks, (4.0 + phi) * l2 * ks],
        ];

        let ms = rho_a * len / (210.0 * op2);
        let m11 = (70.0 * phi2 + 147.0 * phi + 78.0) * ms;
        let m12 = (35.0 * phi2 + 77.0 * phi + 44.0) * (0.25 * len) * ms;
        let m13 = (35.0 * phi2 + 63.0 * phi + 27.0) * ms;
        let m14 = -(35.0 * phi2 + 63.0 * phi + 26.0) * (0.25 * len) * ms;
        let m22 = (7.0 * phi2 + 14.0 * phi + 8.0) * (0.25 * l2) * ms;
        let m24 = -(7.0 * phi2 + 14.0 * phi + 6.0) * (0.25 * l2) * ms;
        let mt = [
            [m11, m12, m13, m14],
            [m12, m22, -m14, m24],
            [m13, -m14, m11, -m12],
            [m14, m24, -m12, m22],
        ];

        let rs = rho_i / (30.0 * len * op2);
        let r11 = 36.0 * rs;
        let r12 = (3.0 - 15.0 * phi) * len * rs;
        let r22 = (10.0 * phi2 + 5.0 * phi + 4.0) * l2 * rs;
        let r24 = (5.0 * phi2 - 5.0 * phi - 1.0) * l2 * rs;
        let mr = [
            [r11, r12, -r11, r12],
            [r12, r22, -r12, r24],
            [-r11, -r12, r11, -r12],
            [r12, r24, -r12, r22],
        ];

        let dofs = [2 * el, 2 * el + 1, 2 * (el + 1), 2 * (el + 1) + 1];
        for a in 0..4 {
            for b in 0..4 {
                let idx = dofs[a] * PLANAR_DOFS + dofs[b];
                stiffness[idx] += ke[a][b];
                mass[idx] += mt[a][b] + mr[a][b];
                // Solid circular cross-section has J_p = 2 * I_d identically.
                gyro[idx] += 2.0 * mr[a][b];
            }
        }
    }

    // Lump the 17 rotor NURBS blade rows + shrouds onto their enclosing shaft nodes (lever rule).
    for row in blade_rows {
        let (rm, rjp, rjd) = rotor_blade_row_inertia(row);
        if rm <= 0.0 {
            continue;
        }
        let z = row.z_center_m;
        let mut el = 0usize;
        while el + 2 < BEAM_NODES && BEAM_STATIONS_M[el + 1] < z {
            el += 1;
        }
        let za = BEAM_STATIONS_M[el];
        let zb = BEAM_STATIONS_M[el + 1];
        let xi = ((z - za) / (zb - za)).clamp(0.0, 1.0);
        let w0 = 1.0 - xi;
        let w1 = xi;
        mass[(2 * el) * PLANAR_DOFS + (2 * el)] += w0 * rm;
        mass[(2 * (el + 1)) * PLANAR_DOFS + (2 * (el + 1))] += w1 * rm;
        mass[(2 * el + 1) * PLANAR_DOFS + (2 * el + 1)] += w0 * rjd;
        mass[(2 * (el + 1) + 1) * PLANAR_DOFS + (2 * (el + 1) + 1)] += w1 * rjd;
        gyro[(2 * el + 1) * PLANAR_DOFS + (2 * el + 1)] += w0 * rjp;
        gyro[(2 * (el + 1) + 1) * PLANAR_DOFS + (2 * (el + 1) + 1)] += w1 * rjp;
        sum_m += rm;
        sum_mz += rm * z;
        sum_jp += rjp;
    }

    // Exact rigid-body transverse inertia about the combined COM: v_rot^T M v_rot.
    let com_z_m = sum_mz / sum_m.max(1.0);
    let mut v_rot = [0.0_f64; PLANAR_DOFS];
    for i in 0..BEAM_NODES {
        v_rot[2 * i] = BEAM_STATIONS_M[i] - com_z_m;
        v_rot[2 * i + 1] = 1.0;
    }
    let mut jd_com = 0.0_f64;
    for r in 0..PLANAR_DOFS {
        let mut row_s = 0.0;
        for c in 0..PLANAR_DOFS {
            row_s += mass[r * PLANAR_DOFS + c] * v_rot[c];
        }
        jd_com += v_rot[r] * row_s;
    }

    PlanarTimoshenkoBeam {
        mass,
        stiffness,
        gyro,
        total_mass_kg: sum_m,
        total_jp_kg_m2: sum_jp,
        total_jd_com_kg_m2: jd_com,
        com_z_m,
    }
}

/// Exact Craig-Bampton reduced flexible beam rotor built once from `AxisymmetricChart` +
/// all 17 rotor `BladeRowSpec` rows. Retains the physical front & rear bearing journal
/// translations `[u_f, u_r]` plus the first 2 fixed-bearing flexible Timoshenko bending modes
/// per plane (`4` planar DOFs → `8` coupled 3D gyroscopic DOFs).
#[derive(Debug, Clone)]
pub struct FlexibleRotorBeam {
    /// Reduced `4 × 4` planar symmetric mass matrix `M_4 = T^T M_p T`.
    pub m_4: [[f64; CB_PLANAR]; CB_PLANAR],
    /// Reduced `4 × 4` planar symmetric stiffness matrix `K_4 = T^T K_p T` (zero `k_shaft_eff` tuning!).
    pub k_4: [[f64; CB_PLANAR]; CB_PLANAR],
    /// Reduced `4 × 4` planar symmetric gyroscopic matrix `G_4 = T^T G_p T`.
    pub g_4: [[f64; CB_PLANAR]; CB_PLANAR],
    /// Fixed-bearing (pinned-pinned) shaft natural frequencies `[ω_1, ω_2]` [rad/s].
    pub pinned_omega_rad_s: [f64; CB_MODES],
    /// Displacement projection rows `u(z_s) = phi · q_planar` for seal, Alford, unbalance, mid-span.
    pub phi_seal: [f64; CB_PLANAR],
    pub phi_alford: [f64; CB_PLANAR],
    pub phi_unbal: [f64; CB_PLANAR],
    pub phi_midspan: [f64; CB_PLANAR],
    /// Total integrated shaft + blade mass properties for diagnostics/tests.
    pub total_mass_kg: f64,
    pub total_jp_kg_m2: f64,
    pub total_jd_com_kg_m2: f64,
    pub com_z_m: f64,
}

impl FlexibleRotorBeam {
    /// Construct and Craig-Bampton-reduce the Timoshenko beam directly from `chart` and `blade_rows`.
    #[must_use]
    pub fn from_chart(chart: &AxisymmetricChart, blade_rows: &[BladeRowSpec]) -> Self {
        let full = assemble_planar_timoshenko_beam(chart, blade_rows);
        let b_dofs = [2 * NODE_FRONT_BRG, 2 * NODE_REAR_BRG];
        let mut i_dofs = [0usize; INTERIOR_DOFS];
        let mut k = 0;
        for d in 0..PLANAR_DOFS {
            if d != b_dofs[0] && d != b_dofs[1] {
                i_dofs[k] = d;
                k += 1;
            }
        }

        let mut k_ii = [[0.0_f64; INTERIOR_DOFS]; INTERIOR_DOFS];
        let mut m_ii = [[0.0_f64; INTERIOR_DOFS]; INTERIOR_DOFS];
        let mut k_ib = [[0.0_f64; 2]; INTERIOR_DOFS];
        for r in 0..INTERIOR_DOFS {
            for c in 0..INTERIOR_DOFS {
                k_ii[r][c] = full.stiffness[i_dofs[r] * PLANAR_DOFS + i_dofs[c]];
                m_ii[r][c] = full.mass[i_dofs[r] * PLANAR_DOFS + i_dofs[c]];
            }
            for b in 0..2 {
                k_ib[r][b] = full.stiffness[i_dofs[r] * PLANAR_DOFS + b_dofs[b]];
            }
        }

        // 1. Exact static constraint modes Ψ_c = -K_ii^{-1} K_ib (24 × 2).
        let psi_0 = solve_dense_n::<INTERIOR_DOFS>(k_ii, core::array::from_fn(|r| -k_ib[r][0]));
        let psi_1 = solve_dense_n::<INTERIOR_DOFS>(k_ii, core::array::from_fn(|r| -k_ib[r][1]));

        // 2. Fixed-interface bending modes: K_ii φ = λ M_ii φ via Cholesky + Jacobi eigensolver.
        let l_chol = cholesky_lower::<INTERIOR_DOFS>(&m_ii);
        // Form standard symmetric matrix A = L^{-1} K_ii L^{-T}.
        let mut tmp = [[0.0_f64; INTERIOR_DOFS]; INTERIOR_DOFS];
        for col in 0..INTERIOR_DOFS {
            let col_vec = core::array::from_fn(|r| k_ii[r][col]);
            let y = forward_sub::<INTERIOR_DOFS>(&l_chol, &col_vec);
            for r in 0..INTERIOR_DOFS {
                tmp[r][col] = y[r];
            }
        }
        let mut std_a = [[0.0_f64; INTERIOR_DOFS]; INTERIOR_DOFS];
        for r in 0..INTERIOR_DOFS {
            let row_vec = core::array::from_fn(|c| tmp[r][c]);
            let y = forward_sub::<INTERIOR_DOFS>(&l_chol, &row_vec);
            for c in 0..INTERIOR_DOFS {
                std_a[r][c] = y[c];
            }
        }
        for r in 0..INTERIOR_DOFS {
            for c in (r + 1)..INTERIOR_DOFS {
                let sym = 0.5 * (std_a[r][c] + std_a[c][r]);
                std_a[r][c] = sym;
                std_a[c][r] = sym;
            }
        }
        let (eigvals, eigvecs_y) = jacobi_symmetric_eigen::<INTERIOR_DOFS>(std_a);
        let mut order: [usize; INTERIOR_DOFS] = core::array::from_fn(|i| i);
        order.sort_by(|&a, &b| eigvals[a].total_cmp(&eigvals[b]));

        let mut phi_modes = [[0.0_f64; INTERIOR_DOFS]; CB_MODES];
        let mut pinned_omega_rad_s = [0.0_f64; CB_MODES];
        for m_idx in 0..CB_MODES {
            let ev_i = order[m_idx];
            pinned_omega_rad_s[m_idx] = eigvals[ev_i].max(1.0).sqrt();
            let y_col = core::array::from_fn(|r| eigvecs_y[r][ev_i]);
            let mut phi = back_sub_transpose::<INTERIOR_DOFS>(&l_chol, &y_col);
            // Enforce exact M_ii-orthonormality φ^T M_ii φ = 1.
            let mut norm2 = 0.0;
            for r in 0..INTERIOR_DOFS {
                let mut s = 0.0;
                for c in 0..INTERIOR_DOFS {
                    s += m_ii[r][c] * phi[c];
                }
                norm2 += phi[r] * s;
            }
            let inv_n = 1.0 / norm2.max(1.0e-30).sqrt();
            for v in &mut phi {
                *v *= inv_n;
            }
            phi_modes[m_idx] = phi;
        }

        // 3. Assemble full 26 × 4 Craig-Bampton transformation matrix T_cb.
        let mut t_cb = [[0.0_f64; CB_PLANAR]; PLANAR_DOFS];
        t_cb[b_dofs[0]][0] = 1.0;
        t_cb[b_dofs[1]][1] = 1.0;
        for r in 0..INTERIOR_DOFS {
            let gd = i_dofs[r];
            t_cb[gd][0] = psi_0[r];
            t_cb[gd][1] = psi_1[r];
            for m_idx in 0..CB_MODES {
                t_cb[gd][2 + m_idx] = phi_modes[m_idx][r];
            }
        }

        let project = |mat: &[f64]| -> [[f64; CB_PLANAR]; CB_PLANAR] {
            let mut mt = [[0.0_f64; CB_PLANAR]; PLANAR_DOFS];
            for r in 0..PLANAR_DOFS {
                for j in 0..CB_PLANAR {
                    let mut s = 0.0;
                    for c in 0..PLANAR_DOFS {
                        s += mat[r * PLANAR_DOFS + c] * t_cb[c][j];
                    }
                    mt[r][j] = s;
                }
            }
            let mut out = [[0.0_f64; CB_PLANAR]; CB_PLANAR];
            for i in 0..CB_PLANAR {
                for j in 0..CB_PLANAR {
                    let mut s = 0.0;
                    for r in 0..PLANAR_DOFS {
                        s += t_cb[r][i] * mt[r][j];
                    }
                    out[i][j] = s;
                }
            }
            for i in 0..CB_PLANAR {
                for j in (i + 1)..CB_PLANAR {
                    let sym = 0.5 * (out[i][j] + out[j][i]);
                    out[i][j] = sym;
                    out[j][i] = sym;
                }
            }
            out
        };

        let m_4 = project(&full.mass);
        let mut k_4 = project(&full.stiffness);
        // Rigid-body bearing constraint block is identically singular (free-free shaft); scrub roundoff.
        for r in 0..2 {
            for c in 0..2 {
                if k_4[r][c].abs() < 1.0e-4 {
                    k_4[r][c] = 0.0;
                }
            }
        }
        let g_4 = project(&full.gyro);

        Self {
            m_4,
            k_4,
            g_4,
            pinned_omega_rad_s,
            phi_seal: t_cb[2 * NODE_SEAL],
            phi_alford: t_cb[2 * NODE_ALFORD],
            phi_unbal: t_cb[2 * NODE_UNBAL],
            phi_midspan: t_cb[2 * 7], // IP1 drum center (z = 2.51 m, near bearing mid-span 2.47 m)
            total_mass_kg: full.total_mass_kg,
            total_jp_kg_m2: full.total_jp_kg_m2,
            total_jd_com_kg_m2: full.total_jd_com_kg_m2,
            com_z_m: full.com_z_m,
        }
    }
}

/// Cached Craig-Bampton flexible Timoshenko rotor beam constructed once from `build_rotor_chart()`.
pub fn turbine_rotor_beam() -> &'static FlexibleRotorBeam {
    static BEAM: OnceLock<FlexibleRotorBeam> = OnceLock::new();
    BEAM.get_or_init(|| {
        let chart = build_rotor_chart();
        let rows = build_blade_rows();
        FlexibleRotorBeam::from_chart(&chart, &rows)
    })
}

/// Assemble the exact 8-DOF Craig-Bampton reduced flexible Timoshenko beam `RotorBearingModel`
/// `[x_f, y_f, x_r, y_r, η_x1, η_y1, η_x2, η_y2]` with live front & rear finite-Reynolds bearing
/// `(K_ij, C_ij)` attached directly at their physical journal nodes (`z = 0.50 m, 4.44 m`) plus
/// Alford aerodynamic cross-coupled steam whirl at the HP/IP drum center (`z = 2.14 m`).
///
/// No hand-set shaft stiffness constant is used: bending compliance `EI(z)`, shear compliance
/// `GA_s(z)`, rotary inertia `ρI_d(z)`, and gyroscopic coupling `ρJ_p(z)` come directly from
/// `AxisymmetricChart::segments()` and the 17 rotor `BladeRowSpec` rows.
#[must_use]
pub fn assemble_flexible_rotor_model(
    front: &BearingDynamicState,
    rear: &BearingDynamicState,
    alford_kxy_n_per_m: f64,
) -> RotorBearingModel {
    let beam = turbine_rotor_beam();
    let n = ROTOR_DOFS;
    let mut mass = [0.0_f64; ROTOR_DOFS * ROTOR_DOFS];
    let mut k_mat = [0.0_f64; ROTOR_DOFS * ROTOR_DOFS];
    let mut c_mat = [0.0_f64; ROTOR_DOFS * ROTOR_DOFS];
    let mut gyro = [0.0_f64; ROTOR_DOFS * ROTOR_DOFS];

    for a in 0..CB_PLANAR {
        for b in 0..CB_PLANAR {
            mass[(2 * a) * n + (2 * b)] = beam.m_4[a][b];
            mass[(2 * a + 1) * n + (2 * b + 1)] = beam.m_4[a][b];
            k_mat[(2 * a) * n + (2 * b)] = beam.k_4[a][b];
            k_mat[(2 * a + 1) * n + (2 * b + 1)] = beam.k_4[a][b];
            // Exact skew-symmetric gyroscopic stiffening of forward CCW whirl:
            //   G[x_a, y_b] = +G_4[a, b],  G[y_a, x_b] = -G_4[a, b].
            gyro[(2 * a) * n + (2 * b + 1)] = beam.g_4[a][b];
            gyro[(2 * a + 1) * n + (2 * b)] = -beam.g_4[a][b];
        }
    }

    // Attach front (DOFs 0, 1) and rear (DOFs 2, 3) finite-Reynolds bearings directly at journal nodes.
    let mut add_2x2 = |base: usize, kb: [[f64; 2]; 2], cb: [[f64; 2]; 2]| {
        for r in 0..2 {
            for c in 0..2 {
                k_mat[(base + r) * n + (base + c)] += kb[r][c];
                c_mat[(base + r) * n + (base + c)] += cb[r][c];
            }
        }
    };
    add_2x2(0, front.k_n_per_m, front.c_ns_per_m);
    add_2x2(2, rear.k_n_per_m, rear.c_ns_per_m);

    // Alford aerodynamic cross-coupled steam whirl at HP/IP drum center (z = 2.14 m).
    if alford_kxy_n_per_m.abs() > 1.0 {
        let p = &beam.phi_alford;
        for a in 0..CB_PLANAR {
            for b in 0..CB_PLANAR {
                let w = alford_kxy_n_per_m * p[a] * p[b];
                k_mat[(2 * a) * n + (2 * b + 1)] += w;
                k_mat[(2 * a + 1) * n + (2 * b)] -= w;
            }
        }
    }

    // Physical CrMoV steel internal modal hysteresis damping on pinned-pinned bending modes
    // (c_m = 2 ζ ω_m for mass-normalized modal coordinates) plus tiny bearing pedestal damping floor.
    for m_idx in 0..CB_MODES {
        let c_mod = 2.0 * SHAFT_MODAL_DAMPING_RATIO * beam.pinned_omega_rad_s[m_idx];
        let base = 2 * (2 + m_idx);
        c_mat[base * n + base] += c_mod;
        c_mat[(base + 1) * n + (base + 1)] += c_mod;
    }
    for d in 0..4 {
        c_mat[d * n + d] += 2.5e3;
    }

    RotorBearingModel::new(n, &mass, &c_mat, &k_mat, &gyro, || false)
        .expect("valid 8-DOF Craig-Bampton gyroscopic RotorBearingModel")
}

/// Live flexible-beam lateral rotor state integrated alongside the `fs_system::System` step.
#[derive(Debug, Clone)]
pub struct LateralRotorDynamics {
    props: RotorGeometryProps,
    /// Craig-Bampton generalized coordinates `[x_f, y_f, x_r, y_r, η_x1, η_y1, η_x2, η_y2]`.
    pub q: [f64; ROTOR_DOFS],
    /// Generalized velocities `q'`.
    pub dq: [f64; ROTOR_DOFS],
    /// Shaft vibration `S(p-p)` at the front journal over the last completed revolution [µm].
    pub front_vib_um_pp: f64,
    /// Shaft vibration `S(p-p)` at the rear journal over the last completed revolution [µm].
    pub rear_vib_um_pp: f64,
    pp_front: RevolutionPeakToPeak,
    pp_rear: RevolutionPeakToPeak,
    /// Time since the last orbit sample [s].
    orbit_sample_age_s: f64,
    /// Maximum labyrinth seal radial excursion [µm].
    pub seal_excursion_um: f64,
    /// Active radial rub normal force [N] (`> 0` when excursion exceeds `LABYRINTH_CLEARANCE_M`).
    pub rub_normal_force_n: f64,
    /// Active Stribeck tangential rub braking torque on shaft [N·m].
    pub rub_torque_nm: f64,
    /// Spectral abscissa `max Re(λ)` [1/s] from `RotorOperatingPoint::poles` (`> 0` => unstable oil/steam whirl!).
    pub spectral_abscissa_per_s: f64,
    /// Dominant whirl frequency [Hz] of the least-damped eigenvalue.
    pub dominant_whirl_hz: f64,
    /// First and second synchronous critical speeds [rpm] computed directly from the beam Campbell sweep.
    pub critical_speeds_rpm: [f64; 2],
    /// Ring buffer of recent `(x_um, y_um)` front-journal orbit samples ([`ORBIT_RING_LEN`] points,
    /// up to 48 per revolution, taken inside the 0.5 ms integration sub-steps).
    pub orbit_ring_um: Vec<[f32; 2]>,
    orbit_cursor: usize,
    /// Precomputed Campbell diagram samples `[rpm, f1_hz, f2_hz, f3_hz, f4_hz, max_re_per_s]` (24 speeds).
    pub campbell_table: Vec<f64>,
    /// Anytime-valid ISO 7919 compliance betting e-process (`fs-eproc`).
    pub iso_eproc: BettingEProcess,
    pub iso_log_e_value: f64,
    steps_since_eig: u32,
}

#[inline]
fn eval_station_xy(phi: &[f64; CB_PLANAR], q: &[f64; ROTOR_DOFS]) -> (f64, f64) {
    let mut x = 0.0;
    let mut y = 0.0;
    for a in 0..CB_PLANAR {
        x += phi[a] * q[2 * a];
        y += phi[a] * q[2 * a + 1];
    }
    (x, y)
}

impl LateralRotorDynamics {
    /// Construct initial quiet lateral state at the flexible rotor's static equilibrium.
    #[must_use]
    pub fn new(props: RotorGeometryProps) -> Self {
        let mut s = Self {
            props,
            q: [2.0e-6, 0.0, 2.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0],
            dq: [0.0; ROTOR_DOFS],
            front_vib_um_pp: 0.0,
            rear_vib_um_pp: 0.0,
            pp_front: RevolutionPeakToPeak::default(),
            pp_rear: RevolutionPeakToPeak::default(),
            orbit_sample_age_s: 0.0,
            seal_excursion_um: 2.0,
            rub_normal_force_n: 0.0,
            rub_torque_nm: 0.0,
            spectral_abscissa_per_s: 0.0,
            dominant_whirl_hz: 0.0,
            critical_speeds_rpm: [0.0, 0.0],
            orbit_ring_um: vec![[0.0, 0.0]; ORBIT_RING_LEN],
            orbit_cursor: 0,
            campbell_table: Vec::with_capacity(24 * 6),
            iso_eproc: BettingEProcess::new(0.15),
            iso_log_e_value: 0.0,
            steps_since_eig: 99,
        };
        // Populate initial Campbell diagram and critical speeds directly from the beam + Reynolds bearings.
        let (f_load, r_load) = s.static_bearing_loads_n();
        let fb = evaluate_journal_bearing(
            0.128,
            0.24,
            BEARING_CLEARANCE_M,
            f_load,
            314.16,
            333.15,
            1.0,
            0.0,
        );
        let rb = evaluate_journal_bearing(
            0.132,
            0.26,
            BEARING_CLEARANCE_M,
            r_load,
            314.16,
            335.15,
            1.0,
            0.0,
        );
        s.refresh_eigenvalues_and_campbell(&fb, &rb, 314.16, 0.0, true);
        s
    }

    /// Instantaneous lateral displacement `(x, y)` [m] at mid-span (IP1 drum center, `z = 2.51 m`).
    #[must_use]
    pub fn midspan_xy_m(&self) -> (f64, f64) {
        eval_station_xy(&turbine_rotor_beam().phi_midspan, &self.q)
    }

    /// Exact static vertical gravity reaction loads on front and rear bearings from COM position [N].
    #[must_use]
    pub fn static_bearing_loads_n(&self) -> (f64, f64) {
        let weight = self.props.total_mass_kg * G0_M_S2;
        let span = (self.props.rear_bearing_rel_z_m - self.props.front_bearing_rel_z_m).max(0.5);
        let f_front = weight * (self.props.rear_bearing_rel_z_m / span).clamp(0.15, 0.85);
        let f_rear = (weight - f_front).max(0.15 * weight);
        (f_front, f_rear)
    }

    /// Recompute exact 8-DOF flexible-beam quadratic eigenvalues and optional 24-point Campbell
    /// sweep via `fs_mbd::rotordynamics::RotorBearingModel` (interpolating synchronous 1× crossings
    /// rather than falling back to hand-typed critical speeds).
    pub fn refresh_eigenvalues_and_campbell(
        &mut self,
        front: &BearingDynamicState,
        rear: &BearingDynamicState,
        omega_rad_s: f64,
        alford_kxy_n_per_m: f64,
        rebuild_campbell: bool,
    ) {
        let model = assemble_flexible_rotor_model(front, rear, alford_kxy_n_per_m);
        if let Ok(op) = model.at_speed(omega_rad_s, || false) {
            if let Ok(report) = op.poles(|| false) {
                let (max_re, dom_hz) = extract_dominant_pole(&report);
                self.spectral_abscissa_per_s = max_re;
                self.dominant_whirl_hz = dom_hz;
            }
        }
        if rebuild_campbell {
            let n_pts = 24;
            let mut speeds = Vec::with_capacity(n_pts);
            for i in 0..n_pts {
                let rpm = 250.0 + (i as f64 / (n_pts - 1) as f64) * 4_250.0;
                speeds.push(rpm * PI / 30.0);
            }
            if let Ok(reports) = model.campbell_samples(&speeds, || false) {
                self.campbell_table.clear();
                let mut rows: Vec<(f64, [f64; 4])> = Vec::with_capacity(reports.len());
                for rep in &reports {
                    let rpm = rep.spin_rad_s * 30.0 / PI;
                    let mut pos_freqs: Vec<f64> = rep
                        .poles_per_s
                        .iter()
                        .filter(|p| p.im > 1.0)
                        .map(|p| p.im / (2.0 * PI))
                        .collect();
                    pos_freqs.sort_by(|a, b| a.total_cmp(b));
                    while pos_freqs.len() < 4 {
                        pos_freqs.push(*pos_freqs.last().unwrap_or(&0.0));
                    }
                    let max_re = rep
                        .poles_per_s
                        .iter()
                        .map(|p| p.re)
                        .fold(f64::NEG_INFINITY, f64::max);
                    self.campbell_table.extend_from_slice(&[
                        rpm,
                        pos_freqs[0],
                        pos_freqs[1],
                        pos_freqs[2],
                        pos_freqs[3],
                        max_re,
                    ]);
                    rows.push((rpm, [pos_freqs[0], pos_freqs[1], pos_freqs[2], pos_freqs[3]]));
                }
                let find_crossing = |branch: usize| -> f64 {
                    for w in rows.windows(2) {
                        let (r0, f0) = (w[0].0, w[0].1[branch]);
                        let (r1, f1) = (w[1].0, w[1].1[branch]);
                        let d0 = f0 - r0 / 60.0;
                        let d1 = f1 - r1 / 60.0;
                        if f0 > 5.0 && d0 >= 0.0 && d1 <= 0.0 && (d0 - d1).abs() > 1.0e-12 {
                            let frac = d0 / (d0 - d1);
                            return r0 + frac * (r1 - r0);
                        }
                    }
                    // Branch sits above the 4,500 rpm sweep ceiling: extrapolate from the top point's frequency.
                    rows.last().map_or(0.0, |(_, f)| f[branch] * 60.0)
                };
                // Branch 0/1 is the first mode split (backward/forward); branch 2/3 is the second mode split.
                let crit1 = find_crossing(1);
                let crit2 = find_crossing(3);
                self.critical_speeds_rpm = [crit1, crit2];
            }
        }
    }

    /// Advance the 8-DOF gyroscopic flexible-beam lateral whirl state over `dt_s` with
    /// sub-stepping (`dt_sub <= 0.5 ms`), synchronous mass unbalance at `z = 2.85 m`,
    /// nonlinear bearing-clearance hardening at both journals (`z = 0.50 m, 4.44 m`), and
    /// Stribeck labyrinth rub contact at the balance-piston station (`z = 0.92 m`).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt_s: f64,
        theta_rad: f64,
        omega_rad_s: f64,
        front: &BearingDynamicState,
        rear: &BearingDynamicState,
        alford_kxy_n_per_m: f64,
        unbalance_g_mm: f64,
        differential_expansion_mm: f64,
    ) {
        let beam = turbine_rotor_beam();
        let model = assemble_flexible_rotor_model(front, rear, alford_kxy_n_per_m);
        let mass = model.mass();
        let k_mat = model.stiffness();
        let c_mat = model.damping();
        let g_mat = model.gyro_per_rad_s();

        let me_kg_m = (unbalance_g_mm * 1.0e-6).max(3.5e-4);
        let c_seal = (LABYRINTH_CLEARANCE_M
            - 0.12e-3 * (differential_expansion_mm.abs() - 1.5).max(0.0))
        .clamp(1.2e-4, LABYRINTH_CLEARANCE_M);

        let n_sub = ((dt_s / 0.0005).ceil() as usize).clamp(1, 40);
        let h = dt_s / n_sub as f64;
        let rev_s = revolution_window_s(omega_rad_s);
        let mut peak_rub_force = 0.0_f64;
        let mut peak_rub_torque = 0.0_f64;

        let n = ROTOR_DOFS;
        let mut c_eff = [[0.0_f64; ROTOR_DOFS]; ROTOR_DOFS];
        let mut a_sys = [[0.0_f64; ROTOR_DOFS]; ROTOR_DOFS];
        let mut m_sq = [[0.0_f64; ROTOR_DOFS]; ROTOR_DOFS];
        for i in 0..n {
            for j in 0..n {
                let idx = i * n + j;
                m_sq[i][j] = mass[idx];
                let ce = c_mat[idx] + omega_rad_s * g_mat[idx];
                c_eff[i][j] = ce;
                a_sys[i][j] = mass[idx] + 0.5 * h * ce + 0.25 * h * h * k_mat[idx];
            }
        }
        let a_inv = invert_8x8(&a_sys);

        let project_force = |phi: &[f64; CB_PLANAR], fx: f64, fy: f64, dst: &mut [f64; ROTOR_DOFS]| {
            for a in 0..CB_PLANAR {
                dst[2 * a] += phi[a] * fx;
                dst[2 * a + 1] += phi[a] * fy;
            }
        };

        // Initial acceleration a_0 = M^{-1} (f_0 - C_eff v_0 - K q_0).
        let mut f0 = [0.0_f64; ROTOR_DOFS];
        {
            let f_unb_amp = me_kg_m * omega_rad_s * omega_rad_s;
            project_force(
                &beam.phi_unbal,
                f_unb_amp * theta_rad.cos(),
                f_unb_amp * theta_rad.sin(),
                &mut f0,
            );
            for i in 0..n {
                for j in 0..n {
                    f0[i] -= c_eff[i][j] * self.dq[j] + k_mat[i * n + j] * self.q[j];
                }
            }
        }
        let mut acc = solve_dense_n::<ROTOR_DOFS>(m_sq, f0);

        let r_lim = 0.68 * BEARING_CLEARANCE_M;
        for sub in 0..n_sub {
            let ph = theta_rad + omega_rad_s * (sub as f64 + 1.0) * h;
            let f_unb_amp = me_kg_m * omega_rad_s * omega_rad_s;
            let mut f_ext = [0.0_f64; ROTOR_DOFS];
            project_force(
                &beam.phi_unbal,
                f_unb_amp * ph.cos(),
                f_unb_amp * ph.sin(),
                &mut f_ext,
            );

            let mut q_pred = [0.0_f64; ROTOR_DOFS];
            let mut v_pred = [0.0_f64; ROTOR_DOFS];
            for i in 0..n {
                q_pred[i] = self.q[i] + h * self.dq[i] + 0.25 * h * h * acc[i];
                v_pred[i] = self.dq[i] + 0.5 * h * acc[i];
            }

            let mut f_nl = [0.0_f64; ROTOR_DOFS];
            let mut k_nl_diag = [0.0_f64; ROTOR_DOFS];
            let mut c_nl_diag = [0.0_f64; ROTOR_DOFS];
            let mut has_nl = false;

            // 1. Front (DOFs 0, 1) & rear (DOFs 2, 3) bearing nonlinear clearance hardening.
            for base in [0usize, 2usize] {
                let xb = q_pred[base];
                let yb = q_pred[base + 1];
                let vxb = v_pred[base];
                let vyb = v_pred[base + 1];
                let rb = xb.hypot(yb);
                if rb > 0.35 * BEARING_CLEARANCE_M {
                    has_nl = true;
                    let ratio = ((rb - 0.35 * BEARING_CLEARANCE_M) / r_lim).min(2.0);
                    let kb = 6.0e8 * ratio * ratio;
                    let cb = 2.8e5 * ratio * ratio;
                    f_nl[base] -= kb * xb + cb * vxb;
                    f_nl[base + 1] -= kb * yb + cb * vyb;
                    k_nl_diag[base] += kb;
                    k_nl_diag[base + 1] += kb;
                    c_nl_diag[base] += cb;
                    c_nl_diag[base + 1] += cb;
                }
            }

            // 2. HP balance-piston labyrinth seal Stribeck rub contact at z = 0.92 m.
            let (xs, ys) = eval_station_xy(&beam.phi_seal, &q_pred);
            let (vxs, vys) = eval_station_xy(&beam.phi_seal, &v_pred);
            let r_seal = xs.hypot(ys);
            if r_seal > c_seal {
                has_nl = true;
                let pen = (r_seal - c_seal).min(3.5e-4);
                let nx = xs / r_seal;
                let ny = ys / r_seal;
                let v_rad = vxs * nx + vys * ny;
                let f_n = (2.2e8 * pen + 5.0e4 * v_rad.max(0.0)).max(0.0);
                let v_slip = (omega_rad_s.abs() * 0.258).max(0.01);
                let mu_stribeck = 0.14 + (0.28 - 0.14) * (-(v_slip / 1.5).powi(2)).exp();
                let f_t = mu_stribeck * f_n * omega_rad_s.signum();
                let frx = -f_n * nx + f_t * ny;
                let fry = -f_n * ny - f_t * nx;
                project_force(&beam.phi_seal, frx, fry, &mut f_nl);
                for a in 0..CB_PLANAR {
                    let p2 = beam.phi_seal[a] * beam.phi_seal[a];
                    k_nl_diag[2 * a] += 2.2e8 * p2;
                    k_nl_diag[2 * a + 1] += 2.2e8 * p2;
                    c_nl_diag[2 * a] += 5.0e4 * p2;
                    c_nl_diag[2 * a + 1] += 5.0e4 * p2;
                }
                peak_rub_force = peak_rub_force.max(f_n);
                peak_rub_torque = peak_rub_torque.max(f_t.abs() * 0.258);
            }

            let mut rhs = [0.0_f64; ROTOR_DOFS];
            for i in 0..n {
                let mut sum = f_ext[i] + f_nl[i];
                for j in 0..n {
                    sum -= c_eff[i][j] * v_pred[j] + k_mat[i * n + j] * q_pred[j];
                }
                rhs[i] = sum;
            }

            let acc_next = if has_nl {
                let mut a_nl = a_sys;
                for i in 0..n {
                    a_nl[i][i] += 0.5 * h * c_nl_diag[i] + 0.25 * h * h * k_nl_diag[i];
                }
                solve_dense_n::<ROTOR_DOFS>(a_nl, rhs)
            } else {
                mat8_vec(&a_inv, &rhs)
            };

            // Journal stops at 350 µm (beyond 220 µm clearance); modal coords bounded safely.
            let q_limits = [3.5e-4, 3.5e-4, 3.5e-4, 3.5e-4, 0.25, 0.25, 0.25, 0.25];
            for i in 0..n {
                acc[i] = acc_next[i];
                self.dq[i] = v_pred[i] + 0.5 * h * acc[i];
                self.q[i] = (q_pred[i] + 0.25 * h * h * acc[i]).clamp(-q_limits[i], q_limits[i]);
            }

            let (xf, yf) = (self.q[0], self.q[1]);
            let (xr, yr) = (self.q[2], self.q[3]);
            if let Some(pp) = self.pp_front.push(xf, yf, h, rev_s) {
                self.front_vib_um_pp = pp * 1.0e6;
            }
            if let Some(pp) = self.pp_rear.push(xr, yr, h, rev_s) {
                self.rear_vib_um_pp = pp * 1.0e6;
            }
            self.orbit_sample_age_s += h;
            if self.orbit_sample_age_s + 0.5 * h >= rev_s / ORBIT_SAMPLES_PER_REV {
                self.orbit_sample_age_s = 0.0;
                self.orbit_ring_um[self.orbit_cursor] = [(xf * 1.0e6) as f32, (yf * 1.0e6) as f32];
                self.orbit_cursor = (self.orbit_cursor + 1) % self.orbit_ring_um.len();
            }
        }

        let (xs_now, ys_now) = eval_station_xy(&beam.phi_seal, &self.q);
        self.seal_excursion_um = xs_now.hypot(ys_now) * 1.0e6;
        self.rub_normal_force_n = peak_rub_force;
        self.rub_torque_nm = peak_rub_torque;

        let max_vib = self.front_vib_um_pp.max(self.rear_vib_um_pp);
        let severity = ((max_vib - ISO_7919_ZONE_AB_UM_PP)
            / (ISO_7919_TRIP_UM_PP - ISO_7919_ZONE_AB_UM_PP))
            .clamp(0.0, 1.0);
        self.iso_log_e_value = self.iso_eproc.observe(severity);

        self.steps_since_eig += 1;
        if self.steps_since_eig >= 25 {
            self.steps_since_eig = 0;
            self.refresh_eigenvalues_and_campbell(
                front,
                rear,
                omega_rad_s,
                alford_kxy_n_per_m,
                false,
            );
        }
    }

    /// Return ordered orbit history `[x0, y0, x1, y1, ...]` in µm from oldest to newest.
    #[must_use]
    pub fn ordered_orbit_flat(&self) -> Vec<f32> {
        let n = self.orbit_ring_um.len();
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let pt = self.orbit_ring_um[(self.orbit_cursor + i) % n];
            out.push(pt[0]);
            out.push(pt[1]);
        }
        out
    }
}

fn extract_dominant_pole(report: &RotorPoleReport) -> (f64, f64) {
    let mut best_re = f64::NEG_INFINITY;
    let mut best_hz = 0.0;
    for p in &report.poles_per_s {
        if p.re > best_re {
            best_re = p.re;
            best_hz = p.im.abs() / (2.0 * PI);
        }
    }
    if !best_re.is_finite() {
        (-10.0, 28.0)
    } else {
        (best_re, best_hz)
    }
}

fn mat8_vec(a: &[[f64; ROTOR_DOFS]; ROTOR_DOFS], x: &[f64; ROTOR_DOFS]) -> [f64; ROTOR_DOFS] {
    let mut out = [0.0_f64; ROTOR_DOFS];
    for i in 0..ROTOR_DOFS {
        let mut s = 0.0;
        for j in 0..ROTOR_DOFS {
            s += a[i][j] * x[j];
        }
        out[i] = s;
    }
    out
}

fn solve_dense_n<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> [f64; N] {
    for col in 0..N {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..N {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1.0e-30 {
            continue;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..N {
            let f = a[r][col] / diag;
            if f != 0.0 {
                for c in (col + 1)..N {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = [0.0_f64; N];
    for r in (0..N).rev() {
        let mut s = b[r];
        for c in (r + 1)..N {
            s -= a[r][c] * x[c];
        }
        let d = a[r][r];
        x[r] = if d.abs() > 1.0e-30 { s / d } else { 0.0 };
    }
    x
}

fn invert_8x8(m: &[[f64; ROTOR_DOFS]; ROTOR_DOFS]) -> [[f64; ROTOR_DOFS]; ROTOR_DOFS] {
    let mut a = *m;
    let mut inv = [[0.0_f64; ROTOR_DOFS]; ROTOR_DOFS];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..ROTOR_DOFS {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..ROTOR_DOFS {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1.0e-30 {
            continue;
        }
        if piv != col {
            a.swap(col, piv);
            inv.swap(col, piv);
        }
        let id = 1.0 / a[col][col];
        for c in 0..ROTOR_DOFS {
            a[col][c] *= id;
            inv[col][c] *= id;
        }
        for r in 0..ROTOR_DOFS {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    for c in 0..ROTOR_DOFS {
                        a[r][c] -= f * a[col][c];
                        inv[r][c] -= f * inv[col][c];
                    }
                }
            }
        }
    }
    inv
}

fn cholesky_lower<const N: usize>(m: &[[f64; N]; N]) -> [[f64; N]; N] {
    let mut l = [[0.0_f64; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let mut s = m[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = s.max(1.0e-30).sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    l
}

fn forward_sub<const N: usize>(l: &[[f64; N]; N], b: &[f64; N]) -> [f64; N] {
    let mut y = [0.0_f64; N];
    for i in 0..N {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    y
}

fn back_sub_transpose<const N: usize>(l: &[[f64; N]; N], y: &[f64; N]) -> [f64; N] {
    let mut x = [0.0_f64; N];
    for i in (0..N).rev() {
        let mut s = y[i];
        for k in (i + 1)..N {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

/// Classical deterministic cyclic Jacobi eigensolver for a small symmetric matrix (`N = 24`).
fn jacobi_symmetric_eigen<const N: usize>(mut a: [[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut v = [[0.0_f64; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let scale = (0..N)
        .map(|i| a[i][i].abs())
        .fold(1.0_f64, f64::max);
    let tol = 1.0e-13 * scale;
    for _sweep in 0..40 {
        let mut max_off = 0.0_f64;
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = a[p][q];
                if apq.abs() <= tol {
                    continue;
                }
                max_off = max_off.max(apq.abs());
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..N {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        let nkp = c * akp - s * akq;
                        let nkq = s * akp + c * akq;
                        a[k][p] = nkp;
                        a[p][k] = nkp;
                        a[k][q] = nkq;
                        a[q][k] = nkq;
                    }
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let vals = core::array::from_fn(|i| a[i][i]);
    (vals, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify `build_finite_reynolds_table` (solved by `fs_tribo::resistive_film::cavitation`)
    /// against classic Raimondi & Boyd (1958) finite-bearing benchmarks at L/D = 1.0, check
    /// short-bearing asymptotics at L/D = 0.25 (confirming the old Ocvirk 4x factor bug is gone),
    /// and check symmetric damping positive-definiteness and destabilizing cross-coupling sign.
    #[test]
    fn finite_reynolds_bearing_table_matches_raimondi_boyd_and_damping_passivity() {
        let tbl = build_finite_reynolds_table(1.0);
        // Strictly monotone decreasing ln(S) with increasing eccentricity eps.
        for w in tbl.entries.windows(2) {
            assert!(
                w[1].ln_sommerfeld < w[0].ln_sommerfeld,
                "Sommerfeld must decrease monotonically: eps {} (S={}) -> eps {} (S={})",
                w[0].eps,
                w[0].ln_sommerfeld.exp(),
                w[1].eps,
                w[1].ln_sommerfeld.exp()
            );
        }
        // Classic Raimondi & Boyd (1958) L/D = 1.0 full 360-deg Reynolds/JFO chart values:
        //   eps = 0.2 -> S = 0.631, phi = 74.0 deg
        //   eps = 0.4 -> S = 0.264, phi = 63.1 deg
        //   eps = 0.6 -> S = 0.121, phi = 50.6 deg
        //   eps = 0.8 -> S = 0.0446, phi = 36.2 deg
        for &(eps_ref, s_ref, phi_deg_ref) in &[
            (0.20, 0.631, 74.0),
            (0.42, 0.244, 61.8),
            (0.64, 0.102, 47.9),
            (0.80, 0.0446, 36.2),
        ] {
            let e = tbl
                .entries
                .iter()
                .find(|x| (x.eps - eps_ref).abs() < 1.0e-6)
                .expect("grid knot present");
            let s = e.ln_sommerfeld.exp();
            let phi_deg = e.attitude_angle_rad.to_degrees();
            let rel_s = (s - s_ref).abs() / s_ref;
            assert!(
                rel_s < 0.22,
                "L/D=1 eps={eps_ref}: Sommerfeld S={s:.4} vs Raimondi-Boyd {s_ref:.4} (rel={rel_s:.3})"
            );
            assert!(
                (phi_deg - phi_deg_ref).abs() < 8.0,
                "L/D=1 eps={eps_ref}: attitude angle {phi_deg:.1} deg vs {phi_deg_ref:.1} deg"
            );
            // Positive-definite symmetric damping matrix C and positive direct stiffnesses K_xx, K_yy.
            assert!(e.k_bar[0][0] > 0.0 && e.k_bar[1][1] > 0.0, "K diag at eps={eps_ref}: {:?}", e.k_bar);
            let c_xy = 0.5 * (e.c_bar[0][1] + e.c_bar[1][0]);
            let det_c = e.c_bar[0][0] * e.c_bar[1][1] - c_xy * c_xy;
            assert!(
                e.c_bar[0][0] > 0.0 && e.c_bar[1][1] > 0.0 && det_c > 0.0,
                "C not SPD at eps={eps_ref}: {:?}",
                e.c_bar
            );
            // Forward-whirl cross-coupling skew part (k_xy - k_yx) > 0!
            assert!(
                e.k_bar[0][1] - e.k_bar[1][0] > 0.0,
                "cross-coupling sign reversed at eps={eps_ref}: k_xy={} k_yx={}",
                e.k_bar[0][1],
                e.k_bar[1][0]
            );
            assert!(e.friction_ratio > 0.5 && e.friction_ratio < 10.0);
        }

        // Short-bearing limit check (L/D = 0.25, eps = 0.5): true Ocvirk gives
        // S_ocvirk = (1 - eps^2)^2 / (pi * (L/D)^2 * eps * sqrt(pi^2(1-eps^2) + 16 eps^2)).
        // The old bug had 4*pi in the denominator (4x too small S / 4x wrong load capacity).
        let tbl_short = build_finite_reynolds_table(0.25);
        let e50 = tbl_short
            .entries
            .iter()
            .find(|x| (x.eps - 0.50).abs() < 1.0e-6)
            .expect("eps=0.50");
        let s_50 = e50.ln_sommerfeld.exp();
        let eps = 0.50_f64;
        let om = 1.0 - eps * eps;
        let s_ocvirk_true =
            (om * om) / (PI * 0.25 * 0.25 * eps * (PI * PI * om + 16.0 * eps * eps).sqrt());
        // Finite L/D = 0.25 lies close to true Ocvirk (within ~35%), far from the buggy 0.25 * S_ocvirk.
        let ratio = s_50 / s_ocvirk_true;
        assert!(
            ratio > 0.70 && ratio < 1.50,
            "L/D=0.25 eps=0.5: S={s_50:.3} vs true Ocvirk {s_ocvirk_true:.3} (ratio={ratio:.3})"
        );
    }

    /// Regression test for `frankensim-89y9b.8`: confirm the Timoshenko shaft FE model matches the
    /// exact Green's-theorem `AxisymmetricChart` mass / COM / `J_p`, and that the 8-DOF
    /// Craig-Bampton reduction matches the full unreduced 52-DOF Timoshenko beam's lowest
    /// damped natural frequencies & stability pole at 3,000 rpm.
    /// G1: below the bearings' hardening radius the rotor is linear, and its answer to a steady
    /// unbalance `m e` is exactly `q = (K - w^2 M + i w (C + w G))^-1 m e w^2 (phi, -i phi)`.
    /// The stepped rotor has to settle on that orbit at both journals.
    #[test]
    fn a_steady_unbalance_settles_on_the_exact_frequency_response() {
        const N2: usize = 2 * ROTOR_DOFS;
        let geom = crate::with_clock_free_cx(|cx| crate::geometry::build_turbine_geometry(cx));
        let mut lat = LateralRotorDynamics::new(geom.rotor_props);
        let omega = 100.0 * PI; // 3,000 rpm
        let (f_load, r_load) = lat.static_bearing_loads_n();
        let c = BEARING_CLEARANCE_M;
        let front = evaluate_journal_bearing(0.128, 0.24, c, f_load, omega, 333.15, 1.0, 0.0);
        let rear = evaluate_journal_bearing(0.132, 0.26, c, r_load, omega, 335.15, 1.0, 0.0);
        let unbalance_g_mm = 100_000.0;

        let beam = turbine_rotor_beam();
        let model = assemble_flexible_rotor_model(&front, &rear, 0.0);
        let force = unbalance_g_mm * 1.0e-6 * omega * omega;
        let mut a = [[0.0_f64; N2]; N2];
        let mut b = [0.0_f64; N2];
        for i in 0..ROTOR_DOFS {
            for j in 0..ROTOR_DOFS {
                let k = i * ROTOR_DOFS + j;
                let re = model.stiffness()[k] - omega * omega * model.mass()[k];
                let im = omega * (model.damping()[k] + omega * model.gyro_per_rad_s()[k]);
                a[i][j] = re;
                a[i + ROTOR_DOFS][j + ROTOR_DOFS] = re;
                a[i][j + ROTOR_DOFS] = -im;
                a[i + ROTOR_DOFS][j] = im;
            }
        }
        for p in 0..CB_PLANAR {
            b[2 * p] = beam.phi_unbal[p] * force; // x: cos(w t)
            b[2 * p + 1 + ROTOR_DOFS] = -beam.phi_unbal[p] * force; // y: sin(w t)
        }
        let z = solve_dense_n::<N2>(a, b);
        let exact_pp_um = |journal: usize| {
            let axis = |d: usize| 2.0e6 * z[d].hypot(z[d + ROTOR_DOFS]);
            axis(2 * journal).max(axis(2 * journal + 1))
        };

        let dt = 0.02; // one revolution
        for k in 0..150 {
            lat.step(
                dt,
                omega * dt * f64::from(k),
                omega,
                &front,
                &rear,
                0.0,
                unbalance_g_mm,
                0.0,
            );
        }
        for (name, stepped, exact) in [
            ("front", lat.front_vib_um_pp, exact_pp_um(0)),
            ("rear", lat.rear_vib_um_pp, exact_pp_um(1)),
        ] {
            eprintln!("[unbalance] {name}: stepped {stepped:.2} um p-p, exact {exact:.2} um p-p");
            assert!(
                exact > 5.0 && exact < 0.7e6 * BEARING_CLEARANCE_M,
                "{name}: not in the linear range: {exact}"
            );
            assert!(
                (stepped - exact).abs() < 0.02 * exact,
                "{name}: {stepped} um against {exact} um"
            );
        }
    }

    #[test]
    fn flexible_beam_rotor_matches_chart_inertia_and_full_52dof_eigenvalues() {
        let chart = build_rotor_chart();
        let rows = build_blade_rows();
        let beam = turbine_rotor_beam();
        let geom = crate::with_clock_free_cx(|cx| crate::geometry::build_turbine_geometry(cx));
        let p = geom.rotor_props;

        let rel_m = (beam.total_mass_kg - p.total_mass_kg).abs() / p.total_mass_kg;
        let rel_jp = (beam.total_jp_kg_m2 - p.polar_inertia_kg_m2).abs() / p.polar_inertia_kg_m2;
        assert!(rel_m < 0.01, "beam mass {} vs chart {}", beam.total_mass_kg, p.total_mass_kg);
        assert!(rel_jp < 0.01, "beam Jp {} vs chart {}", beam.total_jp_kg_m2, p.polar_inertia_kg_m2);
        assert!((beam.com_z_m - p.com_z_m).abs() < 0.02, "beam COM {} vs {}", beam.com_z_m, p.com_z_m);

        let lat = LateralRotorDynamics::new(p);
        let (f_load, r_load) = lat.static_bearing_loads_n();
        let omega = 100.0 * PI;
        let fb = evaluate_journal_bearing(0.128, 0.24, BEARING_CLEARANCE_M, f_load, omega, 333.15, 1.0, 0.0);
        let rb = evaluate_journal_bearing(0.132, 0.26, BEARING_CLEARANCE_M, r_load, omega, 335.15, 1.0, 0.0);

        // Exact full unreduced 26-DOF planar Timoshenko generalized eigenproblem
        // `(K_p + K_brg_diag) φ = ω² M_p φ` compared directly against 8-DOF Craig-Bampton!
        let full = assemble_planar_timoshenko_beam(&chart, &rows);
        let mut k_26 = [[0.0_f64; PLANAR_DOFS]; PLANAR_DOFS];
        let mut m_26 = [[0.0_f64; PLANAR_DOFS]; PLANAR_DOFS];
        for r in 0..PLANAR_DOFS {
            for c in 0..PLANAR_DOFS {
                k_26[r][c] = full.stiffness[r * PLANAR_DOFS + c];
                m_26[r][c] = full.mass[r * PLANAR_DOFS + c];
            }
        }
        // Use horizontal direct bearing stiffnesses k_xx for an isotropic undamped reference.
        let kf_iso = fb.k_n_per_m[0][0];
        let kr_iso = rb.k_n_per_m[0][0];
        k_26[2 * NODE_FRONT_BRG][2 * NODE_FRONT_BRG] += kf_iso;
        k_26[2 * NODE_REAR_BRG][2 * NODE_REAR_BRG] += kr_iso;
        let l26 = cholesky_lower::<PLANAR_DOFS>(&m_26);
        let mut tmp26 = [[0.0_f64; PLANAR_DOFS]; PLANAR_DOFS];
        for col in 0..PLANAR_DOFS {
            let cv = core::array::from_fn(|r| k_26[r][col]);
            let y = forward_sub::<PLANAR_DOFS>(&l26, &cv);
            for r in 0..PLANAR_DOFS {
                tmp26[r][col] = y[r];
            }
        }
        let mut a26 = [[0.0_f64; PLANAR_DOFS]; PLANAR_DOFS];
        for r in 0..PLANAR_DOFS {
            let rv = core::array::from_fn(|c| tmp26[r][c]);
            let y = forward_sub::<PLANAR_DOFS>(&l26, &rv);
            for c in 0..PLANAR_DOFS {
                a26[r][c] = y[c];
            }
        }
        for r in 0..PLANAR_DOFS {
            for c in (r + 1)..PLANAR_DOFS {
                let s = 0.5 * (a26[r][c] + a26[c][r]);
                a26[r][c] = s;
                a26[c][r] = s;
            }
        }
        let (ev26, _) = jacobi_symmetric_eigen::<PLANAR_DOFS>(a26);
        let mut f_full: Vec<f64> = ev26.iter().map(|v| v.max(0.0).sqrt() / (2.0 * PI)).collect();
        f_full.sort_by(|a, b| a.total_cmp(b));

        // Same isotropic undamped bearing stiffnesses on the 4-DOF planar Craig-Bampton reduction:
        let mut k4 = beam.k_4;
        k4[0][0] += kf_iso;
        k4[1][1] += kr_iso;
        let l4 = cholesky_lower::<CB_PLANAR>(&beam.m_4);
        let mut tmp4 = [[0.0_f64; CB_PLANAR]; CB_PLANAR];
        for col in 0..CB_PLANAR {
            let cv = core::array::from_fn(|r| k4[r][col]);
            let y = forward_sub::<CB_PLANAR>(&l4, &cv);
            for r in 0..CB_PLANAR {
                tmp4[r][col] = y[r];
            }
        }
        let mut a4 = [[0.0_f64; CB_PLANAR]; CB_PLANAR];
        for r in 0..CB_PLANAR {
            let rv = core::array::from_fn(|c| tmp4[r][c]);
            let y = forward_sub::<CB_PLANAR>(&l4, &rv);
            for c in 0..CB_PLANAR {
                a4[r][c] = y[c];
            }
        }
        let (ev4, _) = jacobi_symmetric_eigen::<CB_PLANAR>(a4);
        let mut f_cb_undamped: Vec<f64> =
            ev4.iter().map(|v| v.max(0.0).sqrt() / (2.0 * PI)).collect();
        f_cb_undamped.sort_by(|a, b| a.total_cmp(b));
        for k in 0..2 {
            let rel = (f_cb_undamped[k] - f_full[k]).abs() / f_full[k];
            assert!(
                rel < 0.005,
                "mode {k} freq mismatch: 4-DOF CB {:.3} Hz vs 26-DOF full {:.3} Hz (rel={rel:.5})",
                f_cb_undamped[k],
                f_full[k]
            );
        }

        // Also check coupled 8-DOF gyroscopic bearing poles & bearing-extreme oil-whip diagnostics.
        let m_cb = assemble_flexible_rotor_model(&fb, &rb, 0.0);
        let p_cb = m_cb.at_speed(omega, || false).unwrap().poles(|| false).unwrap();
        let mut f_damped: Vec<f64> = p_cb
            .poles_per_s
            .iter()
            .filter(|z| z.im > 1.0)
            .map(|z| z.im / (2.0 * PI))
            .collect();
        f_damped.sort_by(|a, b| a.total_cmp(b));
        let fb_tight = evaluate_journal_bearing(0.128, 0.24, 150.0e-6, f_load, omega, 333.15, 1.0, 0.0);
        let rb_tight = evaluate_journal_bearing(0.132, 0.26, 150.0e-6, r_load, omega, 335.15, 1.0, 0.0);
        let re_tight = extract_dominant_pole(
            &assemble_flexible_rotor_model(&fb_tight, &rb_tight, 0.0)
                .at_speed(omega, || false)
                .unwrap()
                .poles(|| false)
                .unwrap(),
        )
        .0;
        let fb_zero_m =
            evaluate_journal_bearing(0.128, 0.24, BEARING_CLEARANCE_M, f_load, omega, 333.15, 1.0, 0.352);
        let rb_zero_m =
            evaluate_journal_bearing(0.132, 0.26, BEARING_CLEARANCE_M, r_load, omega, 335.15, 1.0, 0.352);
        let re_zero_m = extract_dominant_pole(
            &assemble_flexible_rotor_model(&fb_zero_m, &rb_zero_m, 0.0)
                .at_speed(omega, || false)
                .unwrap()
                .poles(|| false)
                .unwrap(),
        )
        .0;

        let p1_rpm = beam.pinned_omega_rad_s[0] * 30.0 / PI;
        let p2_rpm = beam.pinned_omega_rad_s[1] * 30.0 / PI;
        eprintln!(
            "[beam-rotor] mass={:.1} kg Jp={:.1} kgm2 pinned=[{:.0}, {:.0}] rpm crits=[{:.0}, {:.0}] rpm undamped_cb={:.2?} Hz undamped_26={:.2?} Hz damped_8={:.2?} Hz max_re={:.2}/s tight150={:.2}/s zeroM={:.2}/s",
            beam.total_mass_kg,
            beam.total_jp_kg_m2,
            p1_rpm,
            p2_rpm,
            lat.critical_speeds_rpm[0],
            lat.critical_speeds_rpm[1],
            &f_cb_undamped[..3],
            &f_full[..3],
            &f_damped[..4],
            lat.spectral_abscissa_per_s,
            re_tight,
            re_zero_m,
        );
        // Critical speeds must be emergent, distinct, positive, and below pinned-pinned rigid-bearing bounds.
        assert!(lat.critical_speeds_rpm[0] > 800.0 && lat.critical_speeds_rpm[0] < p1_rpm * 1.15);
        assert!(lat.critical_speeds_rpm[1] > lat.critical_speeds_rpm[0]);
        assert!(
            lat.spectral_abscissa_per_s < 0.0,
            "nominal tilting-pad finite-Reynolds flexible rotor must be stable, got {}",
            lat.spectral_abscissa_per_s
        );
    }
}
