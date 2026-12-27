//! Canonical Phase E3 release gate (`e3.acoustics`) for bead
//! `frankensim-ext-acoustics-core-0ja4` (repointed per OD10 / music plan v8 §11
//! to compose the landed production acoustics owners without creating a
//! duplicate crate or dependency cycle):
//!
//! - **Rung 1 (`fs-duct`):** 1-D viscothermal duct & radiation loads:
//!   - Closed and ideal-open lossless cylinders vs closed-form `+i Z0 cot(kL)`
//!     and `-i Z0 tan(kL)` oracles (`e^{-i omega t}` convention) to `< 1e-10`.
//!   - Zwikker-Kosten `LossModel::WideTube` and `LossModel::Bessel` passivity
//!     (`Re Z_in > 0`), attenuation (`Im k > 0`), and resonance flattening.
//!   - Exact thin-wall Levine-Schwinger (`levine_schwinger_impedance`),
//!     multimodal flanged pipe (`flanged_pipe_impedance`), and exact
//!     Bessel-Struve baffled piston (`baffled_piston_face_impedance`) vs
//!     closed-form low-`ka` asymptotes.
//! - **Rung 3 (`fs-bem::reciprocal_radiation`):** Power-reciprocal symmetric
//!   P1/P0 Galerkin acoustic radiation interface:
//!   - Exact discrete bilinear transpose reciprocity `sum A p^(a) v^(b) == sum A p^(b) v^(a)`
//!     (`< 1e-10` relative).
//!   - Exact Hermitian First-Law power closure (`surface_power.re` vs
//!     `outgoing_power_w`, `flux_balance < 1e-8`, `backward_residual < 1e-10`).
//!   - Explicit non-confusion between transpose reciprocity and Hermitian
//!     symmetry (`Z != Z^*` due to reactive loading).
//! - **Rung 4 (`fs-bem::helmholtz`):** Exterior Helmholtz BEM with
//!   Burton-Miller resonance robustness:
//!   - Pulsating sphere off-resonance (`ka = 1.0`) vs closed-form
//!     `z = rho c (ka^2 - i ka) / (1 + ka^2)` and exact radiated power, with
//!     outward-rounded roundoff enclosure containing `radiated_power`.
//!   - Interior Dirichlet resonance (`ka = pi`): `Formulation::BurtonMiller`
//!     (`alpha = +i/k`) holds accurate while `Formulation::PlainCbie` suffers
//!     fictitious-frequency breakdown (`> 5x` error) and the wrong-sign
//!     mutation `Formulation::BurtonMillerWrongAlphaSign` (`alpha = -i/k`)
//!     degrades (`> 2x` error).
//! - **Rung 5 (`fs-duct::convected`):** Convected subsonic uniform-flow duct
//!   acoustics:
//!   - Exact Doppler-shifted wavenumbers `k+ = omega/(c+U0)`, `k- = -omega/(c-U0)`.
//!   - Exact axial conservation of Myers' physical disturbance power
//!     `Re(H' conj(m'))/2` across interior stations, explicitly distinguished
//!     from stationary `Re(p' conj(U'))/2` power (`(1+M)^2` factor).
//! - **Determinism & Hostile Refusals:** Independent bitwise BLAKE3 replay +
//!   6/6 stable typed refusals (`TooNarrow`, `RadiationKaTooLarge`,
//!   `TooCoarse`, `ShapeMismatch`, supersonic/cut-on convected refusal,
//!   cooperative `Cancelled`).

use core::f64::consts::{PI, TAU};
use fs_bem::helmholtz::{
    Formulation, HelmholtzError, Medium, baffled_piston_face_impedance, solve_radiation,
};
use fs_bem::panel3d::SpherePanels;
use fs_bem::reciprocal_radiation::{Budget as ReciprocalBudget, Prepared as ReciprocalPrepared};
use fs_blake3::hash_bytes;
use fs_duct::convected::UniformFlowCylinder;
use fs_duct::fluid::FluidDuctError;
use fs_duct::levine_schwinger::{LsQuadrature, levine_schwinger_impedance};
use fs_duct::{
    Duct, DuctError, FLANGED_MODES, LossModel, Segment, Termination, flanged_pipe_impedance,
    input_impedance, segment_wave,
};
use fs_material::gas::{GasSpec, GasState};
use fs_math::c64::C64;
use fs_math::det;

fn room_dry_air() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0)
        .expect("USSA-1976 room-temperature dry air must be admitted")
}

/// Exact analytic pulsating-sphere specific surface impedance under `e^{-i omega t}`:
/// `z(ka) = rho c ((ka)^2 - i ka) / (1 + (ka)^2)`.
fn pulsating_sphere_impedance_exact(k: f64, radius: f64, medium: Medium) -> C64 {
    let ka = k * radius;
    C64::new(ka * ka, -ka).scale((medium.density * medium.sound_speed) / (1.0 + ka * ka))
}

/// Area-weighted mean specific impedance `sum(A_i p_i / v_i) / sum(A_i)` for
/// uniform unit normal velocity.
fn mean_surface_impedance(pressure: &[C64], areas: &[f64]) -> C64 {
    let mut num = C64::ZERO;
    let mut area_sum = 0.0;
    for (&p, &a) in pressure.iter().zip(areas) {
        num = num + p.scale(a);
        area_sum += a;
    }
    num.scale(1.0 / area_sum)
}

#[derive(Debug)]
struct AcousticsReplayMetrics {
    closed_cot_rel_err: f64,
    open_tan_rel_err: f64,
    bessel_passive_re_z: f64,
    bessel_imag_k: f64,
    ls_low_ka_rel_err: f64,
    flanged_low_ka_rel_err: f64,
    piston_low_ka_rel_err: f64,
    sphere_ka1_bm_rel_err: f64,
    sphere_ka1_power_rel_err: f64,
    sphere_pi_bm_rel_err: f64,
    sphere_pi_cbie_rel_err: f64,
    sphere_pi_wrong_alpha_rel_err: f64,
    reciprocal_transpose_rel_err: f64,
    reciprocal_hermitian_gap: f64,
    reciprocal_flux_balance_max: f64,
    reciprocal_backward_res_max: f64,
    convected_k_rel_err: f64,
    convected_myers_ratio_err: f64,
    convected_conservation_rel_err: f64,
    digest: [u8; 32],
}

fn run_acoustics_pipeline() -> AcousticsReplayMetrics {
    let air = room_dry_air();
    let medium = Medium::from(&air);
    let rho_c = air.density * air.sound_speed;

    let mut payload = Vec::<u8>::with_capacity(4096);
    let mut push_f64 = |v: f64| {
        assert!(v.is_finite(), "non-finite acoustics metric: {v}");
        payload.extend_from_slice(&v.to_le_bytes());
    };

    // =========================================================================
    // Rung 1: 1-D Viscothermal Ducts & Radiation Loads (fs-duct + fs-phs)
    // =========================================================================
    let duct_r = 0.02;
    let duct_len = 0.50;
    let duct_area = PI * duct_r * duct_r;
    let z0 = rho_c / duct_area;
    let cyl_duct = Duct {
        segments: vec![Segment::Cylinder {
            radius: duct_r,
            length: duct_len,
        }],
    };

    let freq_hz = 230.0; // Away from both quarter-wave (171.6 Hz) and half-wave (343.2 Hz)
    let omega = TAU * freq_hz;
    let k0 = omega / air.sound_speed;
    let kl = k0 * duct_len;

    // 1a. Lossless closed cylinder vs exact +i Z0 cot(kL)
    let z_closed = input_impedance(
        &cyl_duct,
        &air,
        omega,
        LossModel::Lossless,
        Termination::Closed,
    )
    .expect("lossless closed cylinder must solve");
    let z_closed_exact = C64::new(0.0, z0 * det::cos(kl) / det::sin(kl));
    let closed_cot_rel_err = (z_closed.impedance - z_closed_exact).abs() / z_closed_exact.abs();
    assert!(
        closed_cot_rel_err < 1e-10,
        "lossless closed cylinder must match +i Z0 cot(kL) to <1e-10, got {closed_cot_rel_err:.3e}"
    );
    push_f64(z_closed.impedance.re);
    push_f64(z_closed.impedance.im);

    // 1b. Lossless ideal-open cylinder vs exact -i Z0 tan(kL)
    let z_open = input_impedance(
        &cyl_duct,
        &air,
        omega,
        LossModel::Lossless,
        Termination::IdealOpen,
    )
    .expect("lossless ideal-open cylinder must solve");
    let z_open_exact = C64::new(0.0, -z0 * det::sin(kl) / det::cos(kl));
    let open_tan_rel_err = (z_open.impedance - z_open_exact).abs() / z_open_exact.abs();
    assert!(
        open_tan_rel_err < 1e-10,
        "lossless ideal-open cylinder must match -i Z0 tan(kL) to <1e-10, got {open_tan_rel_err:.3e}"
    );
    push_f64(z_open.impedance.re);
    push_f64(z_open.impedance.im);

    // 1c. Viscothermal Zwikker-Kosten WideTube & Bessel passivity + attenuation + peak damping
    let wave_bessel = segment_wave(&air, duct_r, omega, LossModel::Bessel)
        .expect("Bessel segment wave must admit");
    let wave_wide = segment_wave(&air, duct_r, omega, LossModel::WideTube)
        .expect("WideTube segment wave must admit for r=20 mm at 230 Hz");
    assert!(
        wave_bessel.wavenumber.im > 0.0 && wave_wide.wavenumber.im > 0.0,
        "e^{{-i omega t}} propagation requires Im(k) > 0 attenuation"
    );
    let z_bessel = input_impedance(
        &cyl_duct,
        &air,
        omega,
        LossModel::Bessel,
        Termination::FlangedOpen,
    )
    .expect("Bessel flanged cylinder must solve");
    let z_wide = input_impedance(
        &cyl_duct,
        &air,
        omega,
        LossModel::WideTube,
        Termination::FlangedOpen,
    )
    .expect("WideTube flanged cylinder must solve");
    assert!(
        z_bessel.impedance.re > 0.0 && z_wide.impedance.re > 0.0,
        "passive lossy duct must satisfy Re(Z_in) > 0"
    );
    let wide_vs_bessel_rel = (z_wide.impedance - z_bessel.impedance).abs() / z_bessel.impedance.abs();
    assert!(
        wide_vs_bessel_rel < 2e-2,
        "WideTube and full Bessel models must agree closely at large shear number (rv={:.1}), got rel {wide_vs_bessel_rel:.3e}",
        z_wide.min_shear_number
    );
    // Quarter-wave peak flattening: lossless ideal-open diverges at c/(4L), Bessel stays finite & passive.
    let omega_qw = TAU * (air.sound_speed / (4.0 * duct_len));
    let z_qw_lossy = input_impedance(
        &cyl_duct,
        &air,
        omega_qw,
        LossModel::Bessel,
        Termination::IdealOpen,
    )
    .expect("lossy quarter-wave peak must stay finite");
    assert!(
        z_qw_lossy.impedance.re > 0.0 && z_qw_lossy.impedance.abs().is_finite(),
        "viscothermal losses must keep quarter-wave resonance finite and passive"
    );
    push_f64(wave_bessel.wavenumber.re);
    push_f64(wave_bessel.wavenumber.im);
    push_f64(z_bessel.impedance.re);
    push_f64(z_bessel.impedance.im);

    // 1d. Exact Levine-Schwinger, multimodal flanged pipe, and baffled piston low-ka oracles
    let rad_a = 0.015;
    let rad_area = PI * rad_a * rad_a;
    let rad_z0 = rho_c / rad_area;
    let ka_low = 0.05;
    let omega_low = ka_low * air.sound_speed / rad_a;

    let z_ls = levine_schwinger_impedance(&air, rad_a, omega_low, LsQuadrature { nodes: 256 })
        .expect("Levine-Schwinger WH load must solve");
    let z_ls_asym = C64::new(0.25 * ka_low * ka_low, -0.6133 * ka_low).scale(rad_z0);
    let ls_low_ka_rel_err = (z_ls - z_ls_asym).abs() / z_ls_asym.abs();
    assert!(
        z_ls.re > 0.0 && z_ls.im < 0.0 && ls_low_ka_rel_err < 2e-2,
        "Levine-Schwinger low-ka load must be passive mass-like and match asymptote: err={ls_low_ka_rel_err:.3e}"
    );

    let z_flanged = flanged_pipe_impedance(&air, rad_a, omega_low, FLANGED_MODES)
        .expect("multimodal flanged load must solve");
    let z_flanged_asym = C64::new(0.5 * ka_low * ka_low, -0.8216 * ka_low).scale(rad_z0);
    let flanged_low_ka_rel_err = (z_flanged - z_flanged_asym).abs() / z_flanged_asym.abs();
    assert!(
        z_flanged.re > 0.0 && z_flanged.im < 0.0 && flanged_low_ka_rel_err < 2e-2,
        "flanged pipe low-ka load must match Rayleigh asymptote: err={flanged_low_ka_rel_err:.3e}"
    );

    let z_piston = baffled_piston_face_impedance(rad_a, ka_low / rad_a, medium)
        .expect("baffled piston face impedance must solve");
    let z_piston_asym = C64::new(0.5 * ka_low * ka_low, -(8.0 / (3.0 * PI)) * ka_low).scale(rho_c);
    let piston_low_ka_rel_err = (z_piston - z_piston_asym).abs() / z_piston_asym.abs();
    assert!(
        z_piston.re > 0.0 && z_piston.im < 0.0 && piston_low_ka_rel_err < 5e-3,
        "baffled piston low-ka face impedance must match exact Bessel-Struve asymptote: err={piston_low_ka_rel_err:.3e}"
    );
    push_f64(z_ls.re);
    push_f64(z_ls.im);
    push_f64(z_flanged.re);
    push_f64(z_flanged.im);
    push_f64(z_piston.re);
    push_f64(z_piston.im);

    // =========================================================================
    // Rung 4: Exterior Helmholtz BEM + Burton-Miller Interior-Resonance Rescue
    // =========================================================================
    let sphere_r = 1.0;
    let sphere_bem = SpherePanels::icosphere(sphere_r, 2).expect("icosphere-2 must build");
    let n_bem = sphere_bem.centroids().len();
    let v_unit = vec![C64::ONE; n_bem];

    // 4a. Off-resonance pulsating sphere (ka = 1.0) vs closed form + roundoff enclosure
    let ka_off = 1.0;
    let sol_ka1 = solve_radiation(&sphere_bem, ka_off, medium, &v_unit, Formulation::BurtonMiller)
        .expect("Burton-Miller ka=1.0 solve must succeed");
    let z_ka1_exact = pulsating_sphere_impedance_exact(ka_off, sphere_r, medium);
    let z_ka1_num = mean_surface_impedance(&sol_ka1.pressure, sphere_bem.areas());
    let sphere_ka1_bm_rel_err = (z_ka1_num - z_ka1_exact).abs() / z_ka1_exact.abs();
    let w_ka1_exact = 0.5 * (4.0 * PI * sphere_r * sphere_r) * z_ka1_exact.re;
    let sphere_ka1_power_rel_err = (sol_ka1.radiated_power - w_ka1_exact).abs() / w_ka1_exact;
    assert!(
        sphere_ka1_bm_rel_err < 0.06,
        "pulsating sphere Burton-Miller impedance error at ka=1.0 must be <6%, got {sphere_ka1_bm_rel_err:.4}"
    );
    assert!(
        sphere_ka1_power_rel_err < 0.08 && sol_ka1.radiated_power > 0.0,
        "pulsating sphere radiated power error at ka=1.0 must be <8% and positive, got {sphere_ka1_power_rel_err:.4}"
    );
    let (w_lo, w_hi) = sol_ka1.radiated_power_roundoff_interval;
    assert!(
        w_lo <= sol_ka1.radiated_power && sol_ka1.radiated_power <= w_hi && w_lo > 0.0,
        "outward-rounded power enclosure [{w_lo:.6e}, {w_hi:.6e}] must contain radiated_power {:.6e}",
        sol_ka1.radiated_power
    );
    push_f64(z_ka1_num.re);
    push_f64(z_ka1_num.im);
    push_f64(sol_ka1.radiated_power);

    // 4b. Interior Dirichlet resonance (ka = pi): Burton-Miller rescues what plain CBIE loses,
    // and wrong-sign alpha mutation measurably degrades.
    let ka_res = PI;
    let z_pi_exact = pulsating_sphere_impedance_exact(ka_res, sphere_r, medium);
    let sol_pi_bm = solve_radiation(&sphere_bem, ka_res, medium, &v_unit, Formulation::BurtonMiller)
        .expect("Burton-Miller at ka=pi must succeed");
    let sol_pi_cbie = solve_radiation(&sphere_bem, ka_res, medium, &v_unit, Formulation::PlainCbie)
        .expect("PlainCbie at ka=pi runs to expose fictitious-frequency breakdown");
    let sol_pi_wrong = solve_radiation(
        &sphere_bem,
        ka_res,
        medium,
        &v_unit,
        Formulation::BurtonMillerWrongAlphaSign,
    )
    .expect("WrongAlphaSign mutation arm runs for sensitivity contrast");

    let sphere_pi_bm_rel_err =
        (mean_surface_impedance(&sol_pi_bm.pressure, sphere_bem.areas()) - z_pi_exact).abs()
            / z_pi_exact.abs();
    let sphere_pi_cbie_rel_err =
        (mean_surface_impedance(&sol_pi_cbie.pressure, sphere_bem.areas()) - z_pi_exact).abs()
            / z_pi_exact.abs();
    let sphere_pi_wrong_alpha_rel_err =
        (mean_surface_impedance(&sol_pi_wrong.pressure, sphere_bem.areas()) - z_pi_exact).abs()
            / z_pi_exact.abs();
    assert!(
        sphere_pi_bm_rel_err < 0.06,
        "Burton-Miller must hold at interior Dirichlet resonance ka=pi, got {sphere_pi_bm_rel_err:.4}"
    );
    assert!(
        sphere_pi_cbie_rel_err > 5.0 * sphere_pi_bm_rel_err,
        "PlainCbie must visibly break down at ka=pi (cbie={sphere_pi_cbie_rel_err:.4} vs bm={sphere_pi_bm_rel_err:.4})"
    );
    assert!(
        sphere_pi_wrong_alpha_rel_err > 2.0 * sphere_pi_bm_rel_err,
        "BurtonMillerWrongAlphaSign must degrade at ka=pi (wrong={sphere_pi_wrong_alpha_rel_err:.4} vs bm={sphere_pi_bm_rel_err:.4})"
    );
    push_f64(sphere_pi_bm_rel_err);
    push_f64(sphere_pi_cbie_rel_err);
    push_f64(sphere_pi_wrong_alpha_rel_err);

    // =========================================================================
    // Rung 3: Power-Reciprocal Structural-Acoustic Interface (P1/P0 Galerkin)
    // =========================================================================
    let sphere_rec = SpherePanels::icosphere(sphere_r, 1).expect("icosphere-1 must build");
    let rec_budget = ReciprocalBudget {
        maximum_unknowns: 512,
        maximum_cache_bytes: 32 * 1024 * 1024,
        maximum_work: u64::MAX,
        angular_refinement: 1,
    };
    let rec_k = 0.8;
    let rec_prepared = ReciprocalPrepared::new(&sphere_rec, 1.0, rec_budget, || false)
        .expect("reciprocal P1/P0 surface must prepare below slab Dirichlet bound");

    // Two genuinely asymmetric, non-orthogonal complex velocity distributions
    // so both transpose reciprocity and Hermitian non-symmetry are non-trivial.
    let v_a: Vec<C64> = sphere_rec
        .centroids()
        .iter()
        .map(|c| C64::new(1.0 + 0.35 * c[2], 0.20 * c[1]))
        .collect();
    let v_b: Vec<C64> = sphere_rec
        .centroids()
        .iter()
        .map(|c| C64::new(0.45 + 0.55 * c[0], 0.70 - 0.40 * c[2]))
        .collect();
    let rec_sols = rec_prepared
        .solve_batch(rec_k, medium, &[v_a.as_slice(), v_b.as_slice()], || false)
        .expect("reciprocal P1/P0 batch solve must succeed");
    assert_eq!(rec_sols.len(), 2);

    // Exact bilinear transpose reciprocity: sum A_f p^(a)_f v^(b)_f == sum A_f p^(b)_f v^(a)_f
    let mut bil_ab = C64::ZERO;
    let mut bil_ba = C64::ZERO;
    let mut herm_ab = C64::ZERO;
    let mut herm_ba = C64::ZERO;
    for ((&a_f, (&pa, &pb)), (&va, &vb)) in sphere_rec
        .areas()
        .iter()
        .zip(rec_sols[0].pressure.iter().zip(&rec_sols[1].pressure))
        .zip(v_a.iter().zip(&v_b))
    {
        bil_ab = bil_ab + (pa * vb).scale(a_f);
        bil_ba = bil_ba + (pb * va).scale(a_f);
        herm_ab = herm_ab + (pa * vb.conj()).scale(a_f);
        herm_ba = herm_ba + (pb * va.conj()).scale(a_f);
    }
    let bil_scale = bil_ab.abs().max(bil_ba.abs()).max(1e-30);
    let reciprocal_transpose_rel_err = (bil_ab - bil_ba).abs() / bil_scale;
    assert!(
        reciprocal_transpose_rel_err < 1e-10,
        "P1/P0 Galerkin acoustic operator must satisfy exact bilinear transpose reciprocity, got {reciprocal_transpose_rel_err:.3e}"
    );
    // Transpose reciprocity != Hermitian symmetry: reactive + radiative impedance makes Z != Z^*.
    let herm_scale = herm_ab.abs().max(herm_ba.abs()).max(1e-30);
    let reciprocal_hermitian_gap = (herm_ab - herm_ba.conj()).abs() / herm_scale;
    assert!(
        reciprocal_hermitian_gap > 1e-2,
        "acoustic impedance operator must remain complex-symmetric (Z != Z^*), gap={reciprocal_hermitian_gap:.3e}"
    );
    // First-Law power closure on every mode in the batch
    let mut reciprocal_flux_balance_max = 0.0_f64;
    let mut reciprocal_backward_res_max = 0.0_f64;
    for sol in &rec_sols {
        assert!(
            sol.surface_power.re > 0.0 && sol.outgoing_power_w > 0.0,
            "radiated acoustic power must be strictly positive"
        );
        assert!(
            sol.flux_balance < 1e-8 && sol.backward_residual < 1e-10,
            "reciprocal power closure failed: flux_balance={:.3e}, backward_res={:.3e}",
            sol.flux_balance,
            sol.backward_residual
        );
        reciprocal_flux_balance_max = reciprocal_flux_balance_max.max(sol.flux_balance);
        reciprocal_backward_res_max = reciprocal_backward_res_max.max(sol.backward_residual);
        push_f64(sol.surface_power.re);
        push_f64(sol.surface_power.im);
        push_f64(sol.outgoing_power_w);
    }

    // =========================================================================
    // Rung 5: Convected Subsonic Uniform-Flow Duct Acoustics (fs-duct::convected)
    // =========================================================================
    let conv_r = 0.03;
    let conv_len = 0.80;
    let conv_seg = Segment::Cylinder {
        radius: conv_r,
        length: conv_len,
    };
    let mach = 0.35;
    let u0 = mach * air.sound_speed;
    let conv_omega = TAU * 450.0;
    let conv = UniformFlowCylinder::try_new(&air, &conv_seg, conv_omega, u0)
        .expect("subsonic uniform-flow cylinder below cut-on must admit");
    let ks = conv.wavenumbers_rad_m();
    let k_plus_exact = conv_omega / (air.sound_speed + u0);
    let k_minus_exact = -conv_omega / (air.sound_speed - u0);
    let convected_k_rel_err = ((ks[0] - k_plus_exact).abs() / k_plus_exact.abs())
        .max((ks[1] - k_minus_exact).abs() / k_minus_exact.abs());
    assert!(
        convected_k_rel_err < 1e-14,
        "convected Doppler wavenumbers must match exact omega/(c +/- U0), got {convected_k_rel_err:.3e}"
    );

    // Pure +x traveling wave verifies exact Myers (1+M)^2 separation from stationary p'*conj(U')/2.
    let p_fwd = C64::new(3.0, -1.2);
    let exc_fwd = conv
        .prepare_excitation([p_fwd, C64::ZERO])
        .expect("pure forward wave excitation must succeed");
    let field_mid = exc_fwd.at_position(0.5 * conv_len).expect("interior query");
    let expected_myers_ratio = (1.0 + mach) * (1.0 + mach);
    let observed_myers_ratio = field_mid.disturbance_power_w / field_mid.pressure_work_power_w;
    let convected_myers_ratio_err =
        (observed_myers_ratio - expected_myers_ratio).abs() / expected_myers_ratio;
    assert!(
        convected_myers_ratio_err < 1e-13,
        "Myers disturbance power must separate from stationary p*conj(U)/2 by (1+M)^2={expected_myers_ratio:.6}, got {observed_myers_ratio:.6}"
    );

    // Coherent counter-propagating waves verify exact Myers power conservation across interior stations.
    let exc_both = conv
        .prepare_excitation([C64::new(2.5, -0.7), C64::new(-1.1, 0.9)])
        .expect("two-sided convected excitation must succeed");
    let bp = exc_both.boundary_power();
    let mut convected_conservation_rel_err =
        bp.conservation_residual_w.abs() / bp.incident_disturbance_power_w.max(1e-30);
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let f = exc_both
            .at_position(frac * conv_len)
            .expect("station query must succeed");
        let axial_err = (f.disturbance_power_w - bp.axial_disturbance_power_w).abs()
            / bp.incident_disturbance_power_w.max(1e-30);
        convected_conservation_rel_err = convected_conservation_rel_err.max(axial_err);
        assert!(
            f.disturbance_energy_density_j_m3 > 0.0,
            "subsonic Myers disturbance energy density must be strictly positive"
        );
        push_f64(f.pressure_pa.re);
        push_f64(f.pressure_pa.im);
        push_f64(f.disturbance_power_w);
    }
    assert!(
        convected_conservation_rel_err < 1e-12,
        "Myers axial disturbance power must be conserved across the uniform-flow duct, got {convected_conservation_rel_err:.3e}"
    );

    let digest = hash_bytes(&payload).0;
    AcousticsReplayMetrics {
        closed_cot_rel_err,
        open_tan_rel_err,
        bessel_passive_re_z: z_bessel.impedance.re,
        bessel_imag_k: wave_bessel.wavenumber.im,
        ls_low_ka_rel_err,
        flanged_low_ka_rel_err,
        piston_low_ka_rel_err,
        sphere_ka1_bm_rel_err,
        sphere_ka1_power_rel_err,
        sphere_pi_bm_rel_err,
        sphere_pi_cbie_rel_err,
        sphere_pi_wrong_alpha_rel_err,
        reciprocal_transpose_rel_err,
        reciprocal_hermitian_gap,
        reciprocal_flux_balance_max,
        reciprocal_backward_res_max,
        convected_k_rel_err,
        convected_myers_ratio_err,
        convected_conservation_rel_err,
        digest,
    }
}

#[test]
fn e3_acoustics_core_end_to_end_gate() {
    let run1 = run_acoustics_pipeline();
    let run2 = run_acoustics_pipeline();
    assert_eq!(
        run1.digest, run2.digest,
        "independent acoustics pipeline replay must be bitwise identical"
    );

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    let air = room_dry_air();
    let medium = Medium::from(&air);

    // 1. WideTube narrow-capillary shear-number refusal
    let capillary = Duct {
        segments: vec![Segment::Cylinder {
            radius: 2.0e-4,
            length: 0.1,
        }],
    };
    let err_narrow = input_impedance(
        &capillary,
        &air,
        TAU * 50.0,
        LossModel::WideTube,
        Termination::IdealOpen,
    )
    .expect_err("capillary below MIN_SHEAR_NUMBER must refuse WideTube");
    assert!(
        matches!(err_narrow, DuctError::TooNarrow { .. }),
        "expected DuctError::TooNarrow, got {err_narrow:?}"
    );

    // 2. Low-ka unflanged fit ceiling refusal (ka > MAX_RADIATION_KA = 1.0)
    let wide_duct = Duct {
        segments: vec![Segment::Cylinder {
            radius: 0.10,
            length: 0.50,
        }],
    };
    let err_ka = input_impedance(
        &wide_duct,
        &air,
        2.5 * air.sound_speed / 0.10,
        LossModel::Lossless,
        Termination::UnflangedOpen,
    )
    .expect_err("ka > 1.0 must refuse UnflangedOpen low-ka fit");
    assert!(
        matches!(err_ka, DuctError::RadiationKaTooLarge { .. }),
        "expected DuctError::RadiationKaTooLarge, got {err_ka:?}"
    );

    // 3. Exterior BEM mesh too coarse (< 6 panels per wavelength)
    let coarse_sphere = SpherePanels::icosphere(1.0, 1).expect("icosphere-1");
    let v_coarse = vec![C64::ONE; coarse_sphere.centroids().len()];
    let err_coarse = solve_radiation(
        &coarse_sphere,
        8.0,
        medium,
        &v_coarse,
        Formulation::BurtonMiller,
    )
    .expect_err("under-resolved BEM wavenumber must refuse with TooCoarse");
    assert!(
        matches!(err_coarse, HelmholtzError::TooCoarse { .. }),
        "expected HelmholtzError::TooCoarse, got {err_coarse:?}"
    );

    // 4. Exterior BEM velocity length mismatch refusal
    let err_shape = solve_radiation(
        &coarse_sphere,
        1.0,
        medium,
        &[C64::ONE],
        Formulation::BurtonMiller,
    )
    .expect_err("mismatched velocity vector length must refuse");
    assert!(
        matches!(err_shape, HelmholtzError::ShapeMismatch { .. }),
        "expected HelmholtzError::ShapeMismatch, got {err_shape:?}"
    );

    // 5. Convected uniform-flow supersonic AND transverse cut-on refusals
    let conv_seg = Segment::Cylinder {
        radius: 0.03,
        length: 0.80,
    };
    let err_supersonic = UniformFlowCylinder::try_new(&air, &conv_seg, TAU * 450.0, 1.05 * air.sound_speed)
        .expect_err("supersonic mean flow must refuse");
    assert!(
        matches!(err_supersonic, FluidDuctError::Duct(DuctError::BadParameter { .. })),
        "expected BadParameter for supersonic flow, got {err_supersonic:?}"
    );
    let err_cuton = UniformFlowCylinder::try_new(&air, &conv_seg, TAU * 20_000.0, 0.2 * air.sound_speed)
        .expect_err("frequency above first transverse hard-wall cut-on must refuse");
    assert!(
        matches!(err_cuton, FluidDuctError::Duct(DuctError::BadParameter { .. })),
        "expected BadParameter above transverse cut-on, got {err_cuton:?}"
    );

    // 6. Cooperative cancellation during reciprocal preparation publishes no partial state
    let rec_budget = ReciprocalBudget {
        maximum_unknowns: 512,
        maximum_cache_bytes: 32 * 1024 * 1024,
        maximum_work: u64::MAX,
        angular_refinement: 1,
    };
    let err_cancel = ReciprocalPrepared::new(&coarse_sphere, 1.0, rec_budget, || true)
        .err()
        .expect("cancelled reciprocal preparation must refuse cleanly");
    assert!(
        matches!(err_cancel, HelmholtzError::Cancelled),
        "expected HelmholtzError::Cancelled, got {err_cancel:?}"
    );

    println!(
        "E3_ACOUSTICS_OK closed_cot_err={:.3e} open_tan_err={:.3e} bessel_re_z={:.3e} bessel_im_k={:.3e} ls_err={:.3e} flanged_err={:.3e} piston_err={:.3e} sphere_ka1_bm_err={:.4} sphere_ka1_power_err={:.4} sphere_pi_bm_err={:.4} sphere_pi_cbie_err={:.4} sphere_pi_wrong_alpha_err={:.4} recip_transpose_err={:.3e} recip_herm_gap={:.3e} recip_flux_bal={:.3e} recip_back_res={:.3e} conv_k_err={:.3e} conv_myers_ratio_err={:.3e} conv_cons_err={:.3e} hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        run1.closed_cot_rel_err,
        run1.open_tan_rel_err,
        run1.bessel_passive_re_z,
        run1.bessel_imag_k,
        run1.ls_low_ka_rel_err,
        run1.flanged_low_ka_rel_err,
        run1.piston_low_ka_rel_err,
        run1.sphere_ka1_bm_rel_err,
        run1.sphere_ka1_power_rel_err,
        run1.sphere_pi_bm_rel_err,
        run1.sphere_pi_cbie_rel_err,
        run1.sphere_pi_wrong_alpha_rel_err,
        run1.reciprocal_transpose_rel_err,
        run1.reciprocal_hermitian_gap,
        run1.reciprocal_flux_balance_max,
        run1.reciprocal_backward_res_max,
        run1.convected_k_rel_err,
        run1.convected_myers_ratio_err,
        run1.convected_conservation_rel_err,
        run1.digest[0],
        run1.digest[1],
        run1.digest[2],
        run1.digest[3],
    );
}

/// NAFEMS R0083 case CA2 (G2): the sound of a cylinder whose side wall moves
/// while its ends stay still. The published values are read from
/// `data/validation/published`, and `docs/PUBLISHED_BENCHMARKS.md` shows the
/// numbers computed here.
mod published_cylinder {
    use super::{C64, Formulation, Medium, SpherePanels, solve_radiation};
    use fs_bem::closed_cylinder::{Region, panels};
    use fs_bem::helmholtz::exterior_pressure_at_points_integrated;
    use std::time::Instant;

    const FILE: &str = include_str!("../../../data/validation/published/nafems-r0083-ca2.tsv");
    const PAGE: &str = include_str!("../../../docs/PUBLISHED_BENCHMARKS.md");

    /// The published pressure ratios at 0, 10, .. 90 degrees for one wave number.
    fn published(file: &str, k: usize) -> Vec<f64> {
        file.lines()
            .filter_map(|line| line.strip_prefix("value\t"))
            .map(|row| row.split('\t').nth(k).unwrap().parse().unwrap())
            .collect()
    }

    /// Pressure at 100 m over its mid-plane value, at the same ten angles.
    fn directivity(sectors: usize, rings: usize, k: usize) -> (usize, Vec<f64>) {
        let mesh = panels(1.0, 4.0, sectors, rings, 1.0).unwrap();
        let velocity: Vec<C64> = mesh
            .iter()
            .map(|p| C64::new(f64::from(u8::from(p.region == Region::Wall)), 0.0))
            .collect();
        let centred = |q: [f64; 3]| [q[0], q[1], q[2] + 2.0];
        let triangles = mesh.iter().map(|p| p.vertices.map(centred)).collect();
        let surface = SpherePanels::from_triangles(triangles).unwrap();
        let air = Medium {
            density: 1.225,
            sound_speed: 340.0,
        };
        let solution = solve_radiation(
            &surface,
            k as f64,
            air,
            &velocity,
            Formulation::BurtonMiller,
        )
        .unwrap();
        let points: Vec<[f64; 3]> = (0..10)
            .map(|i| {
                let angle = f64::from(10 * i).to_radians();
                [100.0 * angle.cos(), 0.0, 100.0 * angle.sin()]
            })
            .collect();
        let p = exterior_pressure_at_points_integrated(&surface, &solution, air, &points).unwrap();
        let middle = p[0].abs();
        (mesh.len(), p.iter().map(|p| p.abs() / middle).collect())
    }

    /// The angle [tens of degrees] and size of the largest difference.
    fn worst(ours: &[f64], published: &[f64]) -> (usize, f64) {
        assert_eq!(ours.len(), published.len());
        ours.iter()
            .zip(published)
            .map(|(a, b)| a - b)
            .enumerate()
            .fold(
                (0, 0.0),
                |w: (usize, f64), (i, d)| {
                    if d.abs() > w.1.abs() { (i, d) } else { w }
                },
            )
    }

    fn compare(sectors: usize, rings: usize, k: usize) -> Vec<f64> {
        let clock = Instant::now();
        let (count, ours) = directivity(sectors, rings, k);
        let reference = published(FILE, k);
        let (i, difference) = worst(&ours, &reference);
        println!(
            "NAFEMS R0083 CA2 (2003), k = {k} per m: {count} panels, {ours:.4?}, published {reference:?}, {:.1} s",
            clock.elapsed().as_secs_f64()
        );
        let row = format!(
            "| Sound of a vibrating cylinder (NAFEMS R0083 CA2), k = {k} /m, pressure ratio at {}°, the worst of ten angles | {:.3} | {:.2} | {difference:+.3} | {count} panels |",
            10 * i,
            ours[i],
            reference[i],
        );
        println!("{row}");
        assert!(PAGE.contains(&row), "the benchmark page lacks:\n{row}");
        assert!(difference.abs() < 0.02, "{ours:?} against {reference:?}");
        // A different published number has to change the answer.
        let altered = published(
            &FILE.replace("value\t50\t0.88\t0.16", "value\t50\t0.92\t0.20"),
            k,
        );
        assert!(worst(&ours, &altered).1.abs() > 0.02);
        ours
    }

    #[test]
    fn nafems_ca2_cylinder_radiates_as_published() {
        for k in [1, 2] {
            compare(24, 4, k);
        }
    }

    #[test]
    #[ignore = "release only: 2088 and 3744 panels, minutes and about 1 GB"]
    fn nafems_ca2_cylinder_converges_with_finer_panels() {
        for k in [1, 2] {
            let coarse = compare(24, 4, k);
            let fine = compare(36, 6, k);
            let (_, finest) = directivity(48, 8, k);
            let (first, second) = (worst(&coarse, &fine).1.abs(), worst(&fine, &finest).1.abs());
            println!("k = {k} per m: largest change {first:.2e}, then {second:.2e}");
            assert!(second < 0.6 * first && second < 1e-3);
        }
    }
}
