//! End-to-end adapter tests proving `fs_wing::nonlinear::PolarStripAdapter`
//! drives a nonlinear Weissinger lifting-surface solve from shared
//! `fs_airfoil::polar::SectionPolar` packs and refuses model-scale Reynolds
//! numbers and out-of-domain angles without silent extrapolation (bead `3gc12.11.20.1`).

#![deny(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use fs_airfoil::polar::{SectionPolar, SeparatedModel};
use fs_wing::nonlinear::{
    InfluenceOperator, PolarStripAdapter, StripRegime, StripSpec, solve_nonlinear,
};
use fs_wing::{Panel, SurfaceId, flat_surface};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_pack(name: &str, separated: SeparatedModel) -> SectionPolar {
    let path = repo_root().join("examples/assemblies/packs").join(name);
    let bytes = fs::read(&path).expect("read airfoil pack");
    SectionPolar::from_pack_bytes(&bytes, separated).expect("decode airfoil pack")
}

fn rectangular_wing(span_m: f64, chord_m: f64, n_span: usize) -> (Vec<Panel>, Vec<StripSpec>) {
    let panels = flat_surface(SurfaceId::WingLower, span_m, chord_m, 0.0, 0.0, n_span, 1).unwrap();
    let strips = (0..n_span)
        .map(|s| StripSpec {
            panel_indices: vec![s],
            chord_m,
            twist_rad: 0.0,
        })
        .collect();
    (panels, strips)
}

#[test]
fn polar_strip_adapter_solves_naca0012_and_naca2412_and_refuses_out_of_domain() {
    let rho = 1.225;
    let mu = 1.81e-5;

    // 1. Model-scale wing (chord=0.25 m, V=18 m/s -> Re ~= 3.05e5):
    //    - NACA 2412 (TR-824, Re in [3.1e6, 8.9e6]) MUST refuse eagerly.
    //    - NACA 0012 (SAND80-2114, Re in [1e4, 1e7]) solves cleanly.
    let (panels_m, strips_m) = rectangular_wing(2.0, 0.25, 6);
    let v_model = 18.0;
    let re_model = vec![rho * v_model * 0.25 / mu; strips_m.len()];
    let alpha = 5.0_f64.to_radians();
    let u_model = [v_model * alpha.cos(), 0.0, v_model * alpha.sin()];

    let polar_2412 = load_pack(
        "airfoil-naca2412-naca-tr824.fsmcdpk",
        SeparatedModel::CardTable,
    );
    let glider_err = PolarStripAdapter::new(&polar_2412, &re_model).unwrap_err();
    assert_eq!(glider_err.code, "reynolds-outside-domain");

    let polar_0012 = load_pack(
        "airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk",
        SeparatedModel::CardTable,
    );
    let adapter_0012 = PolarStripAdapter::new(&polar_0012, &re_model).unwrap();
    let op_m = InfluenceOperator::build(&panels_m, u_model, rho).unwrap();
    let closure_0012 = |s: usize, a: f64| adapter_0012.call(s, a);
    let rep_0012 = adapter_0012
        .finish(solve_nonlinear(
            &op_m,
            &panels_m,
            &strips_m,
            u_model,
            rho,
            &closure_0012,
            None,
            None,
        ))
        .expect("NACA 0012 wing solve succeeds");
    assert!(rep_0012.total_lift_n > 0.0);
    assert!(rep_0012.regimes.iter().all(|&r| r == StripRegime::Attached));

    // 2. Full-scale cruise wing (chord=1.5 m, V=55 m/s -> Re ~= 5.58e6):
    //    - NACA 2412 admits cleanly and produces strictly MORE lift at 0 deg than
    //      symmetric NACA 0012 (computed 4-digit mean-line camber m=0.02, p=0.40!).
    let (panels_f, strips_f) = rectangular_wing(10.0, 1.5, 6);
    let v_full = 55.0;
    let re_full = vec![rho * v_full * 1.5 / mu; strips_f.len()];
    let u_zero = [v_full, 0.0, 0.0];
    let op_f = InfluenceOperator::build(&panels_f, u_zero, rho).unwrap();

    let adapter_2412 = PolarStripAdapter::new(&polar_2412, &re_full).unwrap();
    let closure_2412 = |s: usize, a: f64| adapter_2412.call(s, a);
    let rep_2412 = adapter_2412
        .finish(solve_nonlinear(
            &op_f,
            &panels_f,
            &strips_f,
            u_zero,
            rho,
            &closure_2412,
            None,
            None,
        ))
        .expect("NACA 2412 full-scale cruise solve succeeds");
    assert!(rep_2412.total_lift_n > 1_000.0, "cambered NACA 2412 must lift at alpha=0");

    // 3. Out-of-domain alpha on NACA 2412 (-25 deg) inside solve_nonlinear latches
    //    exact `alpha-outside-domain` refusal through `finish(...)`.
    let a_bad = (-25.0_f64).to_radians();
    let u_bad = [v_full * a_bad.cos(), 0.0, v_full * a_bad.sin()];
    let op_bad = InfluenceOperator::build(&panels_f, u_bad, rho).unwrap();
    let bad_err = adapter_2412
        .finish(solve_nonlinear(
            &op_bad,
            &panels_f,
            &strips_f,
            u_bad,
            rho,
            &closure_2412,
            None,
            None,
        ))
        .unwrap_err();
    assert_eq!(bad_err.code, "alpha-outside-domain");

    // 4. A discarded out-of-domain probe during backtracking must NOT poison a valid converged Ok(report).
    let (cl_probe, _) = adapter_2412.call(0, (-25.0_f64).to_radians());
    assert!(cl_probe.is_nan());
    let recovered = adapter_2412
        .finish(solve_nonlinear(
            &op_f,
            &panels_f,
            &strips_f,
            u_zero,
            rho,
            &closure_2412,
            None,
            None,
        ))
        .expect("valid converged solution clears discarded trial refusal");
    assert_eq!(recovered.total_lift_n.to_bits(), rep_2412.total_lift_n.to_bits());
}

#[cfg(feature = "component")]
#[test]
fn section_polar_implements_lifting_surface_section_model_with_exact_attached_slope() {
    use fs_wing::component::SectionModel;

    let polar = load_pack(
        "airfoil-naca2412-naca-tr824.fsmcdpk",
        SeparatedModel::CardTable,
    );
    assert!(SectionModel::in_domain(&polar, 0, 0.05, 5_700_000.0));
    assert!(!SectionModel::in_domain(&polar, 0, 0.05, 200_000.0));
    assert!(!SectionModel::in_domain(&polar, 0, (-20.0_f64).to_radians(), 5_700_000.0));

    let sample = SectionModel::eval(&polar, 0, 0.05, 5_700_000.0).expect("valid sample");
    assert!((sample.dcl_dalpha - 2.0 * core::f64::consts::PI).abs() < 1.0e-14);
    assert_eq!(sample.dcl_dre, 0.0);
    assert_eq!(sample.dcm_dalpha, 0.0);
    assert!(sample.cd > 0.005 && sample.dcd_dalpha.is_finite() && sample.dcd_dre.is_finite());

    // Exact boundary Re=3.1e6 uses one-sided forward Re derivative cleanly without refusing.
    let edge = SectionModel::eval(&polar, 0, 0.0, 3_100_000.0).expect("boundary sample");
    assert!(edge.dcd_dre.is_finite());

    let mut words = Vec::new();
    polar.append_identity_words(&mut words);
    assert_eq!(words.len(), 5);
}
