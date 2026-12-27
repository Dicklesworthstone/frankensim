//! End-to-end CLI verification for bead `frankensim-rc-1109-root-3gc12.29.74`:
//! - Runs `examples/assemblies/involute_gear_pair.fsim` with `:stiffness-model tooth`
//!   (stiffness computed directly from the 2-D FE tooth outline + A36 steel card,
//!   NO interface stiffness card required!).
//! - Verifies `frankensim explain` reports tooth-derived 2-D FE stiffness, contact
//!   ratio, analytic-vs-FE error, and interval flank certificate status.
//! - Adds `:tip-relief 0.000014m :tip-relief-start 0.58` to the gears in the `.fsim`
//!   file and proves that the driven-wheel speed ripple and gear-mesh whine harmonics
//!   visibly change in the live `frankensim run` output!

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use fs_cli::exit;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn scratch_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "frankensim_{tag}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&p).expect("create temp scratch dir");
    p
}

fn extract_json_str_after<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let start = text.find(&needle)? + needle.len();
    let end = text[start..].find('"')?;
    Some(&text[start..start + end])
}

fn extract_probe_values(explain_json: &str, probe_name: &str) -> Vec<f64> {
    let needle = format!("\"name\":\"{probe_name}\"");
    let p_idx = explain_json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing probe `{probe_name}` in explain json"));
    let rest = &explain_json[p_idx..];
    let v_idx = rest
        .find("\"values\":[")
        .expect("missing values array for probe")
        + "\"values\":[".len();
    let after = &rest[v_idx..];
    let end = after.find(']').expect("unterminated values array");
    after[..end]
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|tok| tok.trim().parse::<f64>().expect("parse probe f64"))
        .collect()
}

#[test]
fn involute_gear_pair_tooth_stiffness_without_card_and_tip_relief_changes_ripple_and_whine() {
    let root = repo_root();
    let dir = scratch_dir("gear_tooth_2974");
    let base_fsim =
        fs::read_to_string(root.join("examples/assemblies/involute_gear_pair.fsim"))
            .expect("read shipped involute_gear_pair.fsim");
    let a36_path = root.join("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");

    // 1. Replace `:card "steel pinion"` with `:stiffness-model tooth` (NO interface stiffness card!):
    let tooth_fsim = base_fsim.replacen(
        ":card \"steel pinion\"",
        ":stiffness-model tooth",
        1,
    );
    assert!(tooth_fsim.contains(":stiffness-model tooth"));

    let run_and_explain = |tag: &str, src: &str| -> String {
        let fsim_path = dir.join(format!("{tag}.fsim"));
        let db_path = dir.join(format!("{tag}.db"));
        fs::write(&fsim_path, src).expect("write fsim");
        // Run `frankensim --json run` with ONLY `--materials` (zero `--interfaces` pack!):
        let out = fs_cli::run([
            "--json".to_owned(),
            "run".to_owned(),
            fsim_path.to_string_lossy().into_owned(),
            db_path.to_string_lossy().into_owned(),
            "--materials".to_owned(),
            a36_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.exit_code, exit::SUCCESS, "{tag} stderr={}", out.stderr);
        let run_id = extract_json_str_after(&out.stdout, "run")
            .expect("run id in stdout")
            .to_owned();
        let exp = fs_cli::run([
            "--json".to_owned(),
            "explain".to_owned(),
            run_id,
            db_path.to_string_lossy().into_owned(),
        ]);
        assert_eq!(exp.exit_code, exit::SUCCESS, "{tag} explain stderr={}", exp.stderr);
        exp.stdout
    };

    let exp_base = run_and_explain("involute_gear_pair_tooth", &tooth_fsim);
    assert!(
        exp_base.contains("computed from tooth geometry")
            && exp_base.contains("certified_interval_flank_sweep")
            && exp_base.contains("equal_base_pitch")
            && exp_base.contains("tooth_fe_vs_analytic_mean_rel_error")
            && exp_base.contains("flank_cert_max_contact_bound_m"),
        "expected tooth-derived stiffness & flank certificate in explain output: {}",
        exp_base
    );

    // 2. Compare live `frankensim run` trajectories: unmodified vs `:tip-relief 0.000014m`!
    //    Use a 3 ms run at 100 rad/s (~9.5 tooth mesh cycles) so periodic stiffness & tip relief
    //    visibly modulate driven-wheel speed ripple and gear-mesh whine harmonics!
    let fast_tooth_fsim = tooth_fsim
        .replacen(":horizon 0.001s", ":horizon 0.003s", 1)
        .replacen("(0rad/s 0rad/s 20rad/s)", "(0rad/s 0rad/s 100rad/s)", 1)
        .replacen(":limit 0.02rad", ":limit 0.4rad", 1);
    let relieved_fsim = fast_tooth_fsim
        .replacen(
            ":bore-radius 0.004m)",
            ":bore-radius 0.004m :tip-relief 0.000014m :tip-relief-start 0.58)",
            1,
        )
        .replacen(
            ":bore-radius 0.006m)",
            ":bore-radius 0.006m :tip-relief 0.000014m :tip-relief-start 0.58)",
            1,
        );

    let analyze_wheel_spin = |explain_json: &str| -> (f64, f64) {
        let vals = extract_probe_values(explain_json, "wheel_spin");
        assert!(vals.len() >= 1000, "expected >= 1000 wheel_spin samples, got {}", vals.len());
        let tail = &vals[vals.len() / 4..];
        let n = tail.len() as f64;
        let mean = tail.iter().sum::<f64>() / n;
        let min_v = tail.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ripple_pp = max_v - min_v;
        let dt = 2.0e-6_f64;
        let f_gmf = 20.0 * 100.0 / core::f64::consts::TAU;
        let mut c = 0.0_f64;
        let mut s_val = 0.0_f64;
        for (i, &w) in tail.iter().enumerate() {
            let t = (i as f64) * dt;
            let ang = core::f64::consts::TAU * f_gmf * t;
            c += (w - mean) * ang.cos();
            s_val += (w - mean) * ang.sin();
        }
        let gmf_amp = 2.0 * (c * c + s_val * s_val).sqrt() / n;
        (ripple_pp, gmf_amp)
    };

    let exp_unmod = run_and_explain("fast_unmodified_tooth", &fast_tooth_fsim);
    let exp_rel = run_and_explain("fast_tip_relief_tooth", &relieved_fsim);
    let (base_ripple, base_gmf) = analyze_wheel_spin(&exp_unmod);
    let (rel_ripple, rel_gmf) = analyze_wheel_spin(&exp_rel);

    eprintln!(
        "E2E .fsim GEAR TOOTH: unmodified wheel_spin_ripple_pp={:.6} rad/s gmf_amp={:.6} rad/s | tip_relief wheel_spin_ripple_pp={:.6} rad/s gmf_amp={:.6} rad/s",
        base_ripple, base_gmf, rel_ripple, rel_gmf
    );
    assert!(base_ripple.is_finite() && base_ripple > 1.0e-4);
    assert!(rel_ripple.is_finite() && rel_ripple > 1.0e-4);
    assert!(
        (rel_ripple - base_ripple).abs() > 1.0e-4 || (rel_gmf - base_gmf).abs() > 1.0e-4,
        "adding :tip-relief to the .fsim gear must measurably change wheel speed ripple or whine ({base_ripple:.6}/{base_gmf:.6} vs {rel_ripple:.6}/{rel_gmf:.6})"
    );
}
