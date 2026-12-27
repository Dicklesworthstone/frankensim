//! `frankensim machine-bearing` (bead 3gc12.28.7 item 3): fs-machine's rolling-bearing owner
//! through the CLI, checked against closed forms derived here and bitwise against the owner.
//!
//! Oracles independent of fs-machine's solver:
//! - zero clearance and zero contact angle: element approach `delta cos(psi_j)`, so
//!   `F_r = K delta^p sum cos^(p+1)(psi_j)` over loaded elements. That gives `Q_max`, `delta`,
//!   every `Q_j = Q_max cos^p(psi_j)` and `K_rr = p F_r / delta` (degree-`p` homogeneity);
//! - Stribeck's continuous approximation `Z Q_max / F_r ~ 4.37` for ball bearings;
//! - the kinematic defect orders of a fixed outer ring, from geometry alone;
//! - ISO 281 `L10 = (C / P)^3` million revolutions for a ball bearing under radial load;
//! - for an angular-contact case, the reported element loads must balance both applied loads.
//!
//! Planted refusals: a load outside the failure card, an unknown spec field, an element larger
//! than the pitch circle, and a misplaced flag.

use std::path::{Path, PathBuf};

use fs_cli::{exit, run};
use fs_machine::elements::{RollingBearingKind, RollingBearingSpec, evaluate_rolling_bearing};
use fs_machine::{
    FailureModeCard, FailureModeValidityEnvelope, LengthUnit, MachineFrameSpec,
    OrderPhaseConvention,
};

const Z: usize = 9;
const PITCH_M: f64 = 0.0385;
const BALL_M: f64 = 0.007_937_5;
const KN: f64 = 1.0e10;
const C_N: f64 = 14_000.0;

fn spec_json(contact_angle_rad: f64, extra: &str, element_m: f64) -> String {
    format!(
        r#"{{"schema":"frankensim.machine-bearing-spec.v1","id":"test-6205","kind":"ball",
        "num_elements":{Z},"pitch_diameter_m":{PITCH_M},"element_diameter_m":{element_m},
        "contact_angle_rad":{contact_angle_rad},"diametral_clearance_m":0.0,
        "contact_stiffness_kn":{KN},"dynamic_load_rating_n":{C_N},{extra}
        "failure_card":{{"card_id":"test-iso281-card","mode_name":"rolling_contact_fatigue",
        "citation":"ISO 281:2007 basic rating life (test card)","temp_k":[233.15,393.15],
        "speed_rpm":[0.0,20000.0],"load_n":[0.0,14000.0],"primary_limit":{C_N},
        "empirical_only":true}}}}"#
    )
}

fn write_spec(name: &str, text: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "machine-bearing-{}-{name}.json",
        std::process::id()
    ));
    std::fs::write(&path, text).expect("write spec");
    path
}

fn cli(path: &Path, fr: f64, fa: f64, rpm: f64) -> fs_cli::CommandOutput {
    run([
        "--json".to_owned(),
        "machine-bearing".to_owned(),
        path.to_str().unwrap().to_owned(),
        "--radial-n".to_owned(),
        fr.to_string(),
        "--axial-n".to_owned(),
        fa.to_string(),
        "--speed-rpm".to_owned(),
        rpm.to_string(),
        "--temp-k".to_owned(),
        "313.15".to_owned(),
    ])
}

/// The number after `"key":` inside the object that follows `"section":`.
fn field(out: &str, section: &str, key: &str) -> f64 {
    let start = out
        .find(&format!("\"{section}\":"))
        .unwrap_or_else(|| panic!("no section {section} in {out}"));
    let rest = &out[start..];
    let at = rest
        .find(&format!("\"{key}\":"))
        .unwrap_or_else(|| panic!("no {section}.{key} in {out}"));
    let tail = &rest[at + key.len() + 3..];
    let end = tail.find([',', '}', ']']).unwrap();
    tail[..end]
        .parse()
        .unwrap_or_else(|_| panic!("{section}.{key} = {}", &tail[..end]))
}

fn array(out: &str, key: &str) -> Vec<f64> {
    let at = out.find(&format!("\"{key}\":[")).expect("array");
    let tail = &out[at + key.len() + 4..];
    tail[..tail.find(']').unwrap()]
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(f64::MIN_POSITIVE)
}

#[test]
fn g1_radial_ball_bearing_matches_the_discrete_hertz_closed_form() {
    let path = write_spec("radial", &spec_json(0.0, "", BALL_M));
    let (fr, rpm) = (5_000.0_f64, 1_800.0_f64);
    let out = cli(&path, fr, 0.0, rpm);
    assert_eq!(out.exit_code, exit::SUCCESS, "stderr: {}", out.stderr);
    let o = &out.stdout;

    // Closed form for zero clearance, zero contact angle, p = 3/2.
    let p = 1.5_f64;
    let cosines: Vec<f64> = (0..Z)
        .map(|j| (std::f64::consts::TAU * j as f64 / Z as f64).cos())
        .collect();
    let sum: f64 = cosines
        .iter()
        .filter(|c| **c > 0.0)
        .map(|c| c.powf(p + 1.0))
        .sum();
    let q_max = fr / sum;
    let delta = (q_max / KN).powf(1.0 / p);
    assert!(close(
        field(o, "equilibrium", "max_element_load_n"),
        q_max,
        1e-8
    ));
    assert!(close(
        field(o, "equilibrium", "radial_deflection_m"),
        delta,
        1e-8
    ));
    assert!(close(
        field(o, "stiffness_n_per_m", "radial_radial"),
        p * fr / delta,
        1e-8
    ));
    assert!((field(o, "equilibrium", "loaded_elements") - 5.0).abs() < 0.5);
    for (q, c) in array(o, "element_loads_n").iter().zip(&cosines) {
        let expect = if *c > 0.0 { q_max * c.powf(p) } else { 0.0 };
        assert!((q - expect).abs() <= 1e-8 * q_max, "Q_j {q} vs {expect}");
    }
    // Stribeck's continuous load-zone approximation, Z Q_max / F_r ~ 4.37.
    let stribeck = Z as f64 * q_max / fr;
    assert!((stribeck - 4.37).abs() < 0.05, "Stribeck factor {stribeck}");

    // Kinematic defect orders of a fixed outer ring, and their frequencies at 1800 rpm.
    let r = BALL_M / PITCH_M;
    let orders = [
        ("ftf", 0.5 * (1.0 - r)),
        ("bpfo", 0.5 * Z as f64 * (1.0 - r)),
        ("bpfi", 0.5 * Z as f64 * (1.0 + r)),
        ("bsf", PITCH_M / (2.0 * BALL_M) * (1.0 - r * r)),
    ];
    for (name, order) in orders {
        assert!(
            close(field(o, "defect_orders", name), order, 1e-12),
            "{name}"
        );
        assert!(close(
            field(o, "defect_frequencies_hz", name),
            order * rpm / 60.0,
            1e-12
        ));
    }

    // ISO 281 ball bearing under pure radial load: L10 = (C / F_r)^3.
    let l10 = (C_N / fr).powi(3);
    assert!(close(
        field(o, "iso281", "l10_million_revolutions"),
        l10,
        1e-12
    ));
    assert!(close(
        field(o, "iso281", "l10_hours"),
        l10 * 1.0e6 / (60.0 * rpm),
        1e-12
    ));
    assert!(o.contains("\"empirical_only\":true,\"physically_validated\":false"));
}

#[test]
fn g1_cli_numbers_are_the_owner_numbers_bit_for_bit() {
    let path = write_spec("parity", &spec_json(0.26, "", BALL_M));
    let (fr, fa, rpm) = (3_000.0, 1_200.0, 3_600.0);
    let out = cli(&path, fr, fa, rpm);
    assert_eq!(out.exit_code, exit::SUCCESS, "stderr: {}", out.stderr);
    let spec = RollingBearingSpec {
        id: "test-6205".into(),
        frame: MachineFrameSpec {
            frame_id: "test-6205".into(),
            length_unit: LengthUnit::Meters,
            right_handed: true,
        },
        kind: RollingBearingKind::BallPointContact,
        num_elements: Z,
        pitch_diameter_m: PITCH_M,
        element_diameter_m: BALL_M,
        contact_angle_rad: 0.26,
        diametral_clearance_m: 0.0,
        contact_stiffness_kn: KN,
        dynamic_load_rating_n: C_N,
        failure_card: FailureModeCard {
            card_id: "test-iso281-card".into(),
            mode_name: "rolling_contact_fatigue".into(),
            citation: "ISO 281:2007 basic rating life (test card)".into(),
            validity: FailureModeValidityEnvelope {
                temp_k_range: (233.15, 393.15),
                speed_rpm_range: (0.0, 20_000.0),
                load_n_range: (0.0, 14_000.0),
            },
            primary_limit: C_N,
            empirical_only: true,
        },
    };
    let phase = OrderPhaseConvention::standard_ccw("test-6205");
    let direct = evaluate_rolling_bearing(&spec, fr, fa, rpm, 313.15, phase, &mut || false)
        .expect("owner evaluates");
    let o = &out.stdout;
    let pairs = [
        (
            field(o, "equilibrium", "radial_deflection_m"),
            direct.radial_deflection_m,
        ),
        (
            field(o, "equilibrium", "axial_deflection_m"),
            direct.axial_deflection_m,
        ),
        (
            field(o, "equilibrium", "max_element_load_n"),
            direct.max_element_load_n,
        ),
        (
            field(o, "stiffness_n_per_m", "radial_radial"),
            direct.k_rr_n_per_m,
        ),
        (
            field(o, "stiffness_n_per_m", "radial_axial"),
            direct.k_ra_n_per_m,
        ),
        (
            field(o, "stiffness_n_per_m", "axial_axial"),
            direct.k_aa_n_per_m,
        ),
        (
            field(o, "iso281", "l10_million_revolutions"),
            direct.iso281_l10_mrev,
        ),
    ];
    for (cli_value, owner) in pairs {
        assert_eq!(
            cli_value.to_bits(),
            owner.to_bits(),
            "{cli_value} vs {owner}"
        );
    }
    assert!(o.contains(&format!(
        "\"output_digest_sha256\":\"{}\"",
        direct.receipt.output_digest_hex
    )));

    // The reported element loads balance both applied loads (angular contact, alpha = 0.26).
    let (ca, sa) = (0.26_f64.cos(), 0.26_f64.sin());
    let loads = array(o, "element_loads_n");
    let radial: f64 = loads
        .iter()
        .enumerate()
        .map(|(j, q)| q * ca * (std::f64::consts::TAU * j as f64 / Z as f64).cos())
        .sum();
    let axial: f64 = loads.iter().map(|q| q * sa).sum();
    assert!((radial - fr).abs() <= 1e-7 * fr, "radial balance {radial}");
    assert!((axial - fa).abs() <= 1e-7 * fr, "axial balance {axial}");
}

#[test]
fn g2_refusals_name_their_cause() {
    let good = write_spec("good", &spec_json(0.0, "", BALL_M));
    let over = cli(&good, 20_000.0, 0.0, 1_800.0);
    assert_eq!(over.exit_code, exit::REFUSED);
    assert!(
        over.stderr.contains("outside card validity"),
        "{}",
        over.stderr
    );
    assert!(over.stdout.is_empty());

    let typo = write_spec(
        "typo",
        &spec_json(0.0, r#""contact_angle_deg":0.0,"#, BALL_M),
    );
    let out = cli(&typo, 5_000.0, 0.0, 1_800.0);
    assert_eq!(out.exit_code, exit::INPUT);
    assert!(
        out.stderr.contains("unknown field `contact_angle_deg`"),
        "{}",
        out.stderr
    );

    let huge = write_spec("huge", &spec_json(0.0, "", PITCH_M));
    let out = cli(&huge, 5_000.0, 0.0, 1_800.0);
    assert_eq!(out.exit_code, exit::REFUSED);
    assert!(out.stderr.contains("element_diameter_m"), "{}", out.stderr);

    let misplaced = run([
        "machine-bearing".to_owned(),
        good.to_str().unwrap().to_owned(),
        "--axial-n".to_owned(),
        "0".to_owned(),
        "--radial-n".to_owned(),
        "5000".to_owned(),
        "--speed-rpm".to_owned(),
        "1800".to_owned(),
        "--temp-k".to_owned(),
        "313.15".to_owned(),
    ]);
    assert_eq!(misplaced.exit_code, exit::USAGE);
}

#[test]
fn g0_help_lists_the_verb() {
    let out = run(["help".to_owned(), "all".to_owned()]);
    assert!(
        out.stdout.contains("machine-bearing <bearing.json>"),
        "{}",
        out.stdout
    );
}

#[test]
fn g0_text_mode_reports_the_same_operating_point() {
    let path = write_spec("text", &spec_json(0.0, "", BALL_M));
    let json = cli(&path, 5_000.0, 0.0, 1_800.0);
    let text = run([
        "machine-bearing".to_owned(),
        path.to_str().unwrap().to_owned(),
        "--radial-n".to_owned(),
        "5000".to_owned(),
        "--axial-n".to_owned(),
        "0".to_owned(),
        "--speed-rpm".to_owned(),
        "1800".to_owned(),
        "--temp-k".to_owned(),
        "313.15".to_owned(),
    ]);
    assert_eq!(text.exit_code, exit::SUCCESS, "stderr: {}", text.stderr);
    let q_max = field(&json.stdout, "equilibrium", "max_element_load_n");
    for needle in [
        format!("Peak element load {q_max} N on 5 loaded elements"),
        format!(
            "ISO 281 L10 {} million revolutions",
            field(&json.stdout, "iso281", "l10_million_revolutions")
        ),
        "empirical, not physically validated".to_owned(),
        "No claim: ".to_owned(),
    ] {
        assert!(
            text.stdout.contains(&needle),
            "{needle} not in {}",
            text.stdout
        );
    }
}
