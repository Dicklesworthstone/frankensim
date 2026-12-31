//! Real no-mock integration tests for `.11.7` Stage 2 + S2-B:
//! three real lowered coupled assemblies on `stage_driver`, kill/resume at
//! every stage `0..=5`, `Modal`/`Harmonic` analytic checks, S2-B `Stationary`
//! equilibrium convergence (`|x*| = F/k`), `explain_assembly_run`, and
//! explicit `admit`/`probe` refusals.

use std::f64::consts::TAU;

use fs_blake3::{ContentHash, hash_bytes};
use fs_cli::{
    AssemblyAnalysisMode, AssemblyCancelPlan, AssemblyStage, CardPackKind, CardPackSet,
    RawCardPack, SolveRunId, SolveRunStatus, explain_assembly_run, resume_assembly, run_assembly,
};
use fs_evidence::ValidityDomain;
use fs_ledger::{EdgeRole, Ledger};
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedInterfacePack,
    NormalizedMaterialCardPack, NormalizedPack, ObservationDataset, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_package::EvidencePackage;
use fs_qty::Dims;

const DENSITY: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const SPECIFIC_HEAT: Dims = Dims([2, 0, -2, -1, 0, 0]);
const MODULUS: Dims = Dims([-1, 1, -2, 0, 0, 0]);
const CONDUCTANCE: Dims = Dims([2, 1, -3, -1, 0, 0]); // W/K
const CONDUCTIVITY: Dims = Dims([1, 1, -3, -1, 0, 0]); // W/(m K)

fn prov(src: &str) -> Provenance {
    Provenance {
        source: src.to_string(),
        license: "CC-BY-4.0".to_string(),
        artifact: Some(hash_bytes(src.as_bytes())),
    }
}

fn claim(
    name: &str,
    value: f64,
    dims: Dims,
    obs: fs_matdb::ObservationId,
    src: &str,
) -> PropertyClaim {
    PropertyClaim {
        key: PropertyKey::new(name, dims),
        value: PropertyValue::Scalar { value, dims },
        validity: ValidityDomain::unconstrained().with("T", 200.0, 600.0),
        uncertainty: UncertaintyModel::HalfWidth {
            half_width: (value.abs() * 0.01).max(1.0e-6),
            confidence: 0.95,
        },
        interpolation: InterpolationPolicy::ConstantWithinValidity,
        observations: vec![obs],
        provenance: prov(src),
    }
}

fn reg_obs(claims: &mut ClaimSet, tag: &str) -> fs_matdb::ObservationId {
    claims
        .register_observation(ObservationDataset {
            specimen: format!("coupon-{tag}"),
            method: "test-fixture".to_string(),
            artifact: hash_bytes(tag.as_bytes()),
            caveats: "test fixture".to_string(),
            provenance: prov(tag),
        })
        .unwrap()
}

fn pack_from_claims(chem: &str, claims: ClaimSet) -> RawCardPack {
    let norm = NormalizedPack::new(
        format!("pack-{chem}"),
        "fs-cli-test-compiler-v1",
        hash_bytes(chem.as_bytes()),
        "CC-BY-4.0",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let pack = NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: chem.to_string(),
            phase: "wrought".to_string(),
            process: "annealed".to_string(),
            revision: 0,
        },
        norm,
    )
    .unwrap();
    RawCardPack {
        kind: CardPackKind::Material,
        source: format!("{chem}.fsmcdpk"),
        bytes: pack.to_bytes(),
        expect: None,
    }
}

fn material_pack(chem: &str, rho: f64, cp: f64, youngs: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, chem);
    claims
        .insert_claim(claim("density", rho, DENSITY, obs, "asm-rho"))
        .unwrap();
    claims
        .insert_claim(claim(
            "specific_heat_capacity",
            cp,
            SPECIFIC_HEAT,
            obs,
            "asm-cp",
        ))
        .unwrap();
    claims
        .insert_claim(claim("young_modulus", youngs, MODULUS, obs, "asm-e"))
        .unwrap();
    pack_from_claims(chem, claims)
}

fn thermal_interface_pack(g_w_k: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, "thermal-iface");
    claims
        .insert_claim(claim(
            "thermal_conductance",
            g_w_k,
            CONDUCTANCE,
            obs,
            "contact-g",
        ))
        .unwrap();
    let sides = ["AISI-304", "AA6061"];
    interface_pack("thermal-iface", sides, "dry-contact", claims)
}

/// An interface pack `pack-<tag>` of `claims` between two annealed wrought surfaces.
fn interface_pack(tag: &str, sides: [&str; 2], medium: &str, claims: ClaimSet) -> RawCardPack {
    let norm = NormalizedPack::new(
        format!("pack-{tag}"),
        "fs-cli-test-compiler-v1",
        hash_bytes(tag.as_bytes()),
        "CC-BY-4.0",
        claims,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let mk_surf = |chem: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: chem.into(),
            phase: "wrought".into(),
            process: "annealed".into(),
            revision: 0,
        },
        texture_frame: "ground".into(),
    };
    let pack = NormalizedInterfacePack::new(
        mk_surf(sides[0]),
        mk_surf(sides[1]),
        SystemContext {
            medium: medium.into(),
            third_body: None,
            environment: "air".into(),
            history: "run-in".into(),
        },
        norm,
    )
    .unwrap();
    RawCardPack {
        kind: CardPackKind::Interface,
        source: "contact.fsintpk".into(),
        bytes: pack.to_bytes(),
        expect: None,
    }
}

fn step_clock(dt: f64) -> impl FnMut() -> f64 {
    let mut t = 0.0;
    move || {
        t += dt;
        t
    }
}

fn json_str_field<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    json.split(&needle)
        .nth(1)
        .and_then(|r| r.split('"').next())
        .unwrap_or_else(|| panic!("missing `{key}` in {json}"))
}

fn read_report_receipt(ledger: &Ledger, receipt_hex: &str) -> String {
    let h = ContentHash::from_hex(receipt_hex).unwrap();
    String::from_utf8(ledger.get_artifact(&h).unwrap().unwrap()).unwrap()
}

fn retained_output(ledger: &Ledger, op: i64, kind: &str) -> ContentHash {
    ledger
        .op_artifact_edges_bounded(op, 64)
        .unwrap()
        .edges
        .into_iter()
        .find_map(|e| {
            let info = ledger.artifact_info(&e.artifact).unwrap()?;
            (e.role == EdgeRole::Out && info.kind == kind).then_some(e.artifact)
        })
        .unwrap_or_else(|| panic!("missing retained output {kind} for op {op}"))
}

/// The report page of a finished run, as JSON.
fn page(ledger: &Ledger, report_op: i64) -> String {
    let kept = retained_output(ledger, report_op, "assembly-report-json");
    String::from_utf8(ledger.get_artifact(&kept).unwrap().unwrap()).unwrap()
}

fn check_retained_package(ledger: &Ledger, report_op: i64, expected_root: &str) {
    let pkg_h = retained_output(ledger, report_op, "assembly-evidence-package");
    let pkg_json = String::from_utf8(ledger.get_artifact(&pkg_h).unwrap().unwrap()).unwrap();
    let parsed = EvidencePackage::from_json(&pkg_json).expect("valid format-9 package");
    let chk = fs_checker::check(&parsed);
    assert!(chk.passed(), "solver-free checker must pass");
    assert_eq!(chk.merkle_root().to_hex(), expected_root);
}

const SLIDER_ASSEMBLY: &str = r#"(assembly "thermo_mech_slider"
  (version 1)
  (units "SI")
  (seed 0x7)
  (versions (constellation "2026-07") (workspace "stage2-e2e"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded)
  (environment earth-lab-air)
  (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz)
  (part "slider"
    :kind rigid-body
    :geometry (box 0.1m 0.05m 0.05m)
    :material "AISI-304" :query-temp 293.15K
    :physics (mechanics thermal)
    :fidelity lumped)
  (joint "suspension"
    :kind prismatic :parent root :child "slider"
    :axis (1.0 0.0 0.0) :damping 12N*s/m :stiffness 400N/m)
  (source "drive" :part "slider" :port "mechanics"
    :history (harmonic :amplitude 15N :frequency 3Hz :phase 0.25 :offset 5N))
  (probe "slider_temp" :kind thermocouple :target "slider" :sample-rate 1000Hz :time-constant 0.005s)
  (probe "slider_pos" :kind field-quantity :target "slider" :sample-rate 1000Hz :quantity "position" :dims (1 0 0 0 0 0))
)"#;

const TWO_BODY_THERMAL: &str = r#"(assembly "two_body_conduction"
  (version 1)
  (units "SI")
  (seed 0x11)
  (versions (constellation "2026-07") (workspace "stage2-e2e"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.2s :dt 0.005s :sample-rate 200Hz)
  (part "hot"
    :kind solid :geometry (box 0.05m 0.05m 0.05m)
    :material "AISI-304" :query-temp 300K :physics (thermal) :fidelity lumped)
  (part "cold"
    :kind solid :geometry (box 0.05m 0.05m 0.05m)
    :material "AA6061" :query-temp 300K :physics (thermal) :fidelity lumped)
  (interface "joint_tim"
    :kind thermal-contact :a "hot" :b "cold"
    :card "AISI-304" :family "thermal-conductance" :area 0.0025m^2)
  (source "heater" :part "hot" :port "thermal" :history (constant 500W))
  (probe "hot_temp" :kind thermocouple :target "hot" :sample-rate 200Hz)
  (probe "hot_cross" :kind timing :target "hot" :sample-rate 200Hz :threshold 300.05K :edge rising)
)"#;

const HEATED_BODY: &str = r#"(assembly "horizon_heater"
  (version 1)
  (units "SI")
  (seed 0x31)
  (versions (constellation "2026-07") (workspace "horizon-regression"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.01025s :dt 0.003s :sample-rate 333.3333333333333Hz)
  (part "body"
    :kind solid :geometry (box 0.1m 0.1m 0.1m)
    :material "fixture" :query-temp 300K :physics (thermal) :fidelity lumped)
  (source "heater" :part "body" :port "thermal" :history (constant 500W))
  (probe "temperature" :kind thermocouple :target "body" :sample-rate 333.3333333333333Hz)
)"#;

#[test]
fn transient_horizon_uses_accepted_time_and_caps_the_final_step() {
    // rho * volume * cp = 500 J/K, so 500 W gives exactly 1 K/s.
    let packs = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    for (horizon, history) in [
        (0.01025, "(constant 500W)"), // rounding the count used to stop early
        (0.011, "(constant 500W)"),   // rounding up used to overshoot
        (0.01025, "(step :t 0.004s :before 500W :after 500W)"),
    ] {
        // Equal levels isolate source-knot negotiation from the heat law.
        let src = HEATED_BODY
            .replace("0.01025s", &format!("{horizon}s"))
            .replace("(constant 500W)", history);
        let ledger = Ledger::open(":memory:").unwrap();
        let (out, _) = run_assembly(
            &ledger,
            src.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .expect("complete requested horizon");
        assert_eq!(out.status, SolveRunStatus::Completed);
        let receipt = read_report_receipt(&ledger, &out.stages[3].receipt);
        let trace = read_report_receipt(&ledger, json_str_field(&receipt, "trace_artifact"));
        let times: Vec<f64> = trace
            .split("\"times_s\":[")
            .nth(1)
            .unwrap()
            .split(']')
            .next()
            .unwrap()
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(times[0], 0.0);
        assert_eq!(*times.last().unwrap(), horizon, "retained times {times:?}");
        assert!(
            times
                .windows(2)
                .all(|w| { w[1] > w[0] && w[1] - w[0] <= 0.003 * (1.0 + 8.0 * f64::EPSILON) })
        );
        if history.starts_with("(step") {
            assert!(times.len() > 5, "source knots must shorten accepted steps");
        } else {
            assert_eq!(times.len(), 5);
        }
        let final_temperature: f64 = trace
            .rsplit("\"temperature_k\":")
            .next()
            .unwrap()
            .split('}')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!((final_temperature - (300.0 + horizon)).abs() < 1.0e-11);
    }
}

/// Bead vr9rw: a transient probe is read at its declared `:sample-rate`, on the time plan's step.
#[test]
fn a_probe_reads_at_its_declared_rate_and_refuses_one_the_steps_cannot_hit() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let extra = r#"  (probe "slow_temp" :kind thermocouple :target "slider" :sample-rate 200Hz :time-constant 0.005s)
  (probe "slow_pos" :kind field-quantity :target "slider" :sample-rate 200Hz :quantity "position" :dims (1 0 0 0 0 0))
"#;
    let marker = "  (probe \"slider_temp\"";
    let src = SLIDER_ASSEMBLY.replace(marker, &format!("{extra}{marker}"));
    assert_ne!(src, SLIDER_ASSEMBLY);
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("200 Hz probes on a 1 ms plan run");
    assert_eq!(out.status, SolveRunStatus::Completed);
    let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let pj = exp.probe_series_json.as_deref();
    // 0.05 s at 1 ms: 51 samples at 1000 Hz, every fifth of them (11) at 200 Hz, lag included.
    for (fast, slow) in [("slider_temp", "slow_temp"), ("slider_pos", "slow_pos")] {
        let (f, s) = (
            extract_probe_values(pj, fast),
            extract_probe_values(pj, slow),
        );
        assert_eq!((f.len(), s.len()), (51, 11), "{fast}");
        let every_fifth: Vec<f64> = f.iter().step_by(5).copied().collect();
        assert_eq!(s, every_fifth, "{slow}");
    }
    for (rate, words) in [
        ("3000Hz", "faster than the time plan's step rate"),
        ("300Hz", "not a whole number"),
    ] {
        let bad = SLIDER_ASSEMBLY.replace(
            "(probe \"slider_pos\" :kind field-quantity :target \"slider\" :sample-rate 1000Hz",
            &format!(
                "(probe \"slider_pos\" :kind field-quantity :target \"slider\" :sample-rate {rate}"
            ),
        );
        assert_ne!(bad, SLIDER_ASSEMBLY);
        let e = run_assembly(
            &Ledger::open(":memory:").unwrap(),
            bad.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .expect_err("a rate the steps cannot hit refuses");
        assert_eq!(
            (e.code, e.stage),
            ("cli-assembly-probe-rate", Some("probe"))
        );
        assert!(
            e.what.contains("`slider_pos`") && e.what.contains(words),
            "{}",
            e.what
        );
    }
    // A source knot at 4 ms moves the 3 ms steps after it off the 6 ms grid of a 1/(2 dt) probe.
    let fixture = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    let knotted = HEATED_BODY
        .replace(
            "(constant 500W)",
            "(step :t 0.004s :before 500W :after 500W)",
        )
        .replace(
            ":target \"body\" :sample-rate 333.3333333333333Hz",
            ":target \"body\" :sample-rate 166.66666666666666Hz",
        );
    assert!(knotted.contains("(step :t 0.004s") && knotted.contains("166.66666666666666Hz"));
    let e = run_assembly(
        &Ledger::open(":memory:").unwrap(),
        knotted.as_bytes(),
        &fixture,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("a knot-shifted grid refuses");
    assert_eq!(e.code, "cli-assembly-probe-rate");
    assert!(e.what.contains("is not a step of this run"), "{}", e.what);
}

#[test]
fn transient_step_limit_refuses_instead_of_publishing_a_truncated_run() {
    let packs = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    let src = HEATED_BODY.replace(":dt 0.003s", ":dt 0.00000001s");
    let ledger = Ledger::open(":memory:").unwrap();
    let refusal = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("the whole horizon exceeds the accepted-step limit");
    assert_eq!(refusal.code, "cli-assembly-step-limit");
}

const OSCILLATOR_ASSEMBLY: &str = r#"(assembly "harmonic_oscillator"
  (version 1)
  (units "SI")
  (seed 0x22)
  (versions (constellation "2026-07") (workspace "stage2-e2e"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded)
  (environment earth-lab-air)
  (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz)
  (part "mass"
    :kind rigid-body :geometry (box 0.1m 0.05m 0.05m)
    :material "AISI-304" :query-temp 293.15K :physics (mechanics) :fidelity lumped)
  (joint "spring_damper"
    :kind prismatic :parent root :child "mass"
    :axis (1.0 0.0 0.0) :damping 4N*s/m :stiffness 200N/m)
  (analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)
)"#;

fn json_number_field(json: &str, key: &str) -> f64 {
    let needle = format!("\"{key}\":");
    json.split(&needle)
        .nth(1)
        .and_then(|rest| rest.split([',', '}', ']']).next())
        .unwrap_or_else(|| panic!("missing number `{key}` in {json}"))
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("bad number `{key}` in {json}: {e}"))
}

fn retained_transient_trace(ledger: &Ledger, run_receipt: &str) -> (String, Vec<f64>) {
    let receipt = read_report_receipt(ledger, run_receipt);
    let trace = read_report_receipt(ledger, json_str_field(&receipt, "trace_artifact"));
    let times = trace
        .split("\"times_s\":[")
        .nth(1)
        .unwrap()
        .split(']')
        .next()
        .unwrap()
        .split(',')
        .map(|value| value.parse().unwrap())
        .collect();
    (trace, times)
}

fn adaptive_oscillator_source(relative_tol: f64, sample_rate_hz: u32, horizon_s: f64) -> String {
    OSCILLATOR_ASSEMBLY
        .replace(
            "(time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz)",
            &format!(
                "(time-plan :horizon {horizon_s}s :dt-initial 0.1s :dt-min 0.000000001s \
                 :dt-max 0.1s :relative-tol {relative_tol} :order 2 \
                 :sample-rate {sample_rate_hz}Hz)"
            ),
        )
        .replace(
            "  (analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)",
            &format!(
                r#"  (source "load" :part "mass" :port "mechanics" :history (constant 10N))
  (probe "position" :kind field-quantity :target "mass" :sample-rate {sample_rate_hz}Hz
    :quantity "position" :dims (1 0 0 0 0 0))"#
            ),
        )
}

#[test]
fn adaptive_heating_hits_mixed_rate_samples_source_events_and_nonmultiple_horizon() {
    // C = 500 J/K. A 500 -> 1000 W step at 0.115 s has a piecewise-exact solution.
    let packs = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    let src = HEATED_BODY
        .replace(
            "(time-plan :horizon 0.01025s :dt 0.003s :sample-rate 333.3333333333333Hz)",
            "(time-plan :horizon 0.31s :dt-initial 0.1s :dt-min 0.000000001s \
             :dt-max 0.1s :relative-tol 0.000001 :order 1 :sample-rate 20Hz)",
        )
        .replace(
            "(constant 500W)",
            "(step :t 0.115s :before 500W :after 1000W)",
        )
        .replace(
            r#"(probe "temperature" :kind thermocouple :target "body" :sample-rate 333.3333333333333Hz)"#,
            r#"(probe "temperature" :kind thermocouple :target "body" :sample-rate 30Hz)
  (probe "temperature20" :kind thermocouple :target "body" :sample-rate 20Hz)"#,
        );
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("adaptive heating crosses source events and both sample clocks");
    assert_eq!(out.status, SolveRunStatus::Completed);
    let (trace, times) = retained_transient_trace(&ledger, &out.stages[3].receipt);
    assert_eq!((times[0], *times.last().unwrap()), (0.0, 0.31));
    assert!(times.windows(2).all(|pair| pair[1] > pair[0]));
    assert!(times.iter().any(|time| (*time - 0.115).abs() < 1.0e-14));
    // 6 * (1/20) and 9 * (1/30) differ by one ulp. They must share one endpoint.
    assert_eq!(
        times
            .iter()
            .filter(|time| (**time - 0.3).abs() < 1.0e-14)
            .count(),
        1,
        "coincident sample clocks must not create an unbisectable interval: {times:?}"
    );
    let final_temperature: f64 = trace
        .rsplit("\"temperature_k\":")
        .next()
        .unwrap()
        .split('}')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!((final_temperature - 300.505).abs() < 2.0e-11);
    let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    for (probe, rate, count) in [("temperature", 30.0, 10), ("temperature20", 20.0, 7)] {
        let values = extract_probe_values(exp.probe_series_json.as_deref(), probe);
        assert_eq!(
            values.len(),
            count,
            "{probe} must include only its own sample ticks"
        );
        for (index, actual) in values.iter().enumerate() {
            let t = index as f64 / rate;
            let expected = 300.0 + t.min(0.115) + 2.0 * (t - 0.115).max(0.0);
            assert!(
                (actual - expected).abs() < 2.0e-11,
                "{probe} at {t}: {actual} != {expected}"
            );
        }
    }
    let window = exp.window_ledger_json.as_deref().unwrap();
    assert_eq!(
        json_number_field(window, "steps") as usize,
        2 * (times.len() - 1)
    );
    assert!((json_number_field(window, "duration_s") - 0.31).abs() < 1.0e-14);
}

#[test]
fn adaptive_oscillator_tolerance_refines_the_analytic_step_response() {
    // m = 2 kg, c = 4 N*s/m, k = 200 N/m, with a constant 10 N load from rest.
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let mut results = Vec::new();
    for relative_tol in [0.01, 0.00001] {
        let src = adaptive_oscillator_source(relative_tol, 8, 1.0);
        let ledger = Ledger::open(":memory:").unwrap();
        let (out, _) = run_assembly(
            &ledger,
            src.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .expect("adaptive forced oscillator completes");
        assert_eq!(out.status, SolveRunStatus::Completed);
        let (_, times) = retained_transient_trace(&ledger, &out.stages[3].receipt);
        assert_eq!((times[0], *times.last().unwrap()), (0.0, 1.0));
        assert!(times.windows(2).all(|pair| pair[1] > pair[0]));
        let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
        let values = extract_probe_values(exp.probe_series_json.as_deref(), "position");
        assert_eq!(values.len(), 9, "8 Hz samples through one second");
        let omega = 99.0_f64.sqrt();
        let mut max_error = 0.0_f64;
        for (index, actual) in values.iter().enumerate() {
            let t = index as f64 / 8.0;
            let exact = 0.05 * (1.0 - (-t).exp() * ((omega * t).cos() + (omega * t).sin() / omega));
            max_error = max_error.max((actual - exact).abs());
        }
        // The page names the crest, 0.0805 m; the last value is 0.0668 m. Of the nine sample times
        // the exact response is highest at 0.375 s, by 0.002 m, far more than the tight run's error.
        if relative_tol < 0.001 {
            let shown = page(&ledger, out.stages[5].op_id);
            let course = shown.split("\"over_time\": [").nth(1).unwrap();
            let crest = course.split("\"maximum\":").nth(1).unwrap();
            let time = json_number_field(crest, "time_s");
            assert!((time - 0.375).abs() < 1.0e-9, "{course}");
            assert_eq!(json_number_field(crest, "value"), values[3], "{course}");
        }
        let window = exp.window_ledger_json.as_deref().unwrap();
        let intervals = times.len() - 1;
        assert_eq!(json_number_field(window, "steps") as usize, 2 * intervals);
        results.push((intervals, max_error));
    }
    let (loose, tight) = (results[0], results[1]);
    assert!(
        tight.0 > loose.0,
        "tighter tolerance must do more work: {results:?}"
    );
    assert!(
        loose.1 > 1.0e-6,
        "the fixture must exercise truncation error"
    );
    assert!(
        tight.1 < 0.25 * loose.1,
        "tight tolerance must improve accuracy: {results:?}"
    );
    assert!(
        tight.1 < 1.0e-4,
        "tight solution must match the analytic response: {results:?}"
    );
}

#[test]
fn adaptive_qoi_refinement_bisects_the_actual_nominal_intervals() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    // Output ticks already cap every nominal interval below dt_initial / 2.
    // Merely reducing that cap would reproduce the nominal grid and claim zero error.
    let src = adaptive_oscillator_source(0.001, 100, 0.5).replace(
        "\n)",
        "\n  (requirement \"position_cap\" :probe \"position\" :stat max \
         :relation at-most :limit 0.2m)\n)",
    );
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("adaptive QoI comparison completes");
    assert_eq!(out.status, SolveRunStatus::Completed);
    let (_, times) = retained_transient_trace(&ledger, &out.stages[3].receipt);
    assert!(
        times
            .windows(2)
            .all(|pair| pair[1] - pair[0] <= 0.01 + 1.0e-14)
    );
    let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let budget = exp.qoi_budget_json.as_deref().unwrap();
    let half_run = budget
        .split("\"label\":\"step_halving\"")
        .nth(1)
        .unwrap()
        .split('}')
        .next()
        .unwrap();
    assert_eq!(json_str_field(half_run, "status"), "ok", "{budget}");
    let refined_intervals = json_number_field(half_run, "steps") as usize;
    assert!(
        refined_intervals >= 2 * (times.len() - 1),
        "every actual nominal interval must be bisected: {budget}"
    );
    let discretization = budget
        .split("\"kind\":\"discretization\"")
        .nth(1)
        .unwrap()
        .split('}')
        .next()
        .unwrap();
    assert_eq!(
        json_str_field(discretization, "state"),
        "measured",
        "{budget}"
    );
    assert!(
        json_number_field(discretization, "value") > 1.0e-9,
        "a real refinement of this oscillator must expose nonzero discretization error: {budget}"
    );
}

#[test]
fn assembly1_thermo_mech_slider_runs_explains_and_resumes_at_every_stage() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let fresh_ledger = Ledger::open(":memory:").unwrap();
    let (fresh, prog) = run_assembly(
        &fresh_ledger,
        SLIDER_ASSEMBLY.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.25),
        AssemblyCancelPlan::default(),
    )
    .expect("slider runs cleanly");
    assert_eq!(fresh.status, SolveRunStatus::Completed);
    assert_eq!(
        (fresh.stages.len(), fresh.prior_stages, prog.len()),
        (6, 0, 6)
    );
    let report_json = read_report_receipt(&fresh_ledger, &fresh.stages[5].receipt);
    let pkg_root = json_str_field(&report_json, "package_root");
    let plan_hash = json_str_field(&report_json, "plan_hash");
    assert_eq!(plan_hash.len(), 64);
    check_retained_package(&fresh_ledger, fresh.stages[5].op_id, pkg_root);
    // The page names the card, the numbers taken from it and who gives them. A run resumed
    // below has to write the same page.
    let steel = &packs.materials()[0];
    let shown = page(&fresh_ledger, fresh.stages[5].op_id);
    for words in [
        "\"region\": \"slider\"".to_owned(),
        format!("{}; card {}", steel.identity(), steel.card().to_hex()),
        "\"thermal_conductivity\": \"not read from this card\"".to_owned(),
        "\"specific_heat\": \"500 J/(kg K) at 293.15 K\"".to_owned(),
        "\"density\": \"8000 kg/m^3 at 293.15 K\"".to_owned(),
        "asm-rho".to_owned(),
        "asm-cp".to_owned(),
        format!("pack {}\"", steel.root().to_hex()),
    ] {
        assert!(shown.contains(&words), "missing `{words}` in {shown}");
    }

    let run_id = SolveRunId::parse_hex(&fresh.run).unwrap();
    let explained = explain_assembly_run(&fresh_ledger, run_id).expect("explain succeeds");
    assert_eq!(explained.stages_completed, 6);
    assert_eq!(explained.plan_hash.as_deref(), Some(plan_hash));
    assert!(
        explained
            .lowering_receipt_json
            .as_deref()
            .unwrap()
            .contains("frankensim.lowering_receipt.v1")
    );
    // The ledger's lowering receipt is the one the lower stage's receipt names.
    let lower = &fresh.stages[1];
    assert_eq!(lower.stage, "lower");
    let stage_json = read_report_receipt(&fresh_ledger, &lower.receipt);
    let receipt = explained.lowering_receipt_json.as_deref().unwrap();
    let artifact = hash_bytes(receipt.as_bytes()).to_hex();
    assert_eq!(json_str_field(&stage_json, "lowering_artifact"), artifact);
    let receipt_hash = json_str_field(receipt, "receipt_hash");
    let named = json_str_field(&stage_json, "lowering_receipt_hash");
    assert_eq!(named, receipt_hash);
    let explained_hash = explained.lowering_receipt_hash.as_deref();
    assert_eq!(explained_hash, Some(receipt_hash));
    assert!(explained.plan_json.as_deref().unwrap().contains(plan_hash));
    assert!(explained.causalization_audit_json.is_some());
    assert!(
        explained
            .window_ledger_json
            .as_deref()
            .unwrap()
            .contains("frankensim.window_ledger.v1")
    );

    // Kill and resume at EVERY stage boundary 0..=4 and assert exact final report parity.
    for kill_stage in [
        AssemblyStage::Admit,
        AssemblyStage::Lower,
        AssemblyStage::Plan,
        AssemblyStage::Run,
        AssemblyStage::Probe,
    ] {
        let ledger = Ledger::open(":memory:").unwrap();
        let mut clk = step_clock(0.25);
        let plan = AssemblyCancelPlan {
            cancel_after: Some(kill_stage),
            cancel_pre_publish: None,
        };
        let err = run_assembly(
            &ledger,
            SLIDER_ASSEMBLY.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut clk,
            plan,
        )
        .expect_err("cancelled after stage");
        assert_eq!(err.code, "cli-solve-cancelled");
        let before = ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap();
        let partial = explain_assembly_run(&ledger, run_id).expect("read sealed prefix");
        assert_eq!(
            ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap(),
            before
        );
        if kill_stage as usize >= AssemblyStage::Lower as usize {
            assert_eq!(partial.lowering_receipt_hash.as_deref(), Some(receipt_hash));
            assert_eq!(partial.lowering_receipt_json.as_deref(), Some(receipt));
        }
        let (resumed, _) =
            resume_assembly(&ledger, run_id, &mut clk, AssemblyCancelPlan::default())
                .expect("resume completes");
        assert_eq!(resumed.status, SolveRunStatus::Completed);
        assert_eq!(resumed.prior_stages as usize, kill_stage as usize + 1);
        assert_eq!(
            resumed.stages.last().unwrap().receipt,
            fresh.stages[5].receipt
        );
    }
}

#[test]
fn assembly2_two_body_thermal_with_interface_card_and_timing_probe() {
    let iface = thermal_interface_pack(20.0);
    let packs = CardPackSet::admit(vec![
        material_pack("AISI-304", 8000.0, 500.0, 193.0e9),
        material_pack("AA6061", 2700.0, 900.0, 69.0e9),
        iface,
    ])
    .unwrap();
    let iface_card_hex = packs.interfaces()[0].card().to_hex();
    let src =
        TWO_BODY_THERMAL.replace(":card \"AISI-304\"", &format!(":card \"{iface_card_hex}\""));
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("two-body thermal runs");
    assert_eq!(out.status, SolveRunStatus::Completed);
    assert_eq!(out.stages.len(), 6);
    let probe_receipt = read_report_receipt(&ledger, &out.stages[4].receipt);
    let series_h =
        ContentHash::from_hex(json_str_field(&probe_receipt, "series_artifact")).unwrap();
    let series_json = String::from_utf8(ledger.get_artifact(&series_h).unwrap().unwrap()).unwrap();
    assert!(
        series_json.contains("\"name\":\"hot_temp\"")
            && series_json.contains("\"name\":\"hot_cross\"")
    );
    let shown = page(&ledger, out.stages[5].op_id);
    // A thermocouple has a course; a timing probe holds one instant and has none.
    let course = shown.split("\"over_time\": [").nth(1).unwrap();
    let course = course.split("\n  ],").next().unwrap();
    assert!(course.contains("\"hot_temp\""), "{course}");
    assert!(!course.contains("hot_cross"), "{course}");
    for words in [
        "\"region\": \"hot\"",
        "\"region\": \"cold\"",
        "\"region\": \"interface joint_tim\"",
        "\"other_values\": [\"thermal conductance 20 W/K at 300.00 K",
        "contact-g; pack ",
    ] {
        assert!(shown.contains(words), "missing `{words}` in {shown}");
    }
    // 500 W into 500 J/K raises T by ~1 K/s -> crosses 300.05 K well before 0.2 s!
    assert!(
        !series_json
            .contains("\"name\":\"hot_cross\",\"kind\":\"timing\",\"unit\":\"s\",\"count\":0")
    );
    let report_json = read_report_receipt(&ledger, &out.stages[5].receipt);
    check_retained_package(
        &ledger,
        out.stages[5].op_id,
        json_str_field(&report_json, "package_root"),
    );
}

#[test]
fn voxel_flow_deadline_and_resume_keep_explain_free_of_solver_work() {
    use fs_lbm::conjugate::FLOW_SWEEP;
    thread_local! {
        static ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let src = include_bytes!("../../../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim");
    let packs = CardPackSet::admit(vec![RawCardPack {
        kind: CardPackKind::Material,
        source: "aluminum".into(),
        bytes: include_bytes!(
            "../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"
        )
        .to_vec(),
        expect: None,
    }])
    .unwrap();
    FLOW_SWEEP.set(Some(|n, _| {
        if n == 0 {
            ENTRIES.set(ENTRIES.get() + 1);
        }
    }));
    let run = |db: &Ledger, after| {
        run_assembly(
            db,
            src,
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan {
                cancel_after: after,
                cancel_pre_publish: None,
            },
        )
    };
    let db = Ledger::open(":memory:").unwrap();
    let (fresh, _) = run(&db, None).unwrap();
    let id = SolveRunId::parse_hex(&fresh.run).unwrap();
    let total = ENTRIES.get();
    assert!(total > 1, "nominal and verification flow solves expected");
    let baseline = explain_assembly_run(&db, id).unwrap();
    // G1. At t=0 the plate drives two parallel half-cell conductances,
    // one through the air strip and one through the solid fin.
    let power = extract_probe_values(baseline.probe_series_json.as_deref(), "base_power");
    let half_dz = 0.0113 / (2.0 * 8.0);
    let initial_w = 0.090 * (0.00093 * 0.02514 + 0.00043 * 200.0) * 22.0 / half_dz;
    assert_eq!(power.len(), 11);
    assert!((power[0] - initial_w).abs() < 1e-10, "{power:?}");
    assert!(power[1..].iter().all(|&q| q > 0.0 && q < power[0]));
    assert!(power[10] < power[1], "expected a falling start-up load");
    let receipt = baseline.lowering_receipt_json.as_deref().unwrap();
    assert!(receipt.contains("fin_alloy_k"));
    assert!(!receipt.contains("solid.thermal_conductivity"));
    // Explain annotates extra runs with measured wall time. Compare the
    // complete budget as stored, before attaching those live metrics.
    let budget = |ledger: &Ledger, op| retained_output(ledger, op, "assembly-qoi-budget");
    let probe = AssemblyStage::Probe as usize;
    let expected_budget = budget(&db, fresh.stages[probe].op_id);
    assert_eq!(ENTRIES.get(), total);
    for stage in [
        AssemblyStage::Lower,
        AssemblyStage::Plan,
        AssemblyStage::Run,
    ] {
        let db = Ledger::open(":memory:").unwrap();
        ENTRIES.set(0);
        assert_eq!(
            run(&db, Some(stage)).unwrap_err().code,
            "cli-solve-cancelled"
        );
        assert_eq!(ENTRIES.get(), 1);
        let ops = db.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap();
        let prefix = explain_assembly_run(&db, id).unwrap();
        assert_eq!(prefix.stages_completed, stage as usize + 1);
        assert_eq!(ENTRIES.get(), 1, "{stage:?} explain ran SIMPLE");
        assert_eq!(
            ops,
            db.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap()
        );
        let (resumed, _) =
            resume_assembly(&db, id, &mut step_clock(0.1), AssemblyCancelPlan::default()).unwrap();
        assert_eq!(resumed.status, SolveRunStatus::Completed);
        let result = explain_assembly_run(&db, id).unwrap();
        assert_eq!(
            result.probe_series_json, baseline.probe_series_json,
            "{stage:?}"
        );
        assert_eq!(
            budget(&db, result.stages[probe].1),
            expected_budget,
            "{stage:?}"
        );
        assert_eq!(ENTRIES.get(), total + 1, "{stage:?} one reconstruction");
    }
    FLOW_SWEEP.set(None);
}

#[test]
fn oscillator_velocity_limit_reverses_on_lighter_device_after_refinement() {
    let pack = RawCardPack {
        kind: CardPackKind::Material,
        source: "steel".into(),
        bytes: include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        )
        .to_vec(),
        expect: None,
    };
    let packs = CardPackSet::admit(vec![pack]).unwrap();
    let base = include_str!("../../../examples/assemblies/forced_oscillator.fsim");
    // Independent G2 oracle for the exact step from rest, per newton.
    let gain = |mass: f64| {
        let beta = 4.0 / (2.0 * mass);
        let w = (200.0 / mass - beta * beta).sqrt();
        let decay = (-beta * 0.05).exp();
        let (s, c) = (w * 0.05).sin_cos();
        (
            (1.0 - decay * (c + beta * s / w)) / 200.0,
            decay * s / (mass * w),
        )
    };
    let binding = 0.32 / gain(1.95).1;
    for length in [0.099, 0.100, 0.101] {
        let m = 7800.0 * length * 0.05 * 0.05;
        let (x, v) = gain(m);
        for load in [binding, 13.5] {
            let mut prev = (f64::INFINITY, f64::INFINITY);
            for dt in [0.001, 0.0005] {
                let source = base
                    .replace("(box 0.1m ", &format!("(box {length}m "))
                    .replace("(constant 10N)", &format!("(constant {load:.17}N)"))
                    .replace(":dt 0.001s", &format!(":dt {dt}s"));
                let db = Ledger::open(":memory:").unwrap();
                let (out, _) = run_assembly(
                    &db,
                    source.as_bytes(),
                    &packs,
                    AssemblyAnalysisMode::Transient,
                    &mut step_clock(0.01),
                    AssemblyCancelPlan::default(),
                )
                .unwrap();
                let exp =
                    explain_assembly_run(&db, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
                let last = |key| {
                    *extract_probe_values(exp.probe_series_json.as_deref(), key)
                        .last()
                        .unwrap()
                };
                let (pos, vel) = (last("mass_pos"), last("mass_vel"));
                let errors = ((pos - load * x).abs(), (vel - load * v).abs());
                let margin = 0.32 - vel;
                let case = format!(
                    "dt={dt} m={m} F={load} x={pos} v={vel} margin={margin} errors={errors:?}"
                );
                assert!(errors.0 < 3e-7 && errors.1 < 3e-6, "{case}");
                assert!(errors.0 < 0.4 * prev.0 && errors.1 < 0.4 * prev.1, "{case}");
                prev = errors;
                if load == 13.5 || length != 0.100 {
                    assert!(margin.abs() > errors.1, "{case}");
                    assert_eq!(margin < 0.0, load == binding && length < 0.100, "{case}");
                }
            }
        }
    }
}

/// A step load of 10 N on 1.95 kg, 200 N/m and 4 N s/m swings to F/k (1 + exp(-pi zeta / sqrt(1 - zeta^2)))
/// before it settles. A probe read twice a second never sees that peak. What it misses is a known error,
/// so a limit between the two values is not called kept.
#[test]
fn a_peak_between_the_samples_of_a_slow_probe_counts_as_a_known_error() {
    let pack = RawCardPack {
        kind: CardPackKind::Material,
        source: "steel".into(),
        bytes: include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        )
        .to_vec(),
        expect: None,
    };
    let packs = CardPackSet::admit(vec![pack]).unwrap();
    let zeta = 4.0 / (2.0 * (200.0_f64 * 1.95).sqrt());
    let peak = 0.05 * (1.0 + (-std::f64::consts::PI * zeta / (1.0 - zeta * zeta).sqrt()).exp());
    let base = include_str!("../../../examples/assemblies/forced_oscillator.fsim")
        .replace(":horizon 0.05s", ":horizon 2.0s")
        .replace(":limit 0.06m", ":limit 0.07m");
    let read = |rate: &str| {
        let budget = run_budget(&packs, &base.replace("1000Hz", rate));
        let term = budget.split("\"kind\":\"discretization\"").nth(1).unwrap();
        (
            json_number_field(&budget, "nominal"),
            json_number_field(term, "value"),
            json_number_field(&budget, "decision_headroom"),
            budget,
        )
    };
    let (every, error, room, text) = read("1000Hz");
    assert!((every - peak).abs() < 1e-5, "{every} {peak}");
    assert!(error < 1e-5 && room > 0.016, "{error} {room}");
    assert!(!text.contains("between the samples"), "{text}");

    let (seen, error, room, text) = read("2Hz");
    assert!(seen < 0.066 && peak > 0.086, "{seen} {peak}");
    assert!(
        (seen + error - peak).abs() < 1e-5,
        "{seen} + {error}, {peak}"
    );
    assert!(text.contains("between the samples of the probe"), "{text}");
    // 0.07 m lies between what was read and what happened: the known errors reach across it.
    assert_eq!(room, 0.0, "{text}");

    // With every other error declared, that limit was called kept.
    let declared = base.replace("1000Hz", "2Hz").replace(
        "\n  (requirement \"mode1_freq\"",
        "\n  (envelope geometry :part \"mass\" :axis lx :half-width 0.0001m :source \"drawing\")\
         \n  (envelope boundary-conditions :target \"load\" :half-width 0.1N :source \"load cell\")\
         \n  (envelope measurement :probe \"mass_pos\" :half-width 0.0001m :source \"laser\")\
         \n  (envelope model-form :probe \"mass_pos\" :half-width 0.0005m :source \"test\")\
         \n  (requirement \"mode1_freq\"",
    );
    let budget = run_budget(&packs, &declared);
    assert!(budget.contains("\"unmeasured_terms\":[]"), "{budget}");
    assert!(budget.contains("\"outcome\":\"indeterminate\""), "{budget}");
}

#[test]
fn assembly3_oscillator_modal_harmonic_analytic_and_stationary_equilibrium() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    // m = 8000 * 0.1 * 0.05 * 0.05 = 2.0 kg, k = 200 N/m, c = 4 N*s/m
    // => omega_n = sqrt(k/m) = 10 rad/s, zeta = c / (2 sqrt(k m)) = 0.1
    let ledger = Ledger::open(":memory:").unwrap();
    let (modal, _) = run_assembly(
        &ledger,
        OSCILLATOR_ASSEMBLY.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Modal,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("modal runs");
    assert_eq!(modal.status, SolveRunStatus::Completed);
    let probe_r = read_report_receipt(&ledger, &modal.stages[4].receipt);
    let series_h = ContentHash::from_hex(json_str_field(&probe_r, "series_artifact")).unwrap();
    let series = String::from_utf8(ledger.get_artifact(&series_h).unwrap().unwrap()).unwrap();
    let expected_fn = (10.0 * (1.0_f64 - 0.01).sqrt()) / TAU;
    assert!(series.contains("modal.natural_rad_s") && series.contains("modal.damping_ratio"));
    // Check real computed damped frequency matches analytic sqrt(k/m*(1-zeta^2))/(2*pi) within 1%
    let freq_part = series
        .split("\"name\":\"modal.frequency_hz\"")
        .nth(1)
        .unwrap();
    let f_val: f64 = freq_part
        .split("\"final\":")
        .nth(1)
        .unwrap()
        .split(',')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        (f_val - expected_fn).abs() / expected_fn < 0.01,
        "modal f={f_val} expected {expected_fn}"
    );

    let (harm, _) = run_assembly(
        &ledger,
        OSCILLATOR_ASSEMBLY.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Harmonic,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("harmonic runs");
    assert_eq!(harm.status, SolveRunStatus::Completed);
    assert_ne!(harm.run, modal.run, "analysis mode enters run identity");

    // S2-B: Stationary converges on a lowered forced spring-mass (F = 10 N, k = 200 N/m =>
    // |x*| = F/k = 0.05 m, v* = 0; joint lowering attaches port `a` to child so e* = -F/k).
    let forced_osc = OSCILLATOR_ASSEMBLY.replace(
        "(analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)",
        "(source \"load\" :part \"mass\" :port \"mechanics\" :history (constant 10N))",
    );
    let (stat, _) = run_assembly(
        &ledger,
        forced_osc.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Stationary,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("stationary converges on lowered forced spring-mass under S2-B");
    assert_eq!(
        (stat.status, stat.stages.len()),
        (SolveRunStatus::Completed, 6)
    );
    let stat_probe_r = read_report_receipt(&ledger, &stat.stages[4].receipt);
    let stat_series_h =
        ContentHash::from_hex(json_str_field(&stat_probe_r, "series_artifact")).unwrap();
    let stat_series =
        String::from_utf8(ledger.get_artifact(&stat_series_h).unwrap().unwrap()).unwrap();
    let probe_final = |name: &str| -> f64 {
        let needle = format!("\"name\":\"{name}\"");
        stat_series
            .split(&needle)
            .nth(1)
            .unwrap_or_else(|| panic!("missing `{name}` in {stat_series}"))
            .split("\"final\":")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let stat_res = probe_final("stationary.residual_norm");
    let stat_ext = probe_final("stationary.state.joint.spring_damper.spring.state");
    let stat_vel = probe_final("stationary.state.mass.velocity_m_s");
    assert!(
        stat_res < 1.0e-10,
        "stationary residual too large: {stat_res}"
    );
    assert!(
        (stat_ext - (-10.0 / 200.0)).abs() < 1.0e-9,
        "expected e* = -F/k = -0.05 m, got {stat_ext}"
    );
    assert!(stat_vel.abs() < 1.0e-9, "expected v* = 0, got {stat_vel}");
    let stat_rep = read_report_receipt(&ledger, &stat.stages[5].receipt);
    let stat_pkg_root = json_str_field(&stat_rep, "package_root");
    check_retained_package(&ledger, stat.stages[5].op_id, stat_pkg_root);
}

#[test]
fn admit_refusals_probe_refusals_and_unknown_explain_fail_closed() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();

    // 1. Unknown clause on an otherwise valid assembly refuses at admit.
    let bad_src = OSCILLATOR_ASSEMBLY.replace(
        "(analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)",
        "(unknown-clause 1)",
    );
    let e_admit = run_assembly(
        &ledger,
        bad_src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("unknown clause refuses");
    assert_eq!(e_admit.code, "cli-assembly-admit");
    assert!(e_admit.what.contains("unknown assembly clause"));

    // 2. Missing material card refuses with cli-assembly-card-missing.
    let empty_packs = CardPackSet::empty();
    let e_card = run_assembly(
        &ledger,
        SLIDER_ASSEMBLY.as_bytes(),
        &empty_packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("missing card refuses");
    assert_eq!(e_card.code, "cli-assembly-card-missing");

    // 3. Unsupported probe (thermocouple on mechanics-only mass & microphone) refuses explicitly with zero fabricated values.
    let bad_probe_src = OSCILLATOR_ASSEMBLY.replace(
        "(analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)",
        "(probe \"bogus_tc\" :kind thermocouple :target \"mass\" :sample-rate 1000Hz)",
    );
    let e_probe = run_assembly(
        &ledger,
        bad_probe_src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("thermocouple on non-thermal part refuses");
    assert_eq!(
        (e_probe.code, e_probe.stage),
        ("cli-assembly-probe-unsupported", Some("probe"))
    );
    assert!(e_probe.recorded_op.is_some());

    let mic_src = OSCILLATOR_ASSEMBLY.replace(
        "(analysis-options :harmonic-frequencies (1.0 2.0 5.0) :modal-max 4)",
        "(probe \"mic1\" :kind microphone :target \"mass\" :sample-rate 1000Hz)",
    );
    let e_mic = run_assembly(
        &ledger,
        mic_src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect_err("microphone targeting non-radiating mass refuses");
    assert_eq!(e_mic.code, "cli-assembly-lower");

    // 4. Explain on unknown run id refuses cleanly.
    let unk = SolveRunId::parse_hex(&hash_bytes(b"unknown-assembly-run").to_hex()).unwrap();
    assert_eq!(
        explain_assembly_run(&ledger, unk).unwrap_err().code,
        "cli-solve-unknown-run"
    );
}

#[test]
fn qoi_budget_measures_stated_card_corners_resumes_without_recompute_and_refuses_bad_dims_or_wall()
{
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let req_src = SLIDER_ASSEMBLY.replace(
        "\n)",
        "\n  (requirement \"t_lim\" :probe \"slider_temp\" :stat max :relation at-most :limit 310K)\n)",
    );
    let ledger = Ledger::open(":memory:").unwrap();
    let e_cancel = run_assembly(
        &ledger,
        req_src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan {
            cancel_after: Some(AssemblyStage::Probe),
            cancel_pre_publish: None,
        },
    )
    .expect_err("cancel after probe");
    assert_eq!(
        (e_cancel.code, e_cancel.stage),
        ("cli-solve-cancelled", Some("report"))
    );
    let run_id = SolveRunId::parse_hex(e_cancel.run.as_deref().unwrap()).unwrap();
    let before_qb = explain_assembly_run(&ledger, run_id)
        .unwrap()
        .qoi_budget_json
        .unwrap();
    let (resumed, _) = resume_assembly(
        &ledger,
        run_id,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .unwrap();
    assert_eq!(
        (resumed.status, resumed.prior_stages, resumed.stages.len()),
        (SolveRunStatus::Completed, 5, 1)
    );
    let after_qb = explain_assembly_run(&ledger, run_id)
        .unwrap()
        .qoi_budget_json
        .unwrap();
    assert_eq!(
        before_qb, after_qb,
        "resume restores retained qoi_budget without recomputing"
    );
    for needle in [
        "\"id\":\"t_lim\"",
        "\"outcome\":\"indeterminate\"",
        "\"kind\":\"parameters\",\"state\":\"measured\"",
        "\"kind\":\"discretization\",\"state\":\"measured\"",
        "\"kind\":\"roundoff\",\"state\":\"measured\"",
        "\"label\":\"param_corner_3\"",
        "\"wall_s\":",
        "conservative overlap with solver-algebraic",
    ] {
        assert!(
            after_qb.contains(needle),
            "missing `{needle}` in {after_qb}"
        );
    }
    assert!(!after_qb.contains(
        "\"kind\":\"parameters\",\"state\":\"measured\",\"value\":0.00000000000000000e0"
    ));
    let rep_rcpt = read_report_receipt(&ledger, &resumed.stages[0].receipt);
    let rep_json_h = ContentHash::from_hex(json_str_field(&rep_rcpt, "report_json")).unwrap();
    let rep_json = String::from_utf8(ledger.get_artifact(&rep_json_h).unwrap().unwrap()).unwrap();
    assert!(rep_json.contains("\"id\": \"t_lim\"") && rep_json.contains("QoI uncertainty budget"));

    let bad_dim = SLIDER_ASSEMBLY.replace(
        "\n)",
        "\n  (requirement \"bad_dim\" :probe \"slider_temp\" :stat max :relation at-most :limit 5m)\n)",
    );
    let e_dim = run_assembly(
        &ledger,
        bad_dim.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .unwrap_err();
    assert_eq!(
        (e_dim.code, e_dim.stage),
        ("cli-assembly-requirement", Some("probe"))
    );

    let tight_wall = req_src
        .replace("(wall 60s)", "(wall 1s)")
        .replace(":wall 60s", ":wall 1s");
    let mut n = 0usize;
    let (w_out, _) = run_assembly(
        &ledger,
        tight_wall.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut || {
            n += 1;
            if n <= 7 { 0.0 } else { 0.999_999_999 }
        },
        AssemblyCancelPlan::default(),
    )
    .unwrap();
    let w_qb = explain_assembly_run(&ledger, SolveRunId::parse_hex(&w_out.run).unwrap())
        .unwrap()
        .qoi_budget_json
        .unwrap();
    assert!(
        w_qb.contains("\"status\":\"budget_exceeded\"") && w_qb.contains("wall budget"),
        "{w_qb}"
    );
}

fn run_budget(packs: &CardPackSet, src: &str) -> String {
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .unwrap();
    explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap())
        .unwrap()
        .qoi_budget_json
        .unwrap()
}

fn claim_pack(
    chem: &str,
    prop: &str,
    value: f64,
    dims: Dims,
    unc: UncertaintyModel,
) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, chem);
    let mut c = claim(prop, value, dims, obs, chem);
    c.uncertainty = unc;
    claims.insert_claim(c).unwrap();
    pack_from_claims(chem, claims)
}

#[test]
fn shear_film_third_body_qoi_budget_handles_unstated_and_stated_viscosity() {
    let visc = Dims([-1, 1, -1, 0, 0, 0]);
    let zero = UncertaintyModel::HalfWidth {
        half_width: 0.0,
        confidence: 0.95,
    };
    let body = claim_pack("steel-exact", "density", 8000.0, DENSITY, zero);
    let src = r#"(assembly "shear_film_budget" (version 1) (units "SI") (seed 0x41)
  (versions (constellation "2026-07") (workspace "0h46c")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled) (environment earth-lab-air) (time-plan :horizon 0.05s :dt 0.005s :sample-rate 200Hz)
  (part "rotor" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) :material "steel-exact" :query-temp 300K :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (1m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "pad" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) :material "steel-exact" :query-temp 300K :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (interface "film" :kind shear-film :a "rotor" :b "pad" :fluid "test-oil" :gap 0.001m :fluid-at (T 300K) :area 0.01m^2)
  (probe "rotor_vel" :kind field-quantity :target "rotor" :sample-rate 200Hz :quantity "velocity-x" :dims (1 0 -1 0 0 0))
  (requirement "v_end" :probe "rotor_vel" :stat final :relation at-most :limit 0.95m/s))"#;
    let run_source = |source: &str, unc| {
        let p = CardPackSet::admit(vec![
            body.clone(),
            claim_pack("test-oil", "dynamic_viscosity", 2.0, visc, unc),
        ])
        .unwrap();
        run_budget(&p, source)
    };
    let run_with = |unc| run_source(src, unc);
    let u = run_with(UncertaintyModel::Unstated);
    assert!(
        u.contains("\"kind\":\"parameters\",\"state\":\"no-data\"")
            && u.contains("dynamic_viscosity"),
        "{u}"
    );
    let s = run_with(UncertaintyModel::HalfWidth {
        half_width: 0.5,
        confidence: 0.95,
    });
    assert!(
        s.contains("\"kind\":\"parameters\",\"state\":\"measured\"")
            && s.contains("dynamic_viscosity"),
        "{s}"
    );
    assert!(
        !s.contains(
            "\"kind\":\"parameters\",\"state\":\"measured\",\"value\":0.00000000000000000e0"
        ),
        "{s}"
    );
    // A source that prints "2.0 +- 0.5" without a confidence level still
    // decides: the range moves the answer, in step with its width, and the
    // report names what the source left out.
    let term = |half_width| {
        let budget = run_with(UncertaintyModel::Range {
            half_width,
            relative: false,
        });
        assert!(
            budget.contains("dynamic_viscosity (the source does not say how sure)"),
            "{budget}"
        );
        json_term_val(&budget, "parameters")
    };
    let (narrow, wide) = (term(0.25), term(0.5));
    assert!(narrow > 0.0 && wide > 1.5 * narrow, "{narrow} {wide}");
    assert_eq!(wide.to_bits(), json_term_val(&s, "parameters").to_bits());
    // The same cards, but the file says the rotor is PVC, or the oil ISO VG 46. Neither
    // card mentions a grade, so nothing is run on their values.
    let oil = claim_pack("test-oil", "dynamic_viscosity", 2.0, visc, UncertaintyModel::Unstated);
    let packs = CardPackSet::admit(vec![body.clone(), oil]).unwrap();
    for (said, graded, what) in [
        (
            ":query-temp 300K",
            ":query-at (T 300K grade-pvc 1)",
            "part:rotor: no source on this card mentions `grade-pvc`",
        ),
        (
            "(T 300K) :area",
            "(T 300K grade-iso-vg-46 1) :area",
            "interface:film: no source on this card mentions `grade-iso-vg-46`",
        ),
    ] {
        let refused = run_assembly(
            &Ledger::open(":memory:").unwrap(),
            src.replacen(said, graded, 1).as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .unwrap_err();
        assert_eq!(refused.code, "cli-assembly-lower");
        assert!(refused.what.contains(what), "{}", refused.what);
    }
}

#[test]
fn declared_envelopes_yield_determinate_pass_fail_and_indeterminate_on_drop() {
    let packs = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    let g_env =
        "\n  (envelope geometry :part \"body\" :axis lx :half-width 0.001m :source \"ISO 2768-m\")";
    let rest = "\n  (envelope boundary-conditions :target \"heater\" :half-width 5W :source \"PSU 1%\")\
                \n  (envelope measurement :probe \"temperature\" :half-width 0.0005K :source \"SPRT cal\")\
                \n  (envelope model-form :probe \"temperature\" :half-width 0.0005K :source \"Biot<0.01\")";
    let case =
        |extra: &str| run_budget(&packs, &HEATED_BODY.replace("\n)", &format!("{extra}\n)")));
    let pass = case(&format!(
        "{g_env}{rest}\n  (requirement \"t_lim\" :probe \"temperature\" :stat final :relation at-most :limit 305K)"
    ));
    for k in [
        "\"outcome\":\"pass\"",
        "\"unmeasured_terms\":[]",
        "\"kind\":\"geometry\",\"state\":\"measured\"",
        "\"kind\":\"boundary-conditions\",\"state\":\"measured\"",
        "\"kind\":\"measurement\",\"state\":\"measured\"",
        "\"kind\":\"model-form\",\"state\":\"measured\"",
        "\"label\":\"geom_corner_1\"",
        "\"label\":\"bc_corner_1\"",
        "omits O(eps^2) cross-category terms",
        "\"wall_s\":",
    ] {
        assert!(pass.contains(k), "missing `{k}` in {pass}");
    }
    assert!(
        !pass.contains(
            "\"kind\":\"geometry\",\"state\":\"measured\",\"value\":0.00000000000000000e0"
        )
    );
    assert!(!pass.contains(
        "\"kind\":\"boundary-conditions\",\"state\":\"measured\",\"value\":0.00000000000000000e0"
    ));
    let fail = case(&format!(
        "{g_env}{rest}\n  (requirement \"t_lim\" :probe \"temperature\" :stat final :relation at-most :limit 300.001K)"
    ));
    assert!(
        fail.contains("\"outcome\":\"fail\"") && fail.contains("\"unmeasured_terms\":[]"),
        "{fail}"
    );
    let ind = case(&format!(
        "{rest}\n  (requirement \"t_lim\" :probe \"temperature\" :stat final :relation at-most :limit 305K)"
    ));
    assert!(
        ind.contains("\"outcome\":\"indeterminate\"")
            && ind.contains("\"unmeasured_terms\":[\"geometry\"]"),
        "{ind}"
    );
}

#[test]
fn srm1453_slab_stationary_matches_closed_form_and_refuses_transient() {
    let b = include_bytes!("../../../examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let raw = RawCardPack {
        kind: CardPackKind::Material,
        source: "srm".into(),
        bytes: b.to_vec(),
        expect: None,
    };
    let p = CardPackSet::admit(vec![raw]).unwrap();
    let l = Ledger::open(":memory:").unwrap();
    let s = include_bytes!("../../../examples/assemblies/srm1453_slab.fsim");
    let (mut c, cp) = (step_clock(0.1), AssemblyCancelPlan::default());
    let mut r = |m| run_assembly(&l, s, &p, m, &mut c, cp);
    let e = r(AssemblyAnalysisMode::Transient).unwrap_err();
    assert_eq!(
        (e.code, e.what.contains("transient")),
        ("cli-assembly-fidelity-analysis", true)
    );
    let (out, _) = r(AssemblyAnalysisMode::Stationary).unwrap();
    // This surface supplies conductivity at the live mean of the faces.
    let shown = page(&l, out.stages[5].op_id);
    let words = "\"0.03354 W/(m K) at 297.15 K (reference value)\"";
    assert!(shown.contains(words), "{shown}");
    assert!(!shown.contains("\"over_time\""), "{shown}");
    let html = retained_output(&l, out.stages[5].op_id, "assembly-report-html");
    let html = String::from_utf8(l.get_artifact(&html).unwrap().unwrap()).unwrap();
    assert!(html.contains("<h2>1. Answer</h2>"));
    assert!(html.contains("slab_heat_limit: slab_heat_rate"), "{html}");
    assert!(html.contains("remain after allowing for the known errors"));
    let exp = explain_assembly_run(&l, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let ps = exp.probe_series_json.unwrap();
    let t = ps
        .split("\"slab_heat_rate\"")
        .nth(1)
        .unwrap()
        .split("\"final\":")
        .nth(1)
        .unwrap();
    let q: f64 = t.split(',').next().unwrap().parse().unwrap();
    let qr = (0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15) * (0.25 * 0.25 / 0.01343) * 20.0;
    assert!((q - qr).abs() / qr <= 1.0e-12 && ps.contains("stationary.residual_norm"));
    let qb = exp.qoi_budget_json.unwrap();
    for k in [
        "\"outcome\":\"pass\"",
        "\"unmeasured_terms\":[]",
        "\"kind\":\"discretization\",\"state\":\"negligible\"",
        "\"kind\":\"model-form\",\"state\":\"measured\"",
        "Independent face inputs",
        "covered by source",
    ] {
        assert!(qb.contains(k), "missing `{k}` in {qb}");
    }
    let s_str = std::str::from_utf8(s).unwrap();
    let run_src = |src: &str, packs: &CardPackSet, mode| {
        run_assembly(&l, src.as_bytes(), packs, mode, &mut step_clock(0.1), cp)
    };
    let budget_of = |src: &str| {
        let (o, _) = run_src(src, &p, AssemblyAnalysisMode::Stationary).unwrap();
        explain_assembly_run(&l, SolveRunId::parse_hex(&o.run).unwrap())
            .unwrap()
            .qoi_budget_json
            .unwrap()
    };
    let q_of = |a: &str, b: &str| budget_of(&s_str.replace(a, b));
    // Independent endpoint oracle for the known response, including the
    // declared 5 mW observation error. A cross-category sum misses 3.262 W.
    let k = 0.00111 - 0.0000424 * 41.0 + 0.000115 * 297.15;
    let hi = 1.015 * k * 0.2505_f64.powi(2) * 20.1 / 0.01318 + 0.005;
    let lo = 0.985 * k * 0.2495_f64.powi(2) * 19.9 / 0.01368 - 0.005;
    let width: f64 = [
        "geometry",
        "parameters",
        "boundary-conditions",
        "measurement",
    ]
    .iter()
    .map(|term| json_term_val(&qb, term))
    .sum();
    assert!(
        (qr + width - hi).abs() < 1e-11 && qr - width <= lo,
        "{lo} {hi} {qb}"
    );
    // The faces may lie 19.9 to 20.1 K apart while the source measured 20 K. What that can hide
    // follows from the averages it states on both sides, if conductivity never falls with warmth.
    // The slab's own average is the card's at the mean of the faces, 0.05 K off at most.
    let mean_k = |t: f64| 0.00111 - 0.0000424 * 41.0 + 0.000115 * t;
    let more = (20.0 * mean_k(313.0) * 1.015 - 4.25 * mean_k(293.0) * 0.985) / 15.75
        - 0.985 * mean_k(297.10);
    let less = 1.015 * mean_k(297.20)
        - (20.0 * mean_k(281.0) * 0.985 - 3.95 * mean_k(301.0) * 1.015) / 16.05;
    let form = more.max(less) * 0.2505_f64.powi(2) / 0.01318 * 0.1;
    let stated = json_term_val(&qb, "model-form");
    assert!((stated - form).abs() < 1e-9 && form > 1.7e-3, "{form} {qb}");
    assert!(lo < 3.262 && hi > 3.262);
    let gap = q_of("3.35W", "3.262W");
    assert!(gap.contains("\"outcome\":\"indeterminate\""), "{gap}");
    // The known interval straddles the limit. No missing term needs a bound.
    assert!(gap.contains("\"unmeasured_terms\":[]"), "{gap}");
    assert!(gap.contains("\"decision_headroom\":null"), "{gap}");
    assert!(q_of("3.35W", "2.95W").contains("\"outcome\":\"fail\""));
    assert!(q_of("3.35W", "3.20W").contains("\"outcome\":\"indeterminate\""));
    // In this separate model the two prescribed faces are fixed. Only the
    // ambient temperature varies, which does not change either Dirichlet value.
    let fixed = s_str.lines().filter(|l| !l.contains("(envelope boundary-conditions"))
        .collect::<Vec<_>>().join("\n")
        .replace("(envelope measurement", "(envelope boundary-conditions :target \"environment.ambient-temp\" :half-width 0.05K :source \"fixed faces, varying ambient\")\n  (envelope measurement");
    for (limit, verdict) in [
        ("3.35W", "pass"),
        ("2.95W", "fail"),
        ("3.20W", "indeterminate"),
    ] {
        let budget = budget_of(&fixed.replace("3.35W", limit));
        assert_eq!(json_str_field(&budget, "outcome"), verdict, "{budget}");
        assert!(budget.contains("\"unmeasured_terms\":[]"), "{budget}");
        assert!(budget.contains("\"kind\":\"model-form\",\"state\":\"negligible\""));
        assert_eq!(json_term_val(&budget, "boundary-conditions"), 0.0);
    }
    let missing = s_str.replace(
        "(envelope measurement :probe \"slab_heat_rate\" :half-width 0.005W :source \"declared apparatus tolerance (not measured)\")",
        "",
    );
    let drop_m = budget_of(&missing);
    assert!(
        drop_m.contains("\"outcome\":\"indeterminate\"")
            && drop_m.contains("\"unmeasured_terms\":[\"measurement\"]")
    );
    assert!(
        json_number_field(&drop_m, "decision_headroom") > 0.0,
        "{drop_m}"
    );
    // With a missing observation error the permitted magnitude is zero
    // once even the other terms reach the limit.
    let overlap = budget_of(&missing.replace("3.35W", "3.20W"));
    assert_eq!(
        json_number_field(&overlap, "decision_headroom"),
        0.0,
        "{overlap}"
    );
    let assert_ref = |src: &str, packs: &CardPackSet, mode, needle: &str| {
        let w = run_src(src, packs, mode).unwrap_err().what;
        assert!(w.contains(needle), "expected `{needle}` in `{w}`");
    };
    // All measured axes still match. An additional condition on this
    // single-property slab must not disappear into the ambient defaults.
    for (axis, value) in [("effective-stress", "1000Pa"), ("saturation", "1")] {
        assert_ref(
            &s_str.replace(":query-at (", &format!(":query-at ({axis} {value} ")),
            &p,
            AssemblyAnalysisMode::Stationary,
            &format!("no source on this card mentions `{axis}`; remove it"),
        );
    }
    assert_ref(
        &s_str.replace("0.01343m", "0.0254m"),
        &p,
        AssemblyAnalysisMode::Stationary,
        "[12.86, 13.88] mm",
    );
    assert_ref(
        &s_str.replace("307.15K", "309.15K"),
        &p,
        AssemblyAnalysisMode::Stationary,
        "20 K",
    );
    assert_ref(
        &s_str
            .replace("307.15K", "305.15K")
            .replace("287.15K", "285.15K"),
        &p,
        AssemblyAnalysisMode::Stationary,
        "mean-temperature",
    );
    let p_k = CardPackSet::admit(vec![material_pack("fixture", 1000.0, 500.0, 1.0e9)]).unwrap();
    let tr_cov = HEATED_BODY.replace(
        "\n)",
        "\n  (envelope model-form :probe \"temperature\" :covered-by-source \"NIST\")\n  (requirement \"r\" :probe \"temperature\" :stat final :relation at-most :limit 305K)\n)",
    );
    assert_ref(&tr_cov, &p_k, AssemblyAnalysisMode::Transient, "stationary");
    let p_non = CardPackSet::admit(vec![claim_pack(
        "other-eps",
        "thermal_conductivity",
        0.04,
        Dims([1, 1, -3, -1, 0, 0]),
        UncertaintyModel::RelativeHalfWidth {
            fraction: 0.01,
            confidence: 0.95,
        },
    )])
    .unwrap();
    let non_srm = s_str.replace("eps-nist-srm1453-2013", "other-eps").replace(
        ":query-at (mean-temperature 297.15K bulk-density 41kg/m^3 temperature-difference 20K\n               source-lot-srm1453 1 source-conditioning-protocol-satisfied 1\n               unstacked-unsliced-uncontaminated-board 1)",
        ":query-temp 297.15K",
    );
    assert_ref(
        &non_srm,
        &p_non,
        AssemblyAnalysisMode::Stationary,
        "other-eps",
    );
}

#[test]
fn stage3_mode_budgets_si_refusal_and_modal_param_sweep() {
    use AssemblyAnalysisMode as Am;
    let sb = include_bytes!(
        "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
    );
    let raw = RawCardPack {
        kind: CardPackKind::Material,
        source: "steel".into(),
        bytes: sb.to_vec(),
        expect: None,
    };
    let (steel, l) = (
        CardPackSet::admit(vec![raw]).unwrap(),
        Ledger::open(":memory:").unwrap(),
    );
    let run = |s: &[u8], p: &CardPackSet, m| {
        run_assembly(
            &l,
            s,
            p,
            m,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
    };
    let qb_of = |s: &[u8], p: &CardPackSet, m| {
        let id = SolveRunId::parse_hex(&run(s, p, m).unwrap().0.run).unwrap();
        explain_assembly_run(&l, id)
            .unwrap()
            .qoi_budget_json
            .unwrap()
    };
    let fo = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");
    for (mode, id, unit, ro_state) in [
        (Am::Modal, "mode1_freq", "Hz", "measured"),
        (Am::Harmonic, "harm_peak", "s", "no-data"),
        (Am::Stationary, "eq_extension", "m", "no-data"),
    ] {
        let qb = qb_of(fo, &steel, mode);
        let (a, b, ro) = (
            format!("\"id\":\"{id}\""),
            format!("\"unit\":\"{unit}\""),
            format!("\"kind\":\"roundoff\",\"state\":\"{ro_state}\""),
        );
        for k in [
            a.as_str(),
            b.as_str(),
            "\"outcome\":\"indeterminate\"",
            ro.as_str(),
            "\"kind\":\"solver-algebraic\",\"state\":\"measured\"",
            "\"kind\":\"discretization\",\"state\":\"measured\"",
        ] {
            assert!(qb.contains(k), "mode {mode:?} missing `{k}` in {qb}");
        }
    }
    let fo_s = std::str::from_utf8(fo).unwrap();
    let si = fo_s.replace(
        "(requirement \"eq_extension\" :analysis stationary :probe \"stationary.state.joint.spring_damper.spring.state\" :stat final :relation at-least :limit -0.06m)",
        "(requirement \"res_lim\" :analysis stationary :probe \"stationary.residual_norm\" :stat final :relation at-most :limit 1)",
    );
    for (src, pat) in [
        (si, "probe `stationary.residual_norm` has no declared unit"),
        (fo_s.replace("spring.state", "missing.state"), "missing"),
    ] {
        let w = run(src.as_bytes(), &steel, Am::Stationary)
            .unwrap_err()
            .what;
        assert!(w.contains(pat), "expected `{pat}` in `{w}`");
    }
    let u = UncertaintyModel::RelativeHalfWidth {
        fraction: 0.02,
        confidence: 0.95,
    };
    let uc = claim_pack("steel-unc", "density", 7800.0, Dims([-3, 1, 0, 0, 0, 0]), u);
    let unc = CardPackSet::admit(vec![uc]).unwrap();
    let fu = fo_s.replace("steel-music-wire-ligo-p1400229", "steel-unc");
    let qbu = qb_of(fu.as_bytes(), &unc, Am::Modal);
    let tail = qbu
        .split("\"kind\":\"parameters\",\"state\":\"measured\",\"value\":")
        .nth(1)
        .unwrap();
    let pv: f64 = tail.split(',').next().unwrap().parse().unwrap();
    let fd = |m: f64| {
        let (wn, z) = ((200.0 / m).sqrt(), 4.0 / (2.0 * (200.0 * m).sqrt()));
        wn * (1.0 - z * z).sqrt() / std::f64::consts::TAU
    };
    let ex = (fd(1.95 * 0.98) - fd(1.95)).abs();
    assert!((pv - ex).abs() / ex < 1.0e-6, "pv={pv} ex={ex}");
}

/// The rdh memory pair's bushing values, labelled as fixture values in each
/// claim's provenance: Kelvin viscosity 0.4 N s/m and one branch of 1.69 N/m
/// and 0.2 s, all on x, 0 on the other axes.
const FIXTURE: &str = "[fixture: rdh relaxation memory_pair, not a measured compound]";

/// A `relaxation-bushing` card of the fixture's values.
fn relaxation_pack() -> RawCardPack {
    let (damping, stiffness) = (Dims([0, 1, -1, 0, 0, 0]), Dims([0, 1, -2, 0, 0, 0]));
    let turning = [Dims([2, 1, -1, 0, 0, 0]), Dims([2, 1, -2, 0, 0, 0])];
    let time = Dims([0, 0, 1, 0, 0, 0]);
    let mut values = vec![("relaxation_time_0".to_owned(), 0.2, time)];
    for (axis, x) in ["x", "y", "z"].into_iter().enumerate() {
        let on_x = if axis == 0 { 1.0 } else { 0.0 };
        values.push((format!("damping_{x}"), 0.4 * on_x, damping));
        values.push((format!("stiffness_0_{x}"), 1.69 * on_x, stiffness));
        values.push((format!("damping_r{x}"), 0.0, turning[0]));
        values.push((format!("stiffness_0_r{x}"), 0.0, turning[1]));
    }
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, FIXTURE);
    for (name, value, dims) in values {
        let fixture = claim(&name, value, dims, obs, FIXTURE);
        claims.insert_claim(fixture).unwrap();
    }
    interface_pack("relaxation", ["steel"; 2], "relaxation-bushing", claims)
}

/// A 2 kg steel box at rest at the origin, room for a relaxation network's
/// dense preparation (340023768 multiply-adds a step for this pair).
fn steel_box(name: &str) -> String {
    format!(
        r#"(part "{name}" :kind rigid-body :geometry (box 0.1m 0.05m 0.05m) :material "steel"
    :query-temp 300K :physics (mechanics) :fidelity lumped :max-work-units 1000000000
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))"#
    )
}

/// A relaxation bushing `name` from `a` to `b` on `card`, its branch holding
/// the fixture's elastic displacement 0.6 / 1.3 m on x.
fn bushing(name: &str, (a, b): (&str, &str), card: &str) -> String {
    format!(
        r#"(interface "{name}" :kind mechanical-contact :a "{a}" :b "{b}"
    :card "{card}" :family "relaxation-bushing"
    :memory (displacement-0-x 0.4615384615384615m displacement-0-y 0m displacement-0-z 0m
      displacement-0-rx 0rad displacement-0-ry 0rad displacement-0-rz 0rad))"#
    )
}

/// Two boxes on a relaxation bushing `mount` whose `drive_x` holds `port`'s
/// source at 0.7 N, then `extra`.
fn held_bushing(card: &str, port: &str, extra: &str) -> String {
    let (rotor, pad) = (steel_box("rotor"), steel_box("pad"));
    let mount = bushing("mount", ("rotor", "pad"), card);
    format!(
        r#"(assembly "held_bushing" (version 1) (units "SI") (seed 0x43)
  (versions (constellation "2026-07") (workspace "11-2-codec")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled) (environment earth-lab-air)
  (time-plan :horizon 0.02s :dt 0.005s :sample-rate 200Hz)
  {rotor} {pad} {mount}
  (source "hold" :interface "mount" :port "{port}" :history (constant 0.7N))
  {extra}
  (probe "pad_vel" :kind field-quantity :target "pad" :sample-rate 200Hz :quantity "velocity-x"
    :dims (1 0 -1 0 0 0)))"#
    )
}

#[test]
fn a_held_relaxation_bushing_with_declared_memory_runs_from_its_fsim() {
    let steel = material_pack("steel", 8000.0, 500.0, 193.0e9);
    let packs = CardPackSet::admit(vec![steel, relaxation_pack()]).unwrap();
    let card = packs.interfaces()[0].card().to_hex();
    let run = |port: &str, extra: &str| {
        let ledger = Ledger::open(":memory:").unwrap();
        let src = held_bushing(&card, port, extra);
        let out = run_assembly(
            &ledger,
            src.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        );
        // Boxed: a refusal is large.
        out.map(|(out, _)| (ledger, out)).map_err(Box::new)
    };
    let (ledger, out) = run("drive_x", "").expect("the held bushing runs");
    assert_eq!(out.status, SolveRunStatus::Completed);
    let explained =
        explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let receipt = explained.lowering_receipt_json.as_deref().unwrap();
    for shown in [
        "\"card_family\":\"relaxation-bushing\"",
        "\"parameter\":\"state.displacement_0_x\"",
        "\"parameter\":\"state.displacement_0_rz\"",
        "{\"source_name\":\"hold\",\"target\":\"",
        ".drive_x\",\"created_nodes\":[\"relaxation-network\"]",
    ] {
        assert!(receipt.contains(shown), "{shown}: {receipt}");
    }
    // A cell for the temperature sources below to read.
    let cell = r#"(part "cell" :kind solid :geometry (box 0.1m 0.1m 0.1m) :material "steel"
    :query-temp 300K :physics (thermal) :fidelity lumped)"#;
    let free = cell.replace("\"cell\"", "\"free\"");
    let warm =
        |a: &str| format!("(interface \"warm\" :kind temperature-source :a \"{a}\" :b \"cell\")");
    let unjoined = format!("{cell} {free} {}", warm("free"));
    let mount2 = bushing("mount2", ("rotor", "pad2"), &card);
    let twice = format!("{cell} {} {mount2} {}", steel_box("pad2"), warm("rotor"));
    let one = "interface:warm: feature_a must be on a part exactly one bushing joins";
    for (port, extra, named) in [
        ("drive_w", "", "has no exposed port 'drive_w'"),
        ("drive_x", unjoined.as_str(), one),
        ("drive_x", twice.as_str(), one),
    ] {
        let why = run(port, extra).err().unwrap();
        assert_eq!(why.code, "cli-assembly-lower", "{named}: {}", why.what);
        assert!(why.what.contains(named), "{named}: {}", why.what);
    }
}

fn gas_cubic_modes(alpha: f64, w_iso2: f64, w_ad2: f64) -> (f64, f64) {
    let f = |x: f64| ((x + alpha) * x + w_ad2) * x + alpha * w_iso2;
    let df = |x: f64| (3.0 * x + 2.0 * alpha) * x + w_ad2;
    let (mut lo, mut hi) = (-alpha, 0.0);
    for _ in 0..80 {
        let m = 0.5 * (lo + hi);
        if f(m) > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    let mut r = 0.5 * (lo + hi);
    for _ in 0..8 {
        r -= f(r) / df(r);
    }
    let (sig, wn2) = (0.5 * (alpha + r), w_ad2 + r * (alpha + r));
    ((wn2 - sig * sig).sqrt(), sig / wn2.sqrt())
}

fn gas_fsim(extra_phys: &str, extra_iface: &str, force_n: f64) -> String {
    format!(
        r#"(assembly "gas_piston_test" (version 1) (units "SI") (seed 0x41)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 90000Pa)
  (time-plan :horizon 0.01s :dt 0.0005s :sample-rate 2000Hz)
  (part "piston" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K :physics (mechanics) :fidelity lumped)
  (part "gas" :kind cavity :geometry (cylinder 0.15m 0.20m) :material "N2" :query-at (pressure 90000Pa) :physics (fluid{extra_phys}) :fidelity lumped)
  (interface "face" :kind piston-face :a "piston" :b "gas"){extra_iface}
  (source "ambient_pressure" :part "piston" :port "mechanics" :history (constant {force_n:.17}N))
  (probe "gas_temp" :kind field-quantity :target "gas" :quantity "temperature" :dims (0 0 0 1 0 0) :sample-rate 2000Hz)
  (probe "gas_pressure" :kind field-quantity :target "gas" :quantity "pressure" :dims (-1 1 -2 0 0 0) :sample-rate 2000Hz)
  (probe "gas_volume" :kind field-quantity :target "gas" :quantity "volume" :dims (3 0 0 0 0 0) :sample-rate 2000Hz)
  (probe "gas_energy" :kind field-quantity :target "gas" :quantity "internal-energy" :dims (2 1 -2 0 0 0) :sample-rate 2000Hz)
  (probe "piston_pos" :kind field-quantity :target "piston" :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 2000Hz)
  (probe "piston_vel" :kind field-quantity :target "piston" :quantity "velocity" :dims (1 0 -1 0 0 0) :sample-rate 2000Hz)
  (analysis-options :modal-max 4))"#
    )
}

#[test]
fn gas_piston_fsim_adiabatic_finite_g_and_transient_oracles() {
    use fs_qty::semantic::{QuantityKind as Qk, SemanticType, ValueForm};
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assemblies/packs");
    let raw = |s: &str, p| RawCardPack {
        kind: CardPackKind::Material,
        source: s.into(),
        bytes: std::fs::read(dir.join(p)).unwrap(),
        expect: None,
    };
    let n2 = raw("n2.fsmcdpk", "nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
    let st = raw(
        "steel.fsmcdpk",
        "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
    );
    let g_wall = 50.0_f64;
    let card = NormalizedMaterialCardPack::from_bytes(&n2.bytes).unwrap();
    let packs = CardPackSet::admit(vec![n2, st, thermal_interface_pack(g_wall)]).unwrap();
    let (r, h, t0, p0) = (0.15_f64, 0.20_f64, 300.0_f64, 90_000.0_f64);
    let area = std::f64::consts::PI * r * r;
    let (v0, m_p, f_amb) = (area * h, 7.8, -p0 * area);
    let qs = |k| fs_qty::QuantitySpec::semantic(SemanticType::new(k, ValueForm::Static));
    let qp = fs_matdb::QueryPoint::new()
        .with_quantity("temperature", qs(Qk::AbsoluteTemperature), t0)
        .unwrap()
        .with_quantity("pressure", qs(Qk::Pressure), p0)
        .unwrap();
    let parcel = fs_gas::component::parcel_from_material_card(card.card(), qp, v0).unwrap();
    let gs = parcel.state().state();
    let cv = gs.specific_heat_cp - gs.specific_gas_constant;
    let w_iso2 = p0 * area * area / (m_p * v0);
    let w_ad2 = (gs.specific_heat_cp / cv) * w_iso2;
    let ledger = Ledger::open(":memory:").unwrap();
    let try_run = |src: &str, m| -> Result<String, String> {
        let p = AssemblyCancelPlan::default();
        let (o, _) = run_assembly(&ledger, src.as_bytes(), &packs, m, &mut step_clock(0.1), p)
            .map_err(|e| e.what)?;
        assert_eq!(o.status, SolveRunStatus::Completed);
        Ok(o.run)
    };
    let run_one = |src: &str, m| {
        let id = SolveRunId::parse_hex(&try_run(src, m).unwrap()).unwrap();
        explain_assembly_run(&ledger, id).unwrap()
    };
    let pvals = |json: &Option<String>, key: &str| -> Vec<f64> {
        let raw = json.as_deref().unwrap();
        let after = raw.split(&format!("\"name\":\"{key}\"")).nth(1).unwrap();
        let arr = after.split("\"values\":[").nth(1).unwrap();
        let vals = arr.split(']').next().unwrap();
        vals.split(',').map(|s| s.trim().parse().unwrap()).collect()
    };
    let ad_src = gas_fsim("", "", f_amb);
    let ad_m = run_one(&ad_src, AssemblyAnalysisMode::Modal);
    let ad_f = pvals(&ad_m.probe_series_json, "modal.frequency_hz");
    let ad_z = pvals(&ad_m.probe_series_json, "modal.damping_ratio");
    let f_osc = *ad_f.iter().max_by(|a, b| a.total_cmp(b)).unwrap();
    assert!((f_osc - w_ad2.sqrt() / TAU).abs() / (w_ad2.sqrt() / TAU) <= 1e-6);
    assert!(ad_z[2].abs() <= 1e-6);

    let wall = r#"
  (part "frame" :kind driven-body :geometry (box 0.1m 0.1m 0.1m) :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K :physics (mechanics) :fidelity lumped)
  (interface "wall" :kind thermal-contact :a "gas" :b "frame" :card "AISI-304" :family "thermal-conductance"
    :accept-substitute "the piston oracle prescribes a constant wall conductance independently of the material pair")"#;
    let th_src = gas_fsim(" thermal", wall, f_amb);
    let th_m = run_one(&th_src, AssemblyAnalysisMode::Modal);
    let th_f = pvals(&th_m.probe_series_json, "modal.frequency_hz");
    let th_z = pvals(&th_m.probe_series_json, "modal.damping_ratio");
    let (wd_ex, zeta_ex) = gas_cubic_modes(g_wall / (parcel.mass_kg() * cv), w_iso2, w_ad2);
    let idx = th_f.iter().position(|&v| v > 1.0).unwrap();
    assert!((th_f[idx] - wd_ex / TAU).abs() / (wd_ex / TAU) <= 1e-6);
    assert!((th_z[idx] - zeta_ex).abs() / zeta_ex <= 1e-5);

    let tr_src = gas_fsim("", "", f_amb - 500.0);
    let tr = run_one(&tr_src, AssemblyAnalysisMode::Transient);
    let temps = pvals(&tr.probe_series_json, "gas_temp");
    let t_end = *temps.last().unwrap();
    assert!(temps.len() == 21 && (temps[0] - t0).abs() < 1e-12 && t_end > t0 + 0.01);
    let pressure = pvals(&tr.probe_series_json, "gas_pressure");
    let volume = pvals(&tr.probe_series_json, "gas_volume");
    let energy = pvals(&tr.probe_series_json, "gas_energy");
    let pos = pvals(&tr.probe_series_json, "piston_pos");
    let vel = pvals(&tr.probe_series_json, "piston_vel");
    let energy0 = parcel.mass_kg() * parcel.state().specific_internal_energy_j_kg();
    assert!((energy[0] - energy0).abs() < 1.0e-12);
    assert!(
        tr.probe_series_json
            .as_deref()
            .unwrap()
            .contains("\"unit\":\"J\"")
    );
    for i in 0..temps.len() {
        let pv = pressure[i] * volume[i];
        let mrt = parcel.mass_kg() * gs.specific_gas_constant * temps[i];
        assert!((pv / mrt - 1.0).abs() < 2.0e-14, "sample {i}");
        assert!((volume[i] - v0 - area * pos[i]).abs() < 1.0e-13);
        let stored = energy[i] - energy0 + 0.5 * m_p * vel[i].powi(2);
        let work = (f_amb - 500.0) * pos[i];
        assert!(
            (stored - work).abs() < 2.0e-9,
            "sample {i}: {stored} != {work}"
        );
    }
    assert!(pressure.last().unwrap() > &p0 && volume.last().unwrap() < &v0);
    let res = tr.window_ledger_json.as_deref().unwrap();
    let rv = res.split("\"energy_residual_j\":").nth(1).unwrap();
    let rv = rv.split([',', '}']).next().unwrap();
    assert!(rv.parse::<f64>().unwrap().abs() <= 1e-9);

    // A resume reads the physical quantities from the retained run trace;
    // it need not replay the gas or recreate a thermodynamic model.
    let interrupted = Ledger::open(":memory:").unwrap();
    let mut clock = step_clock(0.1);
    let cancel = AssemblyCancelPlan {
        cancel_after: Some(AssemblyStage::Run),
        cancel_pre_publish: None,
    };
    let err = run_assembly(
        &interrupted,
        tr_src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut clock,
        cancel,
    )
    .expect_err("stop after the gas trace is sealed");
    assert_eq!(err.code, "cli-solve-cancelled");
    let run_id = SolveRunId::parse_hex(&tr.run).unwrap();
    resume_assembly(
        &interrupted,
        run_id,
        &mut clock,
        AssemblyCancelPlan::default(),
    )
    .unwrap();
    let resumed = explain_assembly_run(&interrupted, run_id).unwrap();
    assert_eq!(resumed.probe_series_json, tr.probe_series_json);

    let bad = ad_src.replace(
        ":b \"gas\")",
        ":b \"gas\" :card \"AISI-304\" :family \"thermal-conductance\")",
    );
    let err = try_run(&bad, AssemblyAnalysisMode::Modal).unwrap_err();
    assert!(err.contains("piston face takes no card"));
}

fn dry_friction_pack(tag: &str, chem: &str, mu_s: Option<f64>, mu_k: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, tag);
    let val = ValidityDomain::unconstrained()
        .with("temperature", 250.0, 500.0)
        .with("normal_force", 1.0, 50.0)
        .with("sliding_speed", 0.0, 5.0);
    let add = |cs: &mut ClaimSet, name: &str, v: f64| {
        let mut c = claim(name, v, Dims::NONE, obs, name);
        c.validity = val.clone();
        cs.insert_claim(c).unwrap();
    };
    if let Some(s) = mu_s {
        add(&mut claims, "static-friction-coefficient", s);
    }
    add(&mut claims, "kinetic-friction-coefficient", mu_k);
    interface_pack(tag, [chem, chem], "dry-air", claims)
}

fn extract_probe_values(json: Option<&str>, key: &str) -> Vec<f64> {
    let after = json
        .unwrap()
        .split(&format!("\"name\":\"{key}\""))
        .nth(1)
        .unwrap();
    let arr = after.split("\"values\":[").nth(1).unwrap();
    arr.split(']')
        .next()
        .unwrap()
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn dry_friction_packs() -> CardPackSet {
    CardPackSet::admit(vec![
        material_pack("unit-mat", 1.0, 100.0, 200.0e9),
        dry_friction_pack("dry-good", "S355-ground", Some(0.5), 0.3),
        dry_friction_pack("dry-kin-only", "AISI-52100", None, 0.3),
    ])
    .unwrap()
}

fn run_dry_fsim(ledger: &Ledger, packs: &CardPackSet, src: &str) -> Result<String, String> {
    let p = AssemblyCancelPlan::default();
    let (o, _) = run_assembly(
        ledger,
        src.as_bytes(),
        packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        p,
    )
    .map_err(|e| e.what)?;
    assert_eq!(o.status, SolveRunStatus::Completed);
    Ok(o.run)
}

#[test]
fn dry_friction_fsim_stick_slip_and_refusals() {
    let (packs, ledger) = (dry_friction_packs(), Ledger::open(":memory:").unwrap());
    let stick_slip = r#"(assembly "dry_stick_slip" (version 1) (units "SI") (seed 0x43)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 3.5s :dt 0.002s :sample-rate 500Hz)
  (part "block" :kind rigid-body :geometry (box 1m 1m 1m) :material "unit-mat" :query-temp 300K :physics (mechanics thermal) :fidelity lumped :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (0.1m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s) :temperature 300K))
  (part "belt" :kind driven-body :geometry (box 1m 1m 1m) :material "unit-mat" :query-temp 300K :physics (mechanics) :fidelity lumped)
  (joint "spring" :kind prismatic :parent root :child "block" :axis (1 0 0) :stiffness 100N/m)
  (interface "pad" :kind mechanical-contact :a "block" :b "belt" :card "S355-ground" :family "dry-friction" :normal-force 10N :heat-partition-a 0.6 :initial-slip 0m/s :query-at (sliding_speed 0.1m/s) :accept-substitute "a unit body has no friction card")
  (source "belt_v" :part "belt" :port "mechanics" :history (constant 0.1m/s))
  (probe "block_pos" :kind field-quantity :target "block" :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 500Hz)
  (probe "block_vel" :kind field-quantity :target "block" :quantity "velocity" :dims (1 0 -1 0 0 0) :sample-rate 500Hz)
  (probe "block_temp" :kind field-quantity :target "block" :quantity "temperature" :dims (0 0 0 1 0 0) :sample-rate 500Hz)
  (requirement "temp_cap" :probe "block_temp" :stat max :relation at-most :limit 305K))"#;
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, stick_slip).unwrap()).unwrap();
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let pj = exp.probe_series_json.as_deref();
    let (pos, vel, tmp) = (
        extract_probe_values(pj, "block_pos"),
        extract_probe_values(pj, "block_vel"),
        extract_probe_values(pj, "block_temp"),
    );
    let (dt, x_k) = (2.0e-3_f64, 0.03_f64);
    let mut crosses = Vec::new();
    for i in 1..pos.len() {
        if (vel[i] - 0.1).abs() < 1e-6 && pos[i - 1] < x_k && pos[i] >= x_k {
            let f = (x_k - pos[i - 1]) / (pos[i] - pos[i - 1]);
            crosses.push((f64::from(u32::try_from(i - 1).unwrap()) + f) * dt);
        }
    }
    let delta: f64 = 0.02;
    let exact_t = 2.0 * delta / 0.1 + 2.0 * (std::f64::consts::PI - (delta * 100.0).atan()) / 10.0;
    let meas_t = (crosses[crosses.len() - 1] - crosses[1])
        / f64::from(u32::try_from(crosses.len() - 2).unwrap());
    assert!(crosses.len() >= 4 && (meas_t - exact_t).abs() < dt && *tmp.last().unwrap() > 300.005);
    let rcpt = exp.lowering_receipt_json.as_deref().unwrap();
    assert!(
        rcpt.contains("static-friction-coefficient.held")
            && rcpt.contains("kinetic-friction-coefficient.held")
            && rcpt.contains("heat_partition_a")
            && rcpt.contains("heat_partition_ambient")
            && exp.qoi_budget_json.as_deref().unwrap().contains("temp_cap")
    );
    // The friction was measured on S355 and the bodies are not S355: the stored verdict says so,
    // with the author's reason, and leaves the card's part of the error budget open.
    let budget = exp.qoi_budget_json.as_deref().unwrap();
    for told in [
        "a joint card stands in for other materials",
        "measured between `S355-ground` and `S355-ground`, used between `unit-mat` and `unit-mat`",
        "a unit body has no friction card",
    ] {
        assert!(budget.contains(told), "missing `{told}` in {budget}");
    }
    let silent = stick_slip.replace(
        " :accept-substitute \"a unit body has no friction card\"",
        "",
    );
    let msg = run_dry_fsim(&ledger, &packs, &silent).unwrap_err();
    assert!(
        msg.contains("`S355-ground`") && msg.contains("`unit-mat`"),
        "{msg}"
    );
    let wj = exp.window_ledger_json.as_deref().unwrap();
    let res: f64 = wj
        .split("\"energy_residual_j\":")
        .nth(1)
        .unwrap()
        .split([',', '}'])
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(res.abs() <= 1e-12, "res={res}");
    for (bad, want) in [
        (
            stick_slip.replace(":kind mechanical-contact", ":kind thermal-contact"),
            "needs a mechanical contact",
        ),
        (
            stick_slip.replace(
                ":query-at (sliding_speed 0.1m/s)",
                ":query-at (normal_force 20N)",
            ),
            "repeats `normal_force`",
        ),
        (
            stick_slip.replace(":initial-slip 0m/s", ":initial-slip 1m/s"),
            "initial_slip",
        ),
        (
            stick_slip.replace("S355-ground", "AISI-52100"),
            "static-friction-coefficient",
        ),
    ] {
        let msg = run_dry_fsim(&ledger, &packs, &bad).unwrap_err();
        assert!(msg.contains(want), "expected `{want}` in: {msg}");
    }
}

/// A material pack `pack-<chem>` that also claims a thermal conductivity, as an effusivity
/// heat partition needs (`e = sqrt(k rho cp)`).
fn conductive_pack(chem: &str, rho: f64, cp: f64, k: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, chem);
    for (name, value, dims, src) in [
        ("density", rho, DENSITY, "asm-rho"),
        ("specific_heat_capacity", cp, SPECIFIC_HEAT, "asm-cp"),
        ("thermal_conductivity", k, CONDUCTIVITY, "asm-k"),
        ("young_modulus", 200.0e9, MODULUS, "asm-e"),
    ] {
        claims
            .insert_claim(claim(name, value, dims, obs, src))
            .unwrap();
    }
    pack_from_claims(chem, claims)
}

#[test]
fn dry_friction_fsim_effusivity_heat_partition() {
    let ((ra, ca, ka), (rb, cb, kb)) = ((8000.0, 500.0, 16.0), (7850.0, 486.0, 50.0));
    let packs = CardPackSet::admit(vec![
        conductive_pack("eff-a", ra, ca, ka),
        conductive_pack("eff-b", rb, cb, kb),
        dry_friction_pack("dry-good", "S355-ground", Some(0.5), 0.3),
    ])
    .unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    let src = r#"(assembly "dry_effusivity" (version 1) (units "SI") (seed 0x45)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.6s :dt 0.002s :sample-rate 500Hz)
  (part "a" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) :material "eff-a" :query-temp 300K :physics (mechanics thermal) :fidelity lumped :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (1m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s) :temperature 300K))
  (part "b" :kind rigid-body :geometry (box 0.1m 0.1m 0.1m) :material "eff-b" :query-temp 300K :physics (mechanics thermal) :fidelity lumped :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s) :temperature 300K))
  (interface "pad" :kind mechanical-contact :a "a" :b "b" :card "S355-ground" :family "dry-friction" :normal-force 40N :heat-partition-effusivity 1 :accept-substitute "test bodies")
  (probe "a_temp" :kind field-quantity :target "a" :quantity "temperature" :dims (0 0 0 1 0 0) :sample-rate 500Hz)
  (probe "b_temp" :kind field-quantity :target "b" :quantity "temperature" :dims (0 0 0 1 0 0) :sample-rate 500Hz))"#;
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, src).unwrap()).unwrap();
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let pj = exp.probe_series_json.as_deref();
    let (ta, tb) = (
        *extract_probe_values(pj, "a_temp").last().unwrap(),
        *extract_probe_values(pj, "b_temp").last().unwrap(),
    );
    // Heat stored per body is rho cp V (T - T0); the common volume cancels in the share.
    let (dua, dub) = (ra * ca * (ta - 300.0), rb * cb * (tb - 300.0));
    let (ea, eb) = ((ka * ra * ca).sqrt(), (kb * rb * cb).sqrt());
    let share = dua / (dua + dub);
    assert!(dua > 0.0 && dub > 0.0, "a {ta} K, b {tb} K");
    assert!((share - ea / (ea + eb)).abs() <= 1e-8, "share {share}");
    let rcpt = exp.lowering_receipt_json.as_deref().unwrap();
    assert!(rcpt.contains("model: effusivity partition") && rcpt.contains("heat_partition_b"));
    let both = src.replace(
        ":heat-partition-effusivity 1",
        ":heat-partition-effusivity 1 :heat-partition-a 0.5",
    );
    let msg = run_dry_fsim(&ledger, &packs, &both).unwrap_err();
    assert!(msg.contains("cannot set both"), "got: {msg}");
}

/// A material pack `pack-<chem>` with a density and the elastic pair a Hertz contact reads.
fn elastic_pack(chem: &str, rho: f64, young: f64, poisson: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, chem);
    for (name, value, dims, src) in [
        ("density", rho, DENSITY, "asm-rho"),
        ("young_modulus", young, MODULUS, "asm-e"),
        ("poisson_ratio", poisson, Dims::NONE, "asm-nu"),
    ] {
        claims
            .insert_claim(claim(name, value, dims, obs, src))
            .unwrap();
    }
    pack_from_claims(chem, claims)
}

#[test]
fn hertz_contact_fsim_elastic_impact_matches_closed_form() {
    let (young, nu, rho, r, v0, dt) = (200.0e9_f64, 0.3_f64, 7850.0_f64, 0.01_f64, 0.5_f64, 5.0e-7);
    let packs = CardPackSet::admit(vec![elastic_pack("hz-steel", rho, young, nu)]).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    let src = r#"(assembly "hertz_impact" (version 1) (units "SI") (seed 0x46)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.00015s :dt 0.0000005s :sample-rate 2000000Hz)
  (part "ball" :kind rigid-body :geometry (sphere 0.01m) :material "hz-steel" :query-temp 293.15K :physics (mechanics) :fidelity lumped :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (-0.5m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "anvil" :kind driven-body :geometry (box 0.1m 0.1m 0.02m) :material "hz-steel" :query-temp 293.15K :physics (mechanics) :fidelity lumped)
  (interface "hit" :kind hertz-contact :a "ball" :b "anvil" :maximum-force 10000N :maximum-penetration 0.001m)
  (source "hold" :part "anvil" :port "mechanics" :history (constant 0m/s))
  (probe "x" :kind field-quantity :target "ball" :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 2000000Hz)
  (probe "v" :kind field-quantity :target "ball" :quantity "velocity" :dims (1 0 -1 0 0 0) :sample-rate 2000000Hz))"#;
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, src).unwrap()).unwrap();
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let pj = exp.probe_series_json.as_deref();
    let (x, v) = (extract_probe_values(pj, "x"), extract_probe_values(pj, "v"));
    // The junction hands each member port minus its body's velocity, so the closure grows at
    // v_b - v_a: the ball (end a) above the anvil (end b) strikes it at -v0, and the closure is
    // minus the ball's position. Hertz impact (Johnson 1985, sec. 11.4): K = 4/3 E* sqrt(R), the
    // peak closure from m v0^2 / 2 = 2/5 K d^(5/2), the contact time 2 d / v0 times
    // int_0^1 (1 - s^(5/2))^(-1/2) ds.
    let m = rho * 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    let k = 4.0 / 3.0 * young / (2.0 * (1.0 - nu * nu)) * r.sqrt();
    let d_max = (5.0 * m * v0 * v0 / (4.0 * k)).powf(0.4);
    let t_c = 2.943_275_184_324_705 * d_max / v0;
    let peak = -x.iter().copied().fold(f64::MAX, f64::min);
    let v_end = *v.last().unwrap();
    let last = v
        .iter()
        .rposition(|w| (w - v_end).abs() > 1e-9 * v0)
        .unwrap();
    let t_end = f64::from(u32::try_from(last + 1).unwrap()) * dt;
    assert!(
        ((peak - d_max) / d_max).abs() <= 1e-3,
        "peak {peak} m, Hertz {d_max} m"
    );
    assert!(((v_end - v0) / v0).abs() <= 1e-6, "rebound {v_end} m/s");
    assert!(
        (t_end - t_c).abs() <= 3.0 * dt,
        "contact {t_end} s, Hertz {t_c} s"
    );
    let rcpt = exp.lowering_receipt_json.as_deref().unwrap();
    assert!(rcpt.contains("effective_modulus") && rcpt.contains("effective_radius"));
    for (bad, want) in [
        (
            src.replace(":kind hertz-contact", ":kind hertz-contact :card \"x\""),
            "takes no card",
        ),
        (
            src.replace(":kind hertz-contact", ":kind heat-route"),
            ":maximum-force needs a hertz contact",
        ),
    ] {
        let msg = run_dry_fsim(&ledger, &packs, &bad).unwrap_err();
        assert!(msg.contains(want), "expected `{want}` in: {msg}");
    }
}

#[test]
fn dry_friction_fsim_reversing_table_belt() {
    let (packs, ledger) = (dry_friction_packs(), Ledger::open(":memory:").unwrap());
    let rev = r#"(assembly "dry_reversing" (version 1) (units "SI") (seed 0x44)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment :ambient-temp 300K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.8s :dt 0.002s :sample-rate 500Hz)
  (part "block" :kind rigid-body :geometry (box 1m 1m 1m) :material "unit-mat" :query-temp 300K :physics (mechanics thermal) :fidelity lumped :initial (:position (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s) :temperature 300K))
  (part "belt" :kind driven-body :geometry (box 1m 1m 1m) :material "unit-mat" :query-temp 300K :physics (mechanics) :fidelity lumped)
  (interface "pad" :kind mechanical-contact :a "block" :b "belt" :card "S355-ground" :family "dry-friction" :normal-force 10N :accept-substitute "test bodies")
  (source "belt_v" :part "belt" :port "mechanics" :history (table (0s 0m/s) (0.2s 0.6m/s) (0.4s -0.6m/s) (0.8s -0.6m/s)))
  (probe "block_vel" :kind field-quantity :target "block" :quantity "velocity" :dims (1 0 -1 0 0 0) :sample-rate 500Hz)
  (probe "block_temp" :kind field-quantity :target "block" :quantity "temperature" :dims (0 0 0 1 0 0) :sample-rate 500Hz))"#;
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, rev).unwrap()).unwrap();
    let rexp = explain_assembly_run(&ledger, id).unwrap();
    let pj = rexp.probe_series_json.as_deref();
    let (rvel, rtmp) = (
        extract_probe_values(pj, "block_vel"),
        extract_probe_values(pj, "block_temp"),
    );
    assert!((rvel[100] - 0.6).abs() <= 1e-12 && (rtmp[100] - 300.0).abs() <= 1e-12);
    assert!((rvel.last().unwrap() + 0.6).abs() <= 1e-12 && *rtmp.last().unwrap() > 300.003);
    // No requirement here, so no verdict: the report itself names the stand-in card.
    let kept = retained_output(&ledger, rexp.stages[5].1, "assembly-report-json");
    let report = String::from_utf8(ledger.get_artifact(&kept).unwrap().unwrap()).unwrap();
    assert!(
        report.contains("interface:pad") && report.contains("used between `unit-mat`"),
        "{report}"
    );
    let bad = rev.replace(
        "(table (0s 0m/s) (0.2s 0.6m/s) (0.4s -0.6m/s) (0.8s -0.6m/s))",
        "(table (0s 0m/s))",
    );
    let msg = run_dry_fsim(&ledger, &packs, &bad).unwrap_err();
    assert!(msg.contains("at least two"), "got: {msg}");
}

/// A revolute steel box turned 0.6 rad about z and spinning at 10 rad/s, on a
/// spring of 2000 N m/rad, with a probe of `quantity` and `dims`.
fn rotor(quantity: &str, dims: &str) -> String {
    let (c, s) = (0.3_f64.cos(), 0.3_f64.sin());
    format!(
        r#"(assembly "rotor"
  (version 1) (units "SI") (seed 0x23)
  (versions (constellation "2026-07") (workspace "stage2-e2e"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state unloaded) (environment earth-lab-air)
  (time-plan :horizon 0.05s :dt 0.001s :sample-rate 1000Hz)
  (part "rotor" :kind rigid-body :geometry (box 0.5m 0.4m 0.1m)
    :material "AISI-304" :query-temp 293.15K :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation ({c:?} 0 0 {s:?})
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 10rad/s)))
  (joint "pin" :kind revolute :parent root :child "rotor" :axis (0 0 1)
    :stiffness 2000N*m/rad)
  (probe "turn" :kind field-quantity :target "rotor" :sample-rate 1000Hz
    :quantity "{quantity}" :dims ({dims}))
)"#
    )
}

/// A turning body reports its turn (bead wkb9e): `angle` reads the swing
/// `theta0 + (w0 / omega) sin(n phi)`, `tan(phi / 2) = omega dt / 2`, with `I = rho V
/// (lx^2 + ly^2) / 12` from the card's density alone, within O4c's per-step bound;
/// `position` and `velocity` refuse on it, naming `angle`.
#[test]
fn a_turning_body_reports_its_angle_and_refuses_a_position() {
    let packs =
        CardPackSet::admit(vec![material_pack("AISI-304", 8000.0, 500.0, 193.0e9)]).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        rotor("angle", "0 0 0 0 0 0").as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("an angle probe on a revolute box runs");
    assert_eq!(out.status, SolveRunStatus::Completed);
    let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let turn = extract_probe_values(exp.probe_series_json.as_deref(), "turn");
    let inertia = 8000.0_f64 * (0.5 * 0.4 * 0.1) * (0.5 * 0.5 + 0.4 * 0.4) / 12.0;
    let (theta0, w0, omega) = (0.6, 10.0, (2000.0 / inertia).sqrt());
    let phi = 2.0 * (omega * 0.001 / 2.0).atan();
    assert_eq!(turn.len(), 51);
    for (n, got) in (0_u32..).zip(&turn) {
        let k = f64::from(n);
        let want = theta0 + w0 / omega * (k * phi).sin();
        let tol = 16.0 * f64::EPSILON * (theta0 + w0 / omega) * k.max(1.0);
        assert!((got - want).abs() <= tol, "{n}: {got} {want}");
    }
    let (spin_out, _) = run_assembly(
        &ledger,
        rotor("angular-velocity", "0 0 -1 0 0 0").as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("a rotor exposes its scalar angular velocity");
    let spin_exp =
        explain_assembly_run(&ledger, SolveRunId::parse_hex(&spin_out.run).unwrap()).unwrap();
    let spin = extract_probe_values(spin_exp.probe_series_json.as_deref(), "turn");
    assert_eq!(spin.len(), turn.len());
    assert!(
        spin_exp
            .probe_series_json
            .unwrap()
            .contains("\"unit\":\"rad/s\"")
    );
    for (n, got) in (0_u32..).zip(&spin) {
        let k = f64::from(n);
        let want = w0 * (k * phi).cos();
        assert!((got - want).abs() <= 32.0 * f64::EPSILON * w0 * k.max(1.0));
    }
    // Killed after the run, the resumed probe stage reads the turn from the retained trace.
    let killed = Ledger::open(":memory:").unwrap();
    let plan = AssemblyCancelPlan {
        cancel_after: Some(AssemblyStage::Run),
        cancel_pre_publish: None,
    };
    let src = rotor("angle", "0 0 0 0 0 0");
    let mut clk = step_clock(0.1);
    let err = run_assembly(
        &killed,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut clk,
        plan,
    )
    .expect_err("cancelled after the run");
    assert_eq!(err.code, "cli-solve-cancelled");
    let run_id = SolveRunId::parse_hex(&out.run).unwrap();
    let (resumed, _) = resume_assembly(&killed, run_id, &mut clk, AssemblyCancelPlan::default())
        .expect("the probe stage resumes from the retained trace");
    assert_eq!(
        resumed.prior_stages as usize,
        AssemblyStage::Run as usize + 1
    );
    assert_eq!(
        resumed.stages.last().unwrap().receipt,
        out.stages.last().unwrap().receipt
    );
    for (quantity, dims) in [("position", "1 0 0 0 0 0"), ("velocity", "1 0 -1 0 0 0")] {
        let e = run_assembly(
            &Ledger::open(":memory:").unwrap(),
            rotor(quantity, dims).as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .expect_err("a position or velocity probe on a turning body refuses");
        assert_eq!(
            (e.code, e.stage),
            ("cli-assembly-probe-unsupported", Some("probe"))
        );
        assert!(e.what.contains("probe `angle`"), "{quantity}: {}", e.what);
    }
}

/// Bead 3gc12.11.16: an involute gear pair declared in a `.fsim` runs through
/// `frankensim assembly run`. A steel 20-tooth pinion at 10 rad/s drives a
/// 40-tooth wheel at rest (module 2 mm, face 15 mm) through a 500 N m/rad mesh
/// card, 2000 steps of 0.1 ms. Oracle, independent of the kernel: the
/// implicit-midpoint recurrence of `[w1, w2, e]` with `I1 w1' = k e`,
/// `I2 w2' = (z2 / z1) k e`, `e' = -w1 - (z2 / z1) w2`, each turn stepped by its
/// mean speed, `I = rho V (r_pitch^2 + r_bore^2) / 2` from the declared sides
/// and the card's density. The probes read both turns.
#[test]
#[allow(clippy::needless_range_loop)]
fn a_gear_pair_fsim_turns_the_wheel_at_the_tooth_ratio() {
    let (rho, k, w0, dt, steps) = (7850.0_f64, 500.0, 10.0, 1.0e-4, 2000_u32);
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, "gear-mesh");
    let torsional = Dims([2, 1, -2, 0, 0, 0]);
    let mesh_k = claim("mesh_stiffness", k, torsional, obs, "gear-mesh-k");
    claims.insert_claim(mesh_k).unwrap();
    let mesh = interface_pack("gear-mesh", ["steel"; 2], "oil-film", claims);
    let steel = material_pack("steel", rho, 470.0, 200.0e9);
    let packs = CardPackSet::admit(vec![steel, mesh]).unwrap();
    let card = packs.interfaces()[0].card().to_hex();
    let gear = |name: &str, z: u32, bore: &str, w: f64| {
        format!(
            r#"(part "{name}" :kind rigid-body :geometry (gear :teeth {z} :module 0.002m
    :face-width 0.015m :pressure-angle 20deg :bore-radius {bore}) :material "steel"
    :query-temp 293.15K :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w:?}rad/s)))"#
        )
    };
    let src = format!(
        r#"(assembly "gear_pair" (version 1) (units "SI") (seed 0x47)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 600s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 600s :ops (assembly.*)) (reference-state unloaded)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 0.2s :dt 0.0001s :sample-rate 10000Hz)
  {} {}
  (gear-mesh "m" :driver "pinion" :driven "wheel" :pressure-angle 20deg
    :center-distance 0.06m :card "{card}")
  (probe "a1" :kind field-quantity :target "pinion" :sample-rate 10000Hz
    :quantity "angle" :dims (0 0 0 0 0 0))
  (probe "a2" :kind field-quantity :target "wheel" :sample-rate 10000Hz
    :quantity "angle" :dims (0 0 0 0 0 0)))"#,
        gear("pinion", 20, "0.004m", w0),
        gear("wheel", 40, "0.006m", 0.0),
    );
    let ledger = Ledger::open(":memory:").unwrap();
    // Interrupt immediately before the page is sealed. Reusing the trace
    // must preserve the gear checks and the mesh stiffness from the card.
    let mut clock = step_clock(0.1);
    let stop = AssemblyCancelPlan {
        cancel_after: Some(AssemblyStage::Probe),
        cancel_pre_publish: None,
    };
    let failed = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut clock,
        stop,
    )
    .unwrap_err();
    assert_eq!(failed.code, "cli-solve-cancelled");
    let id = SolveRunId::parse_hex(failed.run.as_deref().unwrap()).unwrap();
    let (resumed, _) =
        resume_assembly(&ledger, id, &mut clock, AssemblyCancelPlan::default()).unwrap();
    let report = page(&ledger, resumed.stages.last().unwrap().op_id);
    assert!(report.contains("gear-mesh:m"), "{report}");
    assert!(report.contains("mesh stiffness 500 N m/rad"), "{report}");
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let pj = exp.probe_series_json.as_deref();
    let (a1, a2) = (
        extract_probe_values(pj, "a1"),
        extract_probe_values(pj, "a2"),
    );
    assert_eq!((a1.len(), a2.len()), (2001, 2001));

    let inertia = |teeth: u32, bore: f64| {
        let r = 0.001 * f64::from(teeth);
        let vol = std::f64::consts::PI * (r * r - bore * bore) * 0.015;
        0.5 * rho * vol * (r * r + bore * bore)
    };
    let (i1, i2, g) = (inertia(20, 0.004), inertia(40, 0.006), 2.0);
    let a = [[0.0, 0.0, k / i1], [0.0, 0.0, g * k / i2], [-1.0, -g, 0.0]];
    let (mut x, mut turn) = ([w0, 0.0, 0.0], [0.0_f64; 2]);
    assert_eq!((a1[0], a2[0]), (0.0, 0.0));
    for n in 1..=steps {
        // Midpoint: (1 - dt A / 2) x' = (1 + dt A / 2) x, solved by elimination.
        let mut m = [[0.0; 4]; 3];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, &arc) in a[r].iter().enumerate() {
                let eye = if r == c { 1.0 } else { 0.0 };
                row[c] = eye - 0.5 * dt * arc;
                row[3] += (eye + 0.5 * dt * arc) * x[c];
            }
        }
        for p in 0..3 {
            let piv = (p..3)
                .max_by(|&i, &j| m[i][p].abs().total_cmp(&m[j][p].abs()))
                .unwrap();
            m.swap(p, piv);
            for r in p + 1..3 {
                let f = m[r][p] / m[p][p];
                for c in p..4 {
                    m[r][c] -= f * m[p][c];
                }
            }
        }
        let old = x;
        for r in (0..3).rev() {
            x[r] = (m[r][3] - (r + 1..3).map(|c| m[r][c] * x[c]).sum::<f64>()) / m[r][r];
        }
        for (t, (o, v)) in turn.iter_mut().zip(old.iter().zip(&x)) {
            *t += 0.5 * dt * (o + v);
        }
        // The speeds agree within 32 eps n w0 a step (fs-system's oracle test), so a
        // turn within the sum of those over the steps, doubled.
        let nf = f64::from(n);
        let tol = 32.0 * f64::EPSILON * nf * nf * dt * w0;
        let i = usize::try_from(n).unwrap();
        let (got1, got2) = (a1[i], a2[i]);
        assert!(
            (got1 - turn[0]).abs() <= tol && (got2 - turn[1]).abs() <= tol,
            "step {n}: turns {got1} {got2}, oracle {} {}",
            turn[0],
            turn[1]
        );
    }
    let ratio = a2[2000] / a1[2000];
    assert!(
        (ratio + 0.5).abs() <= 0.005,
        "the wheel turned {ratio} of the pinion's turn"
    );
}

/// A balance on a hairspring, from a `.fsim` (bead `frankensim-rc-1109-root-3gc12.13.6`):
/// a steel box turning on a revolute staff that mounts a spiral spring part. The spring is
/// `k = E h t^3 / (12 L)`, `L = 2 pi r_mean turns`, from the declared blade and the card's
/// `E`, and the balance's inertia `I = rho V (lx^2 + ly^2) / 12` about the staff. Released
/// at zero twist with spin `w0`, the implicit midpoint steps `(omega theta, w)` by the
/// rotation through `phi = 2 atan(omega dt / 2)`, `omega^2 = k / I`, so the probed turn is
/// `theta_n = (w0 / omega) sin(n phi)`: the beat comes from the declared geometry.
#[test]
fn a_balance_on_a_hairspring_fsim_beats_at_the_frequency_its_blade_gives() {
    let (rho, e, w0, dt) = (7850.0_f64, 200.0e9, 1.0_f64, 1.0e-3);
    let steel = material_pack("steel", rho, 470.0, e);
    let packs = CardPackSet::admit(vec![steel]).unwrap();
    let src = format!(
        r#"(assembly "balance" (version 1) (units "SI") (seed 0x48)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 600s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 600s :ops (assembly.*)) (reference-state unloaded)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 1.0s :dt 0.001s :sample-rate 1000Hz)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m) :material "steel"
    :query-temp 293.15K :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w0:?}rad/s)))
  (part "hairspring" :kind spring-beam :geometry (spiral-spring :inner-radius 0.0005m
    :outer-radius 0.0025m :turns 12 :blade-thickness 0.00005m :blade-height 0.0003m)
    :material "steel" :query-temp 293.15K :physics (mechanics) :fidelity lumped)
  (joint "staff" :kind revolute :parent root :child "balance" :axis (0.0 0.0 1.0)
    :spring "hairspring")
  (probe "turn" :kind field-quantity :target "balance" :sample-rate 1000Hz
    :quantity "angle" :dims (0 0 0 0 0 0)))"#
    );
    let ledger = Ledger::open(":memory:").unwrap();
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src).unwrap()).unwrap();
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let turn = extract_probe_values(exp.probe_series_json.as_deref(), "turn");
    assert_eq!(turn.len(), 1001);

    let pi = std::f64::consts::PI;
    let k = e * 0.0003 * 0.000_05_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0);
    let inertia = rho * (0.01 * 0.01 * 0.001) * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;
    let omega = (k / inertia).sqrt();
    let phi = 2.0 * (0.5 * omega * dt).atan();
    let amplitude = w0 / omega;
    for (n, &got) in (0_u32..).zip(&turn) {
        let nf = f64::from(n);
        let want = amplitude * (nf * phi).sin();
        // Round-off a step of a few eps of the swing, summed over the steps.
        let tol = 64.0 * f64::EPSILON * (nf + 1.0) * amplitude;
        assert!(
            (got - want).abs() <= tol,
            "step {n}: turn {got}, closed form {want}"
        );
    }
    // The swing turns back where the closed form puts it: a half period of pi / phi steps.
    let first_return = turn.iter().position(|&a| a < 0.0).unwrap();
    let half = pi / phi;
    assert_eq!(f64::from(u32::try_from(first_return).unwrap()), half.ceil());
}

/// A NormalLoad from its `.fsim` (bead 3gc12.11.17): a steel ball rests on a held flat at its Hertz
/// equilibrium under its own weight, and the contact's reaction is the normal force of a sled's dry
/// friction on a held base. The ball does not move, so the reaction is its weight `m_b g`; the sled
/// then slows at the constant `mu_k m_b g / m_s`, which the implicit midpoint integrates exactly, to
/// rest at `t = v0 m_s / (mu_k m_b g)`, where static friction holds it.
#[test]
fn a_hertz_reaction_loads_a_sleds_dry_friction_from_its_fsim() {
    let (young, nu, rho) = (200.0e9_f64, 0.3_f64, 7850.0_f64);
    let (r, v0, dt, g, mu_k) = (0.05_f64, 0.1_f64, 1.0e-4_f64, 9.80665_f64, 0.3_f64);
    let packs = CardPackSet::admit(vec![
        elastic_pack("hz-steel", rho, young, nu),
        dry_friction_pack("dry-good", "S355-ground", Some(0.5), mu_k),
    ])
    .unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    // Hertz (Johnson 1985, sec. 4.2): a sphere on a flat of the same steel, K = 4/3 E* sqrt(R), the
    // weight held at the closure delta = (m_b g / K)^(2/3).
    let m_b = rho * 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    let k = 4.0 / 3.0 * young / (2.0 * (1.0 - nu * nu)) * r.sqrt();
    let delta = (m_b * g / k).powf(2.0 / 3.0);
    let a = mu_k * m_b * g / (rho * 0.1 * 0.1 * 0.05);
    let free = |part: &str, geometry: &str, v: f64| {
        format!(
            "(part \"{part}\" :kind rigid-body :geometry {geometry} :material \"hz-steel\" \
             :query-temp 293.15K :physics (mechanics) :fidelity lumped :initial (:position \
             (0m 0m 0m) :orientation (1 0 0 0) :linear-velocity ({v}m/s 0m/s 0m/s) \
             :angular-velocity (0rad/s 0rad/s 0rad/s)))"
        )
    };
    let held = |part: &str| {
        format!(
            "(part \"{part}\" :kind driven-body :geometry (box 0.2m 0.2m 0.02m) :material \
             \"hz-steel\" :query-temp 293.15K :physics (mechanics) :fidelity lumped) (source \
             \"hold_{part}\" :part \"{part}\" :port \"mechanics\" :history (constant 0m/s))"
        )
    };
    let src = format!(
        r#"(assembly "loaded_sled" (version 1) (units "SI") (seed 0x47)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*)) (reference-state assembled)
  (environment earth-lab-air)
  (time-plan :horizon 0.05s :dt 0.0001s :sample-rate 10000Hz)
  {} {} {} {}
  (joint "drop" :kind prismatic :parent root :child "ball" :axis (0 0 1))
  (interface "seat" :kind hertz-contact :a "ball" :b "flat" :maximum-force 1000N :maximum-penetration 0.0001m :initial-closure {delta:.24}m)
  (interface "pad" :kind mechanical-contact :a "sled" :b "base" :card "S355-ground" :family "dry-friction" :reference-normal-force 40N :initial-slip 0.1m/s :query-at (sliding_speed 0.1m/s) :accept-substitute "test bodies")
  (interface "press" :kind normal-load :a "sled" :b "ball")
  (probe "sled_v" :kind field-quantity :target "sled" :quantity "velocity" :dims (1 0 -1 0 0 0) :sample-rate 10000Hz)
  (probe "ball_x" :kind field-quantity :target "ball" :quantity "position" :dims (1 0 0 0 0 0) :sample-rate 10000Hz))"#,
        free("ball", "(sphere 0.05m)", 0.0),
        held("flat"),
        free("sled", "(box 0.1m 0.1m 0.05m)", v0),
        held("base"),
    );
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src).unwrap()).unwrap();
    let exp = explain_assembly_run(&ledger, id).unwrap();
    let pj = exp.probe_series_json.as_deref();
    let v = extract_probe_values(pj, "sled_v");
    let x = extract_probe_values(pj, "ball_x");
    // Kinetic friction while the slip stays positive, then held at rest.
    let n_stop = (v0 / (a * dt)).floor();
    assert_eq!(v.len(), 501);
    let mut worst = 0.0_f64;
    for (n, vn) in v.iter().enumerate() {
        let nf = f64::from(u32::try_from(n).unwrap());
        let want = if nf <= n_stop { v0 - a * nf * dt } else { 0.0 };
        worst = worst.max((vn - want).abs());
        let tol = 64.0 * f64::EPSILON * (nf + 1.0) * v0;
        assert!((vn - want).abs() <= tol, "step {n}: v {vn} against {want}");
    }
    // The ball stays at its equilibrium: the reaction it feeds the friction is its weight.
    let x_worst = x.iter().map(|xn| (xn - x[0]).abs()).fold(0.0_f64, f64::max);
    assert!(x_worst <= 1.0e-9 * delta, "ball moved {x_worst} m");
    eprintln!("NL_MEASURED worst_v {worst:e} ball_x {x_worst:e} delta {delta:e} a {a} {n_stop}");
    let rcpt = exp.lowering_receipt_json.as_deref().unwrap();
    assert!(rcpt.contains("normal_load_signal") && rcpt.contains("reference_normal_force"));
    let press = r#":kind normal-load :a "sled" :b "ball""#;
    for (bad, want) in [
        (
            src.replace(":reference-normal-force 40N", ":normal-force 40N"),
            "both normal_force and NormalLoad given",
        ),
        (
            src.replace(" :reference-normal-force 40N", ""),
            "NormalLoad requires reference_normal_force",
        ),
        (
            src.replace(press, r#":kind normal-load :a "sled" :b "base""#),
            "NormalLoad needs one dry-friction (a) and one HertzContact (b)",
        ),
        (
            src.replace(press, &format!("{press} :card \"S355-ground\"")),
            "a normal load takes no card or state",
        ),
    ] {
        let msg = run_dry_fsim(&ledger, &packs, &bad).unwrap_err();
        assert!(msg.contains(want), "expected `{want}` in: {msg}");
    }
}

#[test]
fn nasa_steel316_heated_bar_runs_from_its_published_material_pack() {
    let bytes = include_bytes!("../../../examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let packs = CardPackSet::admit(vec![RawCardPack {
        kind: CardPackKind::Material,
        source: "stainless-316-nasa.fsmcdpk".into(),
        bytes: bytes.to_vec(),
        expect: None,
    }])
    .unwrap();
    let source = include_str!("../../../examples/assemblies/steel316_heated_bar.fsim");
    let ledger = Ledger::open(":memory:").unwrap();
    let run = |source: &str| {
        run_assembly(
            &ledger,
            source.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
    };
    let (out, _) = run(source).unwrap();
    assert_eq!(out.status, SolveRunStatus::Completed);
    let report = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let temperatures = extract_probe_values(report.probe_series_json.as_deref(), "mean_temperature");
    // Table 23 density and specific heat at the authored 300 K reference.
    // The insulated bar receives exactly 20 J during the declared 1 s.
    let capacity = 7960.74 * 467.69 * (0.04 * 0.02 * 0.02);
    let final_k = *temperatures.last().unwrap();
    assert!((final_k - (290.0 + 20.0 / capacity)).abs() < 1e-7, "{final_k}");

    let bad_context =
        source.replace("source-generic-316-identity 1", "source-generic-316-identity 0");
    assert!(run(&bad_context).is_err(), "lost a source applicability coordinate");
    let hot = source.replace(":temperature 290K", ":temperature 401K");
    let refusal = run(&hot).unwrap_err();
    assert!(refusal.what.contains("thermal_conductivity"), "{}", refusal.what);
    // Heated out of the 273 to 400 K of its card during the run, the bar is named with that range
    // and with what helps, not with the kernel's own words.
    let heated = source
        .replace("(constant 20W)", "(constant 900W)")
        .replace(":horizon 1s :dt 0.2s", ":horizon 1000s :dt 100s")
        .replace(":sample-rate 5Hz", ":sample-rate 0.01Hz");
    let refusal = run(&heated).unwrap_err();
    assert_eq!(refusal.code, "cli-assembly-step");
    assert!(
        refusal.what.starts_with("`fe_conduction.bar` came to "),
        "{}",
        refusal.what
    );
    let range = "its material card covers 273 K to 400 K";
    assert!(refusal.what.contains(range), "{}", refusal.what);
    assert!(refusal.fix.contains("lower the heat"), "{}", refusal.fix);
}

fn clone_pack_with_rel_uncertainty(bytes: &[u8], tag: &str, frac: f64) -> RawCardPack {
    let orig = NormalizedMaterialCardPack::from_bytes(bytes).expect("decode seed pack");
    let mut cs = ClaimSet::new();
    for oid in orig.claims_pack().claims().observation_ids() {
        if let Some(obs) = orig.claims_pack().claims().observation(oid) {
            cs.register_observation(obs.clone()).unwrap();
        }
    }
    for (_, cl) in orig.claims_pack().claims().claims_ordered() {
        let mut next = cl.clone();
        next.uncertainty = UncertaintyModel::RelativeHalfWidth {
            fraction: frac,
            confidence: 0.95,
        };
        cs.insert_claim(next).unwrap();
    }
    let norm = NormalizedPack::new(
        format!("{tag}-unc"),
        "fs-cli-test-compiler-v1",
        hash_bytes(tag.as_bytes()),
        "CC-BY-4.0",
        cs,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let state = orig.card().id().clone();
    let pack = match orig.model_pack() {
        Some(mp) => NormalizedMaterialCardPack::new_with_models(state, norm, mp.clone()).unwrap(),
        None => NormalizedMaterialCardPack::new(state, norm).unwrap(),
    };
    RawCardPack {
        kind: CardPackKind::Material,
        source: format!("{tag}-unc.fsmcdpk"),
        bytes: pack.to_bytes(),
        expect: None,
    }
}

fn json_term_val(qb: &str, kind: &str) -> f64 {
    let needle = format!("\"kind\":\"{kind}\",\"state\":\"measured\",\"value\":");
    let tail = qb
        .split(&needle)
        .nth(1)
        .unwrap_or_else(|| panic!("missing measured `{kind}` in {qb}"));
    tail.split(',').next().unwrap().parse::<f64>().unwrap()
}

/// Bead `frankensim-rc-1109-root-3gc12.11.8` Stage 4:
/// Gas-piston modal Rüchardt frequency requirement with all 8 terms populated
/// (Wilkinson eigenpair roundoff, tightened solver, step-halving, cylinder
/// `radius`/`height` geometry, stated steel + N2 card uncertainty, ambient
/// pressure/temperature BC, model-form, measurement) produces determinate
/// `pass` and `fail`, with geometry/parameter/BC half-widths matching the
/// closed-form Rüchardt sensitivity; swapping back to unstated gallery cards
/// flips `parameters` to `NO-DATA` (`indeterminate`).
#[test]
fn stage4_gas_piston_frequency_all_eight_terms() {
    let steel_bytes = include_bytes!(
        "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
    );
    let n2_bytes = include_bytes!(
        "../../../examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk"
    );
    let unc_packs = CardPackSet::admit(vec![
        clone_pack_with_rel_uncertainty(steel_bytes, "steel", 0.01),
        clone_pack_with_rel_uncertainty(n2_bytes, "n2", 0.002),
    ])
    .unwrap();
    let gallery_packs = CardPackSet::admit(vec![
        RawCardPack {
            kind: CardPackKind::Material,
            source: "steel".into(),
            bytes: steel_bytes.to_vec(),
            expect: None,
        },
        RawCardPack {
            kind: CardPackKind::Material,
            source: "n2".into(),
            bytes: n2_bytes.to_vec(),
            expect: None,
        },
    ])
    .unwrap();

    // Omit :query-at (pressure ...) on gas so p0 follows environment.ambient-pressure
    // directly under BC corner sweeps (no hidden query override).
    let gp_base = include_str!("../../../examples/assemblies/gas_piston.fsim")
        .replace(":query-at (pressure 90000Pa)\n    ", "")
        .replace(
            "(requirement \"ruchardt_freq\" :analysis modal :probe \"modal.frequency_hz\" :stat max :relation at-least :limit 11.5Hz)",
            "(envelope geometry :part \"gas\" :axis radius :half-width 0.0005m :source \"ISO 2768-m bore\")\n  \
             (envelope geometry :part \"gas\" :axis height :half-width 0.001m :source \"ISO 2768-m stroke\")\n  \
             (envelope boundary-conditions :target \"environment.ambient-pressure\" :half-width 500Pa :source \"barometer\")\n  \
             (envelope boundary-conditions :target \"environment.ambient-temp\" :half-width 1K :source \"PRT\")\n  \
             (envelope model-form :probe \"modal.frequency_hz\" :half-width 0.05Hz :source \"ideal-gas-adiabatic\")\n  \
             (envelope measurement :probe \"modal.frequency_hz\" :half-width 0.02Hz :source \"counter\")\n  \
             (requirement \"ruchardt_freq\" :analysis modal :probe \"modal.frequency_hz\" :stat max :relation at-least :limit 11.5Hz)",
        );

    let ledger = Ledger::open(":memory:").unwrap();
    let run_modal = |src: &str, packs: &CardPackSet| -> String {
        let out = run_assembly(
            &ledger,
            src.as_bytes(),
            packs,
            AssemblyAnalysisMode::Modal,
            &mut step_clock(0.1),
            AssemblyCancelPlan::default(),
        )
        .unwrap()
        .0;
        let id = SolveRunId::parse_hex(&out.run).unwrap();
        explain_assembly_run(&ledger, id)
            .unwrap()
            .qoi_budget_json
            .unwrap()
    };

    // 1. All 8 terms populated -> determinate PASS with empty unmeasured_terms.
    let qb_pass = run_modal(&gp_base, &unc_packs);
    assert!(
        qb_pass.contains("\"outcome\":\"pass\"") && qb_pass.contains("\"unmeasured_terms\":[]"),
        "expected 8/8 determinate pass: {qb_pass}"
    );
    let ro = json_term_val(&qb_pass, "roundoff");
    let geom = json_term_val(&qb_pass, "geometry");
    let par = json_term_val(&qb_pass, "parameters");
    let bc = json_term_val(&qb_pass, "boundary-conditions");
    let mf = json_term_val(&qb_pass, "model-form");
    let meas = json_term_val(&qb_pass, "measurement");
    let _sol = json_term_val(&qb_pass, "solver-algebraic");
    let _disc = json_term_val(&qb_pass, "discretization");
    // Analytical Rüchardt sensitivity check: f = sqrt(gamma*p0*pi*r^2/(m*h)) / (2*pi)
    // at ambient p0 = 90000 Pa (steel rho = 7800 kg/m^3) -> nominal f ~ 12.024 Hz;
    // dr/r = 0.0005/0.15 = 0.333%, dh/h = 0.001/0.20 = 0.5% ->
    // worst geometry corner df/f ~ (1 + 0.00333)/sqrt(1 - 0.005) - 1 ~ 0.00585 -> ~0.0703 Hz;
    // parameter corner (1% steel density): 1/sqrt(0.99) - 1 ~ 0.00504 -> ~0.0606 Hz;
    // BC corner (500 Pa / 90000 Pa = 0.556%): sqrt(1.00556) - 1 ~ 0.00277 -> ~0.0334 Hz.
    assert!(ro > 0.0 && ro < 1.0e-5, "unexpected modal roundoff {ro}");
    assert!((geom - 0.0703).abs() < 0.003, "geom={geom}");
    assert!((par - 0.0606).abs() < 0.003, "par={par}");
    assert!((bc - 0.0334).abs() < 0.003, "bc={bc}");
    assert!((mf - 0.05).abs() < 1.0e-12 && (meas - 0.02).abs() < 1.0e-12);

    // 2. Raising limit above nominal + total half-width yields determinate FAIL.
    let gp_fail = gp_base.replace(":limit 11.5Hz", ":limit 12.5Hz");
    let qb_fail = run_modal(&gp_fail, &unc_packs);
    assert!(
        qb_fail.contains("\"outcome\":\"fail\"") && qb_fail.contains("\"unmeasured_terms\":[]"),
        "expected 8/8 determinate fail: {qb_fail}"
    );

    // 3. Unstated card uncertainty flips `parameters` to NO-DATA -> indeterminate.
    let qb_nodata = run_modal(&gp_base, &gallery_packs);
    assert!(
        qb_nodata.contains("\"outcome\":\"indeterminate\"")
            && qb_nodata.contains("\"unmeasured_terms\":[\"parameters\"]")
            && qb_nodata.contains("\"kind\":\"parameters\",\"state\":\"no-data\""),
        "expected parameters-only NO-DATA: {qb_nodata}"
    );
}

/// Bead `frankensim-rc-1109-root-3gc12.11.8` Stage 4: hairspring `"rad"`
/// requirement populates `roundoff` via mounted spiral-spring `torsional_stiffness`.
#[test]
fn stage4_hairspring_rad_requirement_populates_torsional_roundoff() {
    let steel_bytes = include_bytes!(
        "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
    );
    let ledger = Ledger::open(":memory:").unwrap();
    let hs_src = include_str!("../../../examples/assemblies/balance_hairspring.fsim");
    let hs_packs = CardPackSet::admit(vec![RawCardPack {
        kind: CardPackKind::Material,
        source: "steel".into(),
        bytes: steel_bytes.to_vec(),
        expect: None,
    }])
    .unwrap();
    let hs_out = run_assembly(
        &ledger,
        hs_src.as_bytes(),
        &hs_packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .unwrap()
    .0;
    let hs_id = SolveRunId::parse_hex(&hs_out.run).unwrap();
    let hs_qb = explain_assembly_run(&ledger, hs_id)
        .unwrap()
        .qoi_budget_json
        .unwrap();
    assert!(
        hs_qb.contains("\"id\":\"swing_cap\"")
            && hs_qb.contains("\"unit\":\"rad\"")
            && hs_qb.contains("\"kind\":\"roundoff\",\"state\":\"measured\""),
        "expected measured rad roundoff on balance_hairspring: {hs_qb}"
    );
}

fn balance_temp_fsim(
    name: &str,
    bal_exp_clause: &str,
    spring_mat: &str,
    spring_query_at: &str,
    w0: f64,
) -> String {
    format!(
        r#"(assembly "{name}" (version 1) (units "SI") (seed 0x48)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 600s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 600s :ops (assembly.*)) (reference-state unloaded)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 1.0s :dt 0.001s :sample-rate 1000Hz)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m)
    :material "beryllium-copper-c17200-ngk-reference"
    :query-at (temperature 293.15K source-temper-known 0 source-pressure-known 0)
    {bal_exp_clause}
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w0:?}rad/s)))
  (part "hairspring" :kind spring-beam :geometry (spiral-spring :inner-radius 0.0005m
    :outer-radius 0.0025m :turns 12 :blade-thickness 0.00005m :blade-height 0.0003m)
    :material "{spring_mat}" :query-at ({spring_query_at})
    :physics (mechanics) :fidelity lumped)
  (joint "staff" :kind revolute :parent root :child "balance" :axis (0.0 0.0 1.0)
    :spring "hairspring")
  (probe "turn" :kind field-quantity :target "balance" :sample-rate 1000Hz
    :quantity "angle" :dims (0 0 0 0 0 0)))"#
    )
}

fn becu_exp_clause(temp_k: f64) -> String {
    format!(
        ":expansion-material \"beryllium-copper-nist-thermal-reference\" \
         :expansion-query-at (temperature {temp_k}K engineering-reference-model 1 \
         source-family-nist-beryllium-copper 1 source-processing-known 0 \
         source-pressure-known 0 source-specimens-matched 0 source-orientation-known 0 \
         source-product-form-known 0 source-temper-known 0)"
    )
}

fn invar_query_at(temp_k: f64) -> String {
    format!(
        "temperature {temp_k}K engineering-reference-model 1 \
         source-family-nist-invar-fe36ni 1 source-processing-known 0 \
         source-pressure-known 0 source-specimens-matched 0 source-orientation-known 0 \
         source-product-form-known 0 source-temper-known 0"
    )
}

/// Recovers the discrete midpoint frequency `omega` from a sine turn series
/// `theta_n = (w0 / omega) sin(n phi)`, `phi = 2 atan(omega dt / 2)`, verifying
/// every sample against the closed form.
fn verify_midpoint_beat_and_omega(
    turn: &[f64],
    k_theta: f64,
    inertia: f64,
    w0: f64,
    dt: f64,
) -> f64 {
    assert_eq!(turn.len(), 1001);
    let omega = (k_theta / inertia).sqrt();
    let phi = 2.0 * (0.5 * omega * dt).atan();
    let amplitude = w0 / omega;
    for (n, &got) in (0_u32..).zip(turn) {
        let nf = f64::from(n);
        let want = amplitude * (nf * phi).sin();
        let tol = 64.0 * f64::EPSILON * (nf + 1.0) * amplitude;
        assert!(
            (got - want).abs() <= tol,
            "step {n}: turn {got}, closed form {want}"
        );
    }
    // Extract discrete phase increment directly from the probed turn series
    // via `2 cos(phi) = (theta_{n+1} + theta_{n-1}) / theta_n` at peak swing.
    let peak = (1..turn.len() - 1)
        .max_by(|&a, &b| turn[a].abs().total_cmp(&turn[b].abs()))
        .unwrap();
    let cos_phi = 0.5 * (turn[peak + 1] + turn[peak - 1]) / turn[peak];
    let phi_obs = cos_phi.clamp(-1.0, 1.0).acos();
    2.0 * (0.5 * phi_obs).tan() / dt
}

/// Synthetic Elinvar-condition hairspring test fixture (explicitly labeled as a
/// test fixture, not a measured alloy card) satisfying Guillaume's thermal
/// compensation condition `(1/E)dE/dT + 3*alpha_s - 2*alpha_b = 0` against the
/// real NIST BeCu balance expansion over `275..293 K`.
fn synthetic_elinvar_pack(alpha_b: f64) -> RawCardPack {
    let mut claims = ClaimSet::new();
    let obs = reg_obs(&mut claims, "synthetic-elinvar-fixture");
    let alpha_s = 6.0e-6_f64;
    let e_293 = 185.0e9_f64;
    // Exact secant compensation: E(275) * lambda_s(275)^3 / lambda_b(275)^2 = E(293).
    let dt = -18.0_f64;
    let lambda_s_275 = 1.0 + alpha_s * dt;
    let lambda_b_275 = 1.0 + alpha_b * dt;
    let e_275 = e_293 * lambda_b_275.powi(2) / lambda_s_275.powi(3);
    let temp = Dims([0, 0, 0, 1, 0, 0]);
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("young-modulus", MODULUS),
            value: PropertyValue::Curve {
                abscissa: "temperature".to_owned(),
                abscissa_dims: temp,
                knots: vec![(275.0, e_275), (293.0, e_293)],
                dims: MODULUS,
            },
            validity: ValidityDomain::unconstrained().with("temperature", 275.0, 293.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: prov("synthetic-elinvar-fixture-E"),
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("linear-expansion-relative-to-293k", Dims::NONE),
            value: PropertyValue::Curve {
                abscissa: "temperature".to_owned(),
                abscissa_dims: temp,
                knots: vec![(275.0, alpha_s * dt), (293.0, 0.0)],
                dims: Dims::NONE,
            },
            validity: ValidityDomain::unconstrained().with("temperature", 275.0, 293.0),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::LinearInside,
            observations: vec![obs],
            provenance: prov("synthetic-elinvar-fixture-eps"),
        })
        .unwrap();
    pack_from_claims("synthetic-elinvar-fixture", claims)
}

/// Bead `frankensim-rc-1109-root-3gc12.13.2`: pocket-watch temperature error
/// (`s/day/K`) emerges from unmodified NIST `E(T)` and `linear-expansion-relative-to-293k`
/// cards + NGK BeCu density through a `.fsim` assembly:
/// 1. Uncompensated NIST 304 stainless hairspring + BeCu balance (`275 K -> 293 K`):
///    `-19.118 s/day/K`; removing the balance expansion card shifts rate by `+1.496 s/day/K`.
/// 2. NIST Invar Fe-36Ni hairspring + BeCu balance (`273.15 K -> 293.15 K -> 298 K`):
///    Guillaume's positive `dE/dT` flips rate error to `+24.243` and `+19.808 s/day/K`.
/// 3. Synthetic Elinvar-condition hairspring + real NIST BeCu balance: cancels drift to
///    `< 0.05 s/day/K`, and removing the balance expansion card breaks compensation by `+1.496 s/day/K`.
/// 4. Out-of-domain temperatures, missing guard axes, and expansion cards without
///    `linear-expansion-relative-to-293k` refuse by name.
#[test]
#[allow(clippy::too_many_lines)]
fn balance_hairspring_rate_per_kelvin_emerges_from_nist_e_and_expansion_cards() {
    let load = |file: &str, bytes: &[u8]| RawCardPack {
        kind: CardPackKind::Material,
        source: file.to_owned(),
        bytes: bytes.to_vec(),
        expect: None,
    };
    let s304 = load(
        "stainless-304-nist-cryogenic.fsmcdpk",
        include_bytes!("../../../examples/assemblies/packs/stainless-304-nist-cryogenic.fsmcdpk"),
    );
    let invar = load(
        "invar-fe36ni-nist-thermal-reference.fsmcdpk",
        include_bytes!(
            "../../../examples/assemblies/packs/invar-fe36ni-nist-thermal-reference.fsmcdpk"
        ),
    );
    let becu_rho = load(
        "beryllium-copper-c17200-ngk-reference.fsmcdpk",
        include_bytes!(
            "../../../examples/assemblies/packs/beryllium-copper-c17200-ngk-reference.fsmcdpk"
        ),
    );
    let becu_exp = load(
        "beryllium-copper-nist-thermal-reference.fsmcdpk",
        include_bytes!(
            "../../../examples/assemblies/packs/beryllium-copper-nist-thermal-reference.fsmcdpk"
        ),
    );

    // Exact NIST BeCu mean linear expansion over 275..293 K for the Elinvar fixture.
    let eps_becu_293 = -5.896_362_812_3e-7_f64;
    let eps_becu_275 = -0.000_318_483_809_204_655_6_f64
        + (275.0 - 274.7) / (277.0 - 274.7)
            * (-0.000_279_176_004_028_43 - -0.000_318_483_809_204_655_6);
    let lambda_becu_275 = (1.0 + eps_becu_275) / (1.0 + eps_becu_293);
    let alpha_becu_18k = (1.0 - lambda_becu_275) / 18.0;
    let elinvar = synthetic_elinvar_pack(alpha_becu_18k);

    let packs = CardPackSet::admit(vec![s304, invar, becu_rho, becu_exp, elinvar]).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();

    let (w0, dt) = (1.0_f64, 1.0e-3_f64);
    let pi = std::f64::consts::PI;
    let f0 = 0.0003 * 0.000_05_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0);
    let rho_becu = 8_248.611_603_640_53_f64;
    let i0_becu = rho_becu * (0.01 * 0.01 * 0.001) * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;

    let run_pair = |name: &str, bal_exp: &str, sp_mat: &str, sp_q: &str| {
        let src = balance_temp_fsim(name, bal_exp, sp_mat, sp_q, w0);
        let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src).unwrap()).unwrap();
        let exp = explain_assembly_run(&ledger, id).unwrap();
        let turn = extract_probe_values(exp.probe_series_json.as_deref(), "turn");
        (turn, exp.lowering_receipt_json.unwrap())
    };

    // 1. NIST 304 stainless steel hairspring + NGK/NIST BeCu balance: 275 K vs 293 K.
    let e_304_275 = 201.173_298_046_875e9_f64;
    let e_304_293 = 199.533_626_924_585e9_f64;
    let lambda_304_275: f64 = (1.0 - 0.000_275_188_253_906_25) / (1.0 + 7.464_619_172_7e-7);

    let (turn_304_275, rcpt_304_275) = run_pair(
        "s304_275k",
        &becu_exp_clause(275.0),
        "stainless-304-nist-cryogenic",
        "temperature 275K source-pressure-known 0",
    );
    let (turn_304_293, _) = run_pair(
        "s304_293k",
        &becu_exp_clause(293.0),
        "stainless-304-nist-cryogenic",
        "temperature 293K source-pressure-known 0",
    );
    let w_304_275 = verify_midpoint_beat_and_omega(
        &turn_304_275,
        e_304_275 * f0 * lambda_304_275.powi(3),
        i0_becu * lambda_becu_275.powi(2),
        w0,
        dt,
    );
    let w_304_293 = verify_midpoint_beat_and_omega(&turn_304_293, e_304_293 * f0, i0_becu, w0, dt);
    let rate_304 = 86_400.0 * (w_304_293 / w_304_275 - 1.0) / 18.0;
    let want_304 = 86_400.0
        * (((e_304_293 / (e_304_275 * lambda_304_275.powi(3))) * lambda_becu_275.powi(2)).sqrt()
            - 1.0)
        / 18.0;
    assert!(
        (rate_304 - want_304).abs() <= 1.0e-7,
        "{rate_304} vs {want_304}"
    );
    assert!(
        (-21.0..=-17.0).contains(&rate_304),
        "expected uncompensated 304 SS rate in [-21, -17] s/day/K, got {rate_304}"
    );
    assert!(rcpt_304_275.contains("young-modulus"));
    assert!(rcpt_304_275.contains("linear-expansion-relative-to-293k"));
    assert!(rcpt_304_275.contains("thermal_expansion_scale"));

    // Card-removal counterfactual: removing BeCu balance expansion shifts rate by +1.496 s/day/K.
    let (turn_304_nobal_275, _) = run_pair(
        "s304_nobal_275k",
        "",
        "stainless-304-nist-cryogenic",
        "temperature 275K source-pressure-known 0",
    );
    let w_304_nobal_275 = verify_midpoint_beat_and_omega(
        &turn_304_nobal_275,
        e_304_275 * f0 * lambda_304_275.powi(3),
        i0_becu,
        w0,
        dt,
    );
    let rate_304_nobal = 86_400.0 * (w_304_293 / w_304_nobal_275 - 1.0) / 18.0;
    let bal_shift = rate_304_nobal - rate_304;
    assert!(
        (bal_shift - 1.496).abs() < 0.01,
        "removing BeCu expansion should shift rate by +1.496 s/day/K, got {bal_shift}"
    );

    // 2. NIST Invar Fe-36Ni hairspring + BeCu balance (273.15 K -> 293.15 K -> 298 K):
    //    positive dE/dT flips the sign of rate error (+24.24 and +19.81 s/day/K).
    let eps_inv_293 = 3.695_206_439_94e-8_f64;
    let lambda_inv_273 = (1.0 - 0.000_021_734_397_478_472_65) / (1.0 + eps_inv_293);
    let lambda_inv_293p15 = (1.0 + 1.770_931_524_654_729e-7) / (1.0 + eps_inv_293);
    let lambda_inv_298 = (1.0 + 0.000_004_499_990_515_830_4) / (1.0 + eps_inv_293);
    let lambda_becu_273 = (1.0 - 0.000_344_874_593_814_467_1) / (1.0 + eps_becu_293);
    let lambda_becu_293p15 = (1.0 + 0.000_002_066_959_166_874_812) / (1.0 + eps_becu_293);
    let eps_becu_298 = 0.000_083_071_870_747_333_96
        + (298.0 - 297.7) / (300.0 - 297.7) * (0.000_124_337 - 0.000_083_071_870_747_333_96);
    let lambda_becu_298 = (1.0 + eps_becu_298) / (1.0 + eps_becu_293);

    let (t_inv_273, _) = run_pair(
        "invar_273k",
        &becu_exp_clause(273.15),
        "invar-fe36ni-nist-thermal-reference",
        &invar_query_at(273.15),
    );
    let (t_inv_293, _) = run_pair(
        "invar_293k",
        &becu_exp_clause(293.15),
        "invar-fe36ni-nist-thermal-reference",
        &invar_query_at(293.15),
    );
    let (t_inv_298, _) = run_pair(
        "invar_298k",
        &becu_exp_clause(298.0),
        "invar-fe36ni-nist-thermal-reference",
        &invar_query_at(298.0),
    );
    let w_inv_273 = verify_midpoint_beat_and_omega(
        &t_inv_273,
        150_142_230_205.226_8 * f0 * lambda_inv_273.powi(3),
        i0_becu * lambda_becu_273.powi(2),
        w0,
        dt,
    );
    let w_inv_293 = verify_midpoint_beat_and_omega(
        &t_inv_293,
        151_927_492_715.763_5 * f0 * lambda_inv_293p15.powi(3),
        i0_becu * lambda_becu_293p15.powi(2),
        w0,
        dt,
    );
    let w_inv_298 = verify_midpoint_beat_and_omega(
        &t_inv_298,
        152_289_880_435.872 * f0 * lambda_inv_298.powi(3),
        i0_becu * lambda_becu_298.powi(2),
        w0,
        dt,
    );
    let rate_inv_cold = 86_400.0 * (w_inv_293 / w_inv_273 - 1.0) / 20.0;
    let rate_inv_warm = 86_400.0 * (w_inv_298 / w_inv_293 - 1.0) / (298.0 - 293.15);
    assert!(
        (rate_inv_cold - 24.243).abs() < 0.01 && (rate_inv_warm - 19.808).abs() < 0.01,
        "Invar positive rate error: cold={rate_inv_cold}, warm={rate_inv_warm}"
    );
    assert!(rate_inv_cold > 0.0 && rate_304 < 0.0);

    // 3. Synthetic Elinvar-condition hairspring + real NIST BeCu balance: cancels drift.
    let (t_el_275, _) = run_pair(
        "elinvar_275k",
        &becu_exp_clause(275.0),
        "synthetic-elinvar-fixture",
        "temperature 275K",
    );
    let (t_el_293, _) = run_pair(
        "elinvar_293k",
        &becu_exp_clause(293.0),
        "synthetic-elinvar-fixture",
        "temperature 293K",
    );
    let w_el_275 = verify_midpoint_beat_and_omega(
        &t_el_275,
        185.0e9 * f0 * lambda_becu_275.powi(2),
        i0_becu * lambda_becu_275.powi(2),
        w0,
        dt,
    );
    let w_el_293 = verify_midpoint_beat_and_omega(&t_el_293, 185.0e9 * f0, i0_becu, w0, dt);
    let rate_elinvar = 86_400.0 * (w_el_293 / w_el_275 - 1.0) / 18.0;
    assert!(
        rate_elinvar.abs() < 1.0e-6,
        "compensated Elinvar-condition pair should cancel thermal drift, got {rate_elinvar} s/day/K"
    );

    // 4. Refusals: out-of-domain E(T) at 300 K, missing guard axis, density-only expansion card.
    for (bad, label) in [
        (
            balance_temp_fsim(
                "s304_ood",
                &becu_exp_clause(300.0),
                "stainless-304-nist-cryogenic",
                "temperature 300K source-pressure-known 0",
                w0,
            ),
            "300 K exceeds 304 SS young-modulus [77, 293] K",
        ),
        (
            balance_temp_fsim(
                "s304_noguard",
                &becu_exp_clause(275.0),
                "stainless-304-nist-cryogenic",
                "temperature 275K",
                w0,
            ),
            "missing source-pressure-known guard",
        ),
        (
            balance_temp_fsim(
                "bad_exp_card",
                ":expansion-material \"beryllium-copper-c17200-ngk-reference\" \
                 :expansion-query-at (temperature 293.15K source-temper-known 0 \
                 source-pressure-known 0)",
                "stainless-304-nist-cryogenic",
                "temperature 275K source-pressure-known 0",
                w0,
            ),
            "expansion card without linear-expansion-relative-to-293k",
        ),
    ] {
        assert!(
            run_dry_fsim(&ledger, &packs, &bad).is_err(),
            "expected refusal for {label}"
        );
    }
}

fn damped_balance_closed_form(t: f64, w0: f64, k_theta: f64, inertia: f64, c_theta: f64) -> f64 {
    let gamma = c_theta / (2.0 * inertia);
    let omega0_sq = k_theta / inertia;
    let disc = omega0_sq - gamma * gamma;
    if disc > 0.0 {
        let wd = disc.sqrt();
        (w0 / wd) * (-gamma * t).exp() * (wd * t).sin()
    } else {
        let beta = (-disc).sqrt();
        (w0 / (2.0 * beta)) * (((beta - gamma) * t).exp() - (-(beta + gamma) * t).exp())
    }
}

/// Bead `frankensim-rc-1109-root-3gc12.13.2`: balance-hairspring stopping when
/// pivot oil viscosity rises at low temperature, driven by the unmodified Shell
/// Heat Transfer Oil S2 pack (`mu = rho(T) * nu(T)` via lumped `shear-film`):
/// - At `373.15 K` (`100 C`, `mu = 3.81 mPa*s`, `zeta = 0.032`): oscillates freely
///   across >= 6 zero crossings, matching the underdamped closed form.
/// - At `313.15 K` (`40 C`, `mu = 21.25 mPa*s`, `zeta = 0.177`): underdamped
///   oscillation across >= 4 zero crossings, matching the underdamped closed form.
/// - At `273.15 K` (`0 C`, `mu = 195.35 mPa*s`, `zeta = 1.623 > 1`): overdamped
///   with zero crossings == 0 (the watch stops cold), matching the overdamped
///   closed form with First-Law energy residual `<= 1e-12 J` and positive entropy.
/// - Removing the oil film restores undamped beats; out-of-domain temperature
///   (`260 K`) and missing guard axes refuse by name.
#[test]
#[allow(clippy::too_many_lines)]
fn balance_hairspring_stops_when_shell_oil_viscosity_rises_at_low_temperature() {
    let load = |file: &str, bytes: &[u8]| RawCardPack {
        kind: CardPackKind::Material,
        source: file.to_owned(),
        bytes: bytes.to_vec(),
        expect: None,
    };
    let steel = load(
        "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
        include_bytes!(
            "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
        ),
    );
    let oil = load(
        "shell-heat-transfer-oil-s2-2011.fsmcdpk",
        include_bytes!(
            "../../../examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk"
        ),
    );
    let packs = CardPackSet::admit(vec![steel, oil]).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();

    let (w0, dt) = (80.0_f64, 1.0e-3_f64);
    let (area, gap) = (1.2e-5_f64, 5.0e-6_f64);
    let pi = std::f64::consts::PI;
    let k_theta = 212.0e9 * (3.0e-4 * 5.0e-5_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0));
    let inertia = 7800.0 * (0.01 * 0.01 * 0.001) * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;
    let j_disk = area * area / (2.0 * pi);

    let make_src = |name: &str, oil_clause: &str| {
        format!(
            r#"(assembly "{name}" (version 1) (units "SI") (seed 0x52)
  (versions (constellation "2026-07") (workspace "test-v1")) (budget (wall 600s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 600s :ops (assembly.*)) (reference-state unloaded)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 1.0s :dt 0.001s :sample-rate 1000Hz)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w0:?}rad/s)))
  (part "hairspring" :kind spring-beam :geometry (spiral-spring :inner-radius 0.0005m
    :outer-radius 0.0025m :turns 12 :blade-thickness 0.00005m :blade-height 0.0003m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (part "plate" :kind driven-body :geometry (box 0.02m 0.02m 0.001m)
    :physics (mechanics) :fidelity lumped)
  (joint "staff" :kind revolute :parent root :child "balance" :axis (0.0 0.0 1.0)
    :spring "hairspring")
  {oil_clause}
  (probe "turn" :kind field-quantity :target "balance" :sample-rate 1000Hz
    :quantity "angle" :dims (0 0 0 0 0 0)))"#
        )
    };
    let oil_at = |temp_k: f64| {
        format!(
            "(interface \"pivot_oil\" :kind shear-film :a \"balance\" :b \"plate\" \
             :fluid \"shell-heat-transfer-oil-s2-2011\" :gap 0.000005m :area 0.000012m^2 \
             :fluid-at (temperature {temp_k}K source-formulation-shell-s2-2011 1 \
             phase-liquid 1 source-pressure-known 0 aged-oil 0))"
        )
    };
    let zero_crossings = |vals: &[f64]| -> usize {
        vals.windows(2)
            .skip(1)
            .filter(|w| (w[0] > 0.0 && w[1] <= 0.0) || (w[0] < 0.0 && w[1] >= 0.0))
            .count()
    };

    let ledger_field = |json: &str, key: &str| -> f64 {
        let needle = format!("\"{key}\":");
        json.split(&needle)
            .nth(1)
            .unwrap()
            .split([',', '}'])
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };

    // Shell S2 exact knots: (T [K], rho [kg/m^3], nu [m^2/s], min_crossings, max_crossings).
    for (label, temp_k, rho, nu, min_zc, max_zc) in [
        ("oil_hot_100c", 373.15, 811.0, 4.7e-6, 6_usize, 8_usize),
        ("oil_warm_40c", 313.15, 850.0, 2.5e-5, 4_usize, 8_usize),
        ("oil_cold_0c", 273.15, 876.0, 2.23e-4, 0_usize, 0_usize),
    ] {
        let src = make_src(label, &oil_at(temp_k));
        let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src).unwrap()).unwrap();
        let exp = explain_assembly_run(&ledger, id).unwrap();
        let turn = extract_probe_values(exp.probe_series_json.as_deref(), "turn");
        assert_eq!(turn.len(), 1001);

        let c_theta = (rho * nu) * j_disk / gap;
        let max_err = (0_u32..)
            .zip(&turn)
            .map(|(n, &got)| {
                let want =
                    damped_balance_closed_form(f64::from(n) * dt, w0, k_theta, inertia, c_theta);
                (got - want).abs()
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 2.0e-3,
            "{label}: max midpoint vs analytic error {max_err:.3e} rad"
        );
        let zc = zero_crossings(&turn);
        assert!(
            (min_zc..=max_zc).contains(&zc),
            "{label}: expected {min_zc}..={max_zc} zero crossings, got {zc}"
        );
        let rcpt = exp.lowering_receipt_json.as_deref().unwrap();
        assert!(rcpt.contains("fluid_density") && rcpt.contains("fluid_kinematic_viscosity"));
        assert!(rcpt.contains("torsional_damping"));
        let wj = exp.window_ledger_json.as_deref().unwrap();
        assert!(ledger_field(wj, "energy_residual_j").abs() <= 1.0e-12);
        assert!(ledger_field(wj, "entropy_generated_j_per_k") > 0.0);
        if max_zc == 0 {
            // Overdamped watch at 0 C: never crosses zero and decays near rest by t = 1 s.
            assert!(turn[1..].iter().all(|&a| a > 0.0));
            assert!(turn[1000] < 0.05 * turn.iter().copied().fold(0.0_f64, f64::max));
        }
    }

    // Removing the oil film restores undamped oscillation (6 zero crossings, constant amplitude).
    let dry_src = make_src("dry_balance", "");
    let dry_id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &dry_src).unwrap()).unwrap();
    let dry_exp = explain_assembly_run(&ledger, dry_id).unwrap();
    let dry_turn = extract_probe_values(dry_exp.probe_series_json.as_deref(), "turn");
    assert_eq!(zero_crossings(&dry_turn), 6);
    let dry_wj = dry_exp.window_ledger_json.as_deref().unwrap();
    assert!(ledger_field(dry_wj, "entropy_generated_j_per_k").abs() <= 1.0e-15);

    // Refusals: out-of-domain temperature (260 K < 273.15 K) and missing aged-oil guard.
    assert!(run_dry_fsim(&ledger, &packs, &make_src("oil_ood", &oil_at(260.0))).is_err());
    let missing_guard = make_src(
        "oil_noguard",
        "(interface \"pivot_oil\" :kind shear-film :a \"balance\" :b \"plate\" \
         :fluid \"shell-heat-transfer-oil-s2-2011\" :gap 0.000005m :area 0.000012m^2 \
         :fluid-at (temperature 273.15K source-formulation-shell-s2-2011 1 \
         phase-liquid 1 source-pressure-known 0))",
    );
    assert!(run_dry_fsim(&ledger, &packs, &missing_guard).is_err());
}

/// A card-backed anchor / Swiss-lever escapement lowered from `.fsim`
/// (bead `frankensim-rc-1109-root-3gc12.13.2` Part 3):
/// - Real tracked `steel-music-wire-ligo-p1400229.fsmcdpk` for the balance +
///   spiral hairspring (`3.38 Hz` natural rate from geometry + `E`).
/// - Bougoffa 2024 (100Cr6 bearing steel on CuZn37Pb2 leaded brass in
///   Neutral-100 oil) two-point friction card (`mu = 0.24` at `323.15 K`,
///   `mu = 0.39` at `473.15 K`, no interpolation) plus a frictionless
///   counterfactual card (`mu = 0.0`).
/// - Proves emergent steady-state balance amplitude matches the exact
///   impulse-minus-unlocking vs viscous-damping balance, shifts downward when
///   card friction rises at `473.15 K`, rises on friction removal, and refuses
///   uninterpolated temperatures, self-locking pallet angles, and missing
///   geometry fields by name.
#[test]
#[allow(clippy::too_many_lines)]
fn anchor_escapement_fsim_emerges_amplitude_from_card_and_geometry() {
    let steel_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let steel_bytes = std::fs::read(&steel_path).expect("read music-wire pack");
    let steel = RawCardPack {
        kind: CardPackKind::Material,
        source: "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk".to_string(),
        bytes: steel_bytes,
        expect: None,
    };

    let make_oil_card = |name: &str, points: &[(f64, f64)]| -> (RawCardPack, String) {
        let mut claims = ClaimSet::new();
        let obs = reg_obs(&mut claims, name);
        for &(t_k, mu) in points {
            let mut val = ValidityDomain::unconstrained().with("T", t_k, t_k);
            val = val
                .with("normal_force", 50.0, 50.0)
                .with("sliding_speed", 0.40, 0.40)
                .with("test_duration", 1800.0, 1800.0);
            claims
                .insert_claim(PropertyClaim {
                    key: PropertyKey::new("kinetic-friction-coefficient", Dims::NONE),
                    value: PropertyValue::Scalar {
                        value: mu,
                        dims: Dims::NONE,
                    },
                    validity: val,
                    uncertainty: UncertaintyModel::Unstated,
                    interpolation: InterpolationPolicy::ConstantWithinValidity,
                    observations: vec![obs],
                    provenance: prov("Bougoffa 2024 100Cr6/CuZn37Pb2 Neutral-100 oil"),
                })
                .unwrap();
        }
        let mk_surf = |chem: &str, tex: &str| SurfaceSpec {
            material: MaterialStateId {
                chemistry: chem.to_string(),
                phase: "wrought".to_string(),
                process: "hardened".to_string(),
                revision: 0,
            },
            texture_frame: tex.to_string(),
        };
        let pack = NormalizedInterfacePack::new(
            mk_surf("100Cr6 chrome bearing steel", "240 mm disc Ra 0.1 um"),
            mk_surf("CuZn37Pb2 leaded brass", "15 mm pin"),
            SystemContext {
                medium: name.to_string(),
                third_body: Some("Neutral-100 mineral oil".to_string()),
                environment: "oil-bath".to_string(),
                history: "Bougoffa 2024 Figure 5 endpoints".to_string(),
            },
            NormalizedPack::new(
                name,
                "fs-cli-test-compiler-v1",
                hash_bytes(name.as_bytes()),
                "CC-BY-4.0",
                claims,
                Vec::new(),
                Vec::new(),
            )
            .unwrap(),
        )
        .unwrap();
        let hex = pack.card().content_hash().to_hex();
        (
            RawCardPack {
                kind: CardPackKind::Interface,
                source: format!("{name}.fsintpk"),
                bytes: pack.to_bytes(),
                expect: None,
            },
            hex,
        )
    };

    let (bougoffa, bougoffa_hex) = make_oil_card(
        "bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil",
        &[(323.15, 0.24), (473.15, 0.39)],
    );
    let (frictionless, frictionless_hex) =
        make_oil_card("frictionless-counterfactual", &[(323.15, 0.0)]);
    let packs = CardPackSet::admit(vec![steel, bougoffa, frictionless]).unwrap();

    // Exact balance & hairspring parameters from steel-music-wire-ligo-p1400229:
    // rho = 7850 kg/m^3, E = 200 GPa -> I = 1.308333e-8 kg*m^2, k = 5.90127e-6 N*m/rad,
    // omega0 = 21.238 rad/s (3.38 Hz).
    let pi = std::f64::consts::PI;
    let rho = 7850.0_f64;
    let e_mod = 200.0e9_f64;
    let inertia = rho * (0.01 * 0.01 * 0.001) * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;
    let k_hair = e_mod * 0.0003 * 0.000_05_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0);
    let omega0 = (k_hair / inertia).sqrt();
    let c_pivot = 2.0 * 0.04 * inertia * omega0; // zeta = 0.04 -> settles cleanly in 12 s
    let tau_e = 2.5e-5_f64;
    let (u0, u1, i0, i1, alpha, draw, ratio) = (
        -0.15_f64, -0.05_f64, -0.05_f64, 0.25_f64, 0.45_f64, 0.15_f64, 0.5_f64,
    );

    let pred_amp = |mu: f64| -> f64 {
        let tan_a = alpha.tan();
        let eta = (1.0 - mu * tan_a) / (1.0 + mu / tan_a);
        let w_net = ratio * tau_e * (eta * (i1 - i0) - (mu + draw.tan()) * (u1 - u0));
        (2.0 * w_net / (pi * c_pivot * omega0)).sqrt()
    };

    let build_fsim = |card: &str, temp_k: f64, lift_rad: f64, w_init: f64| -> String {
        format!(
            r#"(assembly "watch_escapement" (version 1) (units "SI") (seed 0x48)
  (versions (constellation "2026-07") (workspace "test-v1"))
  (budget (wall 600s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 600s :ops (assembly.*))
  (reference-state unloaded)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)
  (time-plan :horizon 12.0s :dt 0.001s :sample-rate 1000Hz)
  (part "frame" :kind driven-body :geometry (box 0.02m 0.02m 0.002m)
    :physics (mechanics) :fidelity lumped)
  (part "balance" :kind rigid-body :geometry (box 0.01m 0.01m 0.001m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (0m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s {w_init:?}rad/s)))
  (part "hairspring" :kind spring-beam :geometry (spiral-spring :inner-radius 0.0005m
    :outer-radius 0.0025m :turns 12 :blade-thickness 0.00005m :blade-height 0.0003m)
    :material "steel-music-wire-ligo-p1400229" :query-temp 293.15K
    :physics (mechanics) :fidelity lumped)
  (joint "staff" :kind revolute :parent root :child "balance" :axis (0.0 0.0 1.0)
    :spring "hairspring" :damping {c_pivot:?}N*m*s)
  (interface "escapement" :kind mechanical-contact :a "frame" :b "balance"
    :card "{card}" :family "anchor-escapement" :accept-substitute "the pallets are not modelled"
    :query-at (T {temp_k:?}K normal_force 50N sliding_speed 0.40m/s test_duration 1800s)
    :unlock-start {u0:?}rad :unlock-end {u1:?}rad
    :impulse-start {i0:?}rad :impulse-end {i1:?}rad
    :pallet-lift-angle {lift_rad:?}rad :draw-angle {draw:?}rad :gear-ratio {ratio:?})
  (source "mainspring" :interface "escapement" :port "escape" :history (constant {tau_e:?}N*m))
  (probe "turn" :kind field-quantity :target "balance" :sample-rate 1000Hz
    :quantity "angle" :dims (0 0 0 0 0 0)))"#
        )
    };

    let measure_tail_amp = |turn: &[f64]| -> f64 {
        let mut peaks = Vec::new();
        for w in turn.windows(3) {
            if (w[1] > w[0] && w[1] >= w[2]) || (w[1] < w[0] && w[1] <= w[2]) {
                peaks.push(w[1].abs());
            }
        }
        assert!(peaks.len() >= 12, "too few oscillations: {}", peaks.len());
        peaks[peaks.len() - 8..].iter().sum::<f64>() / 8.0
    };

    let ledger = Ledger::open(":memory:").unwrap();

    // 1. Bougoffa 2024 oil card at 323.15 K (mu = 0.24): starts from a smaller kick
    //    and builds up to the emergent steady amplitude A*(0.24).
    let a_star_24 = pred_amp(0.24);
    let src_24 = build_fsim(&bougoffa_hex, 323.15, alpha, 0.5 * a_star_24 * omega0);
    let id_24 = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src_24).unwrap()).unwrap();
    let exp_24 = explain_assembly_run(&ledger, id_24).unwrap();
    let turn_24 = extract_probe_values(exp_24.probe_series_json.as_deref(), "turn");
    let got_24 = measure_tail_amp(&turn_24);
    assert!(
        (got_24 - a_star_24).abs() / a_star_24 < 0.02,
        "323.15 K emergent amplitude {got_24} vs closed form {a_star_24}"
    );
    let rcpt = exp_24.lowering_receipt_json.as_deref().unwrap();
    assert!(rcpt.contains("pallet-friction-coefficient.held"));
    assert!(rcpt.contains("impulse_efficiency"));

    // 2. Same Bougoffa card at 473.15 K (mu = 0.39): higher friction lowers amplitude.
    let a_star_39 = pred_amp(0.39);
    let src_39 = build_fsim(&bougoffa_hex, 473.15, alpha, a_star_39 * omega0);
    let id_39 = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src_39).unwrap()).unwrap();
    let exp_39 = explain_assembly_run(&ledger, id_39).unwrap();
    let got_39 = measure_tail_amp(&extract_probe_values(
        exp_39.probe_series_json.as_deref(),
        "turn",
    ));
    assert!(
        (got_39 - a_star_39).abs() / a_star_39 < 0.02,
        "473.15 K emergent amplitude {got_39} vs closed form {a_star_39}"
    );

    // 3. Frictionless counterfactual (mu = 0.0): removing friction raises amplitude.
    let a_star_0 = pred_amp(0.0);
    let src_0 = build_fsim(&frictionless_hex, 323.15, alpha, a_star_0 * omega0);
    let id_0 = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src_0).unwrap()).unwrap();
    let exp_0 = explain_assembly_run(&ledger, id_0).unwrap();
    let got_0 = measure_tail_amp(&extract_probe_values(
        exp_0.probe_series_json.as_deref(),
        "turn",
    ));
    assert!(
        (got_0 - a_star_0).abs() / a_star_0 < 0.02 && got_0 > got_24 && got_24 > got_39,
        "expected got_0 ({got_0}) > got_24 ({got_24}) > got_39 ({got_39})"
    );

    // 4. Named refusals: uninterpolated OOD temperature, self-locking lift angle,
    //    missing impulse-end, and unpaired unlock-start.
    let src_ood = build_fsim(&bougoffa_hex, 350.0, alpha, a_star_24 * omega0);
    assert!(
        run_dry_fsim(&ledger, &packs, &src_ood).is_err(),
        "350 K between 323.15 K and 473.15 K endpoints must refuse without interpolation"
    );

    let src_self_lock = build_fsim(
        &bougoffa_hex,
        323.15,
        1.40, // 0.24 * tan(1.40) = 1.39 > 1 -> self-locking
        a_star_24 * omega0,
    );
    let lock_err = run_dry_fsim(&ledger, &packs, &src_self_lock).unwrap_err();
    assert!(
        lock_err.contains("friction_coeff"),
        "expected self-locking friction_coeff refusal, got: {lock_err}"
    );

    let src_no_imp_end = src_24.replace(&format!(" :impulse-end {i1:?}rad"), "");
    let imp_err = run_dry_fsim(&ledger, &packs, &src_no_imp_end).unwrap_err();
    assert!(
        imp_err.contains(":impulse-end"),
        "expected missing :impulse-end refusal, got: {imp_err}"
    );

    let src_half_unlock = src_24.replace(&format!(" :unlock-end {u1:?}rad"), "");
    let unl_err = run_dry_fsim(&ledger, &packs, &src_half_unlock).unwrap_err();
    assert!(
        unl_err.contains(":unlock-start and :unlock-end"),
        "expected paired unlock refusal, got: {unl_err}"
    );

    let src_bad_part = src_24.replace(
        &format!(":gear-ratio {ratio:?})"),
        &format!(":gear-ratio {ratio:?} :heat-partition-a 0.5)"),
    );
    let part_err = run_dry_fsim(&ledger, &packs, &src_bad_part).unwrap_err();
    assert!(
        part_err.contains(":heat-partition-a"),
        "expected unsupported :heat-partition-a refusal, got: {part_err}"
    );
}

#[test]
fn precision_and_fidelity_ladder_populate_roundoff_and_model_form_budgets() {
    let hickory =
        include_bytes!("../../fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
    let mylar =
        include_bytes!("../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
    let packs = CardPackSet::admit(vec![
        RawCardPack {
            kind: CardPackKind::Material,
            source: "hickory".into(),
            bytes: hickory.to_vec(),
            expect: None,
        },
        RawCardPack {
            kind: CardPackKind::Material,
            source: "mylar".into(),
            bytes: mylar.to_vec(),
            expect: None,
        },
    ])
    .unwrap();
    let src = r#"(assembly "modal_note_budget_levers"
  (version 1) (units "SI") (seed 0x155)
  (precision mixed)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa :relative-humidity 0)
  (time-plan :horizon 0.002s :dt 0.000020833333333333333s :sample-rate 48000Hz)
  (part "stick" :kind rigid-body :geometry (sphere 0.015m) :material "carya-ovata"
    :query-at (T 293.15K moisture_content 0.12) :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (-2m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "head" :kind shell :geometry (tensioned-disk :radius 0.1778m :thickness 0.00025m
      :tension 2500N/m :radial-intervals 6 :azimuths 24)
    :material "polyethylene-terephthalate" :query-temp 293.15K
    :physics (mechanics) :fidelity (ladder (modal 1) (modal 3)) :relative-tol 0.25)
  (interface "hit" :kind hertz-contact :a "stick" :b "head"
    :maximum-force 100000N :maximum-penetration 0.01m :gap 0.0002m
    :station-x 0.0889m :station-y 0m)
  (probe "mic" :kind microphone :target "head" :position (0.08m 0.05m 0.35m) :sample-rate 48000Hz)
  (requirement "peak_spl" :probe "mic" :stat max :relation at-most :limit 500Pa)
)"#;
    let ledger = Ledger::open(":memory:").unwrap();
    let (out, _) = run_assembly(
        &ledger,
        src.as_bytes(),
        &packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("run_assembly with precision mixed + modal ladder");
    let exp = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out.run).unwrap()).unwrap();
    let plan_json = exp.plan_json.as_deref().unwrap();
    assert!(
        plan_json.contains("\"precision\":\"mixed\""),
        "plan JSON missing precision: {plan_json}"
    );
    let qb = exp.qoi_budget_json.as_deref().unwrap();
    for needle in [
        "\"precision_f64_ref\"",
        "\"next_fidelity_rung\"",
        "\"kind\":\"roundoff\",\"state\":\"measured\"",
        "measured mixed-vs-f64 discrepancy",
        "\"kind\":\"model-form\",\"state\":\"measured\"",
        "fidelity rung [stick=lumped, head=modal(1)] vs next rung up [stick=lumped, head=modal(3)]",
    ] {
        assert!(
            qb.contains(needle),
            "missing `{needle}` in QoI budget: {qb}"
        );
    }
}

/// G2: the Otis hand solution predicts a 2076.096 N peak on the second
/// plate. Parts and contact interfaces deliberately share the plate names.
#[test]
fn elevator_interface_reactions_survive_native_run_and_explain() {
    let packs = CardPackSet::admit(
        [
            "steel-a36-onlinemetals-reference.fsmcdpk",
            "wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk",
            "katsivardi-2025-pla-metal-dry-air-interface.fsintpk",
        ]
        .into_iter()
        .map(|name| RawCardPack {
            kind: if name.ends_with(".fsintpk") {
                CardPackKind::Interface
            } else {
                CardPackKind::Material
            },
            source: name.to_owned(),
            bytes: std::fs::read(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../examples/assemblies/packs")
                    .join(name),
            )
            .unwrap(),
            expect: None,
        })
        .collect(),
    )
    .unwrap();
    let mut src = include_str!("../../../examples/assemblies/elevator.fsim")
        .trim_end()
        .strip_suffix(')')
        .unwrap()
        .to_owned();
    for name in ["rope", "plate0", "plate1"] {
        src.push_str(&format!(
            r#"(probe "{name}_N" :kind field-quantity :interface "{name}"
                :quantity "reaction" :dims (1 1 -2 0 0 0) :sample-rate 1048576Hz)"#
        ));
    }
    src.push(')');
    let ledger = Ledger::open(":memory:").unwrap();
    let id = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src).unwrap()).unwrap();
    let report = explain_assembly_run(&ledger, id).unwrap();
    let series = |name| extract_probe_values(report.probe_series_json.as_deref(), name);
    let rope = series("rope_N");
    assert_eq!(rope.len(), 23553);
    assert_eq!(rope[0], 0.0);
    assert!(rope[1] > 0.0);
    assert_eq!(rope.last(), Some(&0.0));
    assert_eq!(series("plate0_N"), vec![0.0; rope.len()]);
    let peak = series("plate1_N").into_iter().fold(0.0_f64, f64::max);
    assert!((peak - 2076.096).abs() < 0.25, "peak {peak} N");
}

/// End-to-end emergence test of the tracked `examples/assemblies/pocket_watch_escapement.fsim`
/// composing all three `.13.2` card-backed slices with zero hard-coded damping or friction:
/// music-wire balance + spiral hairspring (`steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk`),
/// lubricated pivot `shear-film` (`shell-heat-transfer-oil-s2-2011.fsmcdpk`), and Swiss-lever
/// `anchor-escapement` (`bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk`).
#[test]
fn pocket_watch_escapement_assembly_composes_oil_and_bougoffa_cards_end_to_end() {
    let packs = CardPackSet::admit(vec![
        RawCardPack {
            kind: CardPackKind::Material,
            source: "steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk".to_owned(),
            bytes: include_bytes!(
                "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
            )
            .to_vec(),
            expect: None,
        },
        RawCardPack {
            kind: CardPackKind::Material,
            source: "shell-heat-transfer-oil-s2-2011.fsmcdpk".to_owned(),
            bytes: include_bytes!(
                "../../../examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk"
            )
            .to_vec(),
            expect: None,
        },
        RawCardPack {
            kind: CardPackKind::Interface,
            source: "bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk".to_owned(),
            bytes: include_bytes!(
                "../../../examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk"
            )
            .to_vec(),
            expect: None,
        },
    ])
    .expect("admit pocket watch card packs");

    let base_src = include_str!("../../../examples/assemblies/pocket_watch_escapement.fsim");
    let ledger = Ledger::open(":memory:").unwrap();

    let extract_peaks = |turn: &[f64]| -> Vec<f64> {
        turn.windows(3)
            .filter(|w| (w[1] > w[0] && w[1] >= w[2]) || (w[1] < w[0] && w[1] <= w[2]))
            .map(|w| w[1].abs())
            .collect()
    };
    let tail_mean = |peaks: &[f64]| -> f64 {
        assert!(peaks.len() >= 12, "too few oscillations: {}", peaks.len());
        peaks[peaks.len() - 8..].iter().sum::<f64>() / 8.0
    };
    let energy_residual = |wj: &str| -> f64 {
        wj.split("\"energy_residual_j\":")
            .nth(1)
            .unwrap()
            .split([',', '}'])
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
            .abs()
    };

    // Exact closed-form equilibrium amplitude for (mu_pallet, rho_oil, nu_oil).
    let pi = std::f64::consts::PI;
    let inertia = 7800.0 * (0.01 * 0.01 * 0.001) * (0.01 * 0.01 + 0.01 * 0.01) / 12.0;
    let k_hair = 212.0e9 * 0.0003 * 0.000_05_f64.powi(3) / (12.0 * 2.0 * pi * 0.0015 * 12.0);
    let omega0 = (k_hair / inertia).sqrt();
    let f0 = omega0 / (2.0 * pi);
    let j_disk = 6.0e-6_f64 * 6.0e-6_f64 / (2.0 * pi);
    let pred_amp = |mu_pallet: f64, rho_oil: f64, nu_oil: f64| -> f64 {
        let c_theta = (rho_oil * nu_oil) * j_disk / 5.0e-6;
        let tan_a = 0.45_f64.tan();
        let eta = (1.0 - mu_pallet * tan_a) / (1.0 + mu_pallet / tan_a);
        let w_net = 0.5 * 2.5e-5 * (eta * 0.30 - (mu_pallet + 0.15_f64.tan()) * 0.10);
        (2.0 * w_net / (pi * c_theta * omega0)).sqrt()
    };

    // 1. Nominal assembly at 323.15 K (Bougoffa mu=0.24, Shell S2 rho=843.5, nu=2.16167e-5).
    let id_nom = SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, base_src).unwrap()).unwrap();
    let exp_nom = explain_assembly_run(&ledger, id_nom).unwrap();
    let turn_nom = extract_probe_values(exp_nom.probe_series_json.as_deref(), "turn");
    let peaks_nom = extract_peaks(&turn_nom);
    let early_amp = peaks_nom[..4].iter().sum::<f64>() / 4.0;
    let amp_nom = tail_mean(&peaks_nom);
    let a_star_nom = pred_amp(0.24, 843.5, 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0);
    assert!(
        amp_nom > early_amp + 0.4,
        "escapement must pump amplitude up from {early_amp} to {amp_nom}"
    );
    assert!(
        (amp_nom - a_star_nom).abs() / a_star_nom < 0.015,
        "nominal emergent amplitude {amp_nom} vs closed form {a_star_nom}"
    );
    let up_zcs: Vec<usize> = turn_nom
        .windows(2)
        .enumerate()
        .filter(|(_, w)| w[0] <= 0.0 && w[1] > 0.0)
        .map(|(i, _)| i + 1)
        .collect();
    let tail_freq =
        8.0 / ((up_zcs[up_zcs.len() - 1] - up_zcs[up_zcs.len() - 9]) as f64 * 0.001);
    assert!(
        tail_freq < f0 && (f0 - tail_freq) / f0 < 0.01,
        "Airy impulse-after-BDC rate shift must slightly retard clock: {tail_freq} vs f0={f0}"
    );
    assert!(energy_residual(exp_nom.window_ledger_json.as_deref().unwrap()) <= 1.0e-12);
    let rcpt = exp_nom.lowering_receipt_json.as_deref().unwrap();
    assert!(rcpt.contains("pallet-friction-coefficient.held"));
    assert!(rcpt.contains("fluid_kinematic_viscosity"));
    assert!(rcpt.contains("torsional_damping"));

    // 2. Higher Bougoffa pallet friction (473.15 K, mu=0.39) lowers emergent amplitude.
    let src_hot_pallet = base_src.replace(":query-at (T 323.15K", ":query-at (T 473.15K");
    let id_hot =
        SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src_hot_pallet).unwrap()).unwrap();
    let exp_hot = explain_assembly_run(&ledger, id_hot).unwrap();
    let amp_hot = tail_mean(&extract_peaks(&extract_probe_values(
        exp_hot.probe_series_json.as_deref(),
        "turn",
    )));
    let a_star_hot = pred_amp(0.39, 843.5, 2.5e-5 + (4.7e-6 - 2.5e-5) / 6.0);
    assert!(
        (amp_hot - a_star_hot).abs() / a_star_hot < 0.02 && amp_hot < amp_nom - 0.3,
        "higher pallet friction must lower amplitude: got {amp_hot} vs {a_star_hot} (nom {amp_nom})"
    );
    assert!(energy_residual(exp_hot.window_ledger_json.as_deref().unwrap()) <= 1.0e-12);

    // 3. Cooler Shell S2 pivot oil (293.15 K, 5.87x higher viscosity) cuts amplitude in half.
    let src_cool_oil = base_src
        .replace(
            ":fluid-at (temperature 323.15K",
            ":fluid-at (temperature 293.15K",
        )
        .replace(":horizon 10.0s", ":horizon 4.0s");
    let id_cool =
        SolveRunId::parse_hex(&run_dry_fsim(&ledger, &packs, &src_cool_oil).unwrap()).unwrap();
    let exp_cool = explain_assembly_run(&ledger, id_cool).unwrap();
    let amp_cool = tail_mean(&extract_peaks(&extract_probe_values(
        exp_cool.probe_series_json.as_deref(),
        "turn",
    )));
    assert!(
        amp_cool < 0.5 * amp_nom && amp_cool > 0.55,
        "cooler pivot oil must sharply cut amplitude while still ticking: {amp_cool} vs nom {amp_nom}"
    );
    assert!(energy_residual(exp_cool.window_ledger_json.as_deref().unwrap()) <= 1.0e-12);
}

#[test]
fn stage5_heatsink_cht_eight_term_budget_and_all_28_gallery_requirements() {
    // 1. Every tracked gallery assembly in examples/assemblies/*.fsim declares
    //    at least one (requirement ...) so every gallery run produces a verdict table.
    let asm_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies");
    let mut fsim_files: Vec<std::path::PathBuf> = std::fs::read_dir(&asm_dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().and_then(|s| s.to_str()) == Some("fsim")).then_some(p)
        })
        .collect();
    fsim_files.sort();
    assert!(
        fsim_files.len() >= 28,
        "expected >= 28 gallery .fsim files, found {}",
        fsim_files.len()
    );
    for path in &fsim_files {
        let text = std::fs::read_to_string(path).unwrap();
        assert!(
            text.contains("(requirement "),
            "gallery assembly {} lacks a (requirement ...) clause",
            path.display()
        );
    }

    // 2. 3-D finned aluminum heatsink (Pires & Fonseca 2024 Model 2 CHT) through
    //    the generic .fsim path emits a full 8-term QoI budget schema: with
    //    declared geometry, boundary-condition, model-form, measurement, and
    //    1% card uncertainty envelopes, 7/8 terms are measured and only peak-voxel
    //    `roundoff` stays explicitly NO-DATA (`indeterminate`, zero silent drop).
    let al_bytes =
        include_bytes!("../../../examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let bare_packs = CardPackSet::admit(vec![RawCardPack {
        kind: CardPackKind::Material,
        source: "aluminum-pure-thermal-nbs-c447.fsmcdpk".into(),
        bytes: al_bytes.to_vec(),
        expect: None,
    }])
    .unwrap();
    let unc_packs = CardPackSet::admit(vec![clone_pack_with_rel_uncertainty(
        al_bytes,
        "aluminum-pure-thermal-nbs-c447-unc.fsmcdpk",
        0.01,
    )])
    .unwrap();

    let cht_src = include_str!("../../../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim")
        .replace(
            "(requirement \"fin_temp_cap\" :probe \"fin_peak_temp\" :stat max :relation at-most :limit 313.15K))",
            "(envelope geometry :part \"fin_channel\" :axis lx :half-width 0.0005m :source \"ISO 2768-m length\")\n  \
             (envelope boundary-conditions :target \"inlet_velocity\" :half-width 0.1m/s :source \"anemometer\")\n  \
             (envelope model-form :probe \"fin_peak_temp\" :half-width 0.25K :source \"Pires-Fonseca 2024 laminar CHT\")\n  \
             (envelope measurement :probe \"fin_peak_temp\" :half-width 0.10K :source \"calibrated thermocouple\")\n  \
             (requirement \"fin_temp_cap\" :probe \"fin_peak_temp\" :stat max :relation at-most :limit 315.0K))",
        );

    let ledger = Ledger::open(":memory:").unwrap();
    let (out_unc, _) = run_assembly(
        &ledger,
        cht_src.as_bytes(),
        &unc_packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .expect("CHT heatsink run with envelopes must succeed");
    assert_eq!(out_unc.status, SolveRunStatus::Completed);
    let qb_unc = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out_unc.run).unwrap())
        .unwrap()
        .qoi_budget_json
        .expect("qoi_budget_json present for CHT heatsink");
    for term in [
        "discretization",
        "solver-algebraic",
        "geometry",
        "parameters",
        "boundary-conditions",
        "model-form",
        "measurement",
    ] {
        let val = json_term_val(&qb_unc, term);
        assert!(val.is_finite() && val >= 0.0, "{term}={val} in {qb_unc}");
    }
    assert!(
        qb_unc.contains("\"unmeasured_terms\":[\"roundoff\"]")
            && qb_unc.contains("\"outcome\":\"indeterminate\""),
        "only peak-voxel roundoff should stay explicit NO-DATA: {qb_unc}"
    );

    // 3. Dropping card uncertainty exposes `parameters` as explicit NO-DATA.
    let (out_bare, _) = run_assembly(
        &ledger,
        cht_src.as_bytes(),
        &bare_packs,
        AssemblyAnalysisMode::Transient,
        &mut step_clock(0.1),
        AssemblyCancelPlan::default(),
    )
    .unwrap();
    let qb_bare = explain_assembly_run(&ledger, SolveRunId::parse_hex(&out_bare.run).unwrap())
        .unwrap()
        .qoi_budget_json
        .unwrap();
    assert!(
        qb_bare.contains("\"parameters\"") && qb_bare.contains("\"roundoff\"")
            && qb_bare.contains("\"outcome\":\"indeterminate\""),
        "bare pack must mark parameters as unmeasured NO-DATA: {qb_bare}"
    );
    assert!(
        qb_bare.contains("\"unmeasured_terms\":[\"parameters\",\"roundoff\"]")
            || qb_bare.contains("\"unmeasured_terms\":[\"roundoff\",\"parameters\"]"),
        "unexpected unmeasured_terms for bare CHT pack: {qb_bare}"
    );
}
