//! Declared precision, budgeted fidelity-rung selection, and real-time speed
//! lever verification on `drum_strike.fsim`, a struck modal plate note, and
//! `forced_oscillator.fsim` (bead `frankensim-rc-1109-root-3gc12.15.5`).

use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_runtime::{AssemblyRuntime, BlockPrecision, FidelitySelectionPolicy, RuntimeConfig};
use fs_system::acoustic::AcousticMicrophone;
use fs_system::{
    FidelitySelectionBudget, LoweredSystem, LoweringRegistry, select_budgeted_rung_with_probe,
    series_discrepancy,
};

const DRUM_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/drum_strike.fsim");
const FORCED_FSIM: &[u8] = include_bytes!("../../../examples/assemblies/forced_oscillator.fsim");

const N2_PACK: &[u8] =
    include_bytes!("../../../examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
const HICKORY_PACK: &[u8] =
    include_bytes!("../../fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
const MYLAR_PACK: &[u8] =
    include_bytes!("../../fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
const STEEL_PACK: &[u8] = include_bytes!(
    "../../../examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
);

/// Single-head struck PET modal plate note (48 kHz audio rate, 3-rung fidelity
/// ladder `(modal 1) -> (modal 3) -> (modal 6)` + baffled microphone).
const MODAL_NOTE_LADDER_FSIM: &str = r#"(assembly "struck_modal_note"
  (version 1) (units "SI") (seed 0x155)
  (versions (constellation "2026-07") (workspace "gallery-v1"))
  (budget (wall 60s) (mem 64MiB))
  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))
  (reference-state assembled)
  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa :relative-humidity 0)
  (time-plan :horizon 0.005s :dt 0.000020833333333333333s :sample-rate 48000Hz)
  (part "stick" :kind rigid-body :geometry (sphere 0.015m) :material "carya-ovata"
    :query-at (T 293.15K moisture_content 0.12) :physics (mechanics) :fidelity lumped
    :initial (:position (0m 0m 0m) :orientation (1 0 0 0)
      :linear-velocity (-2m/s 0m/s 0m/s) :angular-velocity (0rad/s 0rad/s 0rad/s)))
  (part "head" :kind shell :geometry (tensioned-disk :radius 0.1778m :thickness 0.00025m
      :tension 2500N/m :radial-intervals 6 :azimuths 24)
    :material "polyethylene-terephthalate" :query-temp 293.15K
    :physics (mechanics) :fidelity (ladder (modal 1) (modal 3) (modal 6)) :relative-tol 0.25)
  (interface "hit" :kind hertz-contact :a "stick" :b "head"
    :maximum-force 100000N :maximum-penetration 0.01m :gap 0.0002m
    :station-x 0.0889m :station-y 0m)
  (probe "mic" :kind microphone :target "head" :position (0.08m 0.05m 0.35m) :sample-rate 48000Hz)
)"#;

fn shared_registry(precision: BlockPrecision) -> LoweringRegistry {
    let mut reg = LoweringRegistry::with_kernel_defaults().with_precision(precision);
    fs_system::lowering::owners::register_owner_defaults(&mut reg);
    reg
}

fn run_mic_probe(
    draft: &fs_scenario::assembly::draft::DraftAssembly,
    lowered: &mut LoweredSystem,
    dt_s: f64,
    steps: usize,
) -> Result<(Vec<f64>, f64), String> {
    let probe_decl = draft
        .input()
        .probes
        .first()
        .ok_or_else(|| "assembly has no probe".to_owned())?;
    let mut mic = AcousticMicrophone::from_draft_and_lowered(probe_decl, draft, lowered, dt_s)?;
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let mut out = Vec::with_capacity(steps);
    let t0 = Instant::now();
    for step in 0..steps {
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 155,
                    kernel_id: 155,
                    tile: 0,
                    iteration: step as u64,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            lowered
                .system
                .step(dt_s, &cx)
                .map_err(|e| format!("step {step} failed: {e}"))
        })?;
        let p = mic
            .advance(&lowered.system)
            .map_err(str::to_owned)?
            .unwrap_or_else(|| mic.last_pressure_pa());
        out.push(p);
    }
    #[allow(clippy::cast_precision_loss)]
    let mean_us = (t0.elapsed().as_secs_f64() * 1.0e6) / (steps as f64);
    Ok((out, mean_us))
}

fn render_runtime_series(
    fsim: &[u8],
    packs: &[&[u8]],
    config: RuntimeConfig,
    dt_s: f64,
    steps: usize,
) -> (AssemblyRuntime, Vec<f64>, f64) {
    let mut rt = AssemblyRuntime::load_with_config(fsim, packs, None, config).expect("load");
    let mut buf = vec![0.0_f64; rt.snapshot_len()];
    let mut series = Vec::with_capacity(steps);
    // 1 warm-up step outside wall timing so cold cache fill does not skew steady rate.
    rt.step(dt_s).expect("warmup step");
    rt.read_probes(&mut buf).expect("warmup probes");
    series.push(buf[0]);
    let t0 = Instant::now();
    for _ in 1..steps {
        rt.step(dt_s).expect("step");
        rt.read_probes(&mut buf).expect("read probes");
        series.push(buf[0]);
    }
    #[allow(clippy::cast_precision_loss)]
    let mean_us = (t0.elapsed().as_secs_f64() * 1.0e6) / ((steps - 1).max(1) as f64);
    (rt, series, mean_us)
}

#[test]
fn drum_strike_f32_and_mixed_vs_f64_bounded_and_ledger_disclosed() {
    let packs = [HICKORY_PACK, MYLAR_PACK, N2_PACK];
    let dt_s = 1.0 / 48_000.0;
    let steps = 240; // full 5 ms horizon of drum_strike.fsim

    let (rt64, y64, us64) = render_runtime_series(
        DRUM_FSIM,
        &packs,
        RuntimeConfig {
            precision: BlockPrecision::F64,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_s,
        steps,
    );
    let (rt32, y32, us32) = render_runtime_series(
        DRUM_FSIM,
        &packs,
        RuntimeConfig {
            precision: BlockPrecision::F32,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_s,
        steps,
    );
    let (rtmix, ymix, usmix) = render_runtime_series(
        DRUM_FSIM,
        &packs,
        RuntimeConfig {
            precision: BlockPrecision::Mixed,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_s,
        steps,
    );

    assert_eq!(rt64.precision(), BlockPrecision::F64);
    assert_eq!(rt32.precision(), BlockPrecision::F32);
    assert_eq!(rtmix.precision(), BlockPrecision::Mixed);
    assert!(
        rt32.block_precisions()
            .iter()
            .all(|&p| p == BlockPrecision::F32)
    );
    assert!(
        rtmix
            .chosen_rungs()
            .iter()
            .any(|(p, r)| p == "batter" && r == "modal(3)")
    );

    let peak64 = y64.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    assert!(
        peak64 > 1.0e-3,
        "drum microphone signal should be excited (peak={peak64:.3e})"
    );

    let (abs32, rel32) = series_discrepancy(&y32, &y64);
    let (absm, relm) = series_discrepancy(&ymix, &y64);
    let defect32 = rt32
        .ledger()
        .energy_residual_j()
        .abs()
        .max(rt32.ledger().largest_absolute_energy_defect_j());
    let defectm = rtmix
        .ledger()
        .energy_residual_j()
        .abs()
        .max(rtmix.ledger().largest_absolute_energy_defect_j());

    let audio_us = dt_s * 1.0e6;
    eprintln!(
        "DRUM_PRECISION peak64={peak64:.3e} Pa | f64: {us64:.2} us/step ({:.2}x RT) | f32: {us32:.2} us/step ({:.2}x RT) abs={abs32:.3e} rel={rel32:.3e} ledger_defect={defect32:.3e} J | mixed: {usmix:.2} us/step ({:.2}x RT) abs={absm:.3e} rel={relm:.3e} ledger_defect={defectm:.3e} J",
        us64 / audio_us,
        us32 / audio_us,
        usmix / audio_us,
    );

    assert!(rel32 > 0.0, "f32 drum run must genuinely differ from f64");
    assert!(
        rel32 < 2.0e-2,
        "f32 drum discrepancy {rel32:.3e} exceeded 2e-2"
    );
    assert!(relm > 0.0, "mixed drum run must genuinely differ from f64");
    assert!(
        relm < 2.0e-2,
        "mixed drum discrepancy {relm:.3e} exceeded 2e-2"
    );
    assert!(defect32.is_finite() && defectm.is_finite());
    assert!(
        defect32 < 1.0e-3 && defectm < 1.0e-3,
        "drum ledger defects ({defect32:.3e}, {defectm:.3e} J) exceeded 1e-3 J"
    );
    assert!(
        rtmix.ledger().energy_residual_j().abs() < 1.0e-5,
        "mixed f64 window residual ({:.3e} J) exceeded 1e-5 J",
        rtmix.ledger().energy_residual_j()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn modal_note_and_drum_rung_selection_respects_time_and_error_budgets() {
    let packs = [HICKORY_PACK, MYLAR_PACK];
    let cat = PackCatalog::from_raw_bytes(&packs).expect("packs");
    let adm = admit_assembly_source(MODAL_NOTE_LADDER_FSIM.as_bytes(), &cat).expect("admit note");
    let reg = shared_registry(BlockPrecision::Mixed);

    // Measure actual modal note series once across all 3 rungs via synthetic deterministic
    // step timings (5, 15, 45 us/step) so time-vs-error budget branching is 100% deterministic
    // across fast and slow CI hosts while using genuine coupled physics for probe discrepancies.
    let synthetic_us = [5.0_f64, 15.0, 45.0];
    let mut call_idx = 0usize;
    let (lowered_tight_err, rep_tight_err) = select_budgeted_rung_with_probe(
        &reg,
        &adm.draft,
        &adm.card_store,
        FidelitySelectionBudget {
            max_step_us: Some(100.0),
            max_relative_error: Some(1.0e-3),
            probe_steps: 96,
        },
        |ls, dt_s, steps| {
            let (series, _) = run_mic_probe(&adm.draft, ls, dt_s, steps)?;
            let us = synthetic_us[call_idx.min(synthetic_us.len() - 1)];
            call_idx += 1;
            Ok((series, us))
        },
    )
    .expect("tight error budget selection");

    assert_eq!(rep_tight_err.candidates.len(), 3);
    assert_eq!(rep_tight_err.precision, BlockPrecision::Mixed);
    assert!(rep_tight_err.budgets_satisfied);
    // Top rung modal(6) is required to satisfy the tight 1e-3 error budget.
    assert_eq!(rep_tight_err.chosen_level, 2);
    assert!(
        rep_tight_err
            .chosen_rungs
            .iter()
            .any(|(p, r)| p == "head" && r == "modal(6)")
    );
    assert!(rep_tight_err.next_rung_up.is_none());
    assert!(rep_tight_err.precision_discrepancy_rel > 0.0);
    assert!(rep_tight_err.precision_discrepancy_rel < 2.0e-2);
    assert_eq!(
        lowered_tight_err.system.steps(),
        0,
        "returned system is restored to t=0"
    );

    // Now apply a tight real-time step budget (18 us/step < 20.83 us at 48 kHz) with
    // an error budget satisfied by rung 0 or 1 -> must select a reduced rung AND report
    // both chosen rung and discrepancy to the next rung up!
    let d01 = rep_tight_err.candidates[0]
        .discrepancy_to_next_rel
        .expect("rung 0 discrepancy to rung 1");
    let d12 = rep_tight_err.candidates[1]
        .discrepancy_to_next_rel
        .expect("rung 1 discrepancy to rung 2");
    assert!(
        d01 > 0.0 && d12 > 0.0,
        "distinct modal rungs must produce distinct waveforms"
    );

    let mut call_idx2 = 0usize;
    let (_, rep_budgeted) = select_budgeted_rung_with_probe(
        &reg,
        &adm.draft,
        &adm.card_store,
        FidelitySelectionBudget {
            max_step_us: Some(18.0),
            max_relative_error: Some(d12 * 1.1),
            probe_steps: 96,
        },
        |ls, dt_s, steps| {
            let (series, _) = run_mic_probe(&adm.draft, ls, dt_s, steps)?;
            let us = synthetic_us[call_idx2.min(synthetic_us.len() - 1)];
            call_idx2 += 1;
            Ok((series, us))
        },
    )
    .expect("budgeted reduced rung selection");

    assert!(
        rep_budgeted.chosen_level < 2,
        "must pick a reduced rung under 18 us/step"
    );
    assert!(rep_budgeted.time_budget_met);
    assert!(rep_budgeted.error_budget_met);
    assert!(rep_budgeted.budgets_satisfied);
    assert!(rep_budgeted.next_rung_up.is_some());
    assert!(rep_budgeted.discrepancy_to_next_abs.is_some());
    assert!(rep_budgeted.discrepancy_to_next_rel.is_some());
    let json = rep_budgeted.to_canonical_json();
    assert!(json.contains("\"schema\":\"frankensim.budgeted_selection.v1\""));
    assert!(json.contains("\"precision\":\"mixed\""));
    assert!(rep_budgeted.explain().contains("next_rung_up="));

    // Conflicting budgets (10 us/step AND 1e-9 error) must disclose budgets_satisfied == false.
    // Use 96 steps (2 ms > 1.02 ms causal mic delay at z=0.35m) so sound reaches the mic.
    let mut call_idx3 = 0usize;
    let (_, rep_conflict) = select_budgeted_rung_with_probe(
        &reg,
        &adm.draft,
        &adm.card_store,
        FidelitySelectionBudget {
            max_step_us: Some(10.0),
            max_relative_error: Some(1.0e-9),
            probe_steps: 96,
        },
        |ls, dt_s, steps| {
            let (series, _) = run_mic_probe(&adm.draft, ls, dt_s, steps)?;
            let us = synthetic_us[call_idx3.min(synthetic_us.len() - 1)];
            call_idx3 += 1;
            Ok((series, us))
        },
    )
    .expect("conflict disclosure");
    assert!(rep_conflict.time_budget_met);
    assert!(!rep_conflict.error_budget_met);
    assert!(!rep_conflict.budgets_satisfied);
    assert_eq!(rep_conflict.chosen_level, 0);

    // Same Components run via AssemblyRuntime under stated rung and precision (native & wasm32).
    let rt_note_r0 = AssemblyRuntime::load_with_config(
        MODAL_NOTE_LADDER_FSIM.as_bytes(),
        &packs,
        None,
        RuntimeConfig {
            precision: BlockPrecision::Mixed,
            fidelity_policy: FidelitySelectionPolicy::LadderIndex(0),
        },
    )
    .expect("note rung 0 runtime");
    assert_eq!(rt_note_r0.precision(), BlockPrecision::Mixed);
    assert!(
        rt_note_r0
            .chosen_rungs()
            .iter()
            .any(|(p, r)| p == "head" && r == "modal(1)")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn realtime_capable_configurations_for_drum_and_second_device_with_disclosed_error() {
    let dt_audio = 1.0 / 48_000.0;
    let drum_packs = [HICKORY_PACK, MYLAR_PACK, N2_PACK];
    // Full-fidelity drum reference: nonlinear NASA-9 GasCavity (lumped) + modal(3) heads in f64.
    let (_, drum_full_f64_y, drum_full_f64_us) = render_runtime_series(
        DRUM_FSIM,
        &drum_packs,
        RuntimeConfig {
            precision: BlockPrecision::F64,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_audio,
        240,
    );
    // Real-time drum configuration: reduced-order(1) isentropic acoustic compliance cavity
    // (derived from the exact N2 NASA-9 card equilibrium) + modal(3) heads + Mixed precision.
    let drum_ladder_src = std::str::from_utf8(DRUM_FSIM).unwrap().replace(
        ":physics (fluid) :fidelity lumped",
        ":physics (fluid) :fidelity (ladder (reduced-order 1) lumped)",
    );
    let (drum_rt, drum_rt_y, drum_rt_us) = render_runtime_series(
        drum_ladder_src.as_bytes(),
        &drum_packs,
        RuntimeConfig {
            precision: BlockPrecision::Mixed,
            fidelity_policy: FidelitySelectionPolicy::LadderIndex(0),
        },
        dt_audio,
        240,
    );
    assert!(
        drum_rt
            .chosen_rungs()
            .iter()
            .any(|(p, r)| p == "cavity" && r == "reduced_order(1)")
    );
    let (drum_abs_err, drum_rel_err) = series_discrepancy(&drum_rt_y, &drum_full_f64_y);
    let drum_wall_ratio = (drum_rt_us * 1.0e-6) / dt_audio;
    let drum_defect = drum_rt.ledger().energy_residual_j().abs();

    // Budgeted rung selection on the real drum ladder picks the reduced-order cavity
    // under the 48 kHz real-time step budget (20.83 us) and discloses its exact discrepancy
    // against the next rung up (full nonlinear NASA-9 GasCavity).
    let drum_cat = PackCatalog::from_raw_bytes(&drum_packs).expect("drum packs");
    let drum_adm = admit_assembly_source(drum_ladder_src.as_bytes(), &drum_cat).expect("drum adm");
    let drum_reg = shared_registry(BlockPrecision::Mixed);
    let (_, drum_sel_rep) = select_budgeted_rung_with_probe(
        &drum_reg,
        &drum_adm.draft,
        &drum_adm.card_store,
        FidelitySelectionBudget {
            max_step_us: Some(20.833_333),
            max_relative_error: Some(1.0e-2),
            probe_steps: 120,
        },
        |ls, dt_s, steps| run_mic_probe(&drum_adm.draft, ls, dt_s, steps),
    )
    .expect("drum budgeted rung selection");
    assert_eq!(drum_sel_rep.chosen_level, 0);
    assert!(
        drum_sel_rep
            .next_rung_up
            .as_ref()
            .is_some_and(|nr| nr.iter().any(|(p, r)| p == "cavity" && r == "lumped"))
    );
    assert!(
        drum_sel_rep
            .discrepancy_to_next_rel
            .is_some_and(|d| d < 1.0e-2)
    );

    // Device 2a: struck modal plate note at 48 kHz (rung modal(3), Mixed precision).
    let note_packs = [HICKORY_PACK, MYLAR_PACK];
    let (_, note_f64_y, note_f64_us) = render_runtime_series(
        MODAL_NOTE_LADDER_FSIM.as_bytes(),
        &note_packs,
        RuntimeConfig {
            precision: BlockPrecision::F64,
            fidelity_policy: FidelitySelectionPolicy::LadderIndex(1),
        },
        dt_audio,
        240,
    );
    let (note_rt, note_mix_y, note_mix_us) = render_runtime_series(
        MODAL_NOTE_LADDER_FSIM.as_bytes(),
        &note_packs,
        RuntimeConfig {
            precision: BlockPrecision::Mixed,
            fidelity_policy: FidelitySelectionPolicy::LadderIndex(1),
        },
        dt_audio,
        240,
    );
    let (_, note_rel_err) = series_discrepancy(&note_mix_y, &note_f64_y);
    let note_wall_ratio = (note_mix_us * 1.0e-6) / dt_audio;
    let note_defect = note_rt.ledger().energy_residual_j().abs();

    // Device 2b: forced_oscillator.fsim at 1 kHz (Mixed precision).
    let dt_osc = 1.0e-3;
    let (_, osc_f64_y, _) = render_runtime_series(
        FORCED_FSIM,
        &[STEEL_PACK],
        RuntimeConfig {
            precision: BlockPrecision::F64,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_osc,
        200,
    );
    let (osc_rt, osc_mix_y, osc_mix_us) = render_runtime_series(
        FORCED_FSIM,
        &[STEEL_PACK],
        RuntimeConfig {
            precision: BlockPrecision::Mixed,
            fidelity_policy: FidelitySelectionPolicy::FirstRegistered,
        },
        dt_osc,
        200,
    );
    let (_, osc_rel_err) = series_discrepancy(&osc_mix_y, &osc_f64_y);
    let osc_wall_ratio = (osc_mix_us * 1.0e-6) / dt_osc;
    let osc_defect = osc_rt.ledger().energy_residual_j().abs();

    eprintln!(
        "RT_DRUM_ROM1_MODAL3: full_f64={drum_full_f64_us:.2}us rt_mixed={drum_rt_us:.2}us wall/sim={drum_wall_ratio:.3}x abs_err={drum_abs_err:.3e}Pa rel_err={drum_rel_err:.3e} defect={drum_defect:.3e}J"
    );
    eprintln!(
        "RT_NOTE_MODAL3:      f64={note_f64_us:.2}us mixed={note_mix_us:.2}us wall/sim={note_wall_ratio:.3}x rel_err={note_rel_err:.3e} defect={note_defect:.3e}J"
    );
    eprintln!(
        "RT_FORCED_OSC:       mixed={osc_mix_us:.2}us wall/sim={osc_wall_ratio:.4}x rel_err={osc_rel_err:.3e} defect={osc_defect:.3e}J"
    );

    assert!(drum_rel_err < 1.0e-2 && drum_defect.is_finite());
    assert!(note_rel_err < 1.0e-3 && note_defect.is_finite());
    assert!(osc_rel_err < 5.0e-4 && osc_defect.is_finite());

    #[cfg(not(debug_assertions))]
    {
        assert!(
            drum_wall_ratio < 1.0,
            "drum reduced_order(1)+modal(3) mixed must run faster than real time in release (got {drum_wall_ratio:.3}x = {drum_rt_us:.2} us/step)"
        );
        assert!(
            drum_sel_rep.budgets_satisfied && drum_sel_rep.realtime_capable,
            "budgeted drum selection must certify realtime_capable=true in release: {}",
            drum_sel_rep.explain()
        );
        assert!(
            note_wall_ratio < 1.0,
            "modal note modal(3) mixed must run faster than real time in release (got {note_wall_ratio:.3}x = {note_mix_us:.2} us/step)"
        );
        assert!(
            osc_wall_ratio < 1.0,
            "forced_oscillator mixed must run faster than real time in release (got {osc_wall_ratio:.4}x = {osc_mix_us:.2} us/step)"
        );
    }
}
