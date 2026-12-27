//! `frankensim [--json] system barrier-check`: evaluate a compiled polynomial rule of
//! `fs-system::sos_barrier` at a state or along a [`super::SystemScene`] run.
//!
//! Every rule is withheld today, so every evaluation is refused with the reasons and
//! `--list` prints them. A rule opens when it accepts its object at rest, its
//! coordinates have a physical scale, and `LIMIT_SOURCES` cites its limit. A polynomial
//! certificate proves a property of the polynomial, not of a pan or a string.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_system::sos_barrier::{
    BarrierVerdict, CompiledBarrier, FLAGSHIP_BARRIERS, KITCHEN_PTFE_260C_BARRIER,
    PIANO_GOLD_STRING_UTS_BARRIER,
};

use super::{SystemScene, read, refusal};
use crate::{CommandOutput, exit, push_json_string};

const BARRIER_CHECK_SCHEMA: &str = "frankensim.system.barrier-check.v1";
const BARRIER_LIST_SCHEMA: &str = "frankensim.system.barrier-list.v2";
const BARRIER_NO_CLAIM: &str = "Putinar SOS barrier check evaluates the offline-certified Layer-L3 polynomial on the supplied or simulated discrete trajectory samples only; inter-sample excursions and unmodeled physics remain outside this certificate.";

const BARRIER_HELP: &str = "Usage: frankensim [--json] system barrier-check --list

Withheld. The rules describe a neighbourhood of a set point, not a limit of the real
object. The pan rule rejects a pan at 20 C, the string rule rejects a slack string, and
no rule cites a source for its limit. Every evaluation is refused with exit 4 until that
changes. `--list` gives the reasons for each rule.
";

/// Published limit of a rule, with the temperature or strain rate it holds for:
/// `(rule name, source)`. None is recorded yet.
const LIMIT_SOURCES: &[(&str, &str)] = &[];

/// Why the answer of `barrier` may not be shown; empty when it may.
fn withheld_reasons(barrier: &CompiledBarrier) -> Vec<String> {
    let at_rest: Option<(&[f64], &str)> = match barrier.name {
        "kitchen-ptfe-260c" => Some((&[-3.0], "a pan at 20 C")),
        "piano-gold-string-uts" => Some((&[-1.5], "a slack string")),
        _ => None,
    };
    let mut reasons = Vec::new();
    match at_rest {
        Some((state, object)) => {
            if let BarrierVerdict::Unsafe { margin } = barrier.check(state) {
                reasons.push(format!("it rejects {object} (h = {margin:.2}, limit 0)"));
            }
        }
        None => reasons.push("its coordinates have no physical scale".to_string()),
    }
    if !LIMIT_SOURCES.iter().any(|(name, _)| *name == barrier.name) {
        reasons.push("no source is recorded for its limit".to_string());
    }
    reasons
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn barrier_coords_note(name: &str) -> &'static str {
    match name {
        "kitchen-ptfe-260c" => "x0 = (T_C - 200.0) / 60.0",
        "wright-flyer-stall-ground" => "(x0, x1) = (alpha_norm, speed_dev)",
        "steam-turbine-overspeed" => "(x0, x1) = (omega_dev, temp_dev)",
        "piano-gold-string-uts" => "x0 = (sigma_mpa - 1500.0) / 1000.0",
        _ => "normalized barrier coordinates",
    }
}

fn find_barrier(name: &str) -> Option<&'static CompiledBarrier> {
    FLAGSHIP_BARRIERS.iter().copied().find(|b| b.name == name)
}

fn verdict_rank(v: BarrierVerdict) -> u8 {
    match v {
        BarrierVerdict::Safe { .. } => 0,
        BarrierVerdict::Warning { .. } => 1,
        BarrierVerdict::Unsafe { .. } => 2,
        BarrierVerdict::InvalidState => 3,
    }
}

fn verdict_name(v: BarrierVerdict) -> &'static str {
    match v {
        BarrierVerdict::Safe { .. } => "safe",
        BarrierVerdict::Warning { .. } => "warning",
        BarrierVerdict::Unsafe { .. } => "unsafe",
        BarrierVerdict::InvalidState => "invalid_state",
    }
}

fn verdict_margin(v: BarrierVerdict) -> Option<f64> {
    match v {
        BarrierVerdict::Safe { margin }
        | BarrierVerdict::Warning { margin }
        | BarrierVerdict::Unsafe { margin } => Some(margin),
        BarrierVerdict::InvalidState => None,
    }
}

fn render_list(json: bool) -> CommandOutput {
    let stdout = if json {
        let mut out = format!(
            "{{\"schema\":{},\"command\":\"system-barrier-list\",\"barriers\":[",
            quote(BARRIER_LIST_SCHEMA)
        );
        for (idx, b) in FLAGSHIP_BARRIERS.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let reasons: Vec<String> = withheld_reasons(b).iter().map(|r| quote(r)).collect();
            let _ = write!(
                out,
                "{{\"name\":{},\"nvars\":{},\"coordinates\":{},\"withheld\":{},\"reasons\":[{}]}}",
                quote(b.name),
                b.nvars,
                quote(barrier_coords_note(b.name)),
                !reasons.is_empty(),
                reasons.join(","),
            );
        }
        out.push_str("]}\n");
        out
    } else {
        let mut out = String::from("Polynomial rules in fs-system::sos_barrier:\n");
        for b in FLAGSHIP_BARRIERS {
            let reasons = withheld_reasons(b);
            let status = if reasons.is_empty() {
                "available".to_string()
            } else {
                format!("withheld, {}", reasons.join("; "))
            };
            let _ = writeln!(out, "  {} - {status}", b.name);
        }
        out
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn parse_csv_f64_raw(raw: &str) -> Result<Vec<f64>, String> {
    let mut vals = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("empty numeric entry in `{raw}`"));
        }
        let v = trimmed
            .parse::<f64>()
            .map_err(|_| format!("cannot parse `{trimmed}` as a number"))?;
        vals.push(v);
    }
    if vals.is_empty() {
        return Err("expected at least one numeric coordinate".into());
    }
    Ok(vals)
}

#[derive(Debug)]
struct BarrierEvalReport {
    barrier: &'static CompiledBarrier,
    verdict: BarrierVerdict,
    state: Vec<f64>,
    evaluated_points: usize,
    worst_time_s: Option<f64>,
    scene_path: Option<String>,
    detail: Option<String>,
}

fn render_eval(report: &BarrierEvalReport, json: bool) -> CommandOutput {
    let exit_code = match report.verdict {
        BarrierVerdict::Safe { .. } | BarrierVerdict::Warning { .. } => exit::SUCCESS,
        BarrierVerdict::Unsafe { .. } | BarrierVerdict::InvalidState => exit::REFUSED,
    };
    let margin = verdict_margin(report.verdict);
    let margin_json = margin.map_or_else(|| "null".to_string(), |m| format!("{m:.17e}"));

    if json {
        let mut out = format!(
            "{{\"schema\":{},\"command\":\"system-barrier-check\",\"barrier\":{},\"nvars\":{},\"verdict\":{},\"sos_barrier_margin\":{margin_json},\"unsafe_margin\":{:.17e},\"cbf_alpha\":{:.17e},\"certified_min_pivot\":{:.17e},\"evaluated_points\":{},\"state\":[",
            quote(BARRIER_CHECK_SCHEMA),
            quote(report.barrier.name),
            report.barrier.nvars,
            quote(verdict_name(report.verdict)),
            report.barrier.unsafe_margin,
            report.barrier.cbf_alpha,
            report.barrier.certified_min_pivot,
            report.evaluated_points,
        );
        for (idx, v) in report.state.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            if v.is_finite() {
                let _ = write!(out, "{v:.17e}");
            } else {
                out.push_str("null");
            }
        }
        out.push(']');
        if let Some(t) = report.worst_time_s {
            let _ = write!(out, ",\"worst_time_s\":{t:.17e}");
        }
        if let Some(scene) = &report.scene_path {
            let _ = write!(out, ",\"scene\":{}", quote(scene));
        }
        if let Some(detail) = &report.detail {
            let _ = write!(out, ",\"detail\":{}", quote(detail));
        }
        let _ = write!(out, ",\"no_claim\":{}}}\n", quote(BARRIER_NO_CLAIM));
        CommandOutput {
            exit_code,
            stdout: out,
            stderr: String::new(),
        }
    } else {
        let mut out = format!(
            "command=system-barrier-check\nbarrier={}\nverdict={}\n",
            report.barrier.name,
            verdict_name(report.verdict),
        );
        if let Some(m) = margin {
            let _ = writeln!(out, "sos_barrier_margin={m:.12e}");
        } else {
            out.push_str("sos_barrier_margin=NO-DATA\n");
        }
        let _ = writeln!(
            out,
            "unsafe_margin={:.6e}\ncbf_alpha={:.6e}\ncertified_min_pivot={:.6e}\nevaluated_points={}",
            report.barrier.unsafe_margin,
            report.barrier.cbf_alpha,
            report.barrier.certified_min_pivot,
            report.evaluated_points,
        );
        if let Some(t) = report.worst_time_s {
            let _ = writeln!(out, "worst_time_s={t:.12e}");
        }
        if let Some(detail) = &report.detail {
            let _ = writeln!(out, "detail={detail}");
        }
        CommandOutput {
            exit_code,
            stdout: out,
            stderr: String::new(),
        }
    }
}

/// Entry point for `frankensim [--json] system barrier-check ...`.
pub(super) fn run_barrier_check(args: &[OsString], json: bool) -> CommandOutput {
    if args.is_empty() || matches!(args[0].to_str(), Some("--help" | "-h")) {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: BARRIER_HELP.into(),
            stderr: String::new(),
        };
    }
    if args.len() == 1 && args[0].to_str() == Some("--list") {
        return render_list(json);
    }

    let Some(barrier_name) = args[0].to_str() else {
        return refusal(
            exit::USAGE,
            "system-barrier-usage",
            "barrier name must be valid UTF-8",
            json,
        );
    };
    let Some(barrier) = find_barrier(barrier_name) else {
        let known = FLAGSHIP_BARRIERS
            .iter()
            .map(|b| b.name)
            .collect::<Vec<_>>()
            .join(", ");
        return refusal(
            exit::USAGE,
            "system-barrier-unknown",
            &format!("unknown SOS barrier `{barrier_name}`; expected one of: {known}"),
            json,
        );
    };

    let reasons = withheld_reasons(barrier);
    if !reasons.is_empty() {
        return refusal(
            exit::REFUSED,
            "system-barrier-withheld",
            &format!(
                "rule `{}` is withheld because {}",
                barrier.name,
                reasons.join(", and ")
            ),
            json,
        );
    }

    let mut state_arg: Option<String> = None;
    let mut temp_c_arg: Option<String> = None;
    let mut stress_mpa_arg: Option<String> = None;
    let mut scene_arg: Option<&Path> = None;
    let mut probe_arg: Option<String> = None;
    let mut probe_kelvin = false;
    let mut offset_arg: Option<String> = None;
    let mut scale_arg: Option<String> = None;

    let mut idx = 1usize;
    while idx < args.len() {
        let Some(tok) = args[idx].to_str() else {
            return refusal(
                exit::USAGE,
                "system-barrier-usage",
                "arguments must be valid UTF-8",
                json,
            );
        };
        match tok {
            "--probe-kelvin" => {
                probe_kelvin = true;
                idx += 1;
            }
            "--state" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--state requires comma-separated coordinates",
                        json,
                    );
                };
                state_arg = Some(val.to_string());
                idx += 1;
            }
            "--temp-c" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--temp-c requires a temperature in degrees Celsius",
                        json,
                    );
                };
                temp_c_arg = Some(val.to_string());
                idx += 1;
            }
            "--stress-mpa" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--stress-mpa requires a tensile stress in MPa",
                        json,
                    );
                };
                stress_mpa_arg = Some(val.to_string());
                idx += 1;
            }
            "--scene" => {
                idx += 1;
                let Some(val) = args.get(idx) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--scene requires a system scene JSON path",
                        json,
                    );
                };
                scene_arg = Some(Path::new(val));
                idx += 1;
            }
            "--probe" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--probe requires comma-separated `element.field` names",
                        json,
                    );
                };
                probe_arg = Some(val.to_string());
                idx += 1;
            }
            "--offset" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--offset requires comma-separated numbers",
                        json,
                    );
                };
                offset_arg = Some(val.to_string());
                idx += 1;
            }
            "--scale" => {
                idx += 1;
                let Some(val) = args.get(idx).and_then(|s| s.to_str()) else {
                    return refusal(
                        exit::USAGE,
                        "system-barrier-usage",
                        "--scale requires comma-separated positive numbers",
                        json,
                    );
                };
                scale_arg = Some(val.to_string());
                idx += 1;
            }
            other if !other.starts_with('-') && state_arg.is_none() => {
                state_arg = Some(other.to_string());
                idx += 1;
            }
            other => {
                return refusal(
                    exit::USAGE,
                    "system-barrier-usage",
                    &format!("unknown or unexpected barrier-check option `{other}`\n{BARRIER_HELP}"),
                    json,
                );
            }
        }
    }

    let mode_count = usize::from(state_arg.is_some())
        + usize::from(temp_c_arg.is_some())
        + usize::from(stress_mpa_arg.is_some())
        + usize::from(scene_arg.is_some());
    if mode_count != 1 {
        return refusal(
            exit::USAGE,
            "system-barrier-usage",
            &format!(
                "supply exactly one of --state, --temp-c, --stress-mpa, or --scene\n{BARRIER_HELP}"
            ),
            json,
        );
    }

    if let Some(raw_t) = temp_c_arg {
        if barrier.name != KITCHEN_PTFE_260C_BARRIER.name {
            return refusal(
                exit::USAGE,
                "system-barrier-unit-mismatch",
                "--temp-c is only defined for `kitchen-ptfe-260c`",
                json,
            );
        }
        let temp_c = match raw_t.trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => {
                return refusal(
                    exit::USAGE,
                    "system-barrier-parse",
                    &format!("invalid --temp-c value `{raw_t}`"),
                    json,
                );
            }
        };
        let x = (temp_c - 200.0) / 60.0;
        let state = vec![x];
        let verdict = barrier.check(&state);
        return render_eval(
            &BarrierEvalReport {
                barrier,
                verdict,
                state,
                evaluated_points: 1,
                worst_time_s: None,
                scene_path: None,
                detail: Some(format!("T_C={temp_c}")),
            },
            json,
        );
    }

    if let Some(raw_s) = stress_mpa_arg {
        if barrier.name != PIANO_GOLD_STRING_UTS_BARRIER.name {
            return refusal(
                exit::USAGE,
                "system-barrier-unit-mismatch",
                "--stress-mpa is only defined for `piano-gold-string-uts`",
                json,
            );
        }
        let stress_mpa = match raw_s.trim().parse::<f64>() {
            Ok(v) => v,
            Err(_) => {
                return refusal(
                    exit::USAGE,
                    "system-barrier-parse",
                    &format!("invalid --stress-mpa value `{raw_s}`"),
                    json,
                );
            }
        };
        let x = (stress_mpa - 1500.0) / 1000.0;
        let state = vec![x];
        let verdict = barrier.check(&state);
        return render_eval(
            &BarrierEvalReport {
                barrier,
                verdict,
                state,
                evaluated_points: 1,
                worst_time_s: None,
                scene_path: None,
                detail: Some(format!("sigma_mpa={stress_mpa}")),
            },
            json,
        );
    }

    if let Some(raw_state) = state_arg {
        let coords = match parse_csv_f64_raw(&raw_state) {
            Ok(v) => v,
            Err(msg) => return refusal(exit::USAGE, "system-barrier-parse", &msg, json),
        };
        let (verdict, detail) = if coords.len() != barrier.nvars {
            (
                BarrierVerdict::InvalidState,
                Some(format!(
                    "expected {} coordinates for `{}`, got {}",
                    barrier.nvars,
                    barrier.name,
                    coords.len()
                )),
            )
        } else {
            let v = barrier.check(&coords);
            let d = matches!(v, BarrierVerdict::InvalidState)
                .then(|| "state contained non-finite coordinate".to_string());
            (v, d)
        };
        return render_eval(
            &BarrierEvalReport {
                barrier,
                verdict,
                state: coords,
                evaluated_points: 1,
                worst_time_s: None,
                scene_path: None,
                detail,
            },
            json,
        );
    }

    // Live `fs-system` trajectory barrier check (`--scene <scene.json> --probe <...>`).
    let scene_path = scene_arg.expect("exactly one mode verified above");
    let Some(raw_probes) = probe_arg else {
        return refusal(
            exit::USAGE,
            "system-barrier-usage",
            "--scene requires --probe <element.field[,...]>",
            json,
        );
    };
    let probes: Vec<String> = raw_probes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if probes.len() != barrier.nvars {
        return refusal(
            exit::USAGE,
            "system-barrier-probe-dim",
            &format!(
                "barrier `{}` requires {} probe coordinates, got {}",
                barrier.name,
                barrier.nvars,
                probes.len()
            ),
            json,
        );
    }
    if probe_kelvin && barrier.name != KITCHEN_PTFE_260C_BARRIER.name {
        return refusal(
            exit::USAGE,
            "system-barrier-unit-mismatch",
            "--probe-kelvin is only defined for `kitchen-ptfe-260c`",
            json,
        );
    }
    let offsets = if let Some(raw_o) = offset_arg {
        match parse_csv_f64_raw(&raw_o) {
            Ok(v) if v.len() == barrier.nvars && v.iter().all(|x| x.is_finite()) => v,
            Ok(_) => {
                return refusal(
                    exit::USAGE,
                    "system-barrier-offset",
                    "offset length must match barrier dimension and be finite",
                    json,
                );
            }
            Err(msg) => return refusal(exit::USAGE, "system-barrier-offset", &msg, json),
        }
    } else {
        vec![0.0; barrier.nvars]
    };
    let scales = if let Some(raw_s) = scale_arg {
        match parse_csv_f64_raw(&raw_s) {
            Ok(v) if v.len() == barrier.nvars && v.iter().all(|x| x.is_finite() && *x > 0.0) => v,
            Ok(_) => {
                return refusal(
                    exit::USAGE,
                    "system-barrier-scale",
                    "scale length must match barrier dimension and be strictly positive finite",
                    json,
                );
            }
            Err(msg) => return refusal(exit::USAGE, "system-barrier-scale", &msg, json),
        }
    } else {
        vec![1.0; barrier.nvars]
    };

    let text = match read(scene_path) {
        Ok(t) => t,
        Err(msg) => return refusal(exit::INPUT, "system-input", &msg, json),
    };
    let mut scene = match SystemScene::from_text(&text, scene_path) {
        Ok(s) => s,
        Err(err) => return refusal(err.exit_code, err.code, &err.message, json),
    };

    let mut worst_verdict = BarrierVerdict::Safe {
        margin: f64::INFINITY,
    };
    let mut worst_time_s = 0.0_f64;
    let mut worst_state = vec![0.0_f64; barrier.nvars];
    let mut evaluated_points = 0usize;

    let sample_and_update = |scene: &SystemScene,
                             worst_verdict: &mut BarrierVerdict,
                             worst_time_s: &mut f64,
                             worst_state: &mut Vec<f64>,
                             evaluated_points: &mut usize|
     -> Result<(), super::SystemSceneError> {
        let mut x = Vec::with_capacity(barrier.nvars);
        for (i, probe) in probes.iter().enumerate() {
            let val = scene.probe(probe)?;
            let raw_v = val.unwrap_or(f64::NAN);
            let norm = if probe_kelvin {
                ((raw_v - 273.15) - 200.0) / 60.0
            } else {
                (raw_v - offsets[i]) / scales[i]
            };
            x.push(norm);
        }
        let v = barrier.check(&x);
        *evaluated_points += 1;
        let is_worse = if *evaluated_points == 1 {
            true
        } else {
            let r_new = verdict_rank(v);
            let r_old = verdict_rank(*worst_verdict);
            if r_new != r_old {
                r_new > r_old
            } else {
                match (verdict_margin(v), verdict_margin(*worst_verdict)) {
                    (Some(m_new), Some(m_old)) => m_new < m_old,
                    _ => false,
                }
            }
        };
        if is_worse {
            *worst_verdict = v;
            *worst_time_s = scene.time_s();
            *worst_state = x;
        }
        Ok(())
    };

    if let Err(err) = sample_and_update(
        &scene,
        &mut worst_verdict,
        &mut worst_time_s,
        &mut worst_state,
        &mut evaluated_points,
    ) {
        return refusal(err.exit_code, err.code, &err.message, json);
    }

    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    let step_s = scene.step_s();
    let run_res = pool.scope(|arena| {
        let key = StreamKey {
            seed: 0,
            kernel_id: 0x5954,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        while scene.advance(step_s, &cx)? {
            sample_and_update(
                &scene,
                &mut worst_verdict,
                &mut worst_time_s,
                &mut worst_state,
                &mut evaluated_points,
            )?;
        }
        Ok::<(), super::SystemSceneError>(())
    });
    if let Err(err) = run_res {
        return refusal(err.exit_code, err.code, &err.message, json);
    }

    render_eval(
        &BarrierEvalReport {
            barrier,
            verdict: worst_verdict,
            state: worst_state,
            evaluated_points,
            worst_time_s: Some(worst_time_s),
            scene_path: Some(scene_path.display().to_string()),
            detail: None,
        },
        json,
    )
}
