//! Out-of-process `fs-adapter-usd` CLI executable (`ADPT-2026-07`, `S2`).
//!
//! Usage:
//!   fs-adapter-usd decode <input.usda> <out.xml> <out.receipt.json>
//!   fs-adapter-usd layer-sink <input.usda> <trajectory.txt> <out_override.usda>
//!   fs-adapter-usd version

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use fs_adapter_usd::decode_usda_to_mjcf;
use fs_adapter_usd::layer_sink::{LayerSink, SinkFrame};
use fs_adapter_usd::mjcf_emit::{ADAPTER_ID, ADAPTER_VERSION, AUTHORITY_CEILING, POLICY_RULING};
use fs_adapter_usd::usda::parse_usda;

fn parse_trajectory_text(src: &str) -> Result<(Vec<String>, Vec<SinkFrame>), String> {
    let mut lines = src
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines
        .next()
        .ok_or_else(|| "empty trajectory file (expected `bodies <path0> ...`)".to_owned())?;
    let mut header_tokens = header.split_whitespace();
    if header_tokens.next() != Some("bodies") {
        return Err("first line must start with `bodies`".to_owned());
    }
    let body_paths: Vec<String> = header_tokens.map(ToOwned::to_owned).collect();
    if body_paths.is_empty() {
        return Err("trajectory `bodies` header must list at least one prim path".to_owned());
    }
    let expected_cols = 1 + 7 * body_paths.len();
    let mut frames = Vec::new();
    for (li, line) in lines.enumerate() {
        let vals: Result<Vec<f64>, _> = line.split_whitespace().map(str::parse::<f64>).collect();
        let vals = vals.map_err(|e| format!("bad float on trajectory row {}: {e}", li + 1))?;
        if vals.len() != expected_cols || !vals.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "trajectory row {} expected {expected_cols} finite numbers, got {}",
                li + 1,
                vals.len()
            ));
        }
        let time_code = vals[0];
        let mut poses = Vec::with_capacity(body_paths.len());
        for bi in 0..body_paths.len() {
            let o = 1 + 7 * bi;
            poses.push((
                [vals[o], vals[o + 1], vals[o + 2]],
                [vals[o + 3], vals[o + 4], vals[o + 5], vals[o + 6]],
            ));
        }
        frames.push(SinkFrame { time_code, poses });
    }
    Ok((body_paths, frames))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("version") => {
            println!("{ADAPTER_ID} {ADAPTER_VERSION} ({POLICY_RULING}; authority={AUTHORITY_CEILING})");
            ExitCode::SUCCESS
        }
        Some("decode") if args.len() == 5 => {
            let in_path = &args[2];
            let out_xml = &args[3];
            let out_receipt = &args[4];
            let src = match fs::read_to_string(in_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to read {in_path}: {e}");
                    return ExitCode::from(2);
                }
            };
            match decode_usda_to_mjcf(&src) {
                Ok((mjcf, receipt, _)) => {
                    if let Err(e) = fs::write(out_xml, mjcf.as_bytes()) {
                        eprintln!("failed to write {out_xml}: {e}");
                        return ExitCode::from(3);
                    }
                    if let Err(e) = fs::write(out_receipt, receipt.to_canonical_json().as_bytes()) {
                        eprintln!("failed to write {out_receipt}: {e}");
                        return ExitCode::from(3);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("decode refused: {e}");
                    ExitCode::from(1)
                }
            }
        }
        Some("layer-sink") if args.len() == 5 => {
            let in_usda = &args[2];
            let in_traj = &args[3];
            let out_override = &args[4];
            let stage_src = match fs::read_to_string(in_usda) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to read {in_usda}: {e}");
                    return ExitCode::from(2);
                }
            };
            let traj_src = match fs::read_to_string(in_traj) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to read {in_traj}: {e}");
                    return ExitCode::from(2);
                }
            };
            let stage = match parse_usda(&stage_src) {
                Ok(st) => st,
                Err(e) => {
                    eprintln!("parse_usda refused: {e}");
                    return ExitCode::from(1);
                }
            };
            let (body_paths, frames) = match parse_trajectory_text(&traj_src) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("trajectory refused: {e}");
                    return ExitCode::from(1);
                }
            };
            let sink = LayerSink::bind(&stage, &body_paths);
            let tracks = sink.build_tracks(&frames);
            let override_usda = sink.write_override_usda(&tracks);
            if let Err(e) = fs::write(out_override, override_usda.as_bytes()) {
                eprintln!("failed to write {out_override}: {e}");
                return ExitCode::from(3);
            }
            ExitCode::SUCCESS
        }
        _ => {
            eprintln!("Usage:\n  fs-adapter-usd decode <input.usda> <out.xml> <out.receipt.json>\n  fs-adapter-usd layer-sink <input.usda> <trajectory.txt> <out_override.usda>\n  fs-adapter-usd version");
            ExitCode::from(2)
        }
    }
}
