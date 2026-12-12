//! Out-of-process `fs-adapter-usd` CLI executable (`ADPT-2026-07`, `S2`).
//!
//! Usage:
//!   fs-adapter-usd decode <input.usda> <out.xml> <out.receipt.json>
//!   fs-adapter-usd version

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process::ExitCode;

use fs_adapter_usd::decode_usda_to_mjcf;
use fs_adapter_usd::mjcf_emit::{ADAPTER_ID, ADAPTER_VERSION, AUTHORITY_CEILING, POLICY_RULING};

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
        _ => {
            eprintln!("Usage:\n  fs-adapter-usd decode <input.usda> <out.xml> <out.receipt.json>\n  fs-adapter-usd version");
            ExitCode::from(2)
        }
    }
}
