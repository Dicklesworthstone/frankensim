//! `frankensim structure-run <request.json> <out_dir>`: static and buckling
//! analysis of a three-dimensional frame.
//!
//! The command reads one `frankensim.structure-run.request.v0`, runs the listed
//! analyses on `fs_solid::frame3d` and writes
//! `<out_dir>/report.json` (`frankensim.structure-run.report.v0`). It never
//! replaces an existing report.
//!
//! The report separates what was found from what was not attempted. A mechanism
//! is a finding and carries no displacements. A registered analysis kind or a
//! model feature without an implementation is listed under `NOT_RUN`; a model
//! that uses such a feature runs no analysis at all, because ignoring shells or
//! masses would answer a different question. A computed value that is not a
//! finite number replaces its whole result by `non_finite` with the place where
//! it appeared.

mod report;
mod request;

use std::ffi::OsString;
use std::io::Read as _;
use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes};
use fs_solid::frame3d::Frame3d;

use crate::cli_output::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, format_result, refusal,
};

const COMMAND: &str = "structure-run";

/// Names of the six node or member-end DOFs, in solver order.
const DOFS: [&str; 6] = ["ux", "uy", "uz", "rx", "ry", "rz"];

pub(crate) const USAGE: &str = "frankensim [--json] structure-run <request.json> <out_dir>";

/// Run the command. `executable` is the running image, when the host knows it.
pub(crate) fn run(
    arguments: &[OsString],
    mode: OutputMode,
    executable: Option<&Path>,
) -> CommandOutput {
    let [input, out_dir] = arguments else {
        return refusal(
            mode,
            exit::USAGE,
            &Diagnostic::new(
                COMMAND,
                "cli-structure-usage",
                "structure-run takes a request file and an output directory",
                USAGE,
            ),
            None,
        );
    };
    let (input, out_dir) = (Path::new(input), Path::new(out_dir));
    let input_error = |code: &str, path: &Path, what: String, fix: &str| {
        refusal(
            mode,
            exit::INPUT,
            &Diagnostic::new(COMMAND, code, what, fix).with_subject(path.display().to_string()),
            None,
        )
    };
    let text = match read_request(input) {
        Ok(text) => text,
        Err(what) => {
            return input_error(
                "cli-structure-read",
                input,
                what,
                "pass a readable UTF-8 request file",
            );
        }
    };
    let target = out_dir.join("report.json");
    if target.exists() {
        return input_error(
            "cli-structure-output-exists",
            &target,
            "the output directory already holds a report".into(),
            "choose another output directory; reports are never replaced",
        );
    }

    let refused = |at: &str, what: &str| {
        refusal(
            mode,
            exit::REFUSED,
            &Diagnostic::new(
                COMMAND,
                "cli-structure-request",
                if at.is_empty() {
                    what.to_owned()
                } else {
                    format!("{at}: {what}")
                },
                "correct the request; nothing was run",
            )
            .with_subject(input.display().to_string()),
            None,
        )
    };
    let request = match request::read(&text) {
        Ok(request) => request,
        Err(error) => return refused(&error.at, &error.what),
    };
    let frame = match Frame3d::new(request.model.clone()) {
        Ok(frame) => frame,
        Err(error) => return refused("model", &error.to_string()),
    };
    let report = match report::build(&request, &frame, hash_bytes(text.as_bytes()), || {
        executable.and_then(|path| hash_file(path).ok())
    }) {
        Ok(report) => report,
        Err(error) => return refused(&error.at, &error.what),
    };
    if let Err(error) = publish(out_dir, &target, &report.json) {
        return input_error(
            "cli-structure-write",
            &target,
            format!("the report could not be written: {error}"),
            "choose a writable output directory",
        );
    }
    let status = if report.ran == 0 {
        "not-run"
    } else {
        "complete"
    };
    CommandOutput {
        exit_code: if report.ran == 0 {
            exit::UNAVAILABLE
        } else {
            exit::SUCCESS
        },
        stdout: format_result(
            mode,
            COMMAND,
            status,
            &target.display().to_string(),
            None,
            report.not_run,
        ),
        stderr: String::new(),
    }
}

fn read_request(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "the request is larger than {MAX_PROJECT_BYTES} bytes"
        ));
    }
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

fn hash_file(path: &Path) -> std::io::Result<ContentHash> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = fs_blake3::Blake3::new();
    let mut block = vec![0; 1 << 16];
    loop {
        match file.read(&mut block)? {
            0 => return Ok(hasher.finalize()),
            n => hasher.update(&block[..n]),
        }
    }
}

/// Write beside the target, then link it into place, so that a reader never
/// sees part of a report and a concurrent run cannot replace one.
fn publish(out_dir: &Path, target: &Path, json: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let partial = out_dir.join(format!(".report.{}.partial", std::process::id()));
    std::fs::write(&partial, json)?;
    let linked = std::fs::hard_link(&partial, target);
    std::fs::remove_file(&partial)?;
    linked
}
