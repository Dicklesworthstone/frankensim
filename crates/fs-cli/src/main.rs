//! `frankensim` command-line entry point.

use std::io::{ErrorKind, Write, stderr, stdout};
use std::process::ExitCode;

/// Writes all of `text`. A reader that stops early, such as `head`, has what it wanted: that is no failure.
fn written(mut to: impl Write, text: &str) -> bool {
    match to.write_all(text.as_bytes()).and_then(|()| to.flush()) {
        Err(why) if why.kind() != ErrorKind::BrokenPipe => {
            // If this stream is closed too, the exit code still tells.
            let _ = writeln!(stderr(), "error: the answer could not be written: {why}");
            false
        }
        _ => true,
    }
}

fn main() -> ExitCode {
    // On Linux, retain the running image even if an installation replaces its
    // pathname while a checkpointed study is running.
    #[cfg(target_os = "linux")]
    let worker = Some(std::path::PathBuf::from("/proc/self/exe"));
    #[cfg(not(target_os = "linux"))]
    let worker = std::env::current_exe().ok();
    let output = fs_cli::run_os_with_context(
        std::env::args_os().skip(1),
        fs_cli::CommandContext { cooling_worker: worker.as_deref() },
    );
    // The last lines on a screen are the ones that get read: what was found, or else what went wrong.
    let answer = || written(stdout().lock(), &output.stdout);
    let remarks = || written(stderr().lock(), &output.stderr);
    if output.exit_code == 0 {
        if remarks() & answer() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
    } else {
        let _ = answer() & remarks();
        ExitCode::from(output.exit_code)
    }
}
