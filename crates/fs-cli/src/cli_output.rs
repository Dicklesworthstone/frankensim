//! The CLI's output contract: exit classes, the captured [`CommandOutput`], result and diagnostic
//! records in text or JSON mode, and their string escaping.
//!
//! The command modules write their records through these. The kitchen browser build
//! (`apps/kitchen-lab/engine-run`) compiles this file together with the kitchen modules that
//! import it, so it depends on nothing else in the crate.

use std::fmt::Write as _;

/// Maximum project source accepted by the CLI.
pub const MAX_PROJECT_BYTES: u64 = 16 * 1024 * 1024;

/// Stable process exit classes.
pub mod exit {
    /// Command completed successfully.
    pub const SUCCESS: u8 = 0;
    /// Arguments did not match the documented grammar.
    pub const USAGE: u8 = 2;
    /// Input could not be read, decoded, or admitted by the CLI resource cap.
    pub const INPUT: u8 = 3;
    /// The project was read but refused by its schema or semantic validator.
    pub const REFUSED: u8 = 4;
    /// The command is reserved but its authoritative producer is not shipped.
    pub const UNAVAILABLE: u8 = 5;
    /// The run stopped honestly at budget enforcement with a durable,
    /// resumable completed prefix; the partial is not presented as complete.
    pub const BUDGET: u8 = 6;
    /// Work observed explicit cancellation before publishing a result.
    pub const CANCELLED: u8 = 130;
}

pub(crate) const RESULT_SCHEMA: &str = "frankensim.cli.result.v1";
pub(crate) const DIAGNOSTIC_SCHEMA: &str = "frankensim.cli.diagnostic.v1";

/// Captured command output. Final result records are on stdout; diagnostics
/// are on stderr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Stable process exit code.
    pub exit_code: u8,
    /// Final result records only.
    pub stdout: String,
    /// Diagnostics, one JSON object per line in JSON mode.
    pub stderr: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputMode {
    Text,
    Json,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Diagnostic {
    pub(crate) command: &'static str,
    pub(crate) code: String,
    pub(crate) message: String,
    pub(crate) fix: String,
    pub(crate) subject: Option<String>,
}

impl Diagnostic {
    pub(crate) fn new(
        command: &'static str,
        code: impl Into<String>,
        message: impl Into<String>,
        fix: impl Into<String>,
    ) -> Self {
        Self {
            command,
            code: code.into(),
            message: message.into(),
            fix: fix.into(),
            subject: None,
        }
    }

    pub(crate) fn with_subject(mut self, subject: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self
    }
}

pub(crate) fn refusal(
    mode: OutputMode,
    exit_code: u8,
    diagnostic: &Diagnostic,
    result: Option<(&str, &str, &str, Option<&str>, usize)>,
) -> CommandOutput {
    let stdout = result.map_or_else(String::new, |(command, status, subject, hash, findings)| {
        format_result(mode, command, status, subject, hash, findings)
    });
    CommandOutput {
        exit_code,
        stdout,
        stderr: format_diagnostic(mode, diagnostic),
    }
}

pub(crate) fn format_result(
    mode: OutputMode,
    command: &str,
    status: &str,
    subject: &str,
    hash: Option<&str>,
    finding_count: usize,
) -> String {
    match mode {
        OutputMode::Text => {
            let subject = escape_text(subject);
            let mut out = format!(
                "status={status}\ncommand={command}\nsubject={subject}\nfinding_count={finding_count}\n"
            );
            if let Some(hash) = hash {
                let _ = writeln!(out, "project_hash={hash}");
            }
            out
        }
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":");
            push_json_string(&mut out, command);
            out.push_str(",\"status\":");
            push_json_string(&mut out, status);
            out.push_str(",\"subject\":");
            push_json_string(&mut out, subject);
            if let Some(hash) = hash {
                out.push_str(",\"project_hash\":");
                push_json_string(&mut out, hash);
            }
            let _ = writeln!(out, ",\"finding_count\":{finding_count}}}");
            out
        }
    }
}

pub(crate) fn format_diagnostic(mode: OutputMode, diagnostic: &Diagnostic) -> String {
    match mode {
        OutputMode::Text => format!(
            "ERROR {}: {}\nFIX: {}\n",
            escape_text(&diagnostic.code),
            escape_text(&diagnostic.message),
            escape_text(&diagnostic.fix)
        ),
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, DIAGNOSTIC_SCHEMA);
            out.push_str(",\"command\":");
            push_json_string(&mut out, diagnostic.command);
            out.push_str(",\"severity\":\"error\",\"code\":");
            push_json_string(&mut out, &diagnostic.code);
            out.push_str(",\"message\":");
            push_json_string(&mut out, &diagnostic.message);
            out.push_str(",\"fix\":");
            push_json_string(&mut out, &diagnostic.fix);
            if let Some(subject) = &diagnostic.subject {
                out.push_str(",\"subject\":");
                push_json_string(&mut out, subject);
            }
            out.push_str("}\n");
            out
        }
    }
}

pub(crate) fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character <= '\u{1f}' => {
                let _ = write!(out, "\\u{:04x}", u32::from(character));
            }
            character => out.push(character),
        }
    }
    out.push('"');
}

pub(crate) fn escape_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", u32::from(character));
            }
            character => out.push(character),
        }
    }
    out
}
