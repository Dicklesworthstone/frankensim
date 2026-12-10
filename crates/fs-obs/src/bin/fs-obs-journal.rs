//! Encode the bounded new-domains runner projection using the native event schema.
//! The pipe format is internal to the runner. Retained evidence is fs-obs JSONL.

use std::io::{self, BufRead, Read, Write};
use std::process::ExitCode;

use fs_obs::{
    ArtifactAction, EVENT_CONTENT_IDENTITY_DOMAIN, EVENT_CONTENT_IDENTITY_VERSION, Event,
    EventKind, LifecycleTransitionKind, SCHEMA_VERSION, Severity, lint_failure_record,
    validate_line,
};

const MAX_ROW_BYTES: u64 = 512;
const MAX_ROWS: usize = 2048;
const SUITE: &str = "new-domains";

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 96
        && value
            .bytes()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || b"-._".contains(&ch))
}

fn row_event(
    session: &str,
    seq: u64,
    fields: &[&str],
) -> Result<Event, Box<dyn std::error::Error>> {
    let (scope, severity, kind) = match fields {
        ["manifest", artifact] if is_digest(artifact) && seq == 1 => (
            SUITE.to_owned(),
            Severity::Info,
            EventKind::ArtifactLifecycle {
                artifact: (*artifact).to_owned(),
                action: ArtifactAction::Verify,
                actor: SUITE.to_owned(),
                detail: "case-manifest-sha256".to_owned(),
            },
        ),
        [
            "finalized",
            case,
            stage @ ("production" | "repeat" | "checker"),
            status,
            escalation @ ..,
        ] if seq > 1 && is_token(case) && is_token(status) => {
            let scope = format!("{SUITE}/{case}/{stage}");
            let detail = match escalation {
                [] => (*status).to_owned(),
                [drain @ ("terminated" | "killed")] => format!("{status}/{drain}"),
                _ => return Err("invalid stage drain escalation".into()),
            };
            (
                scope.clone(),
                Severity::Info,
                EventKind::LifecycleTransition {
                    entity: scope,
                    transition: LifecycleTransitionKind::Finalize,
                    detail,
                },
            )
        }
        ["case", case, status, reason, seed] if seq > 1 && is_token(case) && is_token(reason) => {
            let (pass, severity) = match *status {
                "passed" | "expected-refused" => (true, Severity::Info),
                "failed" => (false, Severity::Error),
                "cancelled" | "unqualified" | "not-run" => (false, Severity::Warn),
                _ => return Err("invalid case status".into()),
            };
            (
                format!("{SUITE}/{case}"),
                severity,
                EventKind::ConformanceCase {
                    suite: SUITE.to_owned(),
                    case: (*case).to_owned(),
                    pass,
                    detail: format!("{status}/{reason}"),
                    seed: seed.parse()?,
                },
            )
        }
        _ => return Err("invalid projection row".into()),
    };
    Ok(Event {
        session: session.to_owned(),
        scope,
        seq,
        severity,
        kind,
        wall_ns: None,
    })
}

fn encode(
    mut input: impl BufRead,
    mut output: impl Write,
    session: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    let mut previous = 0;
    let mut rows = 0;
    loop {
        bytes.clear();
        if (&mut input)
            .take(MAX_ROW_BYTES + 1)
            .read_until(b'\n', &mut bytes)?
            == 0
        {
            break;
        }
        rows += 1;
        if rows > MAX_ROWS || bytes.len() as u64 > MAX_ROW_BYTES {
            return Err("projection cap exceeded".into());
        }
        let line = std::str::from_utf8(&bytes)?
            .strip_suffix('\n')
            .ok_or("unterminated projection row")?;
        let (seq, payload) = line.split_once('\t').ok_or("missing row sequence")?;
        let seq: u64 = seq.parse()?;
        if (rows == 1 && seq != 1) || seq <= previous {
            return Err("invalid row sequence".into());
        }
        let event = row_event(session, seq, &payload.split('\t').collect::<Vec<_>>())?;
        lint_failure_record(&event)?;
        let line = event.to_jsonl();
        validate_line(&line)?;
        writeln!(output, "{line}")?;
        previous = seq;
    }
    if rows == 0 {
        return Err("empty projection".into());
    }
    output.flush()?;
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut output = io::BufWriter::new(io::stdout().lock());
    match args.as_slice() {
        [flag] if flag == "--contract" => {
            writeln!(
                output,
                "{SCHEMA_VERSION} {EVENT_CONTENT_IDENTITY_VERSION} {EVENT_CONTENT_IDENTITY_DOMAIN}"
            )?;
            output.flush()?;
            Ok(())
        }
        [version, session]
            if version.parse::<u32>().ok() == Some(EVENT_CONTENT_IDENTITY_VERSION)
                && is_digest(session) =>
        {
            encode(io::stdin().lock(), output, session)
        }
        _ => Err("expected --contract or a supported identity version and session digest".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("fs-obs-journal: {error}");
            ExitCode::FAILURE
        }
    }
}
