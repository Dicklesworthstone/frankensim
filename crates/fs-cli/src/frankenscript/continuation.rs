//! Resume only a committed program prefix. A durable exclusive claim precedes
//! each producer; an unfinished claim refuses replay because effects may have
//! committed before the process stopped. No numerical stage is guessed safe.

use std::path::Path;

use fs_blake3::{ContentHash, hash_bytes};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};

use crate::json_read::JsonValue;
use crate::{CommandOutput, exit, push_json_string};

const PLAN_KIND: &str = "frankenscript-program-plan-v1";
const CLAIM_KIND: &str = "frankenscript-stage-claim-v1";
const RESULT_KIND: &str = "frankenscript-stage-result-v1";
const CLAIM_SCHEMA: &str = "frankensim.frankenscript.stage-claim.v1";
const RESULT_SCHEMA: &str = "frankensim.frankenscript.stage-result.v1";
const MAX_RESULT_BYTES: u64 = 16 * 1024 * 1024;

fn quoted(value: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, value);
    out
}

fn transaction<T>(ledger: &Ledger, work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    ledger.begin_write().map_err(|e| e.to_string())?;
    let result =
        work().and_then(|value| ledger.commit().map(|()| value).map_err(|e| e.to_string()));
    match result {
        Ok(value) => Ok(value),
        Err(error) => match ledger.rollback() {
            Ok(()) => Err(error),
            Err(rollback) => Err(format!("{error}; rollback failed: {rollback}")),
        },
    }
}

fn artifact(ledger: &Ledger, hash: ContentHash, kind: &str, cap: u64) -> Result<Vec<u8>, String> {
    let info = ledger
        .artifact_info(&hash)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("missing retained {kind}"))?;
    if info.kind != kind || info.len > cap {
        return Err(format!(
            "retained {kind} has the wrong kind or exceeds {cap} bytes"
        ));
    }
    // The ledger's bounded read rehashes the full payload against its key.
    ledger
        .get_artifact_bounded(&hash, cap)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("missing retained {kind} bytes"))
}

pub(super) struct Completed {
    pub(super) output: CommandOutput,
    pub(super) consumed_wall_s: f64,
}

pub(super) struct Journal {
    ledger: Ledger,
    plan: ContentHash,
    seed: [u8; 8],
    versions: String,
    budget: String,
    capability: String,
}

impl Journal {
    pub(super) fn run_id(plan: &str) -> String {
        format!("program-{}", hash_bytes(plan.as_bytes()).to_hex())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn open(
        path: &Path,
        plan: &str,
        resume: Option<&str>,
        seed: u64,
        versions: String,
        budget: String,
        capability: String,
    ) -> Result<Self, String> {
        let run_id = Self::run_id(plan);
        if resume.is_some_and(|id| id != run_id) {
            return Err("program continuation identity changed; restore the admitted program, inputs and build".into());
        }
        if plan.len() as u64 > crate::MAX_PROJECT_BYTES.saturating_mul(2) {
            return Err("program continuation plan exceeds the retained-input limit".into());
        }
        if resume.is_some() && !path.is_file() {
            return Err("program continuation requires its existing ledger".into());
        }
        let ledger = Ledger::open(path.to_str().ok_or("program ledger path is not UTF-8")?)
            .map_err(|e| e.to_string())?;
        let hash = hash_bytes(plan.as_bytes());
        transaction(&ledger, || {
            let exists = ledger
                .artifact_info(&hash)
                .map_err(|e| e.to_string())?
                .is_some();
            if resume.is_some() {
                if artifact(&ledger, hash, PLAN_KIND, crate::MAX_PROJECT_BYTES * 2)?
                    != plan.as_bytes()
                {
                    return Err(
                        "retained program continuation plan differs from the admitted plan".into(),
                    );
                }
            } else {
                if exists {
                    return Err(format!(
                        "program already registered; use --resume {run_id} to continue its committed prefix"
                    ));
                }
                ledger
                    .put_artifact(PLAN_KIND, plan.as_bytes(), None)
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        })?;
        Ok(Self {
            ledger,
            plan: hash,
            seed: seed.to_le_bytes(),
            versions,
            budget,
            capability,
        })
    }

    fn claim(&self, index: usize, verb: &str) -> String {
        format!(
            "{{\"schema\":{CLAIM_SCHEMA:?},\"program\":\"program-{}\",\"index\":{index},\"verb\":{}}}",
            self.plan.to_hex(),
            quoted(verb)
        )
    }

    fn check_op(&self, op: i64, claim: &str) -> Result<fs_ledger::OpRow, String> {
        let row = self
            .ledger
            .op(op)
            .map_err(|e| e.to_string())?
            .ok_or("program stage claim has no producing operation")?;
        if row.session.as_deref() != Some(self.plan.as_bytes().as_slice())
            || row.ir != claim
            || row.seed != self.seed
            || row.versions != self.versions
            || row.budget != self.budget
            || row.capability != self.capability
            || row.t_start != 0
            || row.diag.is_some()
        {
            return Err(
                "program stage operation differs from its frozen identity or explicits".into(),
            );
        }
        Ok(row)
    }

    pub(super) fn completed(&self, index: usize, verb: &str) -> Result<Option<Completed>, String> {
        let claim = self.claim(index, verb);
        let hash = hash_bytes(claim.as_bytes());
        let Some(op) = self
            .ledger
            .artifact_output_seal(&hash)
            .map_err(|e| e.to_string())?
        else {
            if self
                .ledger
                .artifact_info(&hash)
                .map_err(|e| e.to_string())?
                .is_some()
            {
                return Err(
                    "program stage claim is present without its exclusive producer seal".into(),
                );
            }
            return Ok(None);
        };
        if artifact(&self.ledger, hash, CLAIM_KIND, crate::MAX_PROJECT_BYTES)? != claim.as_bytes() {
            return Err("program stage claim differs from its ordinal and verb".into());
        }
        let row = self.check_op(op, &claim)?;
        if row.outcome.is_none() || row.t_end.is_none() {
            return Err(format!(
                "stage {index} `{verb}` has an unfinished durable claim; effects may already exist, so automatic replay is refused"
            ));
        }
        if row.t_end != Some(1)
            || self
                .ledger
                .op_artifact_edge_seal(op)
                .map_err(|e| e.to_string())?
                != Some(3)
        {
            return Err("program stage does not have a committed sealed result".into());
        }
        let edges = self
            .ledger
            .op_artifact_edges_bounded(op, 3)
            .map_err(|e| e.to_string())?;
        if edges.truncated
            || edges.edges.len() != 3
            || !edges
                .edges
                .iter()
                .any(|edge| edge.role == EdgeRole::In && edge.artifact == self.plan)
            || !edges
                .edges
                .iter()
                .any(|edge| edge.role == EdgeRole::Out && edge.artifact == hash)
        {
            return Err("program stage lineage differs from its plan and claim".into());
        }
        let result = edges
            .edges
            .iter()
            .find(|edge| edge.role == EdgeRole::Out && edge.artifact != hash)
            .ok_or("program stage lacks a unique output artifact")?
            .artifact;
        if self
            .ledger
            .artifact_output_seal(&result)
            .map_err(|e| e.to_string())?
            != Some(op)
        {
            return Err("program stage result is not sealed to its claimed producer".into());
        }
        let bytes = artifact(&self.ledger, result, RESULT_KIND, MAX_RESULT_BYTES)?;
        let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
        let value = JsonValue::parse(text).map_err(|e| e.to_string())?;
        if value.str_field("schema") != Some(RESULT_SCHEMA)
            || value.str_field("claim") != Some(hash.to_hex().as_str())
            || value.as_object().is_none_or(|fields| fields.len() != 6)
        {
            return Err("program stage result has an invalid identity or schema".into());
        }
        let exit_code = value
            .get("exit")
            .and_then(JsonValue::number_raw)
            .and_then(|n| n.parse::<u8>().ok())
            .ok_or("invalid retained stage exit code")?;
        let consumed_wall_s = value
            .f64_field("consumed_wall_s")
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or("invalid retained stage wall charge")?;
        if row.outcome.as_deref() != Some(outcome(exit_code).as_str()) {
            return Err("program stage exit code disagrees with its committed outcome".into());
        }
        let output = CommandOutput {
            exit_code,
            stdout: value
                .str_field("stdout")
                .ok_or("missing retained stage stdout")?
                .into(),
            stderr: value
                .str_field("stderr")
                .ok_or("missing retained stage stderr")?
                .into(),
        };
        Ok(Some(Completed {
            output,
            consumed_wall_s,
        }))
    }

    pub(super) fn begin(&self, index: usize, verb: &str) -> Result<i64, String> {
        let claim = self.claim(index, verb);
        let hash = hash_bytes(claim.as_bytes());
        transaction(&self.ledger, || {
            if self
                .ledger
                .artifact_info(&hash)
                .map_err(|e| e.to_string())?
                .is_some()
            {
                return Err(
                    "program stage was already claimed; inspect its committed continuation".into(),
                );
            }
            self.ledger
                .put_artifact(CLAIM_KIND, claim.as_bytes(), None)
                .map_err(|e| e.to_string())?;
            let op = self
                .ledger
                .begin_op(
                    Some(self.plan.as_bytes()),
                    &claim,
                    &FiveExplicits {
                        seed: &self.seed,
                        versions: &self.versions,
                        budget: &self.budget,
                        capability: &self.capability,
                    },
                    0,
                )
                .map_err(|e| e.to_string())?;
            self.ledger
                .link(op, &self.plan, EdgeRole::In)
                .map_err(|e| e.to_string())?;
            self.ledger
                .link(op, &hash, EdgeRole::Out)
                .map_err(|e| e.to_string())?;
            self.ledger
                .seal_artifact_output(&hash, op)
                .map_err(|e| e.to_string())?;
            Ok(op)
        })
    }

    pub(super) fn finish(
        &self,
        op: i64,
        index: usize,
        verb: &str,
        output: &CommandOutput,
        cumulative: f64,
    ) -> Result<(), String> {
        if !cumulative.is_finite() || cumulative < 0.0 {
            return Err("invalid cumulative program wall charge".into());
        }
        // JSON escaping needs at most six bytes per UTF-8 input byte.
        if output.stdout.len().saturating_add(output.stderr.len()) as u64
            > (MAX_RESULT_BYTES - 1024) / 6
        {
            return Err("stage output exceeds the retained continuation limit; its claim remains unfinished".into());
        }
        let claim = self.claim(index, verb);
        let hash = hash_bytes(claim.as_bytes());
        let result = format!(
            "{{\"schema\":{RESULT_SCHEMA:?},\"claim\":\"{}\",\"exit\":{},\"consumed_wall_s\":{cumulative},\"stdout\":{},\"stderr\":{}}}",
            hash.to_hex(),
            output.exit_code,
            quoted(&output.stdout),
            quoted(&output.stderr)
        );
        transaction(&self.ledger, || {
            let row = self.check_op(op, &claim)?;
            if row.outcome.is_some()
                || row.t_end.is_some()
                || self
                    .ledger
                    .artifact_output_seal(&hash)
                    .map_err(|e| e.to_string())?
                    != Some(op)
            {
                return Err("program stage is already finished or belongs to another claim".into());
            }
            let saved = self
                .ledger
                .put_artifact(RESULT_KIND, result.as_bytes(), None)
                .map_err(|e| e.to_string())?;
            self.ledger
                .link(op, &saved.hash, EdgeRole::Out)
                .map_err(|e| e.to_string())?;
            self.ledger
                .seal_artifact_output(&saved.hash, op)
                .map_err(|e| e.to_string())?;
            self.ledger
                .seal_op_artifact_edges(op, 3)
                .map_err(|e| e.to_string())?;
            self.ledger
                .finish_op(op, outcome(output.exit_code), None, 1)
                .map_err(|e| e.to_string())
        })
    }
}

fn outcome(code: u8) -> OpOutcome {
    match code {
        exit::SUCCESS => OpOutcome::Ok,
        exit::CANCELLED => OpOutcome::Cancelled,
        _ => OpOutcome::Error,
    }
}

pub(super) struct WallBudget {
    limit: f64,
    pub(super) consumed: f64,
}

impl WallBudget {
    pub(super) fn new(limit: f64) -> Result<Self, String> {
        if !limit.is_finite() || limit <= 0.0 {
            return Err("program wall allowance must be finite and positive".into());
        }
        Ok(Self {
            limit,
            consumed: 0.0,
        })
    }

    pub(super) fn restore(&mut self, cumulative: f64) -> Result<(), String> {
        if !cumulative.is_finite() || cumulative < self.consumed {
            return Err("retained program wall consumption is invalid or retreats".into());
        }
        self.consumed = cumulative;
        Ok(())
    }

    pub(super) fn charge(&mut self, elapsed: f64) -> Result<(), String> {
        if !elapsed.is_finite() || elapsed < 0.0 || !(self.consumed + elapsed).is_finite() {
            return Err("program wall charge must be finite and nonnegative".into());
        }
        self.consumed += elapsed;
        Ok(())
    }

    pub(super) fn exhausted(&self) -> bool {
        self.consumed >= self.limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn path() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = loop {
            let root = std::env::temp_dir().join(format!(
                "fs-script-continuation-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&root) {
                Ok(()) => break root,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{e}"),
            }
        };
        root.join("program.db")
    }

    fn open(path: &Path, resume: Option<&str>) -> Result<Journal, String> {
        Journal::open(
            path,
            "{\"program\":\"original\"}",
            resume,
            7,
            "{\"build\":1}".into(),
            "{\"wall_s\":10}".into(),
            "{\"ops\":[\"study.run\"]}".into(),
        )
    }

    #[test]
    fn committed_success_and_failure_replay_exact_outputs_and_charges() {
        let path = path();
        let id = Journal::run_id("{\"program\":\"original\"}");
        let outputs = [
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: "{\"digest\":\"abc\"}\n".into(),
                stderr: "warning\n".into(),
            },
            CommandOutput {
                exit_code: exit::BUDGET,
                stdout: "partial output".into(),
                stderr: "honest stop".into(),
            },
        ];
        let journal = open(&path, None).unwrap();
        for (index, output) in outputs.iter().enumerate() {
            assert!(journal.completed(index, "study.run").unwrap().is_none());
            let op = journal.begin(index, "study.run").unwrap();
            journal
                .finish(op, index, "study.run", output, (index + 1) as f64 * 0.5)
                .unwrap();
        }
        drop(journal);
        assert!(
            open(&path, None).is_err(),
            "a fresh invocation must not repeat effects"
        );
        let journal = open(&path, Some(&id)).unwrap();
        for (index, expected) in outputs.iter().enumerate() {
            let saved = journal.completed(index, "study.run").unwrap().unwrap();
            assert_eq!(&saved.output, expected);
            assert_eq!(saved.consumed_wall_s, (index + 1) as f64 * 0.5);
            assert!(journal.begin(index, "study.run").is_err());
        }
    }

    #[test]
    fn unfinished_claim_refuses_replay_and_changed_identity_never_opens_ledger() {
        let path = path();
        assert!(open(&path, Some("program-changed")).is_err());
        assert!(!path.exists());
        let journal = open(&path, None).unwrap();
        journal.begin(0, "study.run").unwrap();
        drop(journal);
        let id = Journal::run_id("{\"program\":\"original\"}");
        let journal = open(&path, Some(&id)).unwrap();
        let Err(error) = journal.completed(0, "study.run") else {
            panic!("unfinished stage must refuse")
        };
        assert!(error.contains("unfinished durable claim"), "{error}");
        assert!(journal.begin(0, "study.run").is_err());
    }

    #[test]
    fn restored_wall_prefix_is_not_charged_twice() {
        let mut budget = WallBudget::new(1.0).unwrap();
        budget.restore(0.4).unwrap();
        budget.restore(0.4).unwrap();
        budget.charge(0.3).unwrap();
        assert!((budget.consumed - 0.7).abs() < 1e-15);
        assert!(!budget.exhausted());
        assert!(budget.restore(0.6).is_err());
        assert!(budget.charge(f64::NAN).is_err());
        budget.charge(0.4).unwrap();
        assert!(budget.exhausted());
        assert!(WallBudget::new(f64::INFINITY).is_err());
    }
}
