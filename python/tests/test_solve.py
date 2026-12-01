"""G0 contract tests for native solve results and explicit ledger recovery.

Fixtures follow fs-cli's solve JSON formatter. These test the Python subprocess
boundary; they do not execute a native solver or independently prove durability.
"""

import json
from pathlib import Path
import subprocess
from unittest import TestCase
from unittest.mock import patch

from frankensim import (
    BudgetExceededError,
    FrankenSimClient,
    FrankenSimTimeoutError,
    InputError,
    RefusalError,
    UnavailableError,
)


RUN_ID = "a" * 64


def native_result(exit_code, status, *, code=None, **fields):
    record = {
        "schema": "frankensim.cli.result.v1", "command": "solve",
        "status": status, **fields,
    }
    stderr = ""
    if code:
        stderr = json.dumps({
            "schema": "frankensim.cli.diagnostic.v1", "command": "solve",
            "code": code, "message": "native solve stopped", "fix": "inspect retained evidence",
        }) + "\n"
    return subprocess.CompletedProcess([], exit_code, json.dumps(record) + "\n", stderr)


class TestSolveClient(TestCase):
    def setUp(self):
        self.client = FrankenSimClient()
        self.ledger = Path("retained solves.db")

    def test_fresh_solve_forwards_cards_and_reads_completed_result(self):
        completed = native_result(
            0, "completed", subject="cooled plate.fsim", run=RUN_ID,
            stages_completed=7, run_receipt="b" * 64,
        )
        with patch("frankensim.client.subprocess.run", return_value=completed) as run:
            result = self.client.solve(
                Path("cooled plate.fsim"), self.ledger,
                materials=[Path("first material.pack"), "second.pack"],
                interfaces=[Path("contact card.pack")], timeout_s=2.0,
            )
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "solve", "cooled plate.fsim", str(self.ledger),
            "--materials", "first material.pack", "--materials", "second.pack",
            "--interfaces", "contact card.pack",
        ])
        self.assertEqual(run.call_args.kwargs["timeout"], 2.0)
        self.assertTrue(result.is_completed)
        self.assertEqual((result.run_id, result.stages_completed, result.run_receipt),
                         (RUN_ID, 7, "b" * 64))
        self.assertIsNone(result.stage)
        self.assertIsNone(result.dependency)

    def test_budget_outcome_survives_strict_error_and_resume_preserves_native_refusal(self):
        partial = native_result(
            6, "budget-exceeded", subject="plate.fsim", run=RUN_ID,
            stages_completed=3, code="cli-solve-budget-exceeded",
        )
        refused = native_result(
            4, "refused", subject=RUN_ID, run=RUN_ID, code="cli-solve-resume-budget",
        )
        with patch("frankensim.client.subprocess.run", side_effect=[partial, refused]) as run:
            with self.assertRaises(BudgetExceededError) as stopped:
                self.client.solve("plate.fsim", self.ledger)
            saved = stopped.exception.solve_outcome
            self.assertEqual((saved.status, saved.run_id, saved.stages_completed),
                             ("budget-exceeded", RUN_ID, 3))
            self.assertFalse(saved.is_completed)
            self.assertIsNone(saved.run_receipt)
            self.assertEqual(saved.stages, [])
            self.assertEqual(saved.diagnostics[0].code, "cli-solve-budget-exceeded")
            with self.assertRaises(RefusalError) as retry:
                self.client.resume_solve(saved.run_id, self.ledger, timeout_s=3.0)
        self.assertEqual(run.call_count, 2, "recovery must remain an explicit caller action")
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "solve", "--resume", RUN_ID, str(self.ledger),
        ])
        self.assertEqual(run.call_args.kwargs["timeout"], 3.0)
        self.assertEqual(retry.exception.diagnostics[0].code, "cli-solve-resume-budget")
        self.assertEqual(retry.exception.solve_outcome.run_id, RUN_ID)
        self.assertIsNone(retry.exception.solve_outcome.stages_completed)
        self.assertIsNone(retry.exception.solve_outcome.run_receipt)

    def test_non_strict_budget_stop_returns_the_same_durable_fields(self):
        partial = native_result(
            6, "budget-exceeded", run=RUN_ID, stages_completed=2,
            code="cli-solve-budget-exceeded",
        )
        with patch("frankensim.client.subprocess.run", return_value=partial):
            result = self.client.solve("plate.fsim", self.ledger, strict=False)
        self.assertEqual((result.exit_code, result.run_id, result.stages_completed), (6, RUN_ID, 2))
        self.assertEqual(result.subject, "plate.fsim")
        self.assertFalse(result.is_completed)
        self.assertIsNone(result.run_receipt)

    def test_resume_uses_retained_source_and_cards_without_reopening_original_files(self):
        completed = native_result(
            0, "completed", subject=RUN_ID, run=RUN_ID,
            stages_completed=7, run_receipt="b" * 64,
        )
        with patch("frankensim.client.subprocess.run", return_value=completed) as run:
            with patch("builtins.open", side_effect=AssertionError("reopened original source/card")):
                result = self.client.resume_solve(RUN_ID, self.ledger)
        self.assertEqual(run.call_args.args[0], [
            self.client.binary_path, "--json", "solve", "--resume", RUN_ID, str(self.ledger),
        ])
        self.assertTrue(result.is_completed)
        self.assertEqual((result.subject, result.run_id), (RUN_ID, RUN_ID))
        self.assertEqual(result.run_receipt, "b" * 64)

    def test_typed_refusals_preserve_only_emitted_stage_and_identity_metadata(self):
        cases = [
            (3, InputError, "cli-solve-ledger-open", {}),
            (4, RefusalError, "cli-solve-unknown-run", {}),
            (5, UnavailableError, "cli-solve-stage-gap", {
                "run": RUN_ID, "stage": "conduction", "dependency": "native-producer-bead",
            }),
        ]
        for exit_code, error_type, code, fields in cases:
            with self.subTest(code=code):
                record = native_result(
                    exit_code, "unavailable" if exit_code == 5 else "refused", code=code, **fields,
                )
                with patch("frankensim.client.subprocess.run", return_value=record):
                    with self.assertRaises(error_type) as stopped:
                        self.client.resume_solve(RUN_ID, self.ledger)
                    result = self.client.resume_solve(RUN_ID, self.ledger, strict=False)
                self.assertEqual(result, stopped.exception.solve_outcome)
                self.assertEqual(result.run_id, fields.get("run", ""))
                self.assertEqual(result.stage, fields.get("stage"))
                self.assertEqual(result.dependency, fields.get("dependency"))
                self.assertEqual(result.diagnostics[0].code, code)
                self.assertIsNone(result.stages_completed)
                self.assertIsNone(result.run_receipt)
                self.assertEqual(result.stages, [])

    def test_timeout_has_no_inferred_outcome_or_automatic_retry(self):
        for resume in (False, True):
            for strict in (False, True):
                with self.subTest(resume=resume, strict=strict):
                    expired = subprocess.TimeoutExpired(
                        ["frankensim"], 0.01, output=json.dumps({"run": RUN_ID}),
                    )
                    with patch("frankensim.client.subprocess.run", side_effect=expired) as run:
                        with self.assertRaises(FrankenSimTimeoutError) as stopped:
                            if resume:
                                self.client.resume_solve(RUN_ID, self.ledger, strict=strict, timeout_s=0.01)
                            else:
                                self.client.solve("plate.fsim", self.ledger, strict=strict, timeout_s=0.01)
                    self.assertEqual(run.call_count, 1)
                    self.assertIsNone(stopped.exception.solve_outcome)
                    self.assertNotIsInstance(stopped.exception, BudgetExceededError)
                    self.assertIs(stopped.exception.__cause__, expired)
