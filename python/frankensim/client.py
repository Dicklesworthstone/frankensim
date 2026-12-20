"""
FrankenSim Python SDK - Client Implementation.

Provides an intuitive, strongly-typed Python API over the frankensim binary.
Operates strictly out-of-process via stdin/stdout JSON lines in accordance
with ADPT-2026-07.
"""

from __future__ import annotations
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .exceptions import (
    FrankenSimError,
    UsageError,
    InputError,
    RefusalError,
    UnavailableError,
    BudgetExceededError,
    FrankenSimTimeoutError,
    CancellationError,
)
from .models import (
    AssemblyExplanation,
    AssemblyStage,
    Diagnostic,
    EngineeringReport,
    EvidenceColor,
    ExitCode,
    ImportResult,
    PackageAuditResult,
    QoiItem,
    RunOutcome,
    SolveOutcome,
    SolveStageReceipt,
    StudyOutcome,
    SystemOutcome,
    ValidationFinding,
    ValidationResult,
)
from .study_report import StudyReport


class FrankenSimClient:
    """Out-of-process client for the FrankenSim simulation and optimization engine."""

    def __init__(
        self,
        binary_path: Optional[Union[str, Path]] = None,
        default_timeout_s: float = 120.0,
    ):
        self.binary_path = self._resolve_binary(binary_path)
        self.default_timeout_s = default_timeout_s

    @staticmethod
    def _resolve_binary(explicit: Optional[Union[str, Path]]) -> str:
        if explicit:
            p = Path(explicit)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
            raise InputError(f"Specified frankensim binary not found or not executable: {explicit}")

        env_bin = os.environ.get("FRANKENSIM_BIN")
        if env_bin:
            p = Path(env_bin)
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())

        # Check CARGO_TARGET_DIR
        cargo_target = os.environ.get("CARGO_TARGET_DIR")
        if cargo_target:
            p_rel = Path(cargo_target) / "release" / "frankensim"
            if p_rel.is_file() and os.access(p_rel, os.X_OK):
                return str(p_rel.resolve())
            p_dbg = Path(cargo_target) / "debug" / "frankensim"
            if p_dbg.is_file() and os.access(p_dbg, os.X_OK):
                return str(p_dbg.resolve())

        # Check in target debug / release directories relative to repo root
        current = Path(__file__).resolve()
        for parent in current.parents:
            for cand in [
                parent / "target" / "release" / "frankensim",
                parent / "target" / "debug" / "frankensim",
            ]:
                if cand.is_file() and os.access(cand, os.X_OK):
                    return str(cand.resolve())

        # Check in system PATH
        path_bin = shutil.which("frankensim")
        if path_bin:
            return path_bin

        # Fallback default executable name for PATH lookup
        return "frankensim"

    def _execute(
        self,
        subcommand_args: List[str],
        timeout_s: Optional[float] = None,
    ) -> Tuple[int, Dict[str, Any], List[Diagnostic], str, str]:
        """Execute frankensim binary with --json and parse output."""
        cmd = [self.binary_path, "--json"] + subcommand_args
        timeout = timeout_s if timeout_s is not None else self.default_timeout_s

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            # A client-side wall-clock kill is NOT the engine's honest exit-6
            # budget stop. Prior stages may be durable, but this invocation
            # supplies no validated terminal outcome or resume pointer.
            raise FrankenSimTimeoutError(
                f"Client timeout killed execution after {timeout}s: {' '.join(cmd)}"
            ) from exc
        except (FileNotFoundError, PermissionError) as exc:
            raise InputError(
                f"Could not find or invoke executable at `{self.binary_path}`. "
                "Ensure frankensim is built or set FRANKENSIM_BIN."
            ) from exc

        stdout_raw = proc.stdout
        stderr_raw = proc.stderr

        # Parse diagnostics from stderr JSON lines
        diagnostics: List[Diagnostic] = []
        for line in stderr_raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    if data.get("schema") == "frankensim.cli.diagnostic.v1":
                        diagnostics.append(Diagnostic.from_dict(data))
                    elif data.get("schema") == "frankensim.system.diagnostic.v0":
                        diagnostics.append(Diagnostic.from_dict({**data, "command": "system"}))
            except json.JSONDecodeError:
                pass

        # Parse final result record from stdout JSON
        result_data: Dict[str, Any] = {}
        try:
            full_data = json.loads(stdout_raw.strip())
            if isinstance(full_data, dict):
                result_data = full_data
        except (json.JSONDecodeError, ValueError):
            for line in reversed(stdout_raw.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and "schema" in data:
                        result_data = data
                        break
                except json.JSONDecodeError:
                    pass

        return proc.returncode, result_data, diagnostics, stdout_raw, stderr_raw

    def _raise_for_exit_code(
        self,
        exit_code: int,
        diagnostics: List[Diagnostic],
        raw_stderr: str,
    ) -> None:
        """Map non-zero exit codes to typed Python exceptions."""
        msg = "; ".join(d.message for d in diagnostics) if diagnostics else raw_stderr.strip()
        if not msg:
            msg = f"frankensim process exited with code {exit_code}"

        if exit_code == ExitCode.USAGE:
            raise UsageError(msg, diagnostics)
        elif exit_code == ExitCode.INPUT:
            raise InputError(msg, diagnostics)
        elif exit_code == ExitCode.REFUSED:
            raise RefusalError(msg, diagnostics)
        elif exit_code == ExitCode.UNAVAILABLE:
            raise UnavailableError(msg, diagnostics)
        elif exit_code == ExitCode.BUDGET:
            raise BudgetExceededError(msg, diagnostics)
        elif exit_code == ExitCode.CANCELLED:
            raise CancellationError(msg, diagnostics)
        elif exit_code != ExitCode.SUCCESS:
            raise FrankenSimError(msg, exit_code=exit_code, diagnostics=diagnostics)

    def validate(
        self,
        project_path: Union[str, Path],
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> ValidationResult:
        """Validate a .fsim or .json simulation project."""
        p = Path(project_path)
        exit_code, data, diagnostics, _, stderr_raw = self._execute(
            ["validate", str(p)],
            timeout_s=timeout_s,
        )

        findings = [
            ValidationFinding(code=d.code, what=d.message, fix=d.fix)
            for d in diagnostics
        ]

        result = ValidationResult(
            status=data.get("status", "unknown"),
            command="validate",
            project=data.get("project", str(p)),
            project_hash=data.get("project_hash"),
            fsim_version=data.get("fsim_version"),
            finding_count=int(data.get("finding_count", len(findings))),
            findings=findings,
            authority=data.get("authority", "structural-project-admission"),
            no_claim=data.get("no_claim", ""),
            exit_code=exit_code,
            diagnostics=diagnostics,
        )

        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr_raw)

        return result

    def import_mesh(
        self,
        project_path: Union[str, Path],
        source_path: Union[str, Path, Sequence[Union[str, Path]]],
        ledger_path: Union[str, Path],
        unit: str = "m",
        max_hole_edges: Optional[int] = None,
        step_root: Optional[int] = None,
        target_h: Optional[float] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> ImportResult:
        """Import CAD / STL geometry into durable ledger.

        ``source_path`` may be a sequence: one source per project geometry
        row, in declaration order (a multi-body project).
        """
        sources = (
            [source_path]
            if isinstance(source_path, (str, Path))
            else list(source_path)
        )
        args = [
            "import",
            str(project_path),
            *[str(source) for source in sources],
            str(ledger_path),
            "--unit",
            unit,
        ]

        step_given = step_root is not None
        target_given = target_h is not None
        if step_given != target_given:
            raise UsageError(
                "import_mesh: step_root and target_h must be provided together"
            )
        if step_given and max_hole_edges is not None:
            raise UsageError(
                "import_mesh: max_hole_edges is a mesh-only option and cannot "
                "be combined with the STEP import path (step_root/target_h)"
            )

        if step_given:
            args.extend(["--step-root", str(step_root), "--target-h", str(target_h)])
        elif max_hole_edges is not None:
            args.extend(["--max-hole-edges", str(max_hole_edges)])
        else:
            args.extend(["--max-hole-edges", "0"])

        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)

        result = ImportResult(
            status=data.get("status", "unknown"),
            command="import",
            project=data.get("project", str(project_path)),
            project_hash=data.get("project_hash"),
            ledger=data.get("ledger", str(ledger_path)),
            op_id=int(data.get("op_id", 0)),
            summary_artifact=data.get("summary_artifact"),
            artifact_count=int(data.get("artifact_count", 0)),
            assignment_table=data.get("assignment_table", ""),
            authority=data.get("authority", "retained-import-and-assignment-evidence"),
            no_claim=data.get("no_claim", ""),
            exit_code=exit_code,
            diagnostics=diagnostics,
        )

        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr_raw)

        return result

    def solve(
        self,
        project_path: Union[str, Path],
        ledger_path: Union[str, Path],
        materials: Optional[List[Union[str, Path]]] = None,
        interfaces: Optional[List[Union[str, Path]]] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> SolveOutcome:
        """Solve a project, retaining its source and admitted cards in the ledger.

        Native failures carry their outcome on the typed exception as
        solve_outcome in strict mode, including an honest budget-stop prefix.
        """
        args = ["solve", str(project_path), str(ledger_path)]
        if materials:
            for mat in materials:
                args.extend(["--materials", str(mat)])
        if interfaces:
            for iface in interfaces:
                args.extend(["--interfaces", str(iface)])

        return self._execute_solve(args, str(project_path), strict, timeout_s)

    def resume_solve(
        self,
        run_id: str,
        ledger_path: Union[str, Path],
        *,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> SolveOutcome:
        """Resume a retained solve using its original source, cards and budgets.

        Prior consumption is recharged; an exhausted budget can refuse resume.
        Raising project budgets requires a fresh solve with a new run identity.
        """
        return self._execute_solve(
            ["solve", "--resume", run_id, str(ledger_path)], run_id, strict, timeout_s
        )

    def _execute_solve(
        self, args: List[str], subject: str, strict: bool, timeout_s: Optional[float]
    ) -> SolveOutcome:
        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)

        result = SolveOutcome(
            status=data.get("status", "unknown"),
            command="solve",
            subject=data.get("subject", subject),
            run_id=data.get("run", ""),
            stages_completed=data.get("stages_completed"),
            run_receipt=data.get("run_receipt"),
            exit_code=exit_code,
            diagnostics=diagnostics,
            stage=data.get("stage"),
            dependency=data.get("dependency"),
        )

        if strict and exit_code != ExitCode.SUCCESS:
            try:
                self._raise_for_exit_code(exit_code, diagnostics, stderr_raw or result.status)
            except FrankenSimError as exc:
                exc.solve_outcome = result
                raise

        return result

    def study(
        self,
        study_path: Union[str, Path],
        ledger_path: Union[str, Path],
        *,
        budget: Optional[int] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> StudyOutcome:
        """Run a declared assembly, thermal, elasticity or uncertainty study.

        budget limits native work for this invocation. A retained partial
        run carries its ledger pointer and producer receipt in the returned
        outcome, or on the typed exception as study_outcome in strict mode.
        """
        return self._execute_study(
            ["study", str(study_path), str(ledger_path)], budget, strict, timeout_s
        )

    def resume_study(
        self,
        run_id: str,
        ledger_path: Union[str, Path],
        *,
        budget: Optional[int] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> StudyOutcome:
        """Continue from a retained study pointer using its original ledger."""
        return self._execute_study(
            ["study", "--resume", run_id, str(ledger_path)], budget, strict, timeout_s
        )

    def _execute_study(
        self, args: List[str], budget: Optional[int], strict: bool, timeout_s: Optional[float]
    ) -> StudyOutcome:
        if budget is not None:
            args.extend(["--budget", str(budget)])
        exit_code, data, diagnostics, _, stderr = self._execute(args, timeout_s=timeout_s)
        raw_run = data.get("run_id")
        if not isinstance(raw_run, str) or not raw_run:
            raw_run = data.get("run")
        run_id = raw_run if isinstance(raw_run, str) and raw_run else None
        raw_driver = data.get("driver")
        driver = raw_driver if isinstance(raw_driver, str) and raw_driver else None
        raw_study_status = data.get("study_status")
        study_status = (
            raw_study_status
            if isinstance(raw_study_status, str) and raw_study_status
            else None
        )
        raw_status = data.get("status", "unknown")
        status = (
            study_status
            if raw_status == "ok" and study_status is not None
            else raw_status
        )
        result = StudyOutcome(
            status=status,
            run_id=run_id,
            receipt=data.get("receipt"),
            exit_code=exit_code,
            diagnostics=diagnostics,
            driver=driver,
            study_status=study_status,
        )
        if strict and exit_code != ExitCode.SUCCESS:
            try:
                self._raise_for_exit_code(exit_code, diagnostics, stderr or result.status)
            except FrankenSimError as exc:
                exc.study_outcome = result
                raise
        return result

    def report_study(
        self,
        run_id: str,
        ledger_path: Union[str, Path],
        *,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> StudyReport:
        """Export a retained study's native result and selected design artifacts.

        Successful export does not imply a completed study: inspect
        study_status, raw["termination"] or raw["stop"] and the native no_claim.
        Budget-stopped incumbents and unfinished operating-case candidates
        retain their producer meaning. This does not run an optimizer.
        """
        exit_code, data, diagnostics, _, stderr = self._execute(
            ["report", run_id, str(ledger_path)], timeout_s=timeout_s
        )
        if exit_code != ExitCode.SUCCESS:
            if strict:
                self._raise_for_exit_code(exit_code, diagnostics, stderr)
            return StudyReport(
                run_id=run_id, export=data, exit_code=exit_code, diagnostics=diagnostics,
            )
        if data.get("run") != run_id:
            raise InputError("Study report export does not match requested run", diagnostics)
        json_path = data.get("report_json")
        if not isinstance(json_path, str) or not json_path:
            raise InputError("Study report export did not name its JSON summary", diagnostics)
        result = StudyReport.from_json_file(json_path)
        if data.get("study_status") != result.study_status:
            raise InputError("Study report status does not match its export receipt", diagnostics)
        return replace(
            result, run_id=run_id, html_path=data.get("report_html"),
            selected_project_path=data.get("selected_project"),
            design_path=data.get("design"), iterations_path=data.get("iterations"),
            field_vtu_path=data.get("field_vtu"), export=data,
            exit_code=exit_code, diagnostics=diagnostics,
        )

    def report(
        self,
        run_id: str,
        ledger_path: Optional[Union[str, Path]] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> EngineeringReport:
        """Export a retained report and read its QoIs, decisions and uncertainty budgets.

        Successful exports must have a readable JSON twin for the requested
        run. strict=False preserves native failures as empty report outcomes;
        it does not turn an unreadable successful export into an empty result.
        """
        args = ["report", run_id]
        if ledger_path is not None:
            args.append(str(ledger_path))

        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)

        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr_raw)

        html_file = data.get("report_html", "")
        json_file = data.get("report_json", "")
        if exit_code == ExitCode.SUCCESS:
            if not json_file:
                raise InputError("Successful report export did not name its JSON twin")
            retained = EngineeringReport.from_json_file(json_file)
            if retained.raw.get("schema") == "frankensim.report.engineering.v1":
                if retained.run_id != run_id:
                    raise InputError(
                        f"Report run {retained.run_id!r} does not match requested run {run_id!r}"
                    )
            else:
                system = retained.raw.get("schema") == "frankensim.cli.system-report.v1"
                if data.get("run") != run_id or not run_id.startswith("system-" if system else "study-"):
                    raise InputError("Report export does not match the requested run kind or identity")
                if not system and data.get("study_status") != retained.raw.get("status"):
                    raise InputError("Study report status does not match its export receipt")
            return replace(
                retained,
                run_id=run_id,
                content_hash=data.get("content_hash", ""),
                html_path=html_file,
                field_vtu_path=data.get("field_vtu", ""),
                verdict=data.get("verdict", ""),
                exit_code=exit_code,
                diagnostics=diagnostics,
            )

        return EngineeringReport(
            run_id=run_id,
            project_name="",
            content_hash=data.get("content_hash", ""),
            html_path=html_file,
            json_path=json_file,
            field_vtu_path=data.get("field_vtu", ""),
            verdict=data.get("verdict", ""),
            exit_code=exit_code,
            diagnostics=diagnostics,
        )

    def package(
        self,
        run_id: str,
        ledger_path: Optional[Union[str, Path]] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> PackageAuditResult:
        """Generate and independently verify an evidence package archive."""
        args = ["package", run_id]
        if ledger_path is not None:
            args.append(str(ledger_path))

        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)

        result = PackageAuditResult(
            status=data.get("status", "unknown"),
            command="package",
            package_path=data.get("package", ""),
            merkle_root=data.get("merkle_root", ""),
            claim_count=int(data.get("claim_count", 0)),
            checker=data.get("checker", "unspecified"),
            exit_code=exit_code,
            diagnostics=diagnostics,
            authority=data.get("authority", ""),
        )

        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr_raw)

        return result

    def run(
        self,
        project_path: Union[str, Path],
        ledger_path: Union[str, Path],
        materials: Optional[List[Union[str, Path]]] = None,
        interfaces: Optional[List[Union[str, Path]]] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
        *,
        analysis: Optional[str] = None,
    ) -> RunOutcome:
        """Run a project or assembly. Assemblies accept transient, stationary, modal or harmonic analysis."""
        args = ["run", str(project_path), str(ledger_path)]
        if materials:
            for mat in materials:
                args.extend(["--materials", str(mat)])
        if interfaces:
            for iface in interfaces:
                args.extend(["--interfaces", str(iface)])

        if analysis is not None:
            args.extend(["--analysis", analysis])
        return self._execute_run(args, str(project_path), strict, timeout_s)

    def run_system(
        self,
        scene_path: Union[str, Path],
        *,
        until_s: Optional[float] = None,
        whole_steps: bool = False,
        checkpoint: Optional[Union[str, Path]] = None,
        resume: Optional[Union[str, Path]] = None,
        resume_root: Optional[str] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> SystemOutcome:
        """Step a composition-kernel JSON scene and read its native state and balance ledgers.

        Set until_s to an absolute simulation time. With whole_steps, the runner
        stops at the first accepted step ending at or after that time. To resume,
        supply the saved checkpoint file and its independently retained resume_root.
        """
        args = ["system", str(scene_path)]
        if until_s is not None:
            args.extend(["--until", str(until_s)])
        if whole_steps:
            args.append("--whole-steps")
        if checkpoint is not None:
            args.extend(["--checkpoint", str(checkpoint)])
        if resume is not None:
            args.extend(["--resume", str(resume)])
        if resume_root is not None:
            args.extend(["--resume-root", resume_root])
        exit_code, data, diagnostics, _, stderr = self._execute(args, timeout_s=timeout_s)
        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr)
        if exit_code == ExitCode.SUCCESS and data.get("schema") != "frankensim.system.result.v0":
            raise InputError("The system command returned no recognized scene result.")
        return SystemOutcome(report=data if exit_code == ExitCode.SUCCESS else None,
                             exit_code=exit_code, diagnostics=diagnostics)

    def resume_assembly(
        self,
        run_id: str,
        ledger_path: Union[str, Path],
        *,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> RunOutcome:
        """Resume a retained assembly run with its original source, packs and analysis."""
        return self._execute_run(
            ["run", "--resume", run_id, str(ledger_path)], run_id, strict, timeout_s
        )

    def _execute_run(
        self, args: List[str], subject: str, strict: bool, timeout_s: Optional[float]
    ) -> RunOutcome:
        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)
        result = RunOutcome(
            status=data.get("status", "unknown"),
            command=data.get("command", "run"),
            subject=data.get("subject", subject),
            run_id=data.get("run", ""),
            # Empty means the engine minted no artifact (e.g. an unavailable
            # stage under strict=False): never fabricate success-shaped paths.
            report_file=data.get("report_json", ""),
            package_file=data.get("package", ""),
            verdict=data.get("verdict", ""),
            stage=data.get("stage"),
            kind=data.get("kind"),
            analysis=data.get("analysis"),
            stages_completed=data.get("stages_completed"),
            plan_hash=data.get("plan_hash"),
            report_content_hash=data.get("report_content_hash"),
            package_root=data.get("package_root"),
            checker=data.get("checker"),
            exit_code=exit_code,
            diagnostics=diagnostics,
        )

        if strict and exit_code != ExitCode.SUCCESS:
            try:
                self._raise_for_exit_code(exit_code, diagnostics, stderr_raw or result.status)
            except FrankenSimError as exc:
                exc.run_outcome = result
                raise

        return result

    def explain_assembly(
        self,
        run_id: str,
        ledger_path: Union[str, Path],
        *,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> AssemblyExplanation:
        """Read the retained probe series, conservation ledger, QoI budget and stage receipts."""
        exit_code, data, diagnostics, _, stderr = self._execute(
            ["explain", run_id, str(ledger_path)], timeout_s=timeout_s
        )
        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr)
        if exit_code == ExitCode.SUCCESS and data.get("run") != run_id:
            raise InputError("Assembly explanation does not match requested run", diagnostics)
        return AssemblyExplanation(
            status=data.get("status", "unknown"),
            run_id=data.get("run"),
            stages_completed=data.get("stages_completed"),
            plan_hash=data.get("plan_hash"),
            lowering_receipt=data.get("lowering_receipt"),
            execution_plan=data.get("execution_plan"),
            causalization_audit=data.get("causalization_audit"),
            window_ledger=data.get("window_ledger"),
            probe_series=data.get("probe_series"),
            qoi_budget=data.get("qoi_budget"),
            stages=[
                AssemblyStage(stage=row["stage"], op_id=row["op_id"], receipt=row["receipt"])
                for row in data.get("stages", [])
            ],
            exit_code=exit_code,
            diagnostics=diagnostics,
        )

    def compare(
        self,
        left_run: str,
        right_run: str,
        ledger_path: Optional[Union[str, Path]] = None,
        strict: bool = True,
        timeout_s: Optional[float] = None,
    ) -> CompareResult:
        """Compare retained project runs or composition-kernel system-* runs.

        Project results expose QoIs, requirement decisions, budgets, materials
        and stage changes. System results expose states and conservation totals.
        Missing values and undefined deltas remain None, including relative
        changes from zero and affine temperatures. No physics is replayed here.
        """
        from .models import CompareResult, QoiDiffItem, SystemDiffItem

        args = ["compare", left_run, right_run]
        if ledger_path is not None:
            args.append(str(ledger_path))

        exit_code, data, diagnostics, _, stderr_raw = self._execute(args, timeout_s=timeout_s)

        if strict and exit_code != ExitCode.SUCCESS:
            self._raise_for_exit_code(exit_code, diagnostics, stderr_raw)

        qoi_diffs = []
        for q in data.get("qoi_diffs", []):
            qoi_diffs.append(
                QoiDiffItem(
                    name=q.get("name", ""),
                    unit_left=q.get("unit_left"),
                    unit_right=q.get("unit_right"),
                    nominal_left=q.get("nominal_left"),
                    nominal_right=q.get("nominal_right"),
                    delta=q.get("delta"),
                    rel_delta=q.get("rel_delta"),
                    color_left=q.get("color_left"),
                    color_right=q.get("color_right"),
                    color_evolution=q.get("color_evolution", "same"),
                    classification=q.get("classification", "same"),
                    delta_unit=q.get("delta_unit"),
                    comparison_reason=q.get("comparison_reason"),
                    identity_same=q.get("identity_same"),
                )
            )

        def system_rows(key: str) -> List[SystemDiffItem]:
            return [SystemDiffItem(
                name=row["name"], left=row.get("left"), right=row.get("right"),
                delta=row.get("delta"), rel_delta=row.get("rel_delta"),
                classification=row["classification"],
            ) for row in data.get(key, [])]

        return CompareResult(
            status=data.get("status", "unknown"),
            command="compare",
            left_run=data.get("left_run", left_run),
            right_run=data.get("right_run", right_run),
            summary=data.get("summary", ""),
            qoi_count=data.get("qoi_count"),
            qoi_diffs=qoi_diffs,
            changed=data.get("changed"),
            project_hash_left=data.get("project_hash_left"),
            project_hash_right=data.get("project_hash_right"),
            same_project=data.get("same_project"),
            authority=data.get("authority", "none"),
            no_claim=data.get("no_claim", ""),
            exit_code=exit_code,
            diagnostics=diagnostics,
            verification=data.get("verification"),
            requirements=data.get("requirements", []),
            budget_terms=data.get("budget_terms", []),
            materials=data.get("materials", {}),
            stages=data.get("stages", []),
            evidence_regime=data.get("evidence_regime", {}),
            solver_path=data.get("solver_path", {}),
            warnings_and_no_claims=data.get("warnings_and_no_claims", {}),
            next_actions=data.get("next_actions", []),
            driver=data.get("driver"),
            scene_hash_left=data.get("scene_hash_left"),
            scene_hash_right=data.get("scene_hash_right"),
            same_scene=data.get("same_scene"),
            steps_left=data.get("steps_left"),
            steps_right=data.get("steps_right"),
            states=system_rows("states"),
            totals=system_rows("totals"),
            receipt=data,
            raw=data,
        )
