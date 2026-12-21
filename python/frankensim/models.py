"""
FrankenSim Python SDK - Strongly Typed Models and Data Structures.

Under ADPT-2026-07 (decision record fs-govern::adapter_policy), Python surfaces
are zero-FFI out-of-process client wrappers over the frankensim CLI.
Decoding the engine's evidence labels does not independently validate the
scientific claims behind them.
"""

from __future__ import annotations
import csv
from dataclasses import dataclass, field
from enum import Enum
import json
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


class ExitCode(int, Enum):
    """Stable exit classes from the FrankenSim CLI contract."""
    SUCCESS = 0
    USAGE = 2
    INPUT = 3
    REFUSED = 4
    UNAVAILABLE = 5
    BUDGET = 6
    CANCELLED = 130


class EvidenceColorKind(str, Enum):
    """Epistemic evidence classifications."""
    VERIFIED = "verified"
    VALIDATED = "validated"
    ESTIMATED = "estimated"
    WAIVED = "waived"


@dataclass(frozen=True)
class EvidenceColor:
    """Rigorous evidence classification with quantitative bounds."""
    kind: EvidenceColorKind
    bounds: Optional[Tuple[float, float]] = None
    regime: Optional[str] = None
    estimator: Optional[str] = None
    dispersion: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EvidenceColor:
        """Decode one explicit colour, rejecting malformed or lossy numeric data."""
        if not isinstance(data, dict):
            raise ValueError("Evidence colour must be an object")
        kinds = tuple(kind.value for kind in EvidenceColorKind)
        tags = [kind for kind in kinds if kind in data]
        if "kind" in data:
            kind = data["kind"]
            if tags or kind not in kinds:
                raise ValueError("Evidence colour has conflicting or unknown tags")
            payload = data
        else:
            if len(tags) != 1 or not isinstance(data[tags[0]], dict):
                raise ValueError("Evidence colour needs exactly one object-valued tag")
            kind = tags[0]
            payload = data[kind]

        def number(name: str) -> float:
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Evidence {name} must be a finite number")
            try:
                converted = float(value)
            except OverflowError as exc:
                raise ValueError(f"Evidence {name} is not representable") from exc
            if not isfinite(converted):
                raise ValueError(f"Evidence {name} must be finite")
            # Rounding can collapse distinct bounds and hide an inverted interval.
            if isinstance(value, int) and converted != value:
                raise ValueError(f"Evidence {name} loses integer precision")
            return converted

        def text(name: str) -> str:
            value = payload.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Evidence {name} must be recorded")
            return value

        if kind == "verified":
            lo, hi = number("lo"), number("hi")
            if lo > hi:
                raise ValueError("Verified bounds must be ordered")
            return cls(kind=EvidenceColorKind.VERIFIED, bounds=(lo, hi))
        elif kind == "validated":
            return cls(kind=EvidenceColorKind.VALIDATED, regime=text("regime"))
        elif kind == "waived":
            return cls(kind=EvidenceColorKind.WAIVED)
        else:
            dispersion = number("dispersion")
            if dispersion < 0.0:
                raise ValueError("Estimated dispersion must be nonnegative")
            return cls(kind=EvidenceColorKind.ESTIMATED, estimator=text("estimator"), dispersion=dispersion)


@dataclass(frozen=True)
class Diagnostic:
    """Structured diagnostic record emitted by FrankenSim."""
    schema: str
    command: str
    severity: str
    code: str
    message: str
    fix: str
    subject: Optional[str] = None
    hint: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Diagnostic:
        return cls(
            schema=data.get("schema", "frankensim.cli.diagnostic.v1"),
            command=data.get("command", ""),
            severity=data.get("severity", "error"),
            code=data.get("code", ""),
            message=data.get("message", ""),
            fix=data.get("fix", ""),
            subject=data.get("subject"),
            hint=data.get("hint"),
        )


@dataclass(frozen=True)
class ValidationFinding:
    """Finding from project structural validation."""
    code: str
    what: str
    fix: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of project schema and semantic admission."""
    status: str
    command: str
    project: str
    project_hash: Optional[str]
    fsim_version: Optional[str]
    finding_count: int
    findings: List[ValidationFinding] = field(default_factory=list)
    authority: str = "structural-project-admission"
    no_claim: str = ""
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.exit_code == ExitCode.SUCCESS and self.status == "ok" and self.finding_count == 0


@dataclass(frozen=True)
class ImportResult:
    """Outcome of geometric mesh/STEP import."""
    status: str
    command: str
    project: str
    project_hash: Optional[str]
    ledger: str
    op_id: int
    summary_artifact: Optional[str]
    artifact_count: int
    assignment_table: str
    authority: str
    no_claim: str
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)


@dataclass(frozen=True)
class SolveStageReceipt:
    """Durable receipt for a completed solve stage."""
    stage: str
    wall_s: float
    receipt: str


@dataclass(frozen=True)
class SolveOutcome:
    """Result of solving a simulation project."""
    status: str
    command: str
    subject: str
    run_id: str
    stages_completed: Optional[int]
    run_receipt: Optional[str] = None
    stages: List[SolveStageReceipt] = field(default_factory=list)
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)
    stage: Optional[str] = None
    dependency: Optional[str] = None

    @property
    def is_completed(self) -> bool:
        return self.status == "completed" and self.exit_code == 0


@dataclass(frozen=True)
class StudyOutcome:
    """A native study result and, when retained, its durable ledger pointer."""
    status: str
    run_id: Optional[str]
    # Each producer has its own work, stop-reason and evidence fields.
    receipt: Optional[Dict[str, Any]]
    exit_code: int
    diagnostics: List[Diagnostic] = field(default_factory=list)
    driver: Optional[str] = None
    study_status: Optional[str] = None


@dataclass(frozen=True)
class QoiItem:
    """Quantity of Interest report record; unavailable magnitudes remain None."""
    name: str
    description: str
    nominal_value: Optional[float]
    unit: str
    color: EvidenceColor
    discretization_error: Optional[float]
    parameter_uncertainty: Optional[float]
    surrogate_error: Optional[float]
    total_uncertainty_budget: Optional[float]
    source_root: str

    @classmethod
    def from_report_dict(cls, data: Dict[str, Any]) -> QoiItem:
        """Read the engineering twin's values and evidence label without inventing bounds.

        This producer publishes only the color's name. Detailed verified
        intervals, validation regimes and estimator dispersions remain absent.
        """
        def text(key: str) -> str:
            value = data[key]
            if not isinstance(value, str):
                raise ValueError(f"QoI {key} must be a string")
            return value

        def magnitude(key: str) -> Optional[float]:
            value = data[key]
            if value is not None and (
                type(value) not in (int, float)
                or (isinstance(value, float) and not isfinite(value))
            ):
                raise ValueError(f"QoI {key} must be a finite number or null")
            return value

        return cls(
            name=text("name"),
            description=data.get("description", ""),
            nominal_value=magnitude("value"),
            unit=text("unit"),
            color=EvidenceColor(kind=EvidenceColorKind(text("color").lower())),
            discretization_error=magnitude("discretization_error"),
            parameter_uncertainty=magnitude("parameter_uncertainty"),
            surrogate_error=magnitude("surrogate_error"),
            total_uncertainty_budget=magnitude("total_budget"),
            source_root=text("source_root"),
        )


@dataclass(frozen=True)
class EngineeringReport:
    """An exported report, with typed QoIs when the producer supplies them.

    Existing system/study callers can inspect their native twin through twin
    or raw. StudyReport exposes the additional study-specific fields.
    """
    run_id: str
    project_name: str
    content_hash: str
    html_path: str
    json_path: str
    # The solved mesh + nodal temperature as ParaView-readable VTU.
    field_vtu_path: str = ""
    verdict: str = ""
    qois: List[QoiItem] = field(default_factory=list)
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)
    # Existing SDK access to the complete exported JSON, retained alongside raw.
    twin: Optional[Dict[str, Any]] = None
    requirements: List[Dict[str, Any]] = field(default_factory=list)
    budget_terms: List[Dict[str, Any]] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    no_claims: List[Dict[str, Any]] = field(default_factory=list)
    # Preserve all producer sections, including convergence, uncertainty,
    # materials, stage receipts and future additions, without reinterpreting them.
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> EngineeringReport:
        """Read an exported engineering report without invoking the engine.

        Units, requirement decisions, unknown budgets and no-claims come from
        the retained JSON. Reading does not rerun physics or verify a package;
        it cannot recover the HTML content hash, so content_hash and html_path
        remain empty. client.report() supplies its native export metadata.
        System and study twins retain their complete payload; their run receipt
        pointer is supplied only by the native export envelope.

        Raises InputError for unreadable, malformed or unsupported reports.
        """
        from .exceptions import InputError

        def reject_constant(value: str) -> None:
            raise ValueError(f"non-JSON numeric constant {value}")

        def finite_float(value: str) -> float:
            parsed = float(value)
            if not isfinite(parsed):
                raise ValueError(f"report magnitude overflows a finite float: {value}")
            return parsed

        try:
            with Path(path).open(encoding="utf-8") as source:
                data = json.load(source, parse_constant=reject_constant, parse_float=finite_float)
            if not isinstance(data, dict):
                raise ValueError("report must be a JSON object")
            if data.get("schema") != "frankensim.report.engineering.v1":
                if data.get("schema") == "frankensim.cli.system-report.v1":
                    if data.get("driver") != "fs-system":
                        raise ValueError("system report has an unknown driver")
                elif "study_id" in data:
                    from .study_report import StudyReport

                    data = StudyReport.from_json_file(path).raw
                else:
                    raise ValueError("unsupported native report")
                return cls(
                    run_id="", project_name="", content_hash="", html_path="",
                    json_path=str(path), twin=data, raw=data,
                )
            for key in ("run_id", "project_name"):
                if not isinstance(data.get(key), str):
                    raise ValueError(f"report {key} must be a string")
            for key in ("qois", "requirements", "budget_terms", "no_claims"):
                rows = data.get(key)
                if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                    raise ValueError(f"report {key} must be a list of records")
            if not isinstance(data.get("provenance"), dict):
                raise ValueError("report provenance must be a record")
            return cls(
                run_id=data["run_id"],
                project_name=data["project_name"],
                content_hash="",
                html_path="",
                json_path=str(path),
                qois=[QoiItem.from_report_dict(row) for row in data["qois"]],
                requirements=data["requirements"],
                budget_terms=data["budget_terms"],
                provenance=data["provenance"],
                no_claims=data["no_claims"],
                twin=data,
                raw=data,
            )
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
            raise InputError(f"Cannot read engineering report {path}: {exc}") from exc


@dataclass(frozen=True)
class PackageAuditResult:
    """Outcome of offline evidence package generation and audit."""
    status: str
    command: str
    #: Path of the exported evidence package (`<run>.fspkg` next to the ledger).
    package_path: str
    #: Merkle root the solver-free checker recomputed over the exact bytes.
    merkle_root: str
    #: Number of claims the package carries.
    claim_count: int
    #: The checker's verdict on the retained bytes (`pass`; a refusal is a
    #: diagnostic, never a value here).
    checker: str
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)
    #: Structural integrity is not authenticity: the CLI says so itself.
    authority: str = ""

    @property
    def is_verified(self) -> bool:
        return self.exit_code == ExitCode.SUCCESS and self.status == "ok" and self.checker == "pass"


@dataclass(frozen=True)
class RunOutcome:
    """Unified result of one-command `run` workflow."""
    status: str
    command: str
    subject: str
    run_id: str
    report_file: str
    package_file: str
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)
    verdict: str = ""
    stage: Optional[str] = None
    kind: Optional[str] = None
    analysis: Optional[str] = None
    stages_completed: Optional[int] = None
    plan_hash: Optional[str] = None
    report_content_hash: Optional[str] = None
    package_root: Optional[str] = None
    checker: Optional[str] = None


@dataclass(frozen=True)
class SystemOutcome:
    """State, samples and conservation accounts from a composition-kernel scene."""
    report: Optional[Dict[str, Any]]
    exit_code: int
    diagnostics: List[Diagnostic] = field(default_factory=list)

    @property
    def resume_root(self) -> Optional[str]:
        """Root emitted after a checkpoint has been saved successfully."""
        if self.report is None or "checkpoint" not in self.report:
            return None
        return self.report["checkpoint"]["resume_root"]


@dataclass(frozen=True)
class AssemblyStage:
    """One retained assembly stage and its content-addressed receipt."""
    stage: str
    op_id: int
    receipt: str


@dataclass(frozen=True)
class AssemblyExplanation:
    """Retained assembly outputs. A stage that produced no artifact leaves it absent."""
    status: str
    run_id: Optional[str]
    stages_completed: Optional[int]
    plan_hash: Optional[str]
    lowering_receipt: Optional[Dict[str, Any]]
    execution_plan: Optional[Dict[str, Any]]
    causalization_audit: Optional[Dict[str, Any]]
    window_ledger: Optional[Dict[str, Any]]
    probe_series: Optional[Dict[str, Any]]
    qoi_budget: Optional[Dict[str, Any]]
    stages: List[AssemblyStage]
    exit_code: int
    diagnostics: List[Diagnostic]


    def write_probe_csv(self, path: Union[str, Path]) -> int:
        """Write one CSV row per retained probe value and return the sample count.

        sample_index is zero-based within each probe. In the native v1 artifact
        transient field and microphone samples have no retained timestamps, and
        harmonic magnitudes have no retained drive frequencies. Their physical
        coordinate columns stay empty. Timing probe values are crossing times
        in seconds. Modal spectra share mode order with modal.frequency_hz.
        Stationary outputs have neither a time nor a frequency coordinate.

        An absent probe artifact raises ValueError without opening the path.
        An empty retained series contributes zero rows.
        """
        series = self.probe_series
        if series is None:
            raise ValueError("This assembly run has no retained probe series")
        if series.get("schema") != "frankensim.cli.assembly-probe-series.v1":
            raise ValueError("Expected a native v1 assembly probe series")
        analysis = series.get("analysis")
        probes = series.get("probes")
        if analysis not in ("transient", "harmonic", "modal", "stationary") or not isinstance(probes, list):
            raise ValueError("Invalid analysis or probes in retained assembly probe series")

        frequencies = None
        for probe in probes:
            if not isinstance(probe, dict) or not all(
                isinstance(probe.get(field), str) for field in ("name", "kind", "unit")
            ):
                raise ValueError("Invalid retained probe identity or unit")
            values = probe.get("values")
            if (not isinstance(values, list) or probe.get("count") != len(values)
                    or any(type(value) not in (int, float) or not isfinite(value) for value in values)):
                raise ValueError(f"Invalid retained samples for probe {probe['name']!r}")
            if (analysis == "modal" and probe["name"] == "modal.frequency_hz"
                    and probe["kind"] == "modal-spectrum" and probe["unit"] == "Hz"):
                if frequencies is not None:
                    raise ValueError("Ambiguous modal frequency coordinates")
                frequencies = values

        if frequencies is not None and any(
            len(probe["values"]) != len(frequencies) for probe in probes
            if probe["kind"] == "modal-spectrum"
        ):
            raise ValueError("Retained modal spectra have different mode counts")

        rows = 0
        with Path(path).open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("analysis", "probe", "kind", "sample_index", "time_s",
                             "frequency_hz", "value", "unit"))
            for probe in probes:
                crossing = analysis == "transient" and probe["kind"] == "timing" and probe["unit"] == "s"
                modal = frequencies is not None and probe["kind"] == "modal-spectrum"
                for index, value in enumerate(probe["values"]):
                    writer.writerow((analysis, probe["name"], probe["kind"], index,
                                     value if crossing else None, frequencies[index] if modal else None,
                                     value, probe["unit"]))
                    rows += 1
        return rows


@dataclass(frozen=True)
class QoiDiffItem:
    """Retained QoI comparison; missing values and unavailable deltas stay None.

    Original nominal values keep their original units. A converted delta has
    its own delta_unit; the client never converts or recomputes it.
    """
    name: str
    unit_left: Optional[str]
    unit_right: Optional[str]
    nominal_left: Optional[float]
    nominal_right: Optional[float]
    delta: Optional[float]
    rel_delta: Optional[float]
    color_left: Optional[str]
    color_right: Optional[str]
    color_evolution: str
    classification: str
    delta_unit: Optional[str] = None
    comparison_reason: Optional[str] = None
    identity_same: Optional[bool] = None


@dataclass(frozen=True)
class SystemDiffItem:
    """One composition-kernel state or conservation-total comparison.

    Names and numbers are the producer's retained fields. This projection
    supplies no evidence color or unit metadata beyond the native payload.
    """
    name: str
    left: Optional[float]
    right: Optional[float]
    delta: Optional[float]
    rel_delta: Optional[float]
    classification: str


@dataclass(frozen=True)
class CompareResult:
    """Native project or composition-kernel comparison, without replaying physics.

    Project-only and system-only metadata stays None when the producer does
    not supply it. raw retains the complete native result for other sections.
    """
    status: str
    command: str
    left_run: str
    right_run: str
    summary: str
    qoi_count: Optional[int]
    qoi_diffs: List[QoiDiffItem] = field(default_factory=list)
    #: True when any retained receipt row differs between the two runs.
    changed: Optional[bool] = None
    #: Canonical project hashes of the two runs; a design change is a
    #: different project hash, so they may differ.
    project_hash_left: Optional[str] = None
    project_hash_right: Optional[str] = None
    same_project: Optional[bool] = None
    authority: str = "projection-of-retained-receipts"
    no_claim: str = ""
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)
    # Existing SDK access to the complete native result, retained alongside raw.
    receipt: Dict[str, Any] = field(default_factory=dict)
    verification: Optional[str] = None
    requirements: List[Dict[str, Any]] = field(default_factory=list)
    budget_terms: List[Dict[str, Any]] = field(default_factory=list)
    materials: Dict[str, Any] = field(default_factory=dict)
    stages: List[Dict[str, Any]] = field(default_factory=list)
    evidence_regime: Dict[str, Any] = field(default_factory=dict)
    solver_path: Dict[str, Any] = field(default_factory=dict)
    warnings_and_no_claims: Dict[str, Any] = field(default_factory=dict)
    next_actions: List[Dict[str, Any]] = field(default_factory=list)
    driver: Optional[str] = None
    scene_hash_left: Optional[str] = None
    scene_hash_right: Optional[str] = None
    same_scene: Optional[bool] = None
    steps_left: Optional[int] = None
    steps_right: Optional[int] = None
    states: List[SystemDiffItem] = field(default_factory=list)
    totals: List[SystemDiffItem] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)
