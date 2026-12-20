"""Read retained native study results without running or ranking candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .exceptions import InputError
from .models import Diagnostic


_ASSEMBLY_STUDY_SCHEMA = "frankensim.cli.assembly-study-report.v1"
_ASSEMBLY_STUDY_UQ_SCHEMA_V2 = "frankensim.cli.assembly-study-uq-report.v2"
_ASSEMBLY_STUDY_SCHEMAS = {_ASSEMBLY_STUDY_SCHEMA, _ASSEMBLY_STUDY_UQ_SCHEMA_V2}
_ASSEMBLY_STUDY_DRIVER = "assembly-study-v1"
_RESULT_SCHEMAS = {
    *_ASSEMBLY_STUDY_SCHEMAS,
    "frankensim.cli.native-uncertainty-result.v1",
    *(
        f"frankensim.cli.native-{coordinate}-{cases}design-result.v1"
        for coordinate in ("power", "fan", "schedule")
        for cases in ("", "case-")
    ),
}
_ELASTICITY_DRIVERS = {
    "free-boundary-elasticity-study-v1",
    "adaptive-sdf3-elasticity-study-v1",
    "stress-sdf3-elasticity-study-v1",
    "load-space-sdf3-elasticity-study-v1",
    "affine-load-space-sdf3-elasticity-study-v1",
}


def _finite_float(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError("non-finite study result number")
    return value


def _invalid_constant(text: str) -> None:
    raise ValueError(f"non-JSON study result number: {text}")


@dataclass
class StudyReport:
    """A projection of a native study's retained JSON summary and exports.

    ``study_id`` identifies the model; ``run_id`` is the distinct ledger
    receipt pointer and is populated only by ``report_study``. ``selected``
    is the producer's incumbent (projected from ``best_design`` for
    ``assembly-study-v1`` design reports), which can exist after a budget stop
    and carries no new optimality claim. Case coverage, numerical evidence,
    optimizer work, stop reasons and no-claims remain available in ``raw``.
    ``export`` retains the native export envelope, including verification
    authority and reasons why a field projection is unavailable.
    """

    study_id: Optional[str] = None
    study_status: Optional[str] = None
    driver: Optional[str] = None
    authority: Optional[str] = None
    no_claim: Optional[str] = None
    selected: Optional[Dict[str, Any]] = None
    operating_cases: List[Dict[str, Any]] = field(default_factory=list)
    pending_candidate: Optional[Dict[str, Any]] = None
    run_id: Optional[str] = None
    json_path: Optional[str] = None
    html_path: Optional[str] = None
    selected_project_path: Optional[str] = None
    design_path: Optional[str] = None
    iterations_path: Optional[str] = None
    field_vtu_path: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    export: Dict[str, Any] = field(default_factory=dict)
    exit_code: int = 0
    diagnostics: List[Diagnostic] = field(default_factory=list)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> StudyReport:
        """Read an exported study summary, retaining native nulls and units.

        This reads the projection only; it neither verifies a sealed ledger
        nor loads/replays the selected project. Older thermal and elasticity
        producers have no summary schema and are recognized by their native
        driver or thermal summary fields.
        """
        source = Path(path)
        try:
            summary = json.loads(
                source.read_text(encoding="utf-8"),
                parse_float=_finite_float,
                parse_constant=_invalid_constant,
            )
            if not isinstance(summary, dict):
                raise ValueError("study summary must be a JSON object")
            schema = summary.get("schema")
            legacy_thermal = "driver" not in summary and {
                "iterations_completed", "target_iterations", "final_compliance",
                "final_area", "trace_hash",
            }.issubset(summary)
            if schema is not None:
                recognized = isinstance(schema, str) and schema in _RESULT_SCHEMAS
            else:
                driver = summary.get("driver")
                recognized = legacy_thermal or (
                    isinstance(driver, str) and driver in _ELASTICITY_DRIVERS
                )
            if not recognized:
                raise ValueError("unsupported native study summary")
            for key in ("study_id", "status", "authority", "no_claim"):
                if not isinstance(summary.get(key), str) or not summary[key]:
                    raise ValueError(f"study summary requires {key}")
            for key in ("selected", "pending_candidate"):
                if summary.get(key) is not None and not isinstance(summary[key], dict):
                    raise ValueError(f"study summary {key} must be an object or null")
            if schema in _ASSEMBLY_STUDY_SCHEMAS:
                if summary.get("driver") != _ASSEMBLY_STUDY_DRIVER:
                    raise ValueError("assembly study summary has an unknown driver")
                kind = summary.get("kind")
                if schema == _ASSEMBLY_STUDY_UQ_SCHEMA_V2:
                    if kind != "uncertainty":
                        raise ValueError("assembly uq study v2 summary requires kind uncertainty")
                    uq_ver = summary.get("uq_semantics_version")
                    if uq_ver is not None and (isinstance(uq_ver, bool) or not isinstance(uq_ver, int)):
                        raise ValueError("assembly uq study v2 uq_semantics_version must be an integer")
                elif kind not in ("design", "uncertainty"):
                    raise ValueError("assembly study summary requires kind design or uncertainty")
                if summary.get("best_design") is not None and not isinstance(summary["best_design"], dict):
                    raise ValueError("study summary best_design must be an object or null")
                if kind == "design":
                    for key in ("optimum_qoi_budget", "gradient_verification"):
                        if summary.get(key) is not None and not isinstance(summary[key], dict):
                            raise ValueError(f"study summary {key} must be an object or null")
                else:
                    params = summary.get("parameters")
                    if not isinstance(params, list) or not all(isinstance(p, dict) for p in params):
                        raise ValueError("assembly uncertainty study parameters must be an array of objects")
                    if summary.get("anytime_cs") is not None and not isinstance(summary["anytime_cs"], dict):
                        raise ValueError("study summary anytime_cs must be an object or null")
                    if summary.get("tangent_verification") is not None and not isinstance(summary["tangent_verification"], dict):
                        raise ValueError("study summary tangent_verification must be an object or null")
            cases = summary.get("operating_cases", [])
            if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
                raise ValueError("study summary operating_cases must be an array of objects")
        except (OSError, UnicodeError, ValueError) as exc:
            raise InputError(f"Could not read native study report {source}: {exc}") from exc

        selected = summary.get("selected")
        if "selected" not in summary and schema == _ASSEMBLY_STUDY_SCHEMA:
            selected = summary.get("best_design")

        return cls(
            study_id=summary["study_id"], study_status=summary["status"],
            driver=summary.get("driver"), authority=summary["authority"],
            no_claim=summary["no_claim"], selected=selected,
            operating_cases=cases, pending_candidate=summary.get("pending_candidate"),
            json_path=str(source), raw=summary,
        )
