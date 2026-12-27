#!/usr/bin/env python3
"""Build the static verification data for apps/kitchen-explorer (frankensim.org/kitchen-tests/).

Reads STRICTLY committed git state via `git show <ref>:<path>` by default (`--ref origin/main`),
or an explicit isolated `--fixture-dir <dir>` for deterministic testing — NEVER silently reading
uncommitted dirty working-tree files.

Every family and shift badge (`inside | mixed | off | ungraded`) is recomputed purely from raw
grade receipt numbers (`candidate_error`, `strict_ruler`, `loose_ruler`, `conservation`,
`null_baselines`, `refusals`, and trailing `receipt_sha256` verification): the loose ruler decides
pass or fail and the strict ruler separates `inside` from `mixed` (see `judge_family`). Hand-authored
badges in `status.json` or tampered verdicts in receipts are NEVER trusted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
REPO_ROOT = HERE.parents[2]

SITE_URL = "https://frankensim.org/kitchen-tests/"
DISCLAIMER = "PreOperationalDesignScreen / NoRegulatoryCertification"
RECEIPT_SCHEMA = "frankensim-kitchen-grade-receipt-v1"
DEFAULT_KQ0_LIMIT = 1e-9

BADGE_LABELS = {
    "inside": "Inside strict & loose rulers",
    "mixed": "Passes the loose ruler; outside the strict on some metrics",
    "off": "Outside the loose ruler, a null baseline not beaten, or a red refusal",
    "ungraded": "Ungraded (no verified receipt yet)",
}

RED_REFUSAL_CODES = {
    "ProbeDetached",
    "CameraOccludedBelow70Pct",
    "ScaleTareDrift",
    "HoldoutLeakageDetected",
    "PeakNormalizedTraceDetected",
    "HoldoutPartitionViolation",
    "NonFiniteOrInvalidInput",
    "ReceiptTamperDetected",
}

METRIC_META = {
    "core_rmse_c": ("Core temp RMSE", "K", "Food interior thermal diffusion & phase-change tracking"),
    "surface_rmse_c": ("Surface temp RMSE", "K", "Boundary flux, searing, radiative & crust temperature"),
    "recovery_time_s": ("Recovery time", "s", "Thermal inertia slump & burner/vat/platen recovery"),
    "yield_loss_pct": ("Cook yield loss", "pct", "Evaporative moisture loss & drip shrinkage"),
    "energy_kwh": ("Cumulative energy", "kWh", "Fuel/electrical load & integrated efficiency"),
    "sog_out_min": ("Crust sog-out window", "min", "Headspace RH & glass-transition Tg(w_w) crispness"),
    "walkin_peak_f": ("Walk-in peak excursion", "degF", "Stage-1 BTU wall & doorway infiltration excursion"),
    "hood_capture_pct": ("Hood capture efficiency", "pct", "Type I/II buoyant plume containment"),
    "dock_out_p90_min": ("Dock-out P90 makespan", "min", "Shift critical-path throughput under constraints"),
    "occupancy_iou": ("4K frustum occupancy IoU", "1", "Blind spatial/temporal station occupancy parity"),
    "production_capacity_kg_h": ("Production capacity", "kg/h", "Food cooked per hour at the test's end point, loads back to back"),
    "cooking_efficiency_pct": ("Cooking-energy efficiency", "pct", "Energy into the food over energy into the appliance"),
    "capture_exhaust_cfm": ("Capture & containment exhaust", "cfm", "Least exhaust at which the hood captures and contains the appliance's plume"),
}

# Canonical 19 commercial appliance/process families (1-to-1 with kitchen-claims.json).
# Display titles are strictly Law V-L16 clean (zero OEM brands).
FAMILIES_CATALOG: list[dict[str, Any]] = [
    {
        "id": "gas-ranges-and-woks",
        "example": ("commissary_lpg_3200", "A six-burner range running on LPG"),
        "title": "Gas Ranges & Woks",
        "section": "Heat Sources & Stovetop",
        "wave": "Wave 1",
        "corpus_families": ["gas-ranges"],
        "keywords": ["gas-range", "burner", "wok", "f1521", "combustion"],
        "bead_match": ["KM4.3", "KM9.1", "gas", "burner"],
    },
    {
        "id": "electric-and-induction-ranges",
        "example": ("commissary_induction_3200", "An induction range on a production day"),
        "title": "Electric & Induction Ranges",
        "section": "Heat Sources & Stovetop",
        "wave": "Wave 1",
        "corpus_families": ["induction-ranges"],
        "keywords": ["induction", "eddy", "electric range", "radiant coil", "curie"],
        "bead_match": ["KM3.1", "KM9.1", "induction", "electric"],
    },
    {
        "id": "boiling-pots-tilt-skillets-and-kettles",
        "appliance": "appliances/wave2a/kx_boil_01_stockpot_sauces.fsim.json",
        "title": "Boiling Pots, Tilt Skillets & Kettles",
        "section": "Stovetop & Liquid Cooking",
        "wave": "Wave 2",
        "corpus_families": ["boiling-multiphase"],
        "keywords": ["boiling", "kettle", "tilt skillet", "rohsenow", "chf", "simmer"],
        "bead_match": ["KM2.1", "KM2.2", "KM9.2a", "boiling"],
    },
    {
        "id": "frying-pans-and-searing",
        "appliance": "appliances/wave2a/kx_sear_01_pan_searing_fats_eggs.fsim.json",
        "title": "Frying Pans & Searing",
        "section": "Stovetop & Liquid Cooking",
        "wave": "Wave 2",
        "corpus_families": ["food-thermophysics", "boiling-multiphase"],
        "keywords": ["sear", "frying pan", "skillet", "crowding", "maillard", "coagulation"],
        "bead_match": ["KM1.1", "KM2.2", "KM9.2a", "searing"],
    },
    {
        "id": "wine-deglazing-and-pan-sauces",
        "appliance": "appliances/wave2a/kx_deglaze_01_wine_pansauce.fsim.json",
        "title": "Wine Deglazing & Pan Sauces",
        "section": "Stovetop & Liquid Cooking",
        "wave": "Wave 2",
        "corpus_families": ["vle-deglazing"],
        "keywords": ["deglaz", "nrtl", "uniquac", "azeotrope", "ethanol", "vle"],
        "bead_match": ["KM0.1", "KM2.1", "KM9.2a", "deglazing"],
    },
    {
        "id": "griddles-charbroilers-and-salamanders",
        "example": ("commissary_griddle_3200", "A griddle sharing the kitchen with fryers and a range"),
        "title": "Griddles, Charbroilers & Salamanders",
        "section": "Heavy Thermal Equipment",
        "wave": "Wave 2",
        "corpus_families": ["griddles"],
        "keywords": ["griddle", "charbroiler", "salamander", "f1275", "platen"],
        "bead_match": ["KM4.1", "KM4.3", "KM9.2a", "griddle"],
    },
    {
        "id": "commercial-deep-fryers",
        "example": ("commissary_fried_3200", "Two fryers cooking 32 loads of frozen fries"),
        "title": "Commercial Deep Fryers",
        "section": "Heavy Thermal Equipment",
        "wave": "Wave 2",
        "corpus_families": ["deep-fryers", "porous-frying"],
        "keywords": ["deep fryer", "fryer", "f1361", "f2144", "oil uptake", "crust"],
        "bead_match": ["KM1.1", "KM2.2", "KM9.2a", "fryer"],
    },
    {
        "id": "hot-holding-cabinets-and-cambros",
        "example": ("commissary_cabinet_3200", "Three cabinets keeping food warm"),
        "title": "Hot-Holding Cabinets & Insulated Pan Carriers",
        "section": "Holding & Finishing",
        "wave": "Wave 1",
        "corpus_families": ["hot-holding"],
        "keywords": ["hot-holding", "holding cabinet", "pan carrier", "sog-out", "gab"],
        "bead_match": ["KM9.1", "KM9.2b", "holding", "carrier"],
    },
    {
        "id": "overhead-ir-heat-lamps",
        "appliance": "appliances/wave1/kx_lamp_01_heatlamp.fsim.json",
        "title": "Overhead IR Heat Lamps",
        "section": "Holding & Finishing",
        "wave": "Wave 1",
        "corpus_families": ["food-thermophysics"],
        "keywords": ["heat lamp", "infrared", "radiosity", "view factor", "spectral ir"],
        "bead_match": ["KM4.1", "KM9.1", "heat lamp"],
    },
    {
        "id": "sous-vide-immersion-circulators",
        "appliance": "appliances/wave1/kx_sv_01a_sousvide.fsim.json",
        "title": "Sous-Vide Immersion Circulators",
        "section": "Holding & Finishing",
        "wave": "Wave 1",
        "corpus_families": ["pasteurization", "food-thermophysics"],
        "keywords": ["sous vide", "sous-vide", "circulator", "pasteurization", "fsis"],
        "bead_match": ["KM4.1", "KM9.1", "sous vide"],
    },
    {
        "id": "commercial-ovens-and-steamers",
        "example": ("commissary_oven_3200", "A roll-in oven on a production day"),
        "title": "Commercial Ovens & Steamers",
        "section": "Ovens, Baking & Dielectric",
        "wave": "Wave 2",
        "corpus_families": ["combi-ovens", "convection-ovens"],
        "keywords": ["combi", "convection oven", "steamer", "f2861", "f1496", "braise"],
        "bead_match": ["KM1.1", "KM2.2", "KM9.2b", "oven", "steamer"],
    },
    {
        "id": "commercial-air-fryers",
        "appliance": "appliances/wave1/kx_airfry_01a_airfryer.fsim.json",
        "title": "Commercial Air Fryers",
        "section": "Ovens, Baking & Dielectric",
        "wave": "Wave 1",
        "corpus_families": ["food-thermophysics", "porous-frying"],
        "keywords": ["air fryer", "impingement", "desiccation"],
        "bead_match": ["KM9.1", "KM9.2b", "air fryer"],
    },
    {
        "id": "conveyor-and-popup-toasters",
        "appliance": "appliances/wave1/kx_toast_01a_toaster.fsim.json",
        "title": "Conveyor & Pop-Up Toasters",
        "section": "Ovens, Baking & Dielectric",
        "wave": "Wave 1",
        "corpus_families": ["porous-baking"],
        "keywords": ["toaster", "belt", "browning", "spectral-ir"],
        "bead_match": ["KM4.1", "KM9.1", "toaster"],
    },
    {
        "id": "commercial-microwaves",
        "appliance": "wave2b/appliances/kx_mw_01_commercial_microwave.fsim.json",
        "title": "Commercial Microwaves",
        "section": "Ovens, Baking & Dielectric",
        "wave": "Wave 2",
        "corpus_families": ["microwaves"],
        "keywords": ["microwave", "dielectric", "iec 60705", "60705", "cavity", "2.45"],
        "bead_match": ["KM3.1", "KM3.2", "KM9.2b", "microwave"],
    },
    {
        "id": "baking-crusting-and-yeast-fermentation",
        "appliance": "wave2b/appliances/kx_bake_01_proofing_retarding_baking.fsim.json",
        "title": "Baking, Crusting & Yeast Fermentation",
        "section": "Ovens, Baking & Dielectric",
        "wave": "Wave 2",
        "corpus_families": ["porous-baking"],
        "keywords": ["baking", "yeast", "fermentation", "oven spring", "zhang", "proofing"],
        "bead_match": ["KM1.1", "KM9.2b", "baking", "yeast"],
    },
    {
        "id": "cold-chain-walkins-blast-chillers-and-ice-machines",
        "example": ("commissary_frost_3200", "A walk-in freezer with door openings and defrost cycles"),
        "title": "Cold Chain: Walk-Ins, Blast Chillers & Ice Machines",
        "section": "Cold Chain, Ventilation & Utilities",
        "wave": "Wave 1",
        "corpus_families": ["cold-chain"],
        "keywords": ["walk-in", "walkin", "blast chiller", "ice machine", "gosney", "btu wall", "refrigerant"],
        "bead_match": ["KM2.3", "KM4.2", "KM7.1", "KM9.1", "walk-in", "cold-chain"],
    },
    {
        "id": "exhaust-hoods-makeup-air-and-hvac",
        "example": ("mall_fan_400", "An exhaust fan working against a filter"),
        "title": "Exhaust Hoods, Makeup Air & HVAC",
        "section": "Cold Chain, Ventilation & Utilities",
        "wave": "Wave 3",
        "corpus_families": ["exhaust-hoods"],
        "keywords": ["hood", "ashrae 154", "f1704", "plume", "makeup air", "wbgt"],
        "bead_match": ["KM4.4", "hood", "hvac"],
    },
    {
        "id": "dish-pit-booster-heater-and-warewasher-load",
        "appliance": "appliances/wave1/kx_boost_01_booster.fsim.json",
        "title": "Dish-Pit Booster Heater & Warewasher Load",
        "section": "Cold Chain, Ventilation & Utilities",
        "wave": "Wave 1",
        "corpus_families": ["dish-pit-booster"],
        "keywords": ["booster", "dish-pit", "warewasher", "nsf 3", "nsf3", "peak kw", "breaker"],
        "bead_match": ["KM6.1b", "KM9.1", "booster", "dish-pit"],
    },
    {
        "id": "knives-slicers-graters-and-food-processors",
        "appliance": "wave2c/assemblies/kx_cut_01_knife_push_vs_slice.fsim.json",
        "title": "Knives, Slicers, Graters & Food Processors",
        "section": "Mechanical Prep",
        "wave": "Wave 2",
        "corpus_families": ["mechanical-prep"],
        "keywords": ["knife", "slicer", "grater", "processor", "atkins", "cutting", "fracture"],
        "bead_match": ["KM5.1", "KM9.2c", "knife", "cutting"],
    },
]

SECTIONS = [
    "Heat Sources & Stovetop",
    "Stovetop & Liquid Cooking",
    "Heavy Thermal Equipment",
    "Holding & Finishing",
    "Ovens, Baking & Dielectric",
    "Cold Chain, Ventilation & Utilities",
    "Mechanical Prep",
]

# Five canonical 3D commercial kitchen exemplars (1-to-1 with KM10.3-KM10.8 & Kitchen Studio).
CANONICAL_EXEMPLARS_CATALOG: list[dict[str, Any]] = [
    {
        "id": "mall_qsr_400",
        "title": "Mall QSR 400",
        "subtitle": "Small Mall Food-Court QSR (~400 sq ft · 16'x25')",
        "archetype_id": "ARCH-KITCHEN-MALL-QSR-400",
        "studio_slug": "mall-qsr-v1",
        "scenario_id": "mall_qsr_lunch_burst",
        "summary": "Cramped 38 in single-line QSR testing post-lift fry oil uptake, combi-vs-undercounter door conflict, and hot-aisle WBGT.",
    },
    {
        "id": "freestanding_qsr_1450",
        "title": "Freestanding QSR 1450",
        "subtitle": "Large Freestanding Drive-Thru QSR (~1,450 sq ft · 32'x45')",
        "archetype_id": "ARCH-KITCHEN-FREESTANDING-QSR-1450",
        "studio_slug": "freestanding-qsr-v1",
        "scenario_id": "freestanding_qsr_peak_surge",
        "summary": "Dual mirrored cooklines with 44 in cook aisles, 48 in spine, dual 8x10 walk-ins, and 36 kW booster peak-kW demand coincidence.",
    },
    {
        "id": "fast_casual_1100",
        "title": "Fast Casual 1100",
        "subtitle": "Fast-Casual Exhibition Grill & Assembly (~1,100 sq ft · 24'x46')",
        "archetype_id": "ARCH-KITCHEN-FAST-CASUAL-1100",
        "studio_slug": "fast-casual-v1",
        "scenario_id": "fast_casual_prep_lunch",
        "summary": "Glass-shielded front hot/cold assembly line, 46 in exhibition grill aisle, 12 ft Type I hood, and BOH mechanical prep islands.",
    },
    {
        "id": "fine_dining_950",
        "title": "Fine Dining 950",
        "subtitle": "Fine-Dining Brigade Euro Island Suite (~950 sq ft · 22'x43')",
        "archetype_id": "ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
        "studio_slug": "michelin-brigade-v1",
        "scenario_id": "fine_dining_brigade_dinner",
        "summary": "Central Euro island suite contrasting gas flame against 4-zone induction, radiatively shielded garde-manger, and 12 in pass heatlamps.",
    },
    {
        "id": "commissary_catering_3200",
        "title": "Commissary 3200",
        "subtitle": "Large Commercial Catering Commissary (~3,200 sq ft · 50'x64')",
        "archetype_id": "ARCH-KITCHEN-COMMISSARY-3200",
        "studio_slug": "catering-commissary-v1",
        "scenario_id": "commissary_catering_dockout",
        "summary": "Five-zone central commissary with 60 in speed-rack spine, 44 in combi contention lane, 14x16 cooler, blast chiller, and 600A 3-phase service.",
    },
]

BLAKE3_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
EXEMPLAR_G0_LIMIT = 1e-11
EXEMPLAR_MAX_PENETRATION_MM = 1.0
EXEMPLAR_MAX_FOOT_SKATE_MM = 5.0

# Prose sanitization for upstream committed notes/beads so public JSON never leaks
# private SaaS names, client names, or commercial OEM brand labels in display copy.
PUBLIC_PROSE_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bvittles\.cloud\b", re.I), "downstream consumer"),
    (re.compile(r"\bMRKT\b"), "commissary hub"),
    (re.compile(r"\bRusty'?s\b", re.I), "multi-unit QSR"),
    (re.compile(r"\bMcDonald'?s\b", re.I), "QSR archetype"),
    (re.compile(r"\bCambro\s*/\s*Alto-?Shaam\b", re.I), "insulated pan carrier / hot-holding cabinet"),
    (re.compile(r"\bAlto-?Shaam(?:\s+Halo\s+Heat)?\b", re.I), "low-radiant holding cabinet"),
    (re.compile(r"\bCambro(?:\s+UPC\w*)?\b", re.I), "insulated pan carrier"),
    (re.compile(r"\bRational(?:\s+iCombi(?:\s+Pro)?)?\b", re.I), "commercial combi oven"),
    (re.compile(r"\bBlodgett\b", re.I), "commercial convection oven"),
    (re.compile(r"\bHatco\b", re.I), "overhead IR strip heater"),
    (re.compile(r"\bPolyScience(?:\s+HydroPro)?\b", re.I), "immersion circulator"),
    (re.compile(r"\bTurboChef\b", re.I), "rapid-cook oven"),
    (re.compile(r"\bMerrychef\b", re.I), "rapid-cook oven"),
    (re.compile(r"\bCaptiveAire\b", re.I), "Type I exhaust hood"),
    (re.compile(r"\bPanasonic\b", re.I), "commercial microwave"),
    (re.compile(r"\bHobart\b", re.I), "commercial prep equipment"),
    (re.compile(r"\bRobot\s*-?\s*Coupe\b", re.I), "commercial food processor"),
    (re.compile(r"\bVulcan\b", re.I), "commercial thermal range"),
    (re.compile(r"\bGarland\b", re.I), "commercial range"),
    (re.compile(r"\bPitco\b", re.I), "commercial open-vat fryer"),
    (re.compile(r"\bFry" + "mas" + r"ter\b", re.I), "commercial deep fryer"),
    (re.compile(r"\bHenny\s*-?\s*Penny\b", re.I), "commercial pressure fryer"),
]


def sanitize_public_prose(text: str | None) -> str:
    """Clean upstream repo prose (e.g., internal bead titles/claim notes) for public display."""
    if not text:
        return ""
    out = str(text)
    for rx, repl in PUBLIC_PROSE_REPLACEMENTS:
        out = rx.sub(repl, out)
    return out


def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def round_opt(val: Any, digits: int = 6) -> float | None:
    if is_finite_number(val):
        return round(float(val), digits)
    return None


class SourceReader:
    """Reads inputs strictly from either a committed git ref (`git show <ref>:<path>`)
    or an isolated `--fixture-dir` directory — NEVER silently touching the working tree."""

    def __init__(self, repo: Path, ref: str | None, fixture_dir: Path | None) -> None:
        self.repo = repo
        self.ref = ref
        self.fixture_dir = fixture_dir
        self.ref_sha = "fixture-mode"
        self._git_tree_cache: dict[str, set[str]] = {}
        if fixture_dir is None:
            if not ref:
                raise RuntimeError("either --ref or --fixture-dir is required")
            self.ref_sha = self._git("rev-parse", "--short=12", ref).decode().strip()
            # Pre-index committed kitchen data paths in one git call so missing files short-circuit in O(1).
            self._git_tree_cache["data/kitchens"] = set(self.list_files("data/kitchens"))

    def _git(self, *args: str) -> bytes:
        res = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True)
        if res.returncode != 0:
            err = res.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"git {' '.join(args)} failed: {err}")
        return res.stdout

    def read_bytes(self, rel_path: str) -> bytes | None:
        norm = rel_path.lstrip("/")
        if self.fixture_dir is not None:
            p = self.fixture_dir / norm
            return p.read_bytes() if p.is_file() else None
        assert self.ref is not None
        for prefix, known in self._git_tree_cache.items():
            if norm == prefix or norm.startswith(prefix + "/"):
                if norm not in known:
                    return None
                break
        res = subprocess.run(["git", "-C", str(self.repo), "show", f"{self.ref}:{norm}"], capture_output=True)
        if res.returncode != 0:
            return None
        return res.stdout

    def read_text(self, rel_path: str) -> str | None:
        raw = self.read_bytes(rel_path)
        return raw.decode("utf-8", errors="replace") if raw is not None else None

    def read_json(self, rel_path: str) -> Any | None:
        txt = self.read_text(rel_path)
        if txt is None:
            return None
        try:
            return json.loads(txt)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid JSON in {rel_path}: {exc}") from exc

    def list_files(self, prefix: str) -> list[str]:
        norm = prefix.strip("/")
        if self.fixture_dir is not None:
            base = self.fixture_dir / norm if norm else self.fixture_dir
            if not base.exists():
                return []
            if base.is_file():
                return [norm]
            return sorted(str(p.relative_to(self.fixture_dir)).replace("\\", "/") for p in base.rglob("*") if p.is_file())
        assert self.ref is not None
        res = subprocess.run(
            ["git", "-C", str(self.repo), "ls-tree", "-r", "--name-only", self.ref, "--", norm],
            capture_output=True,
        )
        if res.returncode != 0:
            return []
        return sorted(line for line in res.stdout.decode("utf-8", errors="replace").splitlines() if line.strip())

    def load_commits(self, limit: int = 200) -> list[dict[str, Any]]:
        if self.fixture_dir is not None:
            raw = self.read_json("commits.json")
            return raw if isinstance(raw, list) else []
        assert self.ref is not None
        res = subprocess.run(
            [
                "git",
                "-C",
                str(self.repo),
                "log",
                self.ref,
                f"-n{limit}",
                "--format=%h%x1f%ci%x1f%s%x1e",
            ],
            capture_output=True,
        )
        if res.returncode != 0:
            return []
        commits: list[dict[str, Any]] = []
        for rec in res.stdout.decode("utf-8", errors="replace").split("\x1e"):
            rec = rec.strip()
            if not rec:
                continue
            parts = rec.split("\x1f")
            if len(parts) < 3:
                continue
            sha, when, subj = parts[0], parts[1][:16], sanitize_public_prose(parts[2])
            m = re.match(r"^(\w+)(?:\(([^)]*)\))?!?:\s*(.*)$", subj)
            commits.append(
                {
                    "sha": sha,
                    "when": when,
                    "type": m.group(1) if m else "other",
                    "scope": (m.group(2) or "") if m else "",
                    "subject": m.group(3) if m else subj,
                }
            )
        return commits


def parse_tsv(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        return []
    start = 1 if "\t" not in lines[0] and len(lines) >= 2 else 0
    headers = [h.strip() for h in lines[start].split("\t")]
    rows: list[dict[str, str]] = []
    for ln in lines[start + 1 :]:
        cols = ln.split("\t")
        rows.append({headers[i]: (cols[i].strip() if i < len(cols) else "") for i in range(len(headers))})
    return rows


# ------------------------------------------------------------------ Raw Receipt Verification & Weakest-Ruler Recomputation
def verify_receipt_sha256(raw_line: str, parsed: dict[str, Any]) -> tuple[bool, str | None]:
    """Verify trailing SHA-256 tamper seal matching tools/kitchengrade/src/ledger.rs:400-411."""
    recorded = parsed.get("receipt_sha256")
    if recorded is None:
        return True, None  # legacy or unsealed test snippet
    if not isinstance(recorded, str) or len(recorded) != 64:
        return False, "malformed receipt_sha256 digest length"
    suffix = f',"receipt_sha256":"{recorded}"}}'
    if not raw_line.endswith(suffix):
        return False, "non-canonical trailing receipt_sha256 framing"
    reconstructed = raw_line[: -len(suffix)] + "}"
    recomputed = hashlib.sha256(reconstructed.encode("utf-8")).hexdigest()
    if recomputed != recorded:
        return False, f"SHA-256 mismatch: recorded {recorded[:12]} != recomputed {recomputed[:12]}"
    return True, None


def recompute_conservation(cons: Any, refusals: list[dict[str, str]]) -> dict[str, Any] | None:
    """Recompute KQ0 conservation closure strictly from raw residuals (ignoring stored `passed`)."""
    if cons is None:
        return None
    if not isinstance(cons, dict):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": "malformed conservation object"})
        return None
    limit = cons.get("kq0_limit", DEFAULT_KQ0_LIMIT)
    e_res = cons.get("energy_residual_rel")
    m_res = cons.get("mass_residual_rel")
    el_res = cons.get("elemental_residual_rel")
    if not (is_finite_number(limit) and float(limit) > 0.0):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"invalid kq0_limit={limit!r}"})
        return {"passed": False, "kq0_limit": None, "energy_residual_rel": None, "mass_residual_rel": None, "elemental_residual_rel": None}
    if not (is_finite_number(e_res) and float(e_res) >= 0.0) or not (is_finite_number(m_res) and float(m_res) >= 0.0):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": "non-finite or negative conservation residual"})
        return {
            "passed": False,
            "kq0_limit": float(limit),
            "energy_residual_rel": round_opt(e_res, 12),
            "mass_residual_rel": round_opt(m_res, 12),
            "elemental_residual_rel": round_opt(el_res, 12),
        }
    if el_res is not None and not (is_finite_number(el_res) and float(el_res) >= 0.0):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"invalid elemental_residual_rel={el_res!r}"})
        return {
            "passed": False,
            "kq0_limit": float(limit),
            "energy_residual_rel": float(e_res),
            "mass_residual_rel": float(m_res),
            "elemental_residual_rel": None,
        }
    lim_f = float(limit)
    el_ok = el_res is None or float(el_res) <= lim_f
    passed = float(e_res) <= lim_f and float(m_res) <= lim_f and el_ok
    return {
        "energy_residual_rel": float(e_res),
        "mass_residual_rel": float(m_res),
        "elemental_residual_rel": None if el_res is None else float(el_res),
        "kq0_limit": lim_f,
        "passed": passed,
    }


def recompute_metric(m: dict[str, Any], refusals: list[dict[str, str]]) -> dict[str, Any]:
    """Recompute dual-ruler verdicts strictly from raw `candidate_error`, `strict_ruler`, `loose_ruler`."""
    name = str(m.get("name") or "unknown_metric")
    label, default_unit, desc = METRIC_META.get(name, (name.replace("_", " "), str(m.get("unit") or ""), ""))
    unit = str(m.get("unit") or default_unit)
    err = m.get("candidate_error")
    strict = m.get("strict_ruler")
    loose = m.get("loose_ruler")

    if not (is_finite_number(err) and float(err) >= 0.0):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"metric {name} has invalid candidate_error={err!r}"})
        return {
            "name": name,
            "label": label,
            "unit": unit,
            "description": desc,
            "candidate_error": None,
            "strict_ruler": round_opt(strict),
            "loose_ruler": round_opt(loose),
            "inside_strict": None,
            "inside_loose": None,
            "ruler_verdict": "outside",
        }
    err_f = float(err)
    strict_f: float | None = None
    loose_f: float | None = None
    if strict is not None:
        if not (is_finite_number(strict) and float(strict) >= 0.0):
            refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"metric {name} has invalid strict_ruler={strict!r}"})
        else:
            strict_f = float(strict)
    if loose is not None:
        if not (is_finite_number(loose) and float(loose) >= 0.0):
            refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"metric {name} has invalid loose_ruler={loose!r}"})
        else:
            loose_f = float(loose)
    if strict_f is not None and loose_f is not None and loose_f < strict_f:
        refusals.append(
            {
                "code": "NonFiniteOrInvalidInput",
                "detail": f"metric {name} ruler invalid: loose_ruler ({loose_f}) < strict_ruler ({strict_f})",
            }
        )

    inside_strict = None if strict_f is None else (err_f <= strict_f)
    inside_loose = None if loose_f is None else (err_f <= loose_f)

    if strict_f is not None and loose_f is not None:
        if err_f <= strict_f:
            verdict = "inside"
        elif err_f <= loose_f:
            verdict = "loose-only"
        else:
            verdict = "outside"
    elif strict_f is not None:
        verdict = "inside" if err_f <= strict_f else "outside"
    elif loose_f is not None:
        verdict = "loose-only" if err_f <= loose_f else "outside"
    else:
        verdict = "no-ruler"

    return {
        "name": name,
        "label": label,
        "unit": unit,
        "description": desc,
        "candidate_error": round_opt(err_f),
        "strict_ruler": round_opt(strict_f),
        "loose_ruler": round_opt(loose_f),
        "inside_strict": inside_strict,
        "inside_loose": inside_loose,
        "ruler_verdict": verdict,
        "ratio_strict": round_opt(err_f / strict_f, 3) if strict_f and strict_f > 0 else None,
        "ratio_loose": round_opt(err_f / loose_f, 3) if loose_f and loose_f > 0 else None,
    }


def recompute_null_baselines(nb: Any, refusals: list[dict[str, str]]) -> dict[str, Any] | None:
    """Recompute all 3 mandatory null-baseline margins strictly from raw error numbers."""
    if nb is None:
        return None
    if not isinstance(nb, dict):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": "malformed null_baselines object"})
        return None
    out: dict[str, Any] = {}
    all_beaten = True
    candidate = None
    for key in ("static_nameplate", "lumped_const_h", "fldt_stub_v0"):
        row = nb.get(key)
        if not isinstance(row, dict):
            refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"missing or malformed baseline {key}"})
            return None
        np_err = row.get("null_primary_error")
        cp_err = row.get("candidate_primary_error")
        nc_err = row.get("null_composite_error")
        cc_err = row.get("candidate_composite_error")
        if not all(is_finite_number(v) and v >= 0 for v in (np_err, cp_err, nc_err, cc_err)):
            refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"invalid error in baseline {key}"})
            return None
        np_f, cp_f, nc_f, cc_f = float(np_err), float(cp_err), float(nc_err), float(cc_err)
        if candidate is not None and candidate != (cp_f, cc_f):
            refusals.append({"code": "NonFiniteOrInvalidInput", "detail": f"inconsistent candidate errors in {key}"})
            return None
        candidate = (cp_f, cc_f)
        p_margin = np_f - cp_f
        c_margin = nc_f - cc_f
        # Candidate must strictly beat null on BOTH primary and composite error.
        beaten = (cp_f < np_f) and (cc_f < nc_f)
        if not beaten:
            all_beaten = False
        out[key] = {
            "null_primary_error": round_opt(np_f),
            "candidate_primary_error": round_opt(cp_f),
            "primary_margin": round_opt(p_margin),
            "null_composite_error": round_opt(nc_f),
            "candidate_composite_error": round_opt(cc_f),
            "composite_margin": round_opt(c_margin),
            "beaten": beaten,
        }
    out["beats_all_three"] = all_beaten
    return out


def parse_and_recompute_receipt(raw_line: str, line_no: int, path_hint: str) -> dict[str, Any]:
    """Parse one kitchengrade JSONL line and recompute every verdict strictly from raw numbers."""
    parsed = json.loads(raw_line)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{path_hint}:{line_no}: receipt line must be a JSON object")
    if parsed.get("schema") != RECEIPT_SCHEMA:
        raise RuntimeError(
            f"{path_hint}:{line_no}: unexpected receipt schema {parsed.get('schema')!r}, expected {RECEIPT_SCHEMA!r}"
        )

    refusals: list[dict[str, str]] = []
    for item in parsed.get("refusals") or []:
        if isinstance(item, dict):
            refusals.append(
                {
                    "code": str(item.get("code") or "NonFiniteOrInvalidInput"),
                    "detail": str(item.get("detail") or ""),
                }
            )

    sha_ok, sha_err = verify_receipt_sha256(raw_line, parsed)
    if not sha_ok:
        refusals.append({"code": "ReceiptTamperDetected", "detail": sha_err or "receipt SHA-256 verification failed"})

    conservation = recompute_conservation(parsed.get("conservation"), refusals)
    raw_metrics = parsed.get("metrics")
    if not isinstance(raw_metrics, list) or not all(isinstance(m, dict) for m in raw_metrics):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": "malformed metric list"})
        raw_metrics = []
    metrics = [recompute_metric(m, refusals) for m in raw_metrics]
    null_baselines = recompute_null_baselines(parsed.get("null_baselines"), refusals)
    # A refused run may stop before the measurements or baseline comparisons exist.
    if not refusals and (not metrics or conservation is None or null_baselines is None):
        refusals.append({"code": "NonFiniteOrInvalidInput", "detail": "grade requires measurements, conservation and three baselines"})

    # Recompute scenario-level verdict purely from raw numbers (NEVER trusting parsed["verdict"]).
    strict_in = sum(1 for m in metrics if m["inside_strict"] is True)
    strict_out = sum(1 for m in metrics if m["inside_strict"] is False)
    loose_in = sum(1 for m in metrics if m["inside_loose"] is True)
    loose_out = sum(1 for m in metrics if m["inside_loose"] is False)
    no_ruler_count = sum(1 for m in metrics if m["inside_strict"] is None and m["inside_loose"] is None)

    # Match kitchengrade's scenario verdict order, independently of the family tally.
    results = {m["ruler_verdict"] for m in metrics}
    if refusals:
        recomputed_verdict = "refused"
    elif not conservation["passed"]:
        recomputed_verdict = "conservation-failed"
    elif "outside" in results:
        recomputed_verdict = "outside"
    elif not null_baselines["beats_all_three"]:
        recomputed_verdict = "failed-null-baseline"
    elif results == {"inside"}:
        recomputed_verdict = "verified-inside"
    elif results & {"loose-only", "inside"}:
        recomputed_verdict = "verified-loose-only"
    else:
        recomputed_verdict = "no-ruler"

    return {
        "schema": RECEIPT_SCHEMA,
        "grader_version": str(parsed.get("grader_version") or "kitchengrade-1"),
        "family": str(parsed.get("family") or ""),
        "scenario_id": str(parsed.get("scenario_id") or f"scenario-{line_no}"),
        "partition": str(parsed.get("partition") or "calibration"),
        "qualification_tier": str(parsed.get("qualification_tier") or "KQ1"),
        "grader_sha256": str(parsed.get("grader_sha256") or ""),
        "reference_sha256": str(parsed.get("reference_sha256") or ""),
        "holdout_manifest_sha256": str(parsed.get("holdout_manifest_sha256") or ""),
        "render_git_sha": str(parsed.get("render_git_sha") or ""),
        "recorded_utc": parsed.get("recorded_utc"),
        "host": str(parsed.get("host") or ""),
        "command": list(parsed.get("command") or []),
        "verdict": recomputed_verdict,
        "recorded_verdict_overridden": recomputed_verdict != parsed.get("verdict"),
        "refusals": refusals,
        "conservation": conservation,
        "metrics": metrics,
        "null_baselines": null_baselines,
        "receipt_sha256": str(parsed.get("receipt_sha256") or ""),
        "receipt_sha256_verified": sha_ok,
        "tally": {
            "measures": len(metrics),
            "strict": {"inside": strict_in, "outside": strict_out},
            "loose": {"inside": loose_in, "outside": loose_out},
            "no_ruler": no_ruler_count,
        },
        "seq": line_no,
    }


def ruler_level(inside_count: int, outside_count: int) -> str:
    total = inside_count + outside_count
    if total <= 0:
        return "ungraded"
    if outside_count == 0:
        return "inside"
    if inside_count / total >= 0.5:
        return "mixed"
    return "off"


def judge_family(latest_receipts: list[dict[str, Any]], status: dict[str, Any] | None) -> dict[str, Any]:
    """Compute family badge strictly from raw receipt numbers.

    `inside`: every metric inside every ruler it has. `mixed`: at least half inside the loose
    ruler, but not every metric inside every ruler. `off`: under half inside the loose ruler. With
    no loose ruler, the strict ruler decides alone, by the same thresholds.

    Any red grader refusal, KQ0 conservation failure, or null-baseline failure forces `off`
    and surfaces explicit red refusal diagnostics. Hand-authored badges in `status.json` are
    NEVER trusted; if present and conflicting, they are recorded as overridden.
    """
    hand_badge = (status or {}).get("badge")
    refusals: list[dict[str, Any]] = []
    conservation_failures: list[dict[str, Any]] = []
    null_failures: list[dict[str, Any]] = []

    strict_in = strict_out = loose_in = loose_out = no_ruler = 0
    graded_scenarios = 0
    beats_all_nulls_count = 0
    null_checked_count = 0

    for rec in latest_receipts:
        for r in rec["refusals"]:
            refusals.append({"scenario_id": rec["scenario_id"], "code": r["code"], "detail": r["detail"]})
        if rec["conservation"] is not None and not rec["conservation"]["passed"]:
            conservation_failures.append(
                {
                    "scenario_id": rec["scenario_id"],
                    "energy_residual_rel": rec["conservation"]["energy_residual_rel"],
                    "mass_residual_rel": rec["conservation"]["mass_residual_rel"],
                    "elemental_residual_rel": rec["conservation"]["elemental_residual_rel"],
                    "kq0_limit": rec["conservation"]["kq0_limit"],
                }
            )
        if rec["null_baselines"] is not None:
            null_checked_count += 1
            if rec["null_baselines"]["beats_all_three"]:
                beats_all_nulls_count += 1
            else:
                failed_nulls = [
                    k
                    for k in ("static_nameplate", "lumped_const_h", "fldt_stub_v0")
                    if not (rec["null_baselines"].get(k) or {}).get("beaten")
                ]
                null_failures.append({"scenario_id": rec["scenario_id"], "failed_nulls": failed_nulls})

        t = rec["tally"]
        strict_in += t["strict"]["inside"]
        strict_out += t["strict"]["outside"]
        loose_in += t["loose"]["inside"]
        loose_out += t["loose"]["outside"]
        no_ruler += t["no_ruler"]
        if t["strict"]["inside"] + t["strict"]["outside"] + t["loose"]["inside"] + t["loose"]["outside"] > 0:
            graded_scenarios += 1

    if not latest_receipts:
        badge = "ungraded"
    elif refusals or conservation_failures or null_failures:
        badge = "off"
    elif (strict_in + strict_out == 0) and (loose_in + loose_out == 0):
        badge = "ungraded"
    else:
        # The loose ruler decides pass or fail; the strict ruler only separates `inside` from
        # `mixed`. A strict ruler can be as tight as the printing precision of a single published
        # run, which no model is expected to meet, so on its own it never makes a family `off`
        # (kitchengrade calls that case verified-loose-only).
        loose = ruler_level(loose_in, loose_out) if loose_in + loose_out > 0 else None
        strict = ruler_level(strict_in, strict_out) if strict_in + strict_out > 0 else None
        if loose is None:
            badge = strict
        elif loose == "off" or strict in (None, "inside"):
            badge = loose
        else:
            badge = "mixed"
        if badge == "inside" and any(r["verdict"] != "verified-inside" for r in latest_receipts):
            badge = "mixed"

    overridden = hand_badge is not None and str(hand_badge).lower() != badge
    return {
        "badge": badge,
        "label": BADGE_LABELS[badge],
        "weakest_ruler_strict": ruler_level(strict_in, strict_out) if (strict_in + strict_out) else "ungraded",
        "weakest_ruler_loose": ruler_level(loose_in, loose_out) if (loose_in + loose_out) else "ungraded",
        "has_red_refusal": bool(refusals or conservation_failures),
        "refusals": refusals,
        "conservation_failures": conservation_failures,
        "null_failures": null_failures,
        "hand_authored_badge_overridden": overridden,
        "ignored_hand_authored_badge": str(hand_badge) if overridden else None,
        "counts": {
            "scenarios": len(latest_receipts),
            "graded_scenarios": graded_scenarios,
            "refused_scenarios": sum(1 for rec in latest_receipts if rec["verdict"] == "refused"),
            "strict_inside": strict_in,
            "strict_outside": strict_out,
            "loose_inside": loose_in,
            "loose_outside": loose_out,
            "no_ruler": no_ruler,
            "null_checked": null_checked_count,
            "null_beaten_all_three": beats_all_nulls_count,
        },
    }


def summarize_null_margins(latest_receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median/min win margins across the three mandatory null baselines."""
    out: dict[str, Any] = {}
    for key in ("static_nameplate", "lumped_const_h", "fldt_stub_v0"):
        p_margins: list[float] = []
        c_margins: list[float] = []
        beaten = 0
        total = 0
        for rec in latest_receipts:
            nb = rec.get("null_baselines")
            if not isinstance(nb, dict):
                continue
            row = nb.get(key)
            if not isinstance(row, dict):
                continue
            total += 1
            if row.get("beaten"):
                beaten += 1
            if is_finite_number(row.get("primary_margin")):
                p_margins.append(float(row["primary_margin"]))
            if is_finite_number(row.get("composite_margin")):
                c_margins.append(float(row["composite_margin"]))
        p_margins.sort()
        c_margins.sort()
        out[key] = {
            "scenarios": total,
            "beaten": beaten,
            "median_primary_margin": round_opt(p_margins[len(p_margins) // 2], 4) if p_margins else None,
            "min_composite_margin": round_opt(c_margins[0], 4) if c_margins else None,
            "median_composite_margin": round_opt(c_margins[len(c_margins) // 2], 4) if c_margins else None,
        }
    return out


def compute_kq_ladder(
    latest_receipts: list[dict[str, Any]],
    claim_rows: list[dict[str, Any]],
    verdict: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive honest KQ0-KQ4 qualification rung status purely from receipts & claim gates."""
    has_refusal = verdict["has_red_refusal"]
    any_rec = len(latest_receipts) > 0
    kq0_pass = any_rec and not verdict["conservation_failures"] and all(
        rec["conservation"] is not None and rec["conservation"]["passed"] for rec in latest_receipts
    )
    kq0_state = "fail" if verdict["conservation_failures"] else ("pass" if kq0_pass else "open")

    def tier_state(tier: str, require_holdout: bool = False) -> str:
        recs = [
            rec
            for rec in latest_receipts
            if rec["qualification_tier"] == tier and (not require_holdout or rec["partition"] == "holdout")
        ]
        if not recs:
            return "open"
        if any(rec["verdict"] in ("refused", "conservation-failed", "failed-null-baseline", "outside") for rec in recs):
            return "fail"
        if all(rec["verdict"] == "verified-inside" for rec in recs):
            return "pass"
        if all(rec["verdict"] in ("verified-inside", "verified-loose-only") for rec in recs):
            return "partial"
        return "open"

    claims_green = bool(claim_rows) and all(c.get("gate") == "green" for c in claim_rows)
    kq4_state = "pass" if (claims_green and not has_refusal and tier_state("KQ3", True) == "pass") else "open"
    return [
        {"tier": "KQ0", "name": "Builds, admits & conserves (<= 1e-9)", "state": kq0_state},
        {"tier": "KQ1", "name": "ASTM / ASHRAE / USDA component oracle", "state": tier_state("KQ1", False)},
        {"tier": "KQ2", "name": "Held-out food physics beating all 3 nulls", "state": tier_state("KQ2", True)},
        {"tier": "KQ3", "name": "Blind held-out live kitchen parity", "state": tier_state("KQ3", True)},
        {"tier": "KQ4", "name": "Frozen production surrogate & claim gate", "state": kq4_state},
    ]


def load_beads(reader: SourceReader) -> list[dict[str, Any]]:
    txt = reader.read_text(".beads/issues.jsonl")
    if not txt:
        return []
    beads: list[dict[str, Any]] = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        labels = obj.get("labels") or []
        bid = str(obj.get("id") or "")
        if "kitchen-digital-twin" in labels or "frankensim-kdt" in bid:
            if obj.get("status") == "tombstone":
                continue
            beads.append(
                {
                    "id": bid,
                    "title": sanitize_public_prose(obj.get("title")),
                    "status": str(obj.get("status") or "open"),
                    "priority": obj.get("priority"),
                    "labels": sorted(str(x) for x in labels),
                    "created_at": obj.get("created_at"),
                    "updated_at": obj.get("updated_at"),
                    "closed_at": obj.get("closed_at"),
                    "close_reason": sanitize_public_prose(obj.get("close_reason")),
                }
            )
    beads.sort(key=lambda b: b["id"])
    return beads


def load_receipts_for_path(reader: SourceReader, rel_path: str) -> list[dict[str, Any]]:
    txt = reader.read_text(rel_path)
    if not txt:
        return []
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(txt.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        out.append(parse_and_recompute_receipt(line, idx, rel_path))
    return out


def latest_by_scenario(receipts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sid: dict[str, dict[str, Any]] = {}
    for rec in receipts:
        by_sid[rec["scenario_id"]] = rec
    return [by_sid[k] for k in sorted(by_sid)]


def comparison_samples(reader: SourceReader, rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Show only the numeric pairs from a matching public grade request, never its free text."""
    cmd = rec["command"]
    if rec["refusals"] or len(cmd) < 3 or cmd[:2] != ["kitchengrade", "grade"]:
        return []
    path = str(cmd[2])
    match = re.fullmatch(r"(data/kitchens/references/[a-z0-9-]+)/requests/([a-z0-9.-]+)\.request\.json", path)
    if not match or match[2] != rec["scenario_id"]:
        return []
    req = reader.read_json(path)
    if not isinstance(req, dict) or req.get("schema") != "frankensim-kitchen-grade-request-v1":
        return []
    if any(req.get(k) != rec[k] for k in ("family", "scenario_id", "render_git_sha", "qualification_tier")):
        return []
    for field, digest, folder in (("reference_path", "reference_sha256", ""),
                                  ("holdout_manifest", "holdout_manifest_sha256", "manifests/")):
        rel = str(req.get(field))
        if not re.fullmatch(r"\.\./" + folder + r"[a-z0-9.-]+\.json", rel):
            return []
        source = reader.read_bytes(f"{match[1]}/{rel[3:]}")
        if not source or hashlib.sha256(source).hexdigest() != rec[digest]:
            return []

    # Same unit conversions as kitchengrade::compute_errors_for_bundle.
    scalars = {
        "energy_kwh": ("energy_j", 1 / 3_600_000),
        "production_capacity_kg_h": ("production_rate_kg_s", 3600),
        "cooking_efficiency_pct": ("cooking_efficiency_pct", 1),
        "capture_exhaust_cfm": ("capture_exhaust_m3_s", 60 / 0.3048**3),
    }
    samples = []
    for metric in rec["metrics"]:
        name = metric["name"]
        if name not in scalars and name != "core_rmse_c":
            continue
        try:
            ref, sim = req["reference"], req["candidate"]
            if name == "core_rmse_c":
                a, b = ref["core_temp_k"], sim["core_temp_k"]
                times, measured, model = a["timestamps_s"], a["values"], b["values"]
                if not (a["unit"] == b["unit"] == "K" and times == b["timestamps_s"] and
                        len(times) == len(measured) == len(model) > 0 and
                        all(is_finite_number(t) for t in times) and all(x < y for x, y in zip(times, times[1:]))):
                    return []
                factor = 1
            else:
                key, factor = scalars[name]
                times, measured, model = [None], [ref["scalars"][key]], [sim["scalars"][key]]
        except (KeyError, TypeError):
            return []
        if not all(is_finite_number(v) and v >= 0 for v in (*measured, *model)):
            return []
        error = math.hypot(*(x - y for x, y in zip(measured, model))) / math.sqrt(len(times)) * factor
        if round_opt(error) != metric["candidate_error"] or metric["unit"] != METRIC_META[name][1]:
            return []
        for t, x, y in zip(times, measured, model):
            samples.append({"metric": name, "time_s": t, "unit": metric["unit"],
                            "measured": x * factor, "simulated": y * factor})
    return samples


def read_family_asset(reader: SourceReader, fid: str, filename: str) -> Any | None:
    for prefix in (f"data/kitchens/families/{fid}", f"data/kitchens/descriptions/{fid}", f"data/kitchens/grades/{fid}"):
        path = f"{prefix}/{filename}"
        if filename.endswith(".json"):
            val = reader.read_json(path)
            if val is not None:
                return val
        else:
            val = reader.read_text(path)
            if val is not None:
                return val
    return None


def normalize_unknowns(raw_tsv: str | None) -> list[dict[str, str]]:
    if not raw_tsv:
        return []
    rows = parse_tsv(raw_tsv)
    out: list[dict[str, str]] = []
    for row in rows:
        out.append(
            {
                "id": row.get("id") or row.get("unknown_id") or "",
                "parameter": row.get("parameter") or row.get("symbol") or row.get("item") or "",
                "severity": row.get("severity") or row.get("priority") or "blocker",
                "impact": sanitize_public_prose(row.get("impact") or row.get("effect") or ""),
                "resolution": sanitize_public_prose(row.get("resolution") or row.get("next_step") or row.get("source_needed") or ""),
            }
        )
    return out


def build_site(
    reader: SourceReader,
    out_dir: Path,
    require_claims: bool = False,
    exemplars_root: Path | None = None,
) -> dict[str, Any]:
    claims_doc = reader.read_json("kitchen-claims.json")
    if claims_doc is None and require_claims:
        raise RuntimeError("kitchen-claims.json not found in selected source (--require-claims)")
    claim_rows_raw = (claims_doc or {}).get("rows") or []
    claims_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in claim_rows_raw:
        if not isinstance(row, dict):
            continue
        sub = str(row.get("subsystem") or "")
        claims_by_family[sub].append(
            {
                "subsystem": sub,
                "numerical_image": str(row.get("numerical_image") or ""),
                "qoi": str(row.get("qoi") or ""),
                "owner_crates": list(row.get("owner_crates") or []),
                "exactness": list(row.get("exactness") or []),
                "implementation_status": str(row.get("implementation_status") or "unimplemented"),
                "gate": str(row.get("gate") or "ungated"),
                "live_default": str(row.get("live_default") or "no"),
                "determinism": str(row.get("determinism") or "one-host"),
                "evidence": list(row.get("evidence") or []),
                "budget_row": row.get("budget_row"),
                "corpus_refs": list(row.get("corpus_refs") or []),
                "notes": sanitize_public_prose(row.get("notes")),
            }
        )

    corpus_txt = reader.read_text("data/vv-corpus/kitchen/kitchen-v1.tsv")
    corpus_rows = parse_tsv(corpus_txt) if corpus_txt else []
    corpus_by_id = {row["case_id"]: row for row in corpus_rows if row.get("case_id")}
    absence_rows = [row for row in corpus_rows if row.get("status") == "absent-hunt" or row.get("level") == "absence"]

    beads = load_beads(reader)
    commits = reader.load_commits()

    decisions_doc = (
        reader.read_json("apps/kitchen-explorer/decisions.json")
        or reader.read_json("decisions.json")
        or json.loads((APP_DIR / "decisions.json").read_text(encoding="utf-8"))
    )

    # Preserve canonical 19-family order from catalog, plus any additional claims rows if added later.
    catalog_by_id = {f["id"]: f for f in FAMILIES_CATALOG}
    ordered_ids = [f["id"] for f in FAMILIES_CATALOG]
    for sub in sorted(claims_by_family):
        if sub and sub not in catalog_by_id:
            ordered_ids.append(sub)
            catalog_by_id[sub] = {
                "id": sub,
                "title": sub.replace("-", " ").title(),
                "section": "Other Equipment",
                "wave": "Wave 2",
                "corpus_families": [sub],
                "keywords": [sub],
                "bead_match": [sub],
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    fam_dir = out_dir / "families"
    fam_dir.mkdir(parents=True, exist_ok=True)

    family_summaries: list[dict[str, Any]] = []
    global_measures: dict[str, dict[str, Any]] = {}
    global_provenance_rows: list[dict[str, Any]] = []
    all_receipt_entries: list[dict[str, Any]] = []

    for fid in ordered_ids:
        meta = catalog_by_id[fid]
        raw_status = read_family_asset(reader, fid, "status.json")
        status = raw_status if isinstance(raw_status, dict) else {}
        unknowns = normalize_unknowns(read_family_asset(reader, fid, "unknowns.tsv"))
        traces = read_family_asset(reader, fid, "traces.json")
        comparisons = traces if isinstance(traces, list) else ((traces or {}).get("comparisons") or [] if isinstance(traces, dict) else [])
        extra_prov = read_family_asset(reader, fid, "provenance.json")

        receipt_path = f"data/kitchens/grades/{fid}/receipt.jsonl"
        receipts = load_receipts_for_path(reader, receipt_path)
        latest_recs = latest_by_scenario(receipts)
        for rec in latest_recs:
            rec["comparison_samples"] = comparison_samples(reader, rec)
        verdict = judge_family(latest_recs, status)
        null_margins = summarize_null_margins(latest_recs)
        fam_claims = claims_by_family.get(fid, [])
        kq_ladder = compute_kq_ladder(latest_recs, fam_claims, verdict)

        # Match corpus references linked from kitchen-claims.json OR family tags.
        linked_case_ids: set[str] = set()
        for c in fam_claims:
            for ref in c.get("corpus_refs") or []:
                linked_case_ids.add(ref.removeprefix("vvreg:"))
        fam_corpus: list[dict[str, Any]] = []
        for row in corpus_rows:
            cid = row.get("case_id", "")
            if cid in linked_case_ids or row.get("family") in meta["corpus_families"]:
                fam_corpus.append(
                    {
                        "case_id": cid,
                        "family": row.get("family", ""),
                        "level": row.get("level", ""),
                        "metric": row.get("metric", ""),
                        "reference_value_si": row.get("reference_value_si", ""),
                        "acceptance": row.get("acceptance", ""),
                        "formula": sanitize_public_prose(row.get("formula", "")),
                        "source": sanitize_public_prose(row.get("source", "")),
                        "license": sanitize_public_prose(row.get("license", "")),
                        "status": row.get("status", ""),
                        "partition": row.get("partition", ""),
                    }
                )

        # Match relevant beads and commits deterministically.
        kw_re = re.compile("|".join(re.escape(k) for k in meta["keywords"]), re.I)
        fam_commits = [c for c in commits if kw_re.search(c["subject"]) or kw_re.search(c["scope"])][:60]
        fam_beads = [
            b
            for b in beads
            if any(tok.lower() in b["title"].lower() or tok.lower() in " ".join(b["labels"]).lower() for tok in meta["bead_match"])
        ]

        # Build provenance record combining status/provenance.json and latest receipts.
        prov_entries: list[dict[str, Any]] = []
        if isinstance(extra_prov, dict) and isinstance(extra_prov.get("parameters"), list):
            for p in extra_prov["parameters"]:
                if isinstance(p, dict):
                    prov_entries.append(
                        {
                            "parameter": str(p.get("parameter") or ""),
                            "value": str(p.get("value") or ""),
                            "source_tier": str(p.get("source_tier") or "estimated"),
                            "source": sanitize_public_prose(p.get("source")),
                            "calibration_window": p.get("calibration_window"),
                            "calibration_expiry": p.get("calibration_expiry"),
                            "git_sha": p.get("git_sha") or reader.ref_sha,
                        }
                    )
        elif isinstance(status.get("provenance"), list):
            for p in status["provenance"]:
                if isinstance(p, dict):
                    prov_entries.append(
                        {
                            "parameter": str(p.get("parameter") or ""),
                            "value": str(p.get("value") or ""),
                            "source_tier": str(p.get("source_tier") or "estimated"),
                            "source": sanitize_public_prose(p.get("source")),
                            "calibration_window": p.get("calibration_window"),
                            "calibration_expiry": p.get("calibration_expiry"),
                            "git_sha": p.get("git_sha") or reader.ref_sha,
                        }
                    )

        calibration_meta = {
            "archetype_id": status.get("archetype_id") or (extra_prov.get("archetype_id") if isinstance(extra_prov, dict) else None),
            "parameter_source_tier": status.get("parameter_source_tier")
            or (extra_prov.get("parameter_source_tier") if isinstance(extra_prov, dict) else "unverified-seed"),
            "calibration_window_utc": status.get("calibration_window_utc")
            or (extra_prov.get("calibration_window_utc") if isinstance(extra_prov, dict) else None),
            "calibration_expiry_utc": status.get("calibration_expiry_utc")
            or (extra_prov.get("calibration_expiry_utc") if isinstance(extra_prov, dict) else None),
            "latest_render_git_sha": latest_recs[-1]["render_git_sha"] if latest_recs else None,
            "parameters": prov_entries,
        }

        global_provenance_rows.append(
            {
                "family": fid,
                "title": meta["title"],
                "wave": meta["wave"],
                "badge": verdict["badge"],
                "archetype_id": calibration_meta["archetype_id"],
                "parameter_source_tier": calibration_meta["parameter_source_tier"],
                "calibration_window_utc": calibration_meta["calibration_window_utc"],
                "calibration_expiry_utc": calibration_meta["calibration_expiry_utc"],
                "latest_render_git_sha": calibration_meta["latest_render_git_sha"],
                "receipt_count": len(receipts),
                "all_receipts_sha256_verified": all(r["receipt_sha256_verified"] for r in receipts) if receipts else None,
            }
        )

        # Accumulate global metric statistics across latest receipts.
        for rec in latest_recs:
            all_receipt_entries.append(rec)
            for m in rec["metrics"]:
                if m["candidate_error"] is None or (m["inside_loose"] is None and m["inside_strict"] is None):
                    continue
                bucket = global_measures.setdefault(
                    m["name"],
                    {
                        "name": m["name"],
                        "label": m["label"],
                        "unit": m["unit"],
                        "description": m["description"],
                        "graded": 0,
                        "strict_inside": 0,
                        "loose_inside": 0,
                        "ratios_loose": [],
                        "missed_by": Counter(),
                    },
                )
                bucket["graded"] += 1
                if m["inside_strict"] is True:
                    bucket["strict_inside"] += 1
                if m["inside_loose"] is True:
                    bucket["loose_inside"] += 1
                if m["ratio_loose"] is not None:
                    bucket["ratios_loose"].append(m["ratio_loose"])
                if m["inside_loose"] is False or m["inside_strict"] is False:
                    bucket["missed_by"][meta["title"]] += 1

        # Limits-first status text (derived honestly when no committed status.json exists).
        limits_summary = sanitize_public_prose(status.get("limits_summary") or status.get("summary"))
        summary_derived = False
        if not limits_summary:
            summary_derived = True
            if not latest_recs:
                limits_summary = (
                    f"No committed kitchengrade receipt exists for {meta['title']} at {reader.ref_sha}. "
                    f"Target milestone: {meta['wave']}. Marked honestly as ungraded."
                )
            elif verdict["has_red_refusal"]:
                codes = sorted({r["code"] for r in verdict["refusals"]})
                limits_summary = (
                    f"Latest grading surfaced red refusal/conservation failure ({', '.join(codes) or 'KQ0 conservation'}). "
                    f"Verdict forced to off until physical or telemetry defect is resolved."
                )
            else:
                c = verdict["counts"]
                limits_summary = (
                    f"{c['scenarios']} scenario(s) graded; strict ruler {c['strict_inside']}/"
                    f"{c['strict_inside'] + c['strict_outside']} inside, loose ruler {c['loose_inside']}/"
                    f"{c['loose_inside'] + c['loose_outside']} inside."
                )

        # Build longitudinal commit progression history grouped by scenario_id.
        history_by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in receipts:
            t = rec["tally"]
            s_tot = t["strict"]["inside"] + t["strict"]["outside"]
            l_tot = t["loose"]["inside"] + t["loose"]["outside"]
            history_by_scenario[rec["scenario_id"]].append(
                {
                    "seq": rec["seq"],
                    "recorded_utc": rec["recorded_utc"],
                    "render_git_sha": rec["render_git_sha"],
                    "qualification_tier": rec["qualification_tier"],
                    "partition": rec["partition"],
                    "verdict": rec["verdict"],
                    "refusal_codes": [r["code"] for r in rec["refusals"]],
                    "strict_inside": t["strict"]["inside"],
                    "strict_total": s_tot,
                    "loose_inside": t["loose"]["inside"],
                    "loose_total": l_tot,
                    "beats_all_nulls": (rec["null_baselines"] or {}).get("beats_all_three"),
                    "conservation_passed": (rec["conservation"] or {}).get("passed"),
                    "receipt_sha256": rec["receipt_sha256"],
                }
            )

        family_doc = {
            "schema": "frankensim-kitchen-explorer-family-v1",
            "id": fid,
            "title": meta["title"],
            "section": meta["section"],
            "wave": meta["wave"],
            "disclaimer": DISCLAIMER,
            "verdict": verdict,
            "status": {
                "limits_summary": limits_summary,
                "summary_derived": summary_derived,
                "known_limits": [sanitize_public_prose(x) for x in (status.get("known_limits") or [])],
                "physics_present": [sanitize_public_prose(x) for x in (status.get("physics_present") or [])],
                "physics_missing": [sanitize_public_prose(x) for x in (status.get("physics_missing") or [])],
                "reference_protocol": sanitize_public_prose(status.get("reference_protocol")),
                "blocked": sanitize_public_prose(status.get("blocked")) if status.get("blocked") else None,
            },
            "unknowns": unknowns,
            "comparisons": comparisons,
            "receipts_latest": latest_recs,
            "receipts_all_count": len(receipts),
            "null_margins": null_margins,
            "history": [
                {"scenario_id": sid, "entries": entries}
                for sid, entries in sorted(history_by_scenario.items())
            ],
            "qualification": {
                "ladder": kq_ladder,
                "claims": fam_claims,
            },
            "provenance": calibration_meta,
            "timeline": {
                "commits": fam_commits,
                "beads": fam_beads,
            },
            "references": {
                "corpus": fam_corpus,
                "citations": [sanitize_public_prose(c) for c in (status.get("citations") or [])],
            },
        }
        # Only public examples from the same revision as the evidence.
        # Older revisions can have evidence for a family without a runnable input.
        if "example" in meta or "appliance" in meta:
            if "appliance" in meta:
                source = "data/kitchens/" + meta["appliance"]
                example = {"layout_only": True}
            else:
                stem, description = meta["example"]
                source = f"crates/fs-cli/tests/kitchen_wasm_parity/{stem}.request.json"
                example = {"description": description}
            filename = Path(source).name
            raw = reader.read_bytes(source)
            if raw is not None:
                try:
                    request = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"invalid JSON in {filename}: {exc}") from exc
                if "appliance" in meta:
                    if (not isinstance(request, dict) or "schema" in request or "operation" in request
                            or not request.get("assembly_id") or not isinstance(request.get("shell"), dict)
                            or not isinstance(request.get("fixtures"), list) or not request["fixtures"]):
                        raise RuntimeError(f"{filename} is not a standalone appliance assembly")
                elif not isinstance(request, dict) or request.get("schema") != "frankensim.kitchen_run_request.v1":
                    raise RuntimeError(f"{filename} is not a kitchen-run request")
                (out_dir / "examples").mkdir(exist_ok=True)
                (out_dir / "examples" / filename).write_bytes(raw)
                family_doc["example"] = {"filename": filename, **example}
        write_canonical_json(fam_dir / f"{fid}.json", family_doc)

        family_summaries.append(
            {
                "id": fid,
                "title": meta["title"],
                "section": meta["section"],
                "wave": meta["wave"],
                "badge": verdict["badge"],
                "label": verdict["label"],
                "has_red_refusal": verdict["has_red_refusal"],
                "refusal_codes": sorted({r["code"] for r in verdict["refusals"]}),
                "hand_authored_badge_overridden": verdict["hand_authored_badge_overridden"],
                "counts": verdict["counts"],
                "null_margins": null_margins,
                "limits_summary": limits_summary,
                "summary_derived": summary_derived,
                "unknowns_count": len(unknowns),
                "ladder": kq_ladder,
                "claim_gate": fam_claims[0]["gate"] if fam_claims else "ungated",
                "implementation_status": fam_claims[0]["implementation_status"] if fam_claims else "unimplemented",
            }
        )

    # Full-kitchen shift benchmarks (`data/kitchens/shifts/*.json` + `data/kitchens/grades/shifts/receipt.jsonl`).
    shift_files = [p for p in reader.list_files("data/kitchens/shifts") if p.endswith(".json")]
    shift_receipts = load_receipts_for_path(reader, "data/kitchens/grades/shifts/receipt.jsonl")
    shift_recs_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in shift_receipts:
        shift_recs_by_id[rec["scenario_id"]].append(rec)

    shifts: list[dict[str, Any]] = []
    for sp in shift_files:
        sdoc = reader.read_json(sp)
        if not isinstance(sdoc, dict):
            continue
        sid = str(sdoc.get("id") or Path(sp).stem)
        s_recs = latest_by_scenario(shift_recs_by_id.get(sid, []))
        s_verdict = judge_family(s_recs, sdoc)
        shifts.append(
            {
                "id": sid,
                "title": sanitize_public_prose(sdoc.get("title") or sid),
                "archetype": sanitize_public_prose(sdoc.get("archetype") or "Commercial Kitchen Shift"),
                "archetype_id": sdoc.get("archetype_id"),
                "meal_volume": sdoc.get("meal_volume"),
                "window_hours": sdoc.get("window_hours"),
                "badge": s_verdict["badge"],
                "label": s_verdict["label"],
                "verdict": s_verdict,
                "summary": sanitize_public_prose(sdoc.get("summary")),
                "metrics_snapshot": sdoc.get("metrics_snapshot") or {},
                "null_margins": summarize_null_margins(s_recs),
                "receipts": s_recs,
                "traces": sdoc.get("traces") or [],
            }
        )

    # Finalize global measure summary table (hardest first).
    measures_rows: list[dict[str, Any]] = []
    for bucket in global_measures.values():
        ratios = sorted(bucket.pop("ratios_loose"))
        bucket["median_ratio_loose"] = round_opt(ratios[len(ratios) // 2], 3) if ratios else None
        bucket["missed_by"] = dict(bucket["missed_by"].most_common())
        measures_rows.append(bucket)
    measures_rows.sort(key=lambda m: (m["strict_inside"] / max(m["graded"], 1), m["name"]))

    exemplars = build_exemplars_catalog(reader, out_dir, exemplars_root=exemplars_root)
    ex_badges = Counter(e["badge"] for e in exemplars)

    badge_counts = Counter(f["badge"] for f in family_summaries)
    totals = {
        "families_total": len(family_summaries),
        "families_inside": badge_counts.get("inside", 0),
        "families_mixed": badge_counts.get("mixed", 0),
        "families_off": badge_counts.get("off", 0),
        "families_ungraded": badge_counts.get("ungraded", 0),
        "families_with_refusals": sum(1 for f in family_summaries if f["has_red_refusal"]),
        "scenarios_graded": sum(f["counts"]["graded_scenarios"] for f in family_summaries),
        "scenarios_refused": sum(f["counts"]["refused_scenarios"] for f in family_summaries),
        "strict_inside": sum(f["counts"]["strict_inside"] for f in family_summaries),
        "strict_outside": sum(f["counts"]["strict_outside"] for f in family_summaries),
        "loose_inside": sum(f["counts"]["loose_inside"] for f in family_summaries),
        "loose_outside": sum(f["counts"]["loose_outside"] for f in family_summaries),
        "corpus_references": len([r for r in corpus_rows if r.get("status") != "absent-hunt"]),
        "corpus_absences": len(absence_rows),
        "shifts_total": len(shifts),
        "exemplars_total": len(exemplars),
        "exemplars_inside": ex_badges.get("inside", 0),
        "exemplars_mixed": ex_badges.get("mixed", 0),
        "exemplars_off": ex_badges.get("off", 0),
        "exemplars_ungraded": ex_badges.get("ungraded", 0),
    }

    beads_status = Counter(b["status"] for b in beads)
    sections_used = list(SECTIONS)
    for f in family_summaries:
        if f["section"] not in sections_used:
            sections_used.append(f["section"])
    site_index = {
        "schema": "frankensim-kitchen-explorer-index-v1",
        "site_url": SITE_URL,
        "disclaimer": DISCLAIMER,
        "source_mode": "fixture" if reader.fixture_dir is not None else "git",
        "ref": reader.ref or "fixture",
        "ref_sha": reader.ref_sha,
        "claims_source": "committed" if claims_doc is not None else "catalog-fallback",
        "sections": sections_used,
        "totals": totals,
        "null_summary": summarize_null_margins(all_receipt_entries),
        "measures": measures_rows,
        "families": family_summaries,
        "exemplars": exemplars,
        "shifts": [
            {
                "id": s["id"],
                "title": s["title"],
                "archetype": s["archetype"],
                "badge": s["badge"],
                "label": s["label"],
                "meal_volume": s["meal_volume"],
                "summary": s["summary"],
                "has_red_refusal": s["verdict"]["has_red_refusal"],
            }
            for s in shifts
        ],
        "beads_summary": {
            "total": len(beads),
            "by_status": dict(sorted(beads_status.items())),
        },
    }

    exemplars_doc = {
        "schema": "frankensim-kitchen-explorer-exemplars-v1",
        "disclaimer": DISCLAIMER,
        "ref_sha": reader.ref_sha,
        "exemplars": exemplars,
    }

    shifts_doc = {
        "schema": "frankensim-kitchen-explorer-shifts-v1",
        "disclaimer": DISCLAIMER,
        "ref_sha": reader.ref_sha,
        "shifts": shifts,
    }

    owner_beads = [b for b in beads if "kdt-epic" in b["labels"] or "kdt-root" in b["labels"]]
    decisions_out = {
        "schema": "frankensim-kitchen-explorer-decisions-v1",
        "disclaimer": DISCLAIMER,
        "about": sanitize_public_prose(decisions_doc.get("about")),
        "entries": [
            {
                "date": str(e.get("date") or ""),
                "kind": str(e.get("kind") or "ruling"),
                "title": sanitize_public_prose(e.get("title")),
                "decided": sanitize_public_prose(e.get("decided")),
                "why": sanitize_public_prose(e.get("why")),
                "effect": sanitize_public_prose(e.get("effect")),
                "refs": list(e.get("refs") or []),
            }
            for e in (decisions_doc.get("entries") or [])
            if isinstance(e, dict)
        ],
        "program_beads": owner_beads,
    }

    provenance_out = {
        "schema": "frankensim-kitchen-explorer-provenance-v1",
        "disclaimer": DISCLAIMER,
        "ref": reader.ref or "fixture",
        "ref_sha": reader.ref_sha,
        "families": global_provenance_rows,
        "corpus_absences": [
            {
                "case_id": row.get("case_id", ""),
                "formula": sanitize_public_prose(row.get("formula", "")),
                "source": sanitize_public_prose(row.get("source", "")),
                "license": sanitize_public_prose(row.get("license", "")),
            }
            for row in absence_rows
        ],
        "corpus_total": len(corpus_rows),
    }

    write_canonical_json(out_dir / "index.json", site_index)
    write_canonical_json(out_dir / "exemplars.json", exemplars_doc)
    write_canonical_json(out_dir / "shifts.json", shifts_doc)
    write_canonical_json(out_dir / "decisions.json", decisions_out)
    write_canonical_json(out_dir / "provenance.json", provenance_out)

    # Deterministic content-addressed manifest of every generated JSON file.
    manifest_files: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*.json")):
        if p.name == "manifest.json":
            continue
        rel = str(p.relative_to(out_dir)).replace("\\", "/")
        manifest_files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "schema": "frankensim-kitchen-explorer-manifest-v1",
        "disclaimer": DISCLAIMER,
        "ref": reader.ref or "fixture",
        "ref_sha": reader.ref_sha,
        "file_count": len(manifest_files),
        "files": manifest_files,
    }
    write_canonical_json(out_dir / "manifest.json", manifest)
    return site_index


def recompute_exemplar_scorecard(
    spec: dict[str, Any],
    scene3d: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None,
    *,
    has_thumbnail: bool = False,
) -> dict[str, Any]:
    """Recompute a canonical 3D exemplar's verification badge strictly from raw receipts."""
    ex_id = spec["id"]
    refusals: list[dict[str, str]] = []
    overridden = False

    geometry: dict[str, Any] | None = None
    geometry_ok = False
    if isinstance(scene3d, dict):
        tris = int(scene3d.get("triangle_count") or 0)
        budget = int(scene3d.get("max_triangle_budget") or 180_000)
        fx_count = len(scene3d.get("fixtures") or [])
        glb_hex = str(scene3d.get("glb_blake3_hex") or "")
        room = scene3d.get("room_shell") or {}
        geometry_ok = fx_count > 0 and 0 < tris <= budget and bool(BLAKE3_HEX_RE.match(glb_hex))
        if not geometry_ok:
            refusals.append(
                {
                    "code": "GeometryBudgetOrDigestFailed",
                    "detail": f"fixtures={fx_count}, tris={tris}/{budget}, valid_blake3={bool(BLAKE3_HEX_RE.match(glb_hex))}",
                }
            )
        geometry = {
            "fixture_count": fx_count,
            "triangle_count": tris,
            "max_triangle_budget": budget,
            "room_shell_m": {
                "width_m": round_opt(room.get("width_m"), 3),
                "depth_m": round_opt(room.get("depth_m"), 3),
                "ceiling_height_m": round_opt(room.get("ceiling_height_m"), 3),
            },
            "glb_blake3_hex": glb_hex if BLAKE3_HEX_RE.match(glb_hex) else None,
            "passed": geometry_ok,
        }

    conservation: dict[str, Any] | None = None
    collision: dict[str, Any] | None = None
    scenario_ok = False
    if isinstance(diagnostics, dict):
        g0 = diagnostics.get("g0_conservation") or {}
        col = diagnostics.get("zero_collision_audit") or {}
        mass_d = float(g0.get("max_mass_defect_rel", 1.0)) if is_finite_number(g0.get("max_mass_defect_rel")) else 1.0
        enth_d = float(g0.get("max_enthalpy_defect_rel", 1.0)) if is_finite_number(g0.get("max_enthalpy_defect_rel")) else 1.0
        elem_d = float(g0.get("max_elemental_defect_rel", 1.0)) if is_finite_number(g0.get("max_elemental_defect_rel")) else 1.0
        max_g0 = max(mass_d, enth_d, elem_d)
        gate_val = g0.get("epoch_transfer_gate") or g0.get("epoch_split_transfer_gate")
        g0_pass = max_g0 < EXEMPLAR_G0_LIMIT and gate_val == "pass"
        if not g0_pass:
            refusals.append(
                {
                    "code": "G0ConservationFailed",
                    "detail": f"max_defect_rel={max_g0:.3e} (limit {EXEMPLAR_G0_LIMIT:.0e}), gate={gate_val!r}",
                }
            )
            if gate_val == "pass":
                overridden = True

        max_pen = float(col.get("max_penetration_mm", 999.0)) if is_finite_number(col.get("max_penetration_mm")) else 999.0
        rom_v = int(col.get("joint_rom_violations", 999)) if isinstance(col.get("joint_rom_violations"), int) else 999
        skate_raw = col.get("max_stance_foot_skate_mm", col.get("max_foot_skate_mm", 999.0))
        skate = float(skate_raw) if is_finite_number(skate_raw) else 999.0
        col_pass = max_pen < EXEMPLAR_MAX_PENETRATION_MM and rom_v == 0 and skate < EXEMPLAR_MAX_FOOT_SKATE_MM
        if not col_pass:
            if max_pen >= EXEMPLAR_MAX_PENETRATION_MM:
                refusals.append(
                    {
                        "code": "CollisionPenetrationExceeded",
                        "detail": f"max_penetration_mm={max_pen:.3f} >= {EXEMPLAR_MAX_PENETRATION_MM:.1f} mm",
                    }
                )
            if rom_v != 0:
                refusals.append({"code": "JointRomViolation", "detail": f"joint_rom_violations={rom_v}"})
            if skate >= EXEMPLAR_MAX_FOOT_SKATE_MM:
                refusals.append(
                    {"code": "FootSkateExceeded", "detail": f"max_stance_foot_skate_mm={skate:.2f} >= 5.0 mm"}
                )
            if col.get("status") == "pass":
                overridden = True

        scenario_ok = g0_pass and col_pass
        conservation = {
            "max_mass_defect_rel": mass_d,
            "max_enthalpy_defect_rel": enth_d,
            "max_elemental_defect_rel": elem_d,
            "max_defect_rel": max_g0,
            "limit": EXEMPLAR_G0_LIMIT,
            "passed": g0_pass,
        }
        collision = {
            "max_penetration_mm": round_opt(max_pen, 4),
            "joint_rom_violations": rom_v,
            "max_stance_foot_skate_mm": round_opt(skate, 3),
            "min_clearance_mm": round_opt(col.get("min_clearance_mm"), 2),
            "passed": col_pass,
        }

    if geometry is None and diagnostics is None:
        badge_val = "ungraded"
    elif refusals:
        badge_val = "off"
    elif geometry_ok and scenario_ok:
        badge_val = "inside"
    elif geometry_ok and diagnostics is None:
        badge_val = "mixed"
    else:
        badge_val = "ungraded"

    return {
        "id": ex_id,
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "archetype_id": spec["archetype_id"],
        "studio_slug": spec["studio_slug"],
        "studio_href": f"../kitchen-studio/?exemplar={spec['studio_slug']}",
        "scenario_id": spec["scenario_id"],
        "summary": sanitize_public_prose(spec["summary"]),
        "badge": badge_val,
        "label": BADGE_LABELS.get(badge_val, BADGE_LABELS["ungraded"]),
        "has_red_refusal": len(refusals) > 0,
        "refusals": refusals,
        "hand_authored_status_overridden": overridden,
        "thumbnail": f"thumbs/{ex_id}_ortho_plan.png" if has_thumbnail else None,
        "geometry": geometry,
        "conservation": conservation,
        "collision": collision,
    }


def _read_optional_asset_bytes(reader: SourceReader, exemplars_root: Path | None, rel_path: str) -> bytes | None:
    if exemplars_root is not None:
        p = exemplars_root / rel_path
        return p.read_bytes() if p.is_file() else None
    return reader.read_bytes(rel_path)


def _read_optional_asset_json(reader: SourceReader, exemplars_root: Path | None, rel_path: str) -> Any | None:
    raw = _read_optional_asset_bytes(reader, exemplars_root, rel_path)
    if raw is None:
        return None
    return json.loads(raw.decode("utf-8"))


def build_exemplars_catalog(
    reader: SourceReader,
    out_dir: Path,
    *,
    exemplars_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Build all 5 canonical 3D exemplar scorecards strictly from committed/fixture/explicit receipts."""
    thumbs_dir = out_dir / "thumbs"
    cards: list[dict[str, Any]] = []
    for spec in CANONICAL_EXEMPLARS_CATALOG:
        ex_id = spec["id"]
        sid = spec["scenario_id"]
        scene3d = _read_optional_asset_json(
            reader, exemplars_root, f"assets/kitchens/exemplars/{ex_id}/{ex_id}.scene3d.v1.json"
        )
        diag = _read_optional_asset_json(
            reader, exemplars_root, f"scenarios/kitchen_exemplars/{sid}/diagnostics.json"
        )
        thumb_bytes = _read_optional_asset_bytes(
            reader, exemplars_root, f"assets/kitchens/exemplars/{ex_id}/{ex_id}_view1_ortho_plan.png"
        )
        has_thumb = False
        if thumb_bytes is not None and len(thumb_bytes) > 1000:
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            (thumbs_dir / f"{ex_id}_ortho_plan.png").write_bytes(thumb_bytes)
            has_thumb = True
        cards.append(recompute_exemplar_scorecard(spec, scene3d, diag, has_thumbnail=has_thumb))
    return cards


def write_canonical_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build apps/kitchen-explorer static verification JSON strictly from committed git state or a fixture directory.")
    ap.add_argument("--ref", default="origin/main", help="Committed git ref to read via `git show <ref>:<path>` (default: origin/main).")
    ap.add_argument("--fixture-dir", type=Path, default=None, help="Isolated fixture directory (skips git; for deterministic tests and offline previews).")
    ap.add_argument("--out", type=Path, default=APP_DIR / "data", help="Output directory for generated JSON data.")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT, help="Repository root for git show commands.")
    ap.add_argument("--exemplars-root", type=Path, default=None, help="Explicit opt-in root containing assets/kitchens/exemplars and scenarios/kitchen_exemplars (never read silently in git mode).")
    ap.add_argument("--require-claims", action="store_true", help="Exit non-zero if kitchen-claims.json is absent in the selected source.")
    args = ap.parse_args(argv)

    reader = SourceReader(repo=args.repo, ref=None if args.fixture_dir else args.ref, fixture_dir=args.fixture_dir)
    idx = build_site(reader, args.out, require_claims=args.require_claims, exemplars_root=args.exemplars_root)
    t = idx["totals"]
    print(
        f"kitchen-explorer built -> {args.out} ({idx['source_mode']}:{idx['ref_sha']}): "
        f"{t['families_total']} families (inside={t['families_inside']}, mixed={t['families_mixed']}, "
        f"off={t['families_off']}, ungraded={t['families_ungraded']}, refusals={t['families_with_refusals']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
