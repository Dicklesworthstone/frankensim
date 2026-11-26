"""Unified 67-asset commercial kitchen 3D equipment, cookware, utensil & food catalog (KM10.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..framework import assert_oem_clean, blake3_hex, canonical_json_dumps, load_equipment_dimensions
from ._common import AssetBuildSpec, build_and_export_single_asset
from .cold_and_support import COLD_AND_SUPPORT_SPECS
from .cookware_and_food import COOKWARE_AND_FOOD_SPECS
from .hot_line import HOT_LINE_SPECS

ALL_ASSET_SPECS: list[AssetBuildSpec] = [
    *HOT_LINE_SPECS,
    *COLD_AND_SUPPORT_SPECS,
    *COOKWARE_AND_FOOD_SPECS,
]

EQUIPMENT_CATALOG: dict[str, AssetBuildSpec] = {spec.archetype_id: spec for spec in ALL_ASSET_SPECS}


def build_asset(
    archetype_id: str,
    out_dir: Path,
    blend_dir: Path | None = None,
    specs_dir: Path | None = None,
) -> dict[str, Any]:
    """Build, audit, and export a single catalog asset by generic NSF-/ARCH- archetype ID."""
    equip_table = load_equipment_dimensions(specs_dir)
    if archetype_id not in EQUIPMENT_CATALOG:
        raise KeyError(f"Unknown catalog asset {archetype_id!r}")
    if archetype_id not in equip_table:
        raise KeyError(f"Archetype {archetype_id!r} missing from equipment_dimensions.tsv")
    return build_and_export_single_asset(
        EQUIPMENT_CATALOG[archetype_id], equip_table[archetype_id], out_dir, blend_dir
    )


def build_and_export_all(
    out_dir: Path,
    blend_dir: Path | None = None,
    specs_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministically build and export all 67 assets + canonical catalog_index.json."""
    equip_table = load_equipment_dimensions(specs_dir)
    records: list[dict[str, Any]] = []
    for spec in ALL_ASSET_SPECS:
        if spec.archetype_id not in equip_table:
            raise KeyError(f"Archetype {spec.archetype_id!r} missing from equipment_dimensions.tsv")
        rec = build_and_export_single_asset(spec, equip_table[spec.archetype_id], out_dir, blend_dir)
        records.append(rec)

    index_obj = {
        "schema_id": "fs.kitchen.equipment_catalog.v1",
        "schema_version": 1,
        "asset_count": len(records),
        "assets": records,
    }
    assert_oem_clean(index_obj, "catalog_index")
    index_json = canonical_json_dumps(index_obj)
    index_bytes = index_json.encode("utf-8")
    index_path = out_dir / "catalog_index.json"
    index_path.write_bytes(index_bytes)
    return {
        "index_path": index_path,
        "index_blake3_hex": blake3_hex(index_bytes),
        "asset_count": len(records),
        "records": records,
    }


__all__ = [
    "ALL_ASSET_SPECS",
    "COLD_AND_SUPPORT_SPECS",
    "COOKWARE_AND_FOOD_SPECS",
    "EQUIPMENT_CATALOG",
    "HOT_LINE_SPECS",
    "build_and_export_all",
    "build_asset",
]
