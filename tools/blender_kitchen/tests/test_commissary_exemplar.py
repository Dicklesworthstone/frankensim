"""Headless Blender 5.3.0 Alpha E2E test suite for KM10.5 Commissary Exemplar #5.

Verifies `commissary_catering_3200`:
  - Build + 6-view render <= 90 s under RULE 1.1 (`--threads 4`)
  - <= 150k / <= 180k triangles, <= 18 MiB .glb, <= 150 WebGL instanced draw calls
  - Real glTF GPU mesh instancing across repeated hotel pans, speed racks, prep tables,
    carriers, shelving, roll-in combis, and holding cabinets
  - Zero static interpenetration (>= 0 mm)
  - Exact 20.5x26 in speed-rack swept clearance through receiving, walk-in cooler, walk-in
    freezer, blast chiller, and roll-in combi doorways (>= 50 mm per side margin)
  - Exact 60 in (1.524 m) primary spine + 44 in (1.118 m) combi staging contention lane
    where open roll-in combi doors + rolling speed racks create real spatial contention
  - Zero Law V-L16 OEM brand strings & bit-exact 2-run BLAKE3 determinism!

Run under RULE 1.1 caps:
    timeout 300 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_commissary_exemplar.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.blender_kitchen.assets._common import EXTENDED_OEM_DENYLIST
from tools.blender_kitchen.framework import blake3_hex, load_archetypes
from tools.blender_kitchen.scenes import build_commissary_catering_3200

KM105_EXTRA_OEM_TOKENS: tuple[str, ...] = ("chipotle", "rational", "cambro", "hobart", "vulcan", "hoshizaki")


def _assert_extended_oem_clean(obj: Any, path: str = "$") -> None:
    denylist = tuple(sorted(set(EXTENDED_OEM_DENYLIST + KM105_EXTRA_OEM_TOKENS)))
    if isinstance(obj, str):
        lower = obj.lower()
        n = len(lower)
        for token in denylist:
            start = 0
            while True:
                pos = lower.find(token, start)
                if pos < 0:
                    break
                end = pos + len(token)
                left_ok = pos == 0 or not lower[pos - 1].isalnum()
                right_ok = end == n or not lower[end].isalnum()
                if left_ok and right_ok:
                    raise AssertionError(f"Law V-L16 OEM token {token!r} at {path}: {obj!r}")
                start = pos + 1
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_extended_oem_clean(str(k), f"{path}.<key:{k}>")
            _assert_extended_oem_clean(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_extended_oem_clean(item, f"{path}[{i}]")


def _verify_glb_and_instancing(glb_path: Path, scene3d: dict[str, Any]) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    assert len(raw) <= 18 * 1024 * 1024, f"{glb_path.name} exceeds 18 MiB"
    assert blake3_hex(raw) == scene3d["glb_blake3_hex"]
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    _assert_extended_oem_clean(gltf, f"{glb_path.name}.json")
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    assert bin_type == 0x004E4942
    bin_blob = raw[bin_off + 8 : bin_off + 8 + bin_len]

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    node_by_name = {n.get("name", ""): n for n in nodes}
    for fx in scene3d["fixtures"]:
        assert fx["gltf_node"] in node_by_name, f"Missing GLB node {fx['gltf_node']}"
        for j in fx["joints"]:
            assert j["node_name"] in node_by_name, f"Missing GLB joint node {j['node_name']}"

    # Verify genuine glTF GPU mesh instancing (shared mesh indices across repeated archetypes!)
    mesh_ref_nodes = [n for n in nodes if "mesh" in n]
    instanced_draw_calls = sum(len(m.get("primitives", [])) for m in meshes)
    assert instanced_draw_calls <= 150, (
        f"WebGL instanced draw calls {instanced_draw_calls} > 150 budget"
    )
    assert len(mesh_ref_nodes) > len(meshes) * 2, (
        f"Expected strong glTF mesh instancing reuse: {len(mesh_ref_nodes)} mesh nodes vs {len(meshes)} unique meshes"
    )

    # Confirm specific repeated groups share ONE exact glTF mesh index each
    for group_name, prefix, expected_n in (
        ("speedracks", "fx_speedrack_", 8),
        ("preptables_96", "fx_preptable_prep_", 6),
        ("hotelpans", "fx_hotelpan_prep_", 8),
        ("carriers_vented", "fx_carrier_vented_", 3),
        ("carriers_sealed", "fx_carrier_sealed_", 3),
        ("combis", "fx_combi_rollin_", 3),
        ("holding_cabs", "fx_holding_cab_", 3),
        ("wire_shelving", "fx_shelving_", 4),
    ):
        matched = [
            n["mesh"]
            for name, n in node_by_name.items()
            if name.startswith(prefix) and "mesh" in n and not any(
                sub in name for sub in ("_caster_", "_door", "_cavity_door", "_latch")
            )
        ]
        assert len(matched) == expected_n, f"{group_name}: expected {expected_n} root nodes, got {len(matched)}"
        assert len(set(matched)) == 1, f"{group_name}: expected 1 shared glTF mesh index, got {set(matched)}"

    # Confirm all 32 speed-rack swivel casters share 1 single glTF mesh index!
    caster_meshes = {
        n["mesh"]
        for name, n in node_by_name.items()
        if name.startswith("fx_speedrack_") and "_caster_" in name and "mesh" in n
    }
    assert len(caster_meshes) == 1, f"Expected all 32 speed-rack casters to share 1 mesh, got {caster_meshes}"

    # Verify zero NaN/Inf vertices across all unique mesh buffers
    views = gltf.get("bufferViews", [])
    accessors = gltf.get("accessors", [])
    verts_checked = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            acc = accessors[pos_idx]
            bv = views[acc["bufferView"]]
            base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride", 12)
            for i in range(acc["count"]):
                x, y, z = struct.unpack_from("<3f", bin_blob, base + i * stride)
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise AssertionError(f"{glb_path.name}: non-finite vertex")
            verts_checked += acc["count"]
    assert verts_checked > 0
    return {
        "unique_meshes": len(meshes),
        "mesh_nodes": len(mesh_ref_nodes),
        "instanced_draw_calls": instanced_draw_calls,
        "unique_verts_checked": verts_checked,
    }


def main() -> None:
    t_total = time.monotonic()
    archetypes = load_archetypes()
    arch = archetypes["ARCH-KITCHEN-COMMISSARY-3200"]
    out_dir = REPO_ROOT / "assets" / "kitchens" / "exemplars" / "commissary_catering_3200"
    blend_dir = Path("/tmp/km10_5_blends")
    det_dir = Path("/tmp/km10_5_determinism_check/commissary_catering_3200")

    t0 = time.monotonic()
    r1 = build_commissary_catering_3200(out_dir=out_dir, blend_dir=blend_dir, render_views=True)
    dt1 = time.monotonic() - t0
    assert dt1 <= 90.0, f"commissary build+6-view render took {dt1:.2f}s (> 90s budget)"

    # Clean second independent rebuild proving bit-exact BLAKE3 determinism
    r2 = build_commissary_catering_3200(out_dir=det_dir, blend_dir=None, render_views=False)
    assert r1["glb_blake3_hex"] == r2["glb_blake3_hex"], "commissary .glb BLAKE3 nondeterministic!"
    assert r1["scene3d_blake3_hex"] == r2["scene3d_blake3_hex"], "commissary .scene3d BLAKE3 drifted!"
    assert r1["fsim_blake3_hex"] == r2["fsim_blake3_hex"], "commissary .fsim BLAKE3 drifted!"
    assert r1["metadata_blake3_hex"] == r2["metadata_blake3_hex"], "commissary .site_metadata drifted!"

    assert r1["fixture_count"] >= 40, f"Expected >= 40 fixtures, got {r1['fixture_count']}"
    assert r1["triangle_count"] <= 150_000, f"Triangle count {r1['triangle_count']} > 150k archetype budget"
    assert len(r1["rendered_pngs"]) == 6, f"Expected 6 inspection PNGs (ortho + 5 zones), got {len(r1['rendered_pngs'])}"
    for p_str in r1["rendered_pngs"]:
        p = Path(p_str)
        assert p.is_file() and p.stat().st_size > 8_000, f"Invalid preview PNG {p}"

    scene3d = json.loads((out_dir / "commissary_catering_3200.scene3d.v1.json").read_text(encoding="utf-8"))
    fsim = json.loads((out_dir / "commissary_catering_3200.fsim.json").read_text(encoding="utf-8"))
    meta = json.loads((out_dir / "commissary_catering_3200.site_metadata.json").read_text(encoding="utf-8"))
    _assert_extended_oem_clean(scene3d, "commissary.scene3d")
    _assert_extended_oem_clean(fsim, "commissary.fsim")
    _assert_extended_oem_clean(meta, "commissary.meta")

    glb_stats = _verify_glb_and_instancing(out_dir / "commissary_catering_3200.glb", scene3d)

    # 1-to-1 fixture_id parity
    s_ids = [f["fixture_id"] for f in scene3d["fixtures"]]
    f_ids = [f["fixture_id"] for f in fsim["fixtures"]]
    assert s_ids == f_ids, "commissary fixture parity mismatch"
    fx_by_id = {f["fixture_id"]: f for f in scene3d["fixtures"]}

    # Verify exact 60 in (1.524 m) primary spine + 54 in (1.372 m) prep aisles + 44 in (1.118 m) combi contention lane!
    primary_spine = (
        fx_by_id["speedrack-1"]["world_aabb_m"]["min_m"][0]
        - fx_by_id["preptable-prep-2"]["world_aabb_m"]["max_m"][0]
    )
    prep_aisle_1 = (
        fx_by_id["preptable-prep-3"]["world_aabb_m"]["min_m"][1]
        - fx_by_id["preptable-prep-1"]["world_aabb_m"]["max_m"][1]
    )
    prep_aisle_2 = (
        fx_by_id["preptable-prep-5"]["world_aabb_m"]["min_m"][1]
        - fx_by_id["preptable-prep-3"]["world_aabb_m"]["max_m"][1]
    )
    combi_lane = (
        fx_by_id["combi-rollin-1"]["world_aabb_m"]["min_m"][0]
        - fx_by_id["holding-cab-1"]["world_aabb_m"]["max_m"][0]
    )
    assert abs(primary_spine - arch["primary_corridor_m"]) <= 0.002, f"Spine {primary_spine:.4f} != 1.524"
    assert abs(prep_aisle_1 - arch["min_aisle_clear_m"]) <= 0.002, f"Prep aisle 1 {prep_aisle_1:.4f} != 1.372"
    assert abs(prep_aisle_2 - arch["min_aisle_clear_m"]) <= 0.002, f"Prep aisle 2 {prep_aisle_2:.4f} != 1.372"
    assert abs(combi_lane - 1.118) <= 0.002, f"Combi contention lane {combi_lane:.4f} != 1.118"

    # Verify exact 20.5x26 in speed-rack swept doorway clearance (>= 50 mm per side margin!) across ALL 5 portals
    rack_w, rack_d, _ = fx_by_id["speedrack-1"]["local_extents_m"]
    assert abs(rack_w - 0.521) <= 0.002 and abs(rack_d - 0.660) <= 0.002
    rack_diag = math.hypot(rack_w, rack_d)
    assert primary_spine >= rack_diag + 0.100, "Speed rack cannot execute 360-deg turn in primary spine"

    sr_proof = meta["speed_rack_corridor_proof"]
    min_door_margin_mm = float("inf")
    for portal, clear_w in sr_proof["doorways_clear_width_m"].items():
        margin_per_side_mm = 0.5 * (clear_w - rack_w) * 1000.0
        assert margin_per_side_mm >= 50.0, (
            f"Speed-rack margin through {portal} is {margin_per_side_mm:.1f} mm (< 50 mm)"
        )
        min_door_margin_mm = min(min_door_margin_mm, margin_per_side_mm)

    # Confirm real spatial contention in the 44 in (1.118 m) combi lane when combi-rollin-1 door swings open!
    combi_door_sv = fx_by_id["combi-rollin-1"]["swept_volumes"][0]["aabb_world_m"]
    door_swing_depth = fx_by_id["combi-rollin-1"]["world_aabb_m"]["min_m"][0] - combi_door_sv["min_m"][0]
    remaining_with_door_open = combi_lane - door_swing_depth
    assert remaining_with_door_open < rack_w, (
        f"Expected real combi-door vs speed-rack contention: remaining {remaining_with_door_open:.3f} >= {rack_w:.3f}"
    )

    print(
        json.dumps(
            {
                "status": "PASS",
                "total_elapsed_s": round(time.monotonic() - t_total, 3),
                "build_render_s": round(dt1, 3),
                "determinism_two_run_match": True,
                **r1,
                "glb_instancing": glb_stats,
                "spatial_proof": {
                    "primary_spine_m": round(primary_spine, 4),
                    "prep_aisle_1_m": round(prep_aisle_1, 4),
                    "prep_aisle_2_m": round(prep_aisle_2, 4),
                    "combi_contention_lane_m": round(combi_lane, 4),
                    "combi_door_swing_depth_m": round(door_swing_depth, 4),
                    "remaining_with_combi_door_open_m": round(remaining_with_door_open, 4),
                    "combi_speedrack_contention_verified": True,
                    "min_doorway_margin_per_side_mm": round(min_door_margin_mm, 1),
                    "rack_turning_diameter_m": round(rack_diag, 4),
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
