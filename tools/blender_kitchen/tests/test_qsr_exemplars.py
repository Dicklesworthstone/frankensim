"""Headless Blender 5.3.0 Alpha E2E test suite for KM10.3 QSR Exemplars #1 & #2.

Run under RULE 1.1 caps (<= 4 threads, <= 60 s per exemplar):
    timeout 300 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_qsr_exemplars.py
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
from tools.blender_kitchen.scenes import build_freestanding_qsr_1450, build_mall_qsr_400


def _assert_extended_oem_clean(obj: Any, path: str = "$") -> None:
    if isinstance(obj, str):
        lower = obj.lower()
        n = len(lower)
        for token in EXTENDED_OEM_DENYLIST:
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


def _verify_glb_binary(glb_path: Path, scene3d: dict[str, Any]) -> int:
    raw = glb_path.read_bytes()
    assert len(raw) <= 15 * 1024 * 1024, f"{glb_path.name} exceeds 15 MiB"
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

    # Verify every fixture root & joint node exists in GLB and zero NaN vertices
    node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
    for fx in scene3d["fixtures"]:
        assert fx["gltf_node"] in node_names, f"Missing GLB node {fx['gltf_node']}"
        for j in fx["joints"]:
            assert j["node_name"] in node_names, f"Missing GLB joint node {j['node_name']}"

    views = gltf.get("bufferViews", [])
    accessors = gltf.get("accessors", [])
    checked = 0
    for mesh in gltf.get("meshes", []):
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
            checked += acc["count"]
    assert checked > 0
    return checked


def _aabb_overlap_3d(a: dict[str, list[float]], b: dict[str, list[float]]) -> bool:
    for k in range(3):
        if a["max_m"][k] <= b["min_m"][k] + 1e-4 or b["max_m"][k] <= a["min_m"][k] + 1e-4:
            return False
    return True


def main() -> None:
    t_total = time.monotonic()
    archetypes = load_archetypes()
    blend_dir = Path("/tmp/km10_3_blends")
    det_root = Path("/tmp/km10_3_determinism_check")

    results: dict[str, Any] = {}

    for name, builder, arch_id in (
        ("mall_qsr_400", build_mall_qsr_400, "ARCH-KITCHEN-MALL-QSR-400"),
        ("freestanding_qsr_1450", build_freestanding_qsr_1450, "ARCH-KITCHEN-FREESTANDING-QSR-1450"),
    ):
        t0 = time.monotonic()
        out_dir = REPO_ROOT / "assets" / "kitchens" / "exemplars" / name
        r1 = builder(out_dir=out_dir, blend_dir=blend_dir, render_views=True)
        dt1 = time.monotonic() - t0
        assert dt1 <= 60.0, f"{name} build+render took {dt1:.2f}s (> 60s budget)"

        # Clean independent rebuild without re-rendering PNGs to prove exact BLAKE3 determinism!
        r2 = builder(out_dir=det_root / name, blend_dir=None, render_views=False)
        assert r1["glb_blake3_hex"] == r2["glb_blake3_hex"], f"{name}.glb BLAKE3 nondeterministic!"
        assert r1["scene3d_blake3_hex"] == r2["scene3d_blake3_hex"], f"{name}.scene3d BLAKE3 drifted!"
        assert r1["fsim_blake3_hex"] == r2["fsim_blake3_hex"], f"{name}.fsim BLAKE3 drifted!"
        assert r1["metadata_blake3_hex"] == r2["metadata_blake3_hex"], f"{name}.site_metadata drifted!"

        assert r1["triangle_count"] <= 150_000
        assert len(r1["rendered_pngs"]) == 4
        for p_str in r1["rendered_pngs"]:
            p = Path(p_str)
            assert p.is_file() and p.stat().st_size > 8_000, f"Invalid preview PNG {p}"

        scene3d = json.loads((out_dir / f"{name}.scene3d.v1.json").read_text(encoding="utf-8"))
        fsim = json.loads((out_dir / f"{name}.fsim.json").read_text(encoding="utf-8"))
        meta = json.loads((out_dir / f"{name}.site_metadata.json").read_text(encoding="utf-8"))
        _assert_extended_oem_clean(scene3d, f"{name}.scene3d")
        _assert_extended_oem_clean(fsim, f"{name}.fsim")
        _assert_extended_oem_clean(meta, f"{name}.meta")
        verts_checked = _verify_glb_binary(out_dir / f"{name}.glb", scene3d)

        # Verify 1-to-1 fixture_id parity between scene3d and .fsim.json
        s_ids = [f["fixture_id"] for f in scene3d["fixtures"]]
        f_ids = [f["fixture_id"] for f in fsim["fixtures"]]
        assert s_ids == f_ids, f"{name}: fixture parity mismatch"

        fx_by_id = {f["fixture_id"]: f for f in scene3d["fixtures"]}
        arch = archetypes[arch_id]

        if name == "mall_qsr_400":
            # Exact cramped 38 in (0.965 m) cookline aisle between griddle-24-1 and undercounter-1!
            aisle_m = (
                fx_by_id["undercounter-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["griddle-24-1"]["world_aabb_m"]["max_m"][0]
            )
            assert abs(aisle_m - arch["min_aisle_clear_m"]) <= 0.002, (
                f"Mall QSR aisle {aisle_m:.4f} m drifted > 2 mm from {arch['min_aisle_clear_m']}"
            )
            # Confirm real tight-aisle door-swing conflict between combi-6pan-1 and undercounter-1!
            sv_combi = fx_by_id["combi-6pan-1"]["swept_volumes"][0]["aabb_world_m"]
            sv_uc = fx_by_id["undercounter-1"]["swept_volumes"][0]["aabb_world_m"]
            assert _aabb_overlap_3d(sv_combi, sv_uc), (
                "Expected tight-aisle door-swing conflict between combi-6pan-1 and undercounter-1"
            )
            aisle_info = {"cookline_aisle_m": round(aisle_m, 4), "door_conflict_verified": True}
        else:
            # Exact 44 in (1.118 m) dual cook aisles + 48 in (1.219 m) primary corridor!
            aisle_w = (
                fx_by_id["makeline-west-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["griddle-west-1"]["world_aabb_m"]["max_m"][0]
            )
            aisle_e = (
                fx_by_id["griddle-east-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["makeline-east-1"]["world_aabb_m"]["max_m"][0]
            )
            corridor = (
                fx_by_id["walkin-cooler-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["griddle-east-1"]["world_aabb_m"]["max_m"][0]
            )
            assert abs(aisle_w - arch["min_aisle_clear_m"]) <= 0.002
            assert abs(aisle_e - arch["min_aisle_clear_m"]) <= 0.002
            assert abs(corridor - arch["primary_corridor_m"]) <= 0.002
            aisle_info = {
                "cook_aisle_west_m": round(aisle_w, 4),
                "cook_aisle_east_m": round(aisle_e, 4),
                "primary_corridor_m": round(corridor, 4),
            }

        results[name] = {
            **r1,
            "build_render_s": round(dt1, 3),
            "verts_checked": verts_checked,
            "determinism_two_run_match": True,
            "aisles": aisle_info,
        }

    print(
        json.dumps(
            {
                "status": "PASS",
                "total_elapsed_s": round(time.monotonic() - t_total, 3),
                "exemplars": results,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
