"""Headless Blender 5.3.0 Alpha E2E test suite for KM10.4 Exemplars #3 & #4.

Covers:
  - Exemplar #3: Fast-Casual Assembly-Line Kitchen (`fast_casual_1100`)
  - Exemplar #4: Michelin Fine-Dining Brigade Kitchen (`fine_dining_950`)

Run under RULE 1.1 caps (<= 4 threads, <= 60 s per exemplar):
    timeout 300 /Applications/Blender.app/Contents/MacOS/Blender \
        --background --threads 4 --python-exit-code 1 \
        --python tools/blender_kitchen/tests/test_fastcasual_and_finedining.py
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
from tools.blender_kitchen.scenes import build_fast_casual_1100, build_fine_dining_950

# Extra KM10.4 fast-casual / fine-dining brand guard beyond base EXTENDED_OEM_DENYLIST
KM104_EXTRA_OEM_TOKENS: tuple[str, ...] = ("chipotle", "cava", "sweetgreen", "panera")


def _assert_extended_oem_clean(obj: Any, path: str = "$") -> None:
    denylist = EXTENDED_OEM_DENYLIST + KM104_EXTRA_OEM_TOKENS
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


def _socket_ids(fx: dict[str, Any]) -> set[str]:
    return {s["socket_id"] for s in fx["sockets"]}


def main() -> None:
    t_total = time.monotonic()
    archetypes = load_archetypes()
    blend_dir = Path("/tmp/km10_4_blends")
    det_root = Path("/tmp/km10_4_determinism_check")

    results: dict[str, Any] = {}

    for name, builder, arch_id in (
        ("fast_casual_1100", build_fast_casual_1100, "ARCH-KITCHEN-FAST-CASUAL-1100"),
        ("fine_dining_950", build_fine_dining_950, "ARCH-KITCHEN-FINE-DINING-BRIGADE-950"),
    ):
        t0 = time.monotonic()
        out_dir = REPO_ROOT / "assets" / "kitchens" / "exemplars" / name
        r1 = builder(out_dir=out_dir, blend_dir=blend_dir, render_views=True)
        dt1 = time.monotonic() - t0
        assert dt1 <= 60.0, f"{name} build+render took {dt1:.2f}s (> 60s budget)"

        # Clean independent rebuild without rendering PNGs to prove bit-exact 2-run BLAKE3 determinism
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

        # 1-to-1 fixture_id parity between scene3d.v1 and .fsim.json
        s_ids = [f["fixture_id"] for f in scene3d["fixtures"]]
        f_ids = [f["fixture_id"] for f in fsim["fixtures"]]
        assert s_ids == f_ids, f"{name}: fixture parity mismatch"

        fx_by_id = {f["fixture_id"]: f for f in scene3d["fixtures"]}
        arch = archetypes[arch_id]

        if name == "fast_casual_1100":
            # Exact 46 in (1.168 m) exhibition grill aisle + exact 48 in (1.219 m) BOH prep corridor
            exhibition_aisle = (
                fx_by_id["griddle-48-1"]["world_aabb_m"]["min_m"][1]
                - fx_by_id["steamtable-hot-1"]["world_aabb_m"]["max_m"][1]
            )
            boh_corridor = (
                fx_by_id["preptable-boh-2"]["world_aabb_m"]["min_m"][1]
                - fx_by_id["preptable-boh-1"]["world_aabb_m"]["max_m"][1]
            )
            assert abs(exhibition_aisle - arch["min_aisle_clear_m"]) <= 0.002, (
                f"fast_casual exhibition aisle {exhibition_aisle:.4f} m != {arch['min_aisle_clear_m']}"
            )
            assert abs(boh_corridor - arch["primary_corridor_m"]) <= 0.002, (
                f"fast_casual BOH corridor {boh_corridor:.4f} m != {arch['primary_corridor_m']}"
            )
            # NFPA 96 Type I hood overhang >= 6 in (0.152 m) over left & right gas appliances
            hood_aabb = fx_by_id["hood-type1-fc"]["world_aabb_m"]
            left_overhang = fx_by_id["griddle-48-1"]["world_aabb_m"]["min_m"][0] - hood_aabb["min_m"][0]
            right_overhang = hood_aabb["max_m"][0] - fx_by_id["range-6b-1"]["world_aabb_m"]["max_m"][0]
            assert left_overhang >= 0.152 and right_overhang >= 0.152, (
                f"NFPA 96 hood overhang < 6 in: left={left_overhang:.3f}, right={right_overhang:.3f}"
            )
            # Front assembly line counter height & sneeze-guard clearance parity
            fl = meta["front_line_spec"]
            assert abs(fl["counter_height_m"] - 0.914) <= 1e-3
            assert abs(fl["sneeze_guard_clearance_m"] - 0.420) <= 1e-3
            assert abs(fl["sneeze_guard_top_m"] - 1.334) <= 1e-3
            # Verify utensil & speed-rack grasp sockets exist
            assert "pinch_grip_R" in _socket_ids(fx_by_id["knife-prep-1"])
            assert "pinch_grip_R" in _socket_ids(fx_by_id["knife-prep-2"])
            assert "claw_zone_L" in _socket_ids(fx_by_id["board-prep-1"])
            assert "grip_R" in _socket_ids(fx_by_id["grater-prep-1"])
            assert {"push_bar_L", "push_bar_R"}.issubset(_socket_ids(fx_by_id["speedrack-fc-1"]))

            geometry_checks = {
                "exhibition_aisle_m": round(exhibition_aisle, 4),
                "boh_prep_corridor_m": round(boh_corridor, 4),
                "hood_overhang_left_m": round(left_overhang, 4),
                "hood_overhang_right_m": round(right_overhang, 4),
                "front_counter_height_m": fl["counter_height_m"],
                "sneeze_guard_clearance_m": fl["sneeze_guard_clearance_m"],
            }
        else:
            # Fine-Dining Euro Island Suite: ALL 4 perimeter aisles >= 42 in (1.067 m)!
            west_aisle = (
                fx_by_id["range-saucier-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["combi-pastry-10pan"]["world_aabb_m"]["max_m"][0]
            )
            east_aisle_floor = (
                fx_by_id["reachin-retarder-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["induction-poisson-1"]["world_aabb_m"]["max_m"][0]
            )
            east_aisle_rack = (
                fx_by_id["reachin-retarder-1"]["world_aabb_m"]["min_m"][0]
                - fx_by_id["skillet-ptfe-14"]["world_aabb_m"]["max_m"][0]
            )
            south_aisle = (
                fx_by_id["range-saucier-1"]["world_aabb_m"]["min_m"][1]
                - fx_by_id["pass-table-1"]["world_aabb_m"]["max_m"][1]
            )
            north_aisle = (
                fx_by_id["reachin-retarder-1"]["world_aabb_m"]["min_m"][1]
                - fx_by_id["charbroiler-rotisseur-1"]["world_aabb_m"]["max_m"][1]
            )
            min_req = arch["min_aisle_clear_m"]
            for label, val in (
                ("west", west_aisle),
                ("east_floor", east_aisle_floor),
                ("east_rack", east_aisle_rack),
                ("south", south_aisle),
                ("north", north_aisle),
            ):
                assert val >= min_req - 1e-4, f"fine_dining {label} aisle {val:.4f} m < {min_req:.4f} m"

            # Dual plating-pass heatlamps mounted at exact 12 in (0.305 m) above 0.914 m pass deck
            pass_top_z = fx_by_id["pass-table-1"]["world_aabb_m"]["max_m"][2]
            for hl_id in ("heatlamp-pass-left", "heatlamp-pass-right"):
                hl_z = fx_by_id[hl_id]["world_aabb_m"]["min_m"][2]
                clearance = hl_z - pass_top_z
                assert abs(clearance - 0.305) <= 0.002, (
                    f"{hl_id} mount clearance {clearance:.4f} m != 0.305 m (12 in)"
                )

            # Verify cookware rack skillets + stockpot grasp sockets exist
            for sk_id in ("skillet-ci-8", "skillet-ss-10", "skillet-cs-12", "skillet-ptfe-14"):
                assert "grip_R" in _socket_ids(fx_by_id[sk_id]), f"Missing grip_R on {sk_id}"
            assert {"grip_L", "grip_R"}.issubset(_socket_ids(fx_by_id["stockpot-saucier-20qt"]))

            # Verify all 6 Michelin brigade stance anchors & radiative zoning metadata
            expected_brigade = {"saucier", "poissonnier", "rotisseur", "garde_manger", "pastry", "expediter"}
            assert set(meta["brigade_stance_anchors"].keys()) == expected_brigade
            rz = meta["radiative_zoning"]
            assert len(rz["shield_wall_bounds_m"]) == 6
            assert rz["shield_emissivity"] < 0.25

            geometry_checks = {
                "west_aisle_m": round(west_aisle, 4),
                "east_aisle_floor_m": round(east_aisle_floor, 4),
                "east_aisle_potrack_m": round(east_aisle_rack, 4),
                "south_aisle_m": round(south_aisle, 4),
                "north_aisle_m": round(north_aisle, 4),
                "pass_heatlamp_mount_m": round(
                    fx_by_id["heatlamp-pass-left"]["world_aabb_m"]["min_m"][2] - pass_top_z, 4
                ),
                "brigade_anchors": len(meta["brigade_stance_anchors"]),
            }

        results[name] = {
            **r1,
            "build_render_s": round(dt1, 3),
            "verts_checked": verts_checked,
            "determinism_two_run_match": True,
            "geometry_checks": geometry_checks,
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
