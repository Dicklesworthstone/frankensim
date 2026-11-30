"""Shared Blender 5.3 architectural shell, placement, .fsim + scene3d exporter & 4-view renderer (KM10.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

from ..assets import EQUIPMENT_CATALOG
from ..assets._common import (
    AssetGeometry,
    EXTENDED_OEM_DENYLIST,
    add_four_legs,
    add_open_top_box_walls,
    box,
    create_extended_kitchen_materials,
    cyl_x,
    cyl_y,
    cyl_z,
    finalize_part,
    make_joint,
    make_socket,
    make_swept_local,
    make_thermal_slot,
    node_prefix,
)
from ..assets.cold_and_support import _build_hood_canopy, _build_walkin
from ..framework import (
    BLENDER_TO_GLTF_MATRIX,
    EXPORT_FRAME_GLTF_Y_UP,
    GLTF_TO_BLENDER_MATRIX,
    SCENE3D_SCHEMA_ID,
    SCENE3D_SCHEMA_VERSION,
    SOURCE_FRAME_BLENDER_Z_UP,
    assert_oem_clean,
    audit_mesh_object,
    blake3_hex,
    canonical_json_dumps,
    clear_scene,
    load_archetypes,
    load_equipment_dimensions,
    sha256_hex,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MATDB_KITCHEN_ROOT = REPO_ROOT / "data" / "matdb" / "kitchen-v1"


@dataclass
class FixturePlacement:
    """Single placed commercial kitchen fixture shared 1-to-1 by Blender, scene3d & .fsim."""

    fixture_id: str
    archetype_id: str
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float
    heating_source: str  # KM6.3 HeatingSourceKind string
    rated_power_w: float
    cavity_class: str | None = None
    circuit_id: str | None = None
    gas_header_id: str | None = None
    matdb_cards: dict[str, str] = field(default_factory=dict)  # role -> relative path under kitchen-v1/
    si_parameters: dict[str, float] = field(default_factory=dict)
    cavity_dims_mm: tuple[float, float, float] | None = None
    rack_pitch_mm: float | None = None
    hob_diameter_mm: float | None = None


def _build_handwash_sink(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Compact wall-mounted 17 in NSF handwashing sink with side splash guards."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Basin bowl + deck [0, 0.24] + backsplash & side splash guards reaching z = h
    add_open_top_box_walls(bm, 0.0, 0.0, 0.0, w, d, 0.22, wall=0.025, bottom=0.025, mat_index=0)
    box(bm, 0.0, d - 0.028, 0.22, w, d, h, mat_index=0)
    box(bm, 0.0, 0.06, 0.22, 0.014, d - 0.028, h, mat_index=0)
    box(bm, w - 0.014, 0.06, 0.22, w, d - 0.028, h, mat_index=0)
    # Gooseneck faucet spout
    cyl_z(bm, 0.5 * w, d - 0.055, 0.22, 0.36, 0.010, segments=8, mat_index=0)
    box(bm, 0.5 * w - 0.010, 0.14, 0.34, 0.5 * w + 0.010, d - 0.045, 0.36, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, -0.80)),
        make_socket("grip_R", "right_hand_grasp", (0.5 * w, d - 0.055, 0.26)),
    ]
    thermal = [make_thermal_slot("handwash_basin", "brushed_ss304", "handsink.water_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_commissary_walkin(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Large commissary walk-in (14x16 cooler w/ twin evaps + 48-pan racking, or 10x14 freezer) w/ 42 in door."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    wall_t = 0.102
    front_y = 0.075
    door_w, door_h = 1.067, 2.083  # Exact 42 in clear speed-rack doorway (>= 273 mm per side margin!)
    door_x0 = round(0.5 * (w - door_w), 3)

    bm = bmesh.new()
    box(bm, 0.0, front_y, 0.0, w, d, wall_t, mat_index=0)
    box(bm, 0.0, front_y, h - wall_t, w, d, h, mat_index=0)
    box(bm, 0.0, d - wall_t, wall_t, w, d, h - wall_t, mat_index=0)
    box(bm, 0.0, front_y, wall_t, wall_t, d - wall_t, h - wall_t, mat_index=0)
    box(bm, w - wall_t, front_y, wall_t, w, d - wall_t, h - wall_t, mat_index=0)
    box(bm, wall_t, front_y, wall_t, door_x0, front_y + wall_t, h - wall_t, mat_index=0)
    box(bm, door_x0 + door_w, front_y, wall_t, w - wall_t, front_y + wall_t, h - wall_t, mat_index=0)
    box(bm, door_x0, front_y, door_h, door_x0 + door_w, front_y + wall_t, h - wall_t, mat_index=0)

    # Twin ceiling evaporators for 14x16 cooler; high-capacity single/dual coil for 10x14 freezer
    evap_xs = (0.30 * w, 0.70 * w) if w >= 3.8 else (0.50 * w,)
    for ex in evap_xs:
        box(bm, ex - 0.50, d - 0.62, h - wall_t - 0.32, ex + 0.50, d - 0.18, h - wall_t - 0.04, mat_index=1)
    # Interior multi-tier 48-pan wire shelving runs along left/right & rear walls
    for sz in (0.30, 0.85, 1.40, 1.90):
        box(bm, wall_t + 0.04, front_y + 0.40, sz, wall_t + 0.58, d - wall_t - 0.20, sz + 0.025, mat_index=0)
        box(bm, w - wall_t - 0.58, front_y + 0.40, sz, w - wall_t - 0.04, d - wall_t - 0.20, sz + 0.025, mat_index=0)

    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["frost_evaporator"]], col)

    hinge_x = door_x0 + 0.03
    pivot = (hinge_x, front_y, wall_t + 0.5 * (door_h - wall_t))
    dh = door_h - wall_t
    bm_d = bmesh.new()
    box(bm_d, -0.03, -0.045, -0.5 * dh, door_w - 0.03, 0.0, 0.5 * dh, bevel=0.004, mat_index=0)
    box(bm_d, door_w - 0.12, -front_y, -0.08, door_w - 0.07, -0.045, 0.12, mat_index=1)
    cyl_y(bm_d, door_w - 0.11, 0.0, 0.035, 0.05, 0.026, segments=10, mat_index=2)
    dname = f"{p}_cam_door"
    dobj = finalize_part(
        dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"], mats["digital_led_green"]], col, pivot, root
    )

    strips = []
    joints = [make_joint("cam_lift_door", dname, "z", pivot, 0.0, math.radians(110.0), "walkin.door_open")]
    n_strips = 5
    sw = door_w / n_strips
    for idx in range(n_strips):
        spivot = (door_x0 + (idx + 0.5) * sw, front_y + wall_t + 0.015, door_h - 0.02)
        bm_s = bmesh.new()
        box(bm_s, -0.48 * sw, -0.004, -(dh - 0.06), 0.48 * sw, 0.004, 0.0, mat_index=0)
        sname = f"{p}_pvc_strip_{idx}"
        sobj = finalize_part(sname, bm_s, [mats["pvc_strip_clear"]], col, spivot, root)
        strips.append(sobj)
        joints.append(make_joint(f"pvc_strip_{idx}", sname, "x", spivot, -0.9, 0.9, f"walkin.strip_{idx}_rad"))

    swept = [
        make_swept_local(
            "walkin_door_swing", "door_swing", (door_x0, -door_w, wall_t), (door_x0 + door_w, front_y, door_h), door_w
        )
    ]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (door_x0 + door_w - 0.09, 0.005, 1.08)),
        make_socket("grip_R", "right_hand_grasp", (door_x0 + door_w - 0.09, 0.005, 1.08)),
        make_socket("stance_front", "stance_anchor", (door_x0 + 0.5 * door_w, -0.60, 0.0)),
        make_socket("rack_dock_interior", "rack_dock", (0.5 * w, 0.5 * d, wall_t)),
    ]
    thermal = [
        make_thermal_slot("evaporator_coil", "frost_evaporator", "walkin.coil_frost_mm"),
        make_thermal_slot("door_infiltration", "pvc_strip_clear", "walkin.infiltration_w"),
    ]
    return AssetGeometry(root, [dobj, *strips], joints, swept, sockets, thermal)


def _build_wire_shelving_48(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """48x24 in 4-tier commercial epoxy wire dry-storage shelving unit."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    for px in (0.02, w - 0.02):
        for py in (0.02, d - 0.02):
            cyl_z(bm, px, py, 0.0, h, 0.014, segments=8, mat_index=0)
    for sz in (0.20, 0.70, 1.20, 1.70):
        box(bm, 0.0, 0.0, sz, w, d, sz + 0.028, bevel=0.002, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_mid", "pan_seat", (0.5 * w, 0.5 * d, 0.728), (0.0, 0.0, 1.0)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_veg_prep_sink_48(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """48 in single-bowl commercial vegetable prep sink with right drainboard & faucet."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    add_four_legs(bm, w, d, work_z - 0.05, inset=0.055, radius=0.020)
    add_open_top_box_walls(bm, 0.0, 0.02, 0.58, 0.64, d - 0.06, work_z, 0.02, 0.02, mat_index=0)
    box(bm, 0.64, 0.0, work_z - 0.05, w, d, work_z, mat_index=0)
    box(bm, 0.0, d - 0.04, work_z, w, d, h, mat_index=0)
    cyl_z(bm, 0.32, d - 0.07, work_z + 0.08, h - 0.02, 0.012, segments=8, mat_index=0)
    box(bm, 0.305, 0.32, h - 0.04, 0.335, d - 0.06, h - 0.015, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (0.32, 0.34, work_z + 0.14)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_portion_scale_digi(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """NSF commercial washdown stainless digital staging/pack-out scale."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    box(bm, 0.0, 0.0, 0.0, w, d, 0.075, bevel=0.004, mat_index=0)
    box(bm, 0.015, 0.04, 0.075, w - 0.015, d - 0.02, h, bevel=0.003, mat_index=0)
    box(bm, 0.08, 0.0, 0.025, w - 0.08, 0.018, 0.062, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["digital_led_green"]], col)
    sockets = [make_socket("pan_seat_platter", "pan_seat", (0.5 * w, 0.5 * d, h), (0.0, 0.0, 1.0))]
    return AssetGeometry(root, [], [], [], sockets, [])


def _resolve_builder(archetype_id: str):
    if archetype_id in EQUIPMENT_CATALOG:
        return EQUIPMENT_CATALOG[archetype_id].builder
    if archetype_id in (
        "NSF-HOOD-TYPE1-CANOPY-144IN",
        "NSF-HOOD-TYPE1-CANOPY-168IN",
        "NSF-HOOD-TYPE1-CANOPY-288IN",
        "NSF-HOOD-TYPE1-ISLAND-144IN",
    ):
        return lambda s, m, c: _build_hood_canopy(s, m, c, type1=True)
    if archetype_id == "NSF-WALKIN-FREEZER-8X10":
        return _build_walkin
    if archetype_id in ("NSF-WALKIN-COOLER-14X16", "NSF-WALKIN-FREEZER-10X14"):
        return _build_commissary_walkin
    if archetype_id == "NSF-HANDWASH-SINK-WALL-17IN":
        return _build_handwash_sink
    if archetype_id == "NSF-WIRE-SHELVING-48IN":
        return _build_wire_shelving_48
    if archetype_id == "NSF-VEG-PREP-SINK-48IN":
        return _build_veg_prep_sink_48
    if archetype_id == "NSF-PORTION-SCALE-DIGI":
        return _build_portion_scale_digi
    raise KeyError(f"No 3D builder registered for archetype {archetype_id!r}")


def _matdb_card_blake3(rel_card: str) -> str:
    """Compute real BLAKE3 digest over data/matdb/kitchen-v1/<rel_card>/manifest.tsv."""
    path = MATDB_KITCHEN_ROOT / rel_card / "manifest.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"KM0.3/KM0.4 matdb card missing: {path}")
    return blake3_hex(path.read_bytes())


def _local_to_world(x_m: float, y_m: float, z_m: float, yaw_rad: float, pt: tuple[float, float, float]) -> list[float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return [x_m + c * pt[0] - s * pt[1], y_m + s * pt[0] + c * pt[1], z_m + pt[2]]


def _world_aabb(x_m: float, y_m: float, z_m: float, yaw_rad: float, w: float, d: float, h: float) -> dict[str, list[float]]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    corners = (
        (x_m, y_m),
        (x_m + c * w, y_m + s * w),
        (x_m + c * w - s * d, y_m + s * w + c * d),
        (x_m - s * d, y_m + c * d),
    )
    return {
        "min_m": [min(p[0] for p in corners), min(p[1] for p in corners), z_m],
        "max_m": [max(p[0] for p in corners), max(p[1] for p in corners), z_m + h],
    }


def _transform_local_aabb(
    x_m: float, y_m: float, z_m: float, yaw_rad: float, mn: list[float], mx: list[float]
) -> dict[str, list[float]]:
    pts = [
        _local_to_world(x_m, y_m, z_m, yaw_rad, (lx, ly, lz))
        for lx in (mn[0], mx[0])
        for ly in (mn[1], mx[1])
        for lz in (mn[2], mx[2])
    ]
    return {
        "min_m": [min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts)],
        "max_m": [max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)],
    }


def _obb_corners_2d(x_m: float, y_m: float, yaw_rad: float, w: float, d: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return [
        (x_m, y_m),
        (x_m + c * w, y_m + s * w),
        (x_m + c * w - s * d, y_m + s * w + c * d),
        (x_m - s * d, y_m + c * d),
    ]


def _sat_2d_overlap(
    poly_a: list[tuple[float, float]],
    yaw_a: float,
    poly_b: list[tuple[float, float]],
    yaw_b: float,
    eps: float = 1e-4,
) -> bool:
    axes = [
        (math.cos(yaw_a), math.sin(yaw_a)),
        (-math.sin(yaw_a), math.cos(yaw_a)),
        (math.cos(yaw_b), math.sin(yaw_b)),
        (-math.sin(yaw_b), math.cos(yaw_b)),
    ]
    for ax, ay in axes:
        pa = [p[0] * ax + p[1] * ay for p in poly_a]
        pb = [p[0] * ax + p[1] * ay for p in poly_b]
        if max(pa) <= min(pb) + eps or max(pb) <= min(pa) + eps:
            return False
    return True


def assert_zero_static_overlaps(fixtures_manifest: list[dict[str, Any]], room: dict[str, float]) -> None:
    """Exact 2D SAT OBB + Z-interval zero-overlap + swept-volume + room-shell containment gate."""
    eps = 1e-4
    rw, rd, rh = room["width_m"], room["depth_m"], room["ceiling_height_m"]
    for fx in fixtures_manifest:
        mn, mx = fx["world_aabb_m"]["min_m"], fx["world_aabb_m"]["max_m"]
        if mn[0] < -eps or mn[1] < -eps or mn[2] < -eps or mx[0] > rw + eps or mx[1] > rd + eps or mx[2] > rh + eps:
            raise ValueError(f"Fixture {fx['fixture_id']} breaches room bounds: {mn}..{mx} vs {(rw, rd, rh)}")
    for i in range(len(fixtures_manifest)):
        a = fixtures_manifest[i]
        pa, ea = a["pose"], a["local_extents_m"]
        za0, za1 = pa["z_m"], pa["z_m"] + ea[2]
        poly_a = _obb_corners_2d(pa["x_m"], pa["y_m"], pa["yaw_rad"], ea[0], ea[1])
        for j in range(i + 1, len(fixtures_manifest)):
            b = fixtures_manifest[j]
            pb, eb = b["pose"], b["local_extents_m"]
            zb0, zb1 = pb["z_m"], pb["z_m"] + eb[2]
            if za1 <= zb0 + eps or zb1 <= za0 + eps:
                continue
            poly_b = _obb_corners_2d(pb["x_m"], pb["y_m"], pb["yaw_rad"], eb[0], eb[1])
            if _sat_2d_overlap(poly_a, pa["yaw_rad"], poly_b, pb["yaw_rad"], eps):
                raise ValueError(f"Static OBB overlap between {a['fixture_id']} and {b['fixture_id']}")
    # Dynamic swept-volume clearance parity with crates/fs-scenario/src/scene3d.rs:872-895
    for fx in fixtures_manifest:
        for sv in fx.get("swept_volumes", []):
            sa = sv["aabb_world_m"]
            smn, smx = sa["min_m"], sa["max_m"]
            if (
                smn[0] < -eps
                or smn[1] < -eps
                or smn[2] < -eps
                or smx[0] > rw + eps
                or smx[1] > rd + eps
                or smx[2] > rh + eps
            ):
                raise ValueError(
                    f"Swept volume {sv['volume_id']} on {fx['fixture_id']} breaches room bounds: {smn}..{smx}"
                )
            poly_sv = [(smn[0], smn[1]), (smx[0], smn[1]), (smx[0], smx[1]), (smn[0], smx[1])]
            for other in fixtures_manifest:
                if other["fixture_id"] == fx["fixture_id"]:
                    continue
                po, eo = other["pose"], other["local_extents_m"]
                zo0, zo1 = po["z_m"], po["z_m"] + eo[2]
                if smx[2] <= zo0 + eps or zo1 <= smn[2] + eps:
                    continue
                poly_o = _obb_corners_2d(po["x_m"], po["y_m"], po["yaw_rad"], eo[0], eo[1])
                if _sat_2d_overlap(poly_sv, 0.0, poly_o, po["yaw_rad"], eps):
                    raise ValueError(
                        f"SWEPT_VOLUME_OBSTRUCTED: {fx['fixture_id']}.{sv['volume_id']} intersects {other['fixture_id']}"
                    )


def build_architectural_shell(
    room_w: float,
    room_d: float,
    room_h: float,
    mats: dict[str, Any],
    col: Any,
    stainless_cladding_zones: list[tuple[float, float, float, float, float, float]],
    equipment_stands: list[tuple[float, float, float, float, float, float]],
    service_counters: list[dict[str, Any]],
    floor_drains: list[tuple[float, float]],
    mua_diffusers: list[dict[str, Any]],
    breaker_panel: dict[str, Any],
    gas_drop: dict[str, Any],
    openings: list[dict[str, Any]],
) -> tuple[list[Any], Any]:
    """Build detailed commercial kitchen shell: quarry floor, FRP/SS walls, utilities, counters, ceiling."""
    wall_t = 0.14
    slab_t = 0.12
    objs: list[Any] = []

    # 1. Quarry-tile floor slab + recessed stainless floor drains
    bm_floor = bmesh.new()
    box(bm_floor, -wall_t, -wall_t, -slab_t, room_w + wall_t, room_d + wall_t, 0.0, mat_index=0)
    for dx, dy in floor_drains:
        box(bm_floor, dx - 0.15, dy - 0.15, 0.0, dx + 0.15, dy + 0.15, 0.004, mat_index=1)
    objs.append(finalize_part("arch_floor_quarry_tile", bm_floor, [mats["quarry_tile_floor"], mats["brushed_ss304"]], col))

    # 2. Exterior/partition FRP walls + sanitary cove base + stainless hot-line cladding
    bm_walls = bmesh.new()
    # South wall (y in [-wall_t, 0])
    box(bm_walls, -wall_t, -wall_t, 0.0, room_w + wall_t, 0.0, room_h, mat_index=0)
    # West wall (x in [-wall_t, 0])
    box(bm_walls, -wall_t, 0.0, 0.0, 0.0, room_d, room_h, mat_index=0)
    # East wall (x in [room_w, room_w + wall_t])
    box(bm_walls, room_w, 0.0, 0.0, room_w + wall_t, room_d, room_h, mat_index=0)
    # North front wall header above service pass opening (low knee wall + header beam)
    box(bm_walls, -wall_t, room_d, 0.0, room_w + wall_t, room_d + wall_t, 0.95, mat_index=0)
    box(bm_walls, -wall_t, room_d, 2.20, room_w + wall_t, room_d + wall_t, room_h, mat_index=0)
    # Stainless wall cladding zones behind hot cooking lines (sits inside wall thickness to avoid stealing floor!)
    for x0, y0, z0, x1, y1, z1 in stainless_cladding_zones:
        box(bm_walls, x0, y0, z0, x1, y1, z1, mat_index=1)
    # Door / drive-thru window visual trim frames
    for op in openings:
        ox0, oy0, oz0, ox1, oy1, oz1 = op["bounds"]
        mat_idx = 2 if op.get("glass") else 1
        box(bm_walls, ox0, oy0, oz0, ox1, oy1, oz1, mat_index=mat_idx)
    objs.append(
        finalize_part(
            "arch_walls_frp_and_ss",
            bm_walls,
            [mats["frp_wall_panel"], mats["stainless_backsplash"], mats["tempered_oven_glass"]],
            col,
        )
    )

    # 3. Heavy-duty stainless equipment stands beneath countertop hot appliances + service counters
    bm_mill = bmesh.new()
    for sx0, sy0, sz0, sx1, sy1, sz1 in equipment_stands:
        # Solid top deck + 4 corner legs + lower shelf (exact z0=0..sz1, zero floating!)
        box(bm_mill, sx0, sy0, sz1 - 0.045, sx1, sy1, sz1, bevel=0.003, mat_index=0)
        box(bm_mill, sx0 + 0.04, sy0 + 0.04, 0.16, sx1 - 0.04, sy1 - 0.04, 0.19, mat_index=0)
        for lx in (sx0 + 0.05, sx1 - 0.05):
            for ly in (sy0 + 0.05, sy1 - 0.05):
                cyl_z(bm_mill, lx, ly, sz0, sz1 - 0.045, 0.022, segments=8, mat_index=0)
    for ctr in service_counters:
        cx0, cy0, cz0, cx1, cy1, cz1 = ctr["bounds"]
        box(bm_mill, cx0, cy0, cz0, cx1, cy1, cz1, bevel=0.005, mat_index=0)
        if ctr.get("sneeze_guard"):
            box(bm_mill, cx0 + 0.08, cy1 - 0.08, cz1, cx1 - 0.08, cy1 - 0.065, cz1 + 0.42, mat_index=1)
    if len(bm_mill.verts) > 0:
        objs.append(finalize_part("arch_stands_and_counters", bm_mill, [mats["brushed_ss304"], mats["tempered_oven_glass"]], col))
    else:
        bm_mill.free()

    # 4. Utility drops: 208V breaker panel, NG gas manifold header + pipe drops, ceiling MUA supply diffusers
    bm_util = bmesh.new()
    bx0, by0, bz0, bx1, by1, bz1 = breaker_panel["bounds"]
    box(bm_util, bx0, by0, bz0, bx1, by1, bz1, bevel=0.004, mat_index=0)
    gx0, gy0, gz0, gx1, gy1, gz1 = gas_drop["bounds"]
    box(bm_util, gx0, gy0, gz0, gx1, gy1, gz1, mat_index=1)
    for diff in mua_diffusers:
        mx, my, mz = diff["pos_m"]
        box(bm_util, mx - 0.25, my - 0.25, mz - 0.04, mx + 0.25, my + 0.25, mz, mat_index=2)
    objs.append(
        finalize_part(
            "arch_utilities_and_mua",
            bm_util,
            [mats["polymer_handle_dark"], mats["brass_valve"], mats["brushed_ss304"]],
            col,
        )
    )

    # 5. Ceiling slab (separate object so top-down orthographic plan view can hide it cleanly!)
    bm_ceil = bmesh.new()
    box(bm_ceil, -wall_t, -wall_t, room_h, room_w + wall_t, room_d + wall_t, room_h + slab_t, mat_index=0)
    ceil_obj = finalize_part("arch_ceiling_slab", bm_ceil, [mats["ceiling_acoustic_washable"]], col)
    objs.append(ceil_obj)
    return objs, ceil_obj


def render_four_angle_views(
    out_dir: Path,
    scene_id: str,
    room_w: float,
    room_d: float,
    room_h: float,
    ceil_obj: Any,
    interior_views: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
) -> list[Path]:
    """Render 1 top-down orthographic plan + 3 interior perspective inspection PNGs."""
    scene = bpy.context.scene
    col = bpy.data.collections.new(f"{scene_id}_render_rig")
    scene.collection.children.link(col)

    # Studio lighting (balanced for crisp stainless speculars without highlight blowout)
    for idx, (lx, ly, lz, energy) in enumerate(
        (
            (0.30 * room_w, 0.30 * room_d, room_h - 0.12, 480.0),
            (0.70 * room_w, 0.30 * room_d, room_h - 0.12, 480.0),
            (0.30 * room_w, 0.72 * room_d, room_h - 0.12, 480.0),
            (0.70 * room_w, 0.72 * room_d, room_h - 0.12, 480.0),
        )
    ):
        ld = bpy.data.lights.new(name=f"led_{idx}", type="AREA")
        ld.energy = energy
        ld.size = 1.8
        lo = bpy.data.objects.new(name=f"led_{idx}", object_data=ld)
        lo.location = (lx, ly, lz)
        col.objects.link(lo)

    world = bpy.data.worlds.new(name=f"{scene_id}_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.30, 0.32, 0.34, 1.0)
        bg.inputs["Strength"].default_value = 0.55
    scene.world = world

    available = [item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items]
    scene.render.engine = "BLENDER_WORKBENCH" if "BLENDER_WORKBENCH" in available else available[0]
    scene.render.resolution_x = 768
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new(name="inspect_cam")
    cam_obj = bpy.data.objects.new(name="inspect_cam", object_data=cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    rendered: list[Path] = []

    # View 1: Top-down orthographic plan (hide ceiling so entire floorplan is readable!)
    ceil_obj.hide_render = True
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(room_w * 1.15, room_d * 1.15 * (768.0 / 512.0))
    if room_d > room_w:
        cam_data.ortho_scale = max(room_d * 1.12 * (768.0 / 512.0), room_w * 1.15)
        # Rotate camera 90 deg so long kitchen axis runs horizontally across 768x512 frame!
        cam_data.ortho_scale = max(room_d * 1.12, room_w * 1.12 * (768.0 / 512.0))
        cam_obj.location = (0.5 * room_w, 0.5 * room_d, room_h + 6.0)
        cam_obj.rotation_euler = (0.0, 0.0, -math.pi * 0.5)
    else:
        cam_obj.location = (0.5 * room_w, 0.5 * room_d, room_h + 6.0)
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    p_ortho = out_dir / f"{scene_id}_view1_ortho_plan.png"
    scene.render.filepath = str(p_ortho)
    bpy.ops.render.render(write_still=True)
    rendered.append(p_ortho)
    ceil_obj.hide_render = False

    # Views 2-4: Interior perspectives
    cam_data.type = "PERSP"
    cam_data.lens = 20.0
    for tag, pos, tgt in interior_views:
        cam_obj.location = Vector(pos)
        cam_obj.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        p_persp = out_dir / f"{scene_id}_{tag}.png"
        scene.render.filepath = str(p_persp)
        bpy.ops.render.render(write_still=True)
        rendered.append(p_persp)

    return rendered


def _canonicalize_mesh_triangulation(obj: Any) -> None:
    """Eliminate Blender BEAUTY-ngon pointer tie-break jitter on coplanar cylinder caps."""
    mesh = obj.data
    if mesh is None or not hasattr(mesh, "polygons"):
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=1e-2,
        use_dissolve_boundaries=False,
        verts=list(bm.verts),
        edges=list(bm.edges),
        delimit={"MATERIAL"},
    )
    bm.faces.ensure_lookup_table()
    non_convex: list[Any] = []
    for f in list(bm.faces):
        if len(f.verts) <= 3:
            continue
        verts = list(f.verts)
        normal = f.normal.copy()
        n = len(verts)
        min_i = min(
            range(n),
            key=lambda i: (round(verts[i].co.x, 6), round(verts[i].co.y, 6), round(verts[i].co.z, 6)),
        )
        verts = verts[min_i:] + verts[:min_i]
        is_convex = normal.length > 1e-9
        if is_convex:
            for k in range(n):
                e1 = verts[(k + 1) % n].co - verts[k].co
                e2 = verts[(k + 2) % n].co - verts[(k + 1) % n].co
                if e1.cross(e2).dot(normal) < -1e-7:
                    is_convex = False
                    break
        if is_convex:
            mat_idx = f.material_index
            bm.faces.remove(f)
            for k in range(1, n - 1):
                tri = bm.faces.new((verts[0], verts[k], verts[k + 1]))
                tri.material_index = mat_idx
        else:
            non_convex.append(f)
    if non_convex:
        bmesh.ops.triangulate(bm, faces=non_convex, quad_method="FIXED", ngon_method="CLIP")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    vert_order = sorted(
        bm.verts, key=lambda v: (round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6))
    )
    vert_rank = {v: i for i, v in enumerate(vert_order)}
    bm.verts.sort(key=lambda v: vert_rank[v])
    bm.verts.index_update()
    face_order = sorted(
        bm.faces,
        key=lambda f: (f.material_index, tuple(sorted(v.index for v in f.verts))),
    )
    face_rank = {f: i for i, f in enumerate(face_order)}
    bm.faces.sort(key=lambda f: face_rank[f])
    bm.faces.index_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.validate(verbose=False)
    mesh.update()


def _instancing_part_key(archetype_id: str, suffix: str) -> tuple[str, str]:
    """Group repeated identical subparts (casters, PVC strip blades) onto 1 shared glTF mesh."""
    if suffix.startswith("_caster_"):
        return (archetype_id, "_caster_shared")
    if suffix.startswith("_pvc_strip_"):
        return (archetype_id, "_pvc_strip_shared")
    return (archetype_id, suffix)


def build_and_export_exemplar(
    scene_id: str,
    archetype_id: str,
    placements: list[FixturePlacement],
    shell_cfg: dict[str, Any],
    fsim_cfg: dict[str, Any],
    site_metadata: dict[str, Any],
    interior_views: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    out_dir: Path,
    blend_dir: Path | None = None,
    render_views: bool = True,
    canonicalize_caps: bool = False,
    enable_instancing: bool = False,
) -> dict[str, Any]:
    """Build complete 3D exemplar, verify zero overlaps, export .glb + scene3d.v1 + .fsim.json + PNGs."""
    clear_scene()
    archetypes = load_archetypes()
    equip_table = load_equipment_dimensions()
    arch = archetypes[archetype_id]
    room_w = float(arch["width_m"])
    room_d = float(arch["depth_m"])
    room_h = float(arch["ceiling_height_m"])
    max_tris = int(arch["max_scene_triangles"])

    mats = create_extended_kitchen_materials()
    col = bpy.data.collections.new(scene_id)
    bpy.context.scene.collection.children.link(col)

    arch_objs, ceil_obj = build_architectural_shell(
        room_w,
        room_d,
        room_h,
        mats,
        col,
        stainless_cladding_zones=shell_cfg["stainless_cladding_zones"],
        equipment_stands=shell_cfg["equipment_stands"],
        service_counters=shell_cfg["service_counters"],
        floor_drains=shell_cfg["floor_drains"],
        mua_diffusers=shell_cfg["mua_diffusers"],
        breaker_panel=shell_cfg["breaker_panel"],
        gas_drop=shell_cfg["gas_drop"],
        openings=shell_cfg["openings"],
    )

    if canonicalize_caps:
        for obj in arch_objs:
            _canonicalize_mesh_triangulation(obj)

    all_audits = [audit_mesh_object(o) for o in arch_objs]
    scene3d_fixtures: list[dict[str, Any]] = []
    fsim_fixtures: list[dict[str, Any]] = []
    mesh_instance_cache: dict[tuple[str, str], Any] = {}

    for pl in placements:
        dim = equip_table[pl.archetype_id]
        builder = _resolve_builder(pl.archetype_id)
        geom = builder(dim, mats, col)

        # Rename root & articulated child nodes uniquely per fixture_id (zero glTF name collisions!)
        unique_root = f"fx_{pl.fixture_id.replace('-', '_')}"
        old_prefix = geom.root_object.name
        geom.root_object.name = unique_root
        geom.root_object.location = (pl.x_m, pl.y_m, pl.z_m)
        geom.root_object.rotation_euler = (0.0, 0.0, pl.yaw_rad)

        part_suffixes: list[tuple[Any, str]] = [(geom.root_object, "")]
        rename_map = {old_prefix: unique_root}
        for child in geom.child_objects:
            suffix = child.name[len(old_prefix) :] if child.name.startswith(old_prefix) else f"_{child.name}"
            new_child = f"{unique_root}{suffix}"
            rename_map[child.name] = new_child
            child.name = new_child
            part_suffixes.append((child, suffix))

        if enable_instancing:
            for obj, suffix in part_suffixes:
                key = _instancing_part_key(pl.archetype_id, suffix)
                cached = mesh_instance_cache.get(key)
                if cached is None:
                    if canonicalize_caps:
                        _canonicalize_mesh_triangulation(obj)
                    mesh_instance_cache[key] = obj.data
                else:
                    old_mesh = obj.data
                    obj.data = cached
                    if old_mesh is not None and old_mesh != cached and old_mesh.users == 0:
                        bpy.data.meshes.remove(old_mesh)
        elif canonicalize_caps:
            for obj, _ in part_suffixes:
                _canonicalize_mesh_triangulation(obj)

        bpy.context.view_layer.update()
        fx_audits = [audit_mesh_object(o) for o in [geom.root_object, *geom.child_objects]]
        for rep in fx_audits:
            if not rep.is_watertight:
                raise ValueError(f"{scene_id}/{pl.fixture_id}/{rep.object_name} not watertight")
            if not rep.has_outward_normals:
                raise ValueError(f"{scene_id}/{pl.fixture_id}/{rep.object_name} inverted normals")
        all_audits.extend(fx_audits)
        fx_tris = sum(a.triangle_count for a in fx_audits)

        w, d, h = float(dim["width_m"]), float(dim["depth_m"]), float(dim["height_m"])
        world_aabb = _world_aabb(pl.x_m, pl.y_m, pl.z_m, pl.yaw_rad, w, d, h)

        swept_world = [
            {
                "volume_id": sv["volume_id"],
                "kind": sv["kind"],
                "aabb_world_m": _transform_local_aabb(
                    pl.x_m, pl.y_m, pl.z_m, pl.yaw_rad, sv["min_local"], sv["max_local"]
                ),
                "clearance_required_m": sv["clearance_required_m"],
            }
            for sv in geom.swept_volumes_local
        ]
        joints_renamed = [
            {
                **j,
                "node_name": rename_map.get(j["node_name"], j["node_name"]),
                "bound_signal": f"{pl.fixture_id}.{j['joint_id']}",
            }
            for j in geom.joints
        ]
        thermal_renamed = [
            {
                **t,
                "bound_channel": f"{pl.fixture_id}.{t['slot_id']}",
            }
            for t in geom.thermal_slots
        ]

        scene3d_fixtures.append(
            {
                "fixture_id": pl.fixture_id,
                "archetype_id": pl.archetype_id,
                "gltf_node": unique_root,
                "pose": {"x_m": pl.x_m, "y_m": pl.y_m, "z_m": pl.z_m, "yaw_rad": pl.yaw_rad},
                "local_extents_m": [w, d, h],
                "world_aabb_m": world_aabb,
                "swept_volumes": swept_world,
                "joints": joints_renamed,
                "sockets": geom.sockets,
                "thermal_slots": thermal_renamed,
                "triangle_count": fx_tris,
            }
        )

        # Resolve real BLAKE3 digests for every referenced KM0.3/KM0.4 matdb card
        card_digests = {role: _matdb_card_blake3(card) for role, card in sorted(pl.matdb_cards.items())}
        cav_w = pl.cavity_dims_mm[0] if pl.cavity_dims_mm else None
        cav_d = pl.cavity_dims_mm[1] if pl.cavity_dims_mm else None
        cav_h = pl.cavity_dims_mm[2] if pl.cavity_dims_mm else None
        fsim_fixtures.append(
            {
                "fixture_id": pl.fixture_id,
                "archetype_id": pl.archetype_id,
                "cavity_class": pl.cavity_class,
                "heating_source": pl.heating_source,
                "x_mm": round(pl.x_m * 1000.0, 3),
                "y_mm": round(pl.y_m * 1000.0, 3),
                "width_mm": round(w * 1000.0, 3),
                "depth_mm": round(d * 1000.0, 3),
                "height_mm": round(h * 1000.0, 3),
                "rated_power_w": float(pl.rated_power_w),
                "circuit_id": pl.circuit_id,
                "gas_header_id": pl.gas_header_id,
                "hob_diameter_mm": pl.hob_diameter_mm,
                "rack_pitch_mm": pl.rack_pitch_mm,
                "cavity_width_mm": cav_w,
                "cavity_depth_mm": cav_d,
                "cavity_height_mm": cav_h,
                "matdb_card_digests": card_digests,
                "si_parameters": dict(sorted(pl.si_parameters.items())),
            }
        )

    room_shell = {"width_m": room_w, "depth_m": room_d, "ceiling_height_m": room_h}
    assert_zero_static_overlaps(scene3d_fixtures, room_shell)

    total_triangles = sum(a.triangle_count for a in all_audits)
    if total_triangles > max_tris:
        raise ValueError(f"{scene_id} triangle count {total_triangles} > budget {max_tris}")

    out_dir.mkdir(parents=True, exist_ok=True)
    glb_name = f"{scene_id}.glb"
    glb_path = out_dir / glb_name
    scene3d_path = out_dir / f"{scene_id}.scene3d.v1.json"
    fsim_path = out_dir / f"{scene_id}.fsim.json"
    meta_path = out_dir / f"{scene_id}.site_metadata.json"

    if blend_dir is not None:
        blend_dir.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_dir / f"{scene_id}.blend"))

    # Export clean glTF 2.0 BEFORE attaching render cameras/lights!
    rna_props = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    export_kw = {
        k: v
        for k, v in {
            "filepath": str(glb_path),
            "export_format": "GLB",
            "export_yup": True,
            "export_apply": False,
            "export_extras": True,
            "export_materials": "EXPORT",
            "export_normals": True,
            "export_texcoords": True,
            "export_cameras": False,
            "export_lights": False,
        }.items()
        if k in rna_props
    }
    res = bpy.ops.export_scene.gltf(**export_kw)
    if "FINISHED" not in res:
        raise RuntimeError(f"glTF export failed for {scene_id}: {res!r}")

    glb_bytes = glb_path.read_bytes()
    if len(glb_bytes) > 15 * 1024 * 1024:
        raise ValueError(f"{scene_id}.glb size {len(glb_bytes)} exceeds 15 MiB budget")
    glb_b3 = blake3_hex(glb_bytes)
    glb_sha = sha256_hex(glb_bytes)

    # Write canonical fs.kitchen.scene3d.v1 manifest
    scene3d_manifest = {
        "schema_id": SCENE3D_SCHEMA_ID,
        "schema_version": SCENE3D_SCHEMA_VERSION,
        "scene_id": scene_id,
        "archetype_id": archetype_id,
        "glb_path": glb_name,
        "glb_blake3_hex": glb_b3,
        "glb_sha256_hex": glb_sha,
        "triangle_count": total_triangles,
        "max_triangle_budget": max_tris,
        "coordinate_contract": {
            "source_frame": SOURCE_FRAME_BLENDER_Z_UP,
            "export_frame": EXPORT_FRAME_GLTF_Y_UP,
            "blender_to_gltf_matrix": BLENDER_TO_GLTF_MATRIX,
            "gltf_to_blender_matrix": GLTF_TO_BLENDER_MATRIX,
        },
        "room_shell": room_shell,
        "fixtures": scene3d_fixtures,
    }
    assert_oem_clean(scene3d_manifest, f"{scene_id}.scene3d")
    scene3d_bytes = canonical_json_dumps(scene3d_manifest).encode("utf-8")
    scene3d_path.write_bytes(scene3d_bytes)

    # Write canonical KM6.3 KitchenAssembly (.fsim.json)
    walk_ins = []
    for wi in fsim_cfg.get("walk_ins", []):
        walk_ins.append({**wi, "refrigerant_card_digest": _matdb_card_blake3(wi["refrigerant_card"])})
        del walk_ins[-1]["refrigerant_card"]
    vessels = []
    for v in fsim_cfg.get("vessels", []):
        vessels.append({**v, "matdb_card_digest": _matdb_card_blake3(v["matdb_card"])})
        del vessels[-1]["matdb_card"]
    batches = []
    for b in fsim_cfg.get("batches", []):
        batches.append({**b, "matdb_card_digest": _matdb_card_blake3(b["matdb_card"])})
        del batches[-1]["matdb_card"]

    fsim_assembly = {
        "schema_version": 1,
        "assembly_id": scene_id,
        "shell": {
            "width_mm": round(room_w * 1000.0, 3),
            "depth_mm": round(room_d * 1000.0, 3),
            "ceiling_height_mm": round(room_h * 1000.0, 3),
            "wall_u_value_w_m2_k": float(fsim_cfg["wall_u_value_w_m2_k"]),
            "slab_temp_k": float(fsim_cfg["slab_temp_k"]),
        },
        "ambient": {
            "elevation_m": 0.0,
            "barometric_pressure_pa": 101325.0,
            "barometric_provenance": "isa-sea-level-default-101325Pa",
            "t_amb_k": float(fsim_cfg["t_amb_k"]),
            "rh_amb": float(fsim_cfg["rh_amb"]),
        },
        "hoods": fsim_cfg["hoods"],
        "circuits": fsim_cfg["circuits"],
        "gas_headers": fsim_cfg["gas_headers"],
        "fixtures": fsim_fixtures,
        "walk_ins": walk_ins,
        "carriers": fsim_cfg.get("carriers", []),
        "vessels": vessels,
        "batches": batches,
        "gestures": fsim_cfg.get("gestures", []),
    }
    assert_oem_clean(fsim_assembly, f"{scene_id}.fsim")
    fsim_bytes = canonical_json_dumps(fsim_assembly).encode("utf-8")
    fsim_path.write_bytes(fsim_bytes)

    # Write explicit Polish Pass site metadata (thermal envelope layers, MUA diffuser coords, drains, walk mesh)
    meta_doc = {
        "schema_id": "fs.kitchen.site_metadata.v1",
        "schema_version": 1,
        "scene_id": scene_id,
        "archetype_id": archetype_id,
        "glb_blake3_hex": glb_b3,
        "scene3d_blake3_hex": blake3_hex(scene3d_bytes),
        "fsim_blake3_hex": blake3_hex(fsim_bytes),
        **site_metadata,
    }
    assert_oem_clean(meta_doc, f"{scene_id}.site_metadata")
    meta_bytes = canonical_json_dumps(meta_doc).encode("utf-8")
    meta_path.write_bytes(meta_bytes)

    rendered_pngs: list[Path] = []
    if render_views:
        rendered_pngs = render_four_angle_views(
            out_dir, scene_id, room_w, room_d, room_h, ceil_obj, interior_views
        )

    return {
        "scene_id": scene_id,
        "archetype_id": archetype_id,
        "fixture_count": len(scene3d_fixtures),
        "triangle_count": total_triangles,
        "max_triangle_budget": max_tris,
        "glb_bytes": len(glb_bytes),
        "glb_blake3_hex": glb_b3,
        "glb_sha256_hex": glb_sha,
        "scene3d_blake3_hex": blake3_hex(scene3d_bytes),
        "fsim_blake3_hex": blake3_hex(fsim_bytes),
        "metadata_blake3_hex": blake3_hex(meta_bytes),
        "rendered_pngs": [str(p) for p in rendered_pngs],
    }
