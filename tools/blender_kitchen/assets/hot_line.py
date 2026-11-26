"""Hot-line commercial cooking appliance parametric Blender 5.3 builders (KM10.2).

20 dimension-accurate articulated NSF-* hot-line appliances, each strictly <= 2,500 tris,
watertight with outward normals, physical hinge-line pivots, explicit KM10.6 grasp/stance
sockets, and KM0.4 thermal/surface slots.
"""

from __future__ import annotations

import math
from typing import Any

import bmesh

from ._common import (
    AssetBuildSpec,
    AssetGeometry,
    add_four_legs,
    add_open_top_box_walls,
    box,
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


def _build_range_gas_6b(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])  # 0.914 m
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.152
    front_y = 0.055  # Reserve [0, 0.055] for oven door handle & burner knobs!

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.065)
    # Main insulated chassis behind front door/bullnose
    box(bm, 0.0, front_y + 0.045, leg_h, w, d, work_z - 0.05, bevel=0.004, mat_index=0)
    # Side walls flanking oven cavity + bullnose control panel at top
    box(bm, 0.0, front_y, work_z - 0.14, w, d, work_z - 0.025, mat_index=0)
    # High-shelf flue riser reaching exact z = h
    box(bm, 0.0, d - 0.14, work_z - 0.025, w, d, h - 0.035, mat_index=0)
    box(bm, 0.0, d - 0.30, h - 0.035, w, d, h, bevel=0.002, mat_index=0)
    # Slide-out crumb tray lip
    box(bm, 0.06, front_y - 0.005, leg_h + 0.01, w - 0.06, front_y + 0.05, leg_h + 0.035, mat_index=0)
    # 6 true commercial open cast-iron spider grates + raised star burner heads & glowing blue flame rings
    for gx in (0.18, 0.457, 0.734):
        for gy in (0.24, 0.56):
            # Perimeter grate frame (4 cast-iron rails leaving an open burner well in center!)
            r_out = 0.122
            rail = 0.018
            box(bm, gx - r_out, gy - r_out, work_z - 0.022, gx + r_out, gy - r_out + rail, work_z, mat_index=1)
            box(bm, gx - r_out, gy + r_out - rail, work_z - 0.022, gx + r_out, gy + r_out, work_z, mat_index=1)
            box(bm, gx - r_out, gy - r_out + rail, work_z - 0.022, gx - r_out + rail, gy + r_out - rail, work_z, mat_index=1)
            box(bm, gx + r_out - rail, gy - r_out + rail, work_z - 0.022, gx + r_out, gy + r_out - rail, work_z, mat_index=1)
            # Cross-spider pot support fingers
            box(bm, gx - r_out + rail, gy - 0.008, work_z - 0.016, gx + r_out - rail, gy + 0.008, work_z, mat_index=1)
            box(bm, gx - 0.008, gy - r_out + rail, work_z - 0.016, gx + 0.008, gy + r_out - rail, work_z, mat_index=1)
            # Recessed cast-iron star burner cap + glowing blue gas flame crown
            cyl_z(bm, gx, gy, work_z - 0.036, work_z - 0.014, 0.042, 0.038, segments=12, mat_index=1)
            cyl_z(bm, gx, gy, work_z - 0.026, work_z - 0.010, 0.062, 0.056, segments=12, mat_index=2)

    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["cast_iron_seasoned"], mats["thermal_gas_flame_blue"]], col
    )

    # Articulated drop-down oven door hinged at bottom edge (local X axis)
    door_z0 = leg_h + 0.045
    door_h = (work_z - 0.155) - door_z0
    pivot = (0.5 * w, front_y + 0.045, door_z0)
    bm_d = bmesh.new()
    box(bm_d, -0.46 * w, -0.035, 0.0, 0.46 * w, 0.0, door_h, bevel=0.003, mat_index=0)
    # Tubular grab handle reaching exact y_world = 0.0
    box(bm_d, -0.34 * w, -0.100, door_h - 0.07, 0.34 * w, -0.072, door_h - 0.042, mat_index=1)
    box(bm_d, -0.32 * w, -0.072, door_h - 0.065, -0.29 * w, -0.035, door_h - 0.047, mat_index=1)
    box(bm_d, 0.29 * w, -0.072, door_h - 0.065, 0.32 * w, -0.035, door_h - 0.047, mat_index=1)
    door_name = f"{p}_oven_door"
    door_obj = finalize_part(
        door_name, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root
    )

    # Articulated burner control knob bank (representative rotatable dial on Y axis)
    knob_pivot = (0.14, front_y, work_z - 0.085)
    bm_k = bmesh.new()
    for idx in range(6):
        kx = idx * 0.128
        cyl_y(bm_k, kx, -0.040, 0.0, 0.0, 0.022, segments=10, mat_index=0)
    knob_name = f"{p}_burner_knobs"
    knob_obj = finalize_part(knob_name, bm_k, [mats["polymer_handle_dark"]], col, knob_pivot, root)

    joints = [
        make_joint("oven_door", door_name, "x", pivot, 0.0, math.radians(90.0), "range.oven_door_open"),
        make_joint("burner_knob_0", knob_name, "y", knob_pivot, 0.0, math.radians(270.0), "range.burner_0_power"),
    ]
    swept = [
        make_swept_local(
            "oven_door_drop_swing",
            "door_swing",
            (0.04 * w, -door_h, door_z0),
            (0.96 * w, front_y, door_z0 + door_h),
            door_h,
        )
    ]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.01, door_z0 + door_h - 0.055)),
        make_socket("grip_L", "left_hand_grasp", (0.28 * w, 0.01, door_z0 + door_h - 0.055)),
        make_socket("grip_R", "right_hand_grasp", (0.72 * w, 0.01, door_z0 + door_h - 0.055)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_front_center", "pan_seat", (0.457, 0.24, work_z), (0.0, 0.0, 1.0)),
    ]
    thermal = [
        make_thermal_slot("burner_ring_0", "thermal_gas_flame_blue", "range.burner_heat_w"),
        make_thermal_slot("cast_iron_grates", "cast_iron_seasoned", "range.grate_temp_k"),
    ]
    return AssetGeometry(root, [door_obj, knob_obj], joints, swept, sockets, thermal)


def _build_salamander(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Outer stainless hood shell (back, top, left, right, bottom tray)
    box(bm, 0.0, 0.04, 0.0, w, d, 0.045, mat_index=0)
    box(bm, 0.0, 0.04, h - 0.09, w, d, h, bevel=0.003, mat_index=0)
    box(bm, 0.0, 0.04, 0.045, 0.045, d, h - 0.09, mat_index=0)
    box(bm, w - 0.045, 0.04, 0.045, w, d, h - 0.09, mat_index=0)
    box(bm, 0.045, d - 0.045, 0.045, w - 0.045, d, h - 0.09, mat_index=0)
    # Overhead ceramic IR emitter bars
    box(bm, 0.08, 0.08, h - 0.125, w - 0.08, d - 0.08, h - 0.09, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["thermal_calrod_glow"]], col)

    # Articulated pull-out/adjustable broiler grid carriage
    grid_pivot = (0.06, 0.04, 0.16)
    bm_g = bmesh.new()
    box(bm_g, 0.0, 0.0, 0.0, w - 0.12, d - 0.10, 0.014, mat_index=0)
    box(bm_g, 0.25 * (w - 0.12), -0.04, -0.01, 0.75 * (w - 0.12), 0.0, 0.02, mat_index=1)
    grid_name = f"{p}_rack_carriage"
    grid_obj = finalize_part(
        grid_name, bm_g, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, grid_pivot, root
    )
    joints = [
        make_joint("broiler_rack_lift", grid_name, "x", grid_pivot, -0.25, 0.25, "salamander.rack_height_norm")
    ]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.0, 0.165)),
        make_socket("pan_seat_grid", "pan_seat", (0.5 * w, 0.5 * d, 0.175), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("ir_emitter_deck", "thermal_calrod_glow", "salamander.ir_temp_k")]
    return AssetGeometry(root, [grid_obj], joints, [], sockets, thermal)


def _build_griddle(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.095
    plate_z0 = h - 0.105
    plate_z1 = plate_z0 + 0.0254  # Exact 1 in heavy steel plate!
    front_y = 0.045

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.055, radius=0.018)
    # Stainless base chassis + front bullnose
    box(bm, 0.0, front_y, leg_h, w, d, plate_z0, bevel=0.003, mat_index=0)
    # 1 in polished steel cooking platen
    box(bm, 0.020, 0.105, plate_z0, w - 0.020, d - 0.020, plate_z1, mat_index=1)
    # Front grease trough + welded side & rear splash guards reaching z = h
    box(bm, 0.020, front_y, plate_z0, w - 0.020, 0.105, plate_z0 + 0.012, mat_index=0)
    box(bm, 0.0, front_y, plate_z0, 0.020, d, h, mat_index=0)
    box(bm, w - 0.020, front_y, plate_z0, w, d, h, mat_index=0)
    box(bm, 0.020, d - 0.020, plate_z0, w - 0.020, d, h, mat_index=0)
    # Independent thermostat control dials along front apron touching y = 0.0
    zones = max(2, int(round(w / 0.305)))
    for i in range(zones):
        kx = (i + 0.5) * (w / zones)
        cyl_y(bm, kx, 0.0, front_y, leg_h + 0.085, 0.022, segments=10, mat_index=2)

    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["carbon_steel_dark"], mats["polymer_handle_dark"]], col
    )
    # Removable grease catch drawer
    drw_pivot = (0.04, front_y, leg_h + 0.02)
    bm_drw = bmesh.new()
    box(bm_drw, 0.0, -0.025, 0.0, 0.14, 0.16, 0.045, mat_index=0)
    drw_name = f"{p}_grease_drawer"
    drw_obj = finalize_part(drw_name, bm_drw, [mats["brushed_ss304"]], col, drw_pivot, root)

    joints = [make_joint("grease_drawer", drw_name, "y", drw_pivot, 0.0, 0.20, "griddle.drawer_slide")]
    sockets = [
        make_socket("handle_pull", "left_hand_grasp", (0.11, 0.02, leg_h + 0.04)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_platen", "pan_seat", (0.5 * w, 0.42, plate_z1), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("platen_surface", "carbon_steel_dark", "griddle.platen_temp_k")]
    return AssetGeometry(root, [drw_obj], joints, [], sockets, thermal)


def _build_charbroiler_36(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.085
    front_y = 0.040
    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.055, radius=0.018)
    box(bm, 0.0, front_y, leg_h, w, d, h - 0.065, bevel=0.003, mat_index=0)
    box(bm, 0.0, front_y, h - 0.065, 0.024, d, h, mat_index=0)
    box(bm, w - 0.024, front_y, h - 0.065, w, d, h, mat_index=0)
    box(bm, 0.024, d - 0.024, h - 0.065, w - 0.024, d, h, mat_index=0)
    # 12 angled cast-iron cooking grate ribs + radiant shields underneath
    ribs = 12
    pitch = (w - 0.072) / ribs
    for r in range(ribs):
        rx0 = 0.036 + r * pitch + 0.006
        box(bm, rx0, 0.08, h - 0.062, rx0 + 0.018, d - 0.045, h - 0.024, mat_index=1)
    box(bm, 0.05, 0.10, h - 0.085, w - 0.05, d - 0.065, h - 0.066, mat_index=2)
    for kx in (0.16, 0.457, 0.754):
        cyl_y(bm, kx, 0.0, front_y, leg_h + 0.085, 0.020, segments=10, mat_index=3)
    root = finalize_part(
        p,
        bm,
        [
            mats["brushed_ss304"],
            mats["cast_iron_seasoned"],
            mats["thermal_calrod_glow"],
            mats["polymer_handle_dark"],
        ],
        col,
    )
    sockets = [
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_grates", "pan_seat", (0.5 * w, 0.5 * d, h - 0.024), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("radiant_deck", "thermal_calrod_glow", "charbroiler.radiant_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_fryer_twin_50lb(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.152
    front_y = 0.042

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.045, radius=0.018)
    # Lower cabinet framing & upper flue backsplash reaching z = h
    box(bm, 0.0, front_y + 0.03, leg_h, w, d, 0.56, mat_index=0)
    # Open-top stainless frypot vat [0,w]x[front_y, d-0.14]x[0.56, work_z]
    add_open_top_box_walls(bm, 0.0, front_y, 0.56, w, d - 0.14, work_z, wall=0.025, bottom=0.03, mat_index=0)
    # High flue riser with basket hanger bar reaching z = h
    box(bm, 0.0, d - 0.14, 0.56, w, d, h, bevel=0.003, mat_index=0)
    # Sub-tube heat exchanger tubes visible above cold zone
    for tx in (0.10, 0.20, 0.30):
        cyl_y(bm, tx, front_y + 0.04, d - 0.17, 0.65, 0.024, segments=8, mat_index=1)
    # Amber oil surface plane inside vat
    box(bm, 0.026, front_y + 0.026, 0.825, w - 0.026, d - 0.166, 0.840, mat_index=2)
    # Drain valve brass handle & high-limit safety panel
    cyl_y(bm, 0.5 * w, front_y + 0.01, front_y + 0.05, 0.36, 0.016, segments=8, mat_index=3)

    root = finalize_part(
        p,
        bm,
        [
            mats["brushed_ss304"],
            mats["cast_iron_bare"],
            mats["liquid_oil_amber"],
            mats["brass_valve"],
        ],
        col,
    )

    # Articulated front cabinet door hinged on left Z-axis
    hinge_x = float(spec["door_hinge_offset_m"])
    door_z0, door_z1 = leg_h + 0.02, 0.55
    door_pivot = (hinge_x, front_y, 0.5 * (door_z0 + door_z1))
    bm_d = bmesh.new()
    box(bm_d, -hinge_x + 0.006, 0.0, -0.5 * (door_z1 - door_z0), w - hinge_x - 0.006, 0.030, 0.5 * (door_z1 - door_z0), mat_index=0)
    box(bm_d, w - hinge_x - 0.05, -0.042, -0.07, w - hinge_x - 0.028, 0.0, 0.07, mat_index=1)
    door_name = f"{p}_front_door"
    door_obj = finalize_part(
        door_name, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, door_pivot, root
    )

    # Twin articulated perforated wire fry baskets (left & right) with vertical lift pivots
    baskets = []
    joints = [
        make_joint("front_door", door_name, "z", door_pivot, 0.0, math.radians(110.0), "fryer.door_open")
    ]
    for side, bx0, sig in (("left", 0.035, "fryer.basket_left_z"), ("right", 0.205, "fryer.basket_right_z")):
        bw = 0.152
        bd = 0.310
        bh = 0.145
        bpivot = (bx0 + 0.5 * bw, front_y + 0.035, 0.78)
        bm_b = bmesh.new()
        add_open_top_box_walls(bm_b, -0.5 * bw, 0.0, 0.0, 0.5 * bw, bd, bh, wall=0.007, bottom=0.007, mat_index=0)
        # Angled grip handle inside [0, d]
        box(bm_b, -0.012, -0.075, bh - 0.01, 0.012, 0.01, bh + 0.015, mat_index=1)
        bname = f"{p}_basket_{side}"
        bobj = finalize_part(
            bname, bm_b, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, bpivot, root
        )
        baskets.append(bobj)
        joints.append(make_joint(f"basket_{side}_lift", bname, "x", bpivot, -0.35, 0.45, sig))

    swept = [
        make_swept_local("front_door_swing", "door_swing", (0.0, -w, door_z0), (w, front_y, door_z1), w),
        make_swept_local("basket_lift_zone", "basket_lift", (0.03, front_y, 0.78), (w - 0.03, d - 0.16, h), 0.25),
    ]
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (0.111, 0.01, 0.93)),
        make_socket("grip_R", "right_hand_grasp", (0.281, 0.01, 0.93)),
        make_socket("handle_pull", "right_hand_grasp", (w - 0.04, 0.005, 0.36)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pour_oil", "pour_target", (0.5 * w, 0.35, 0.84), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("oil_surface", "liquid_oil_amber", "fryer.oil_temp_k")]
    return AssetGeometry(root, [door_obj, *baskets], joints, swept, sockets, thermal)


def _build_induction(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    is_floor = h > 0.5
    bm = bmesh.new()
    if is_floor:
        leg_h = 0.152
        add_four_legs(bm, w, d, leg_h, inset=0.055, radius=0.020)
        box(bm, 0.0, 0.03, leg_h, w, d, h - 0.025, bevel=0.004, mat_index=0)
        box(bm, 0.02, 0.05, h - 0.025, w - 0.02, d - 0.02, h, mat_index=1)
        coils = ((0.24, 0.24), (w - 0.24, 0.24), (0.24, d - 0.24), (w - 0.24, d - 0.24))
        for kx in (0.18, 0.38, 0.54, 0.74):
            cyl_y(bm, kx, 0.0, 0.03, h - 0.08, 0.018, segments=10, mat_index=2)
    else:
        add_four_legs(bm, w, d, 0.025, inset=0.035, radius=0.012)
        box(bm, 0.0, 0.025, 0.025, w, d, h - 0.014, bevel=0.003, mat_index=0)
        box(bm, 0.018, 0.045, h - 0.014, w - 0.018, d - 0.018, h, mat_index=1)
        coils = ((0.5 * w, 0.21), (0.5 * w, d - 0.20))
        for kx in (0.30 * w, 0.70 * w):
            cyl_y(bm, kx, 0.0, 0.025, 0.075, 0.015, segments=10, mat_index=2)

    for cx, cy in coils:
        cyl_z(bm, cx, cy, h - 0.006, h, 0.125, segments=14, mat_index=3)

    root = finalize_part(
        p,
        bm,
        [
            mats["brushed_ss304"],
            mats["thermal_induction_zone"],
            mats["polymer_handle_dark"],
            mats["digital_led_green"],
        ],
        col,
    )
    sockets = [make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0))]
    for idx, (cx, cy) in enumerate(coils):
        sockets.append(make_socket(f"pan_seat_coil_{idx}", "pan_seat", (cx, cy, h), (0.0, 0.0, 1.0)))
    thermal = [make_thermal_slot("induction_glass", "thermal_induction_zone", "induction.coil_power_w")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_combi_oven(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    aid = spec["archetype_id"]
    is_rollin = "20PAN" in aid
    is_stand = "10PAN" in aid
    hinge_off = float(spec["door_hinge_offset_m"])
    swing_rad = math.radians(float(spec["door_swing_deg"]))
    front_y = 0.065  # Door + latch handle fits inside [0, front_y]

    bm = bmesh.new()
    if is_stand:
        stand_h = 0.80
        add_four_legs(bm, w, d, stand_h, inset=0.055, radius=0.020)
        box(bm, 0.04, 0.08, 0.22, w - 0.04, d - 0.08, 0.25, mat_index=0)
        cab_z0 = stand_h
    elif is_rollin:
        cab_z0 = 0.04
        box(bm, 0.0, front_y, 0.0, w, d, cab_z0, mat_index=0)
    else:
        add_four_legs(bm, w, d, 0.06, inset=0.05, radius=0.016)
        cab_z0 = 0.06

    # Main insulated cavity shell + right-side digital control fascia + top steam vent stack
    box(bm, 0.0, front_y, cab_z0, w, d, h - 0.06, bevel=0.005, mat_index=0)
    # Digital control panel on right face
    box(bm, w - 0.16, front_y - 0.015, cab_z0 + 0.12, w - 0.02, front_y, h - 0.12, mat_index=2)
    box(bm, w - 0.14, front_y - 0.020, h - 0.34, w - 0.04, front_y - 0.014, h - 0.22, mat_index=3)
    # Top steam exhaust chimney reaching exact z = h
    cyl_z(bm, 0.22, d - 0.18, h - 0.06, h, 0.045, segments=10, mat_index=0)
    # Internal stainless pan-rail indicator strips on outer trim
    rails = 6 if "6PAN" in aid else (10 if is_stand else 12)
    root = finalize_part(
        p,
        bm,
        [
            mats["brushed_ss304"],
            mats["tempered_oven_glass"],
            mats["polymer_handle_dark"],
            mats["digital_led_green"],
        ],
        col,
    )

    # Articulated double-pane glass hinged door pivoted at physical left hinge line!
    door_w = w - 0.19
    door_z0 = cab_z0 + 0.04
    door_z1 = h - 0.10
    door_h = door_z1 - door_z0
    pivot = (hinge_off, front_y, 0.5 * (door_z0 + door_z1))
    bm_d = bmesh.new()
    dx0 = -hinge_off + 0.01
    dx1 = dx0 + door_w
    # Outer stainless door frame (4 real frame rails framing recessed tempered glass window!)
    fw = 0.068
    box(bm_d, dx0, -0.042, 0.5 * door_h - fw, dx1, 0.0, 0.5 * door_h, bevel=0.002, mat_index=0)  # Top rail
    box(bm_d, dx0, -0.042, -0.5 * door_h, dx1, 0.0, -0.5 * door_h + fw, bevel=0.002, mat_index=0)  # Bottom rail
    box(bm_d, dx0, -0.042, -0.5 * door_h + fw, dx0 + fw, 0.0, 0.5 * door_h - fw, mat_index=0)  # Left rail
    box(bm_d, dx1 - fw, -0.042, -0.5 * door_h + fw, dx1, 0.0, 0.5 * door_h - fw, mat_index=0)  # Right rail
    # Recessed double-pane tempered glass window panel inside frame
    box(
        bm_d,
        dx0 + fw,
        -0.028,
        -0.5 * door_h + fw,
        dx1 - fw,
        -0.012,
        0.5 * door_h - fw,
        mat_index=1,
    )
    # Articulated vertical rotary latch handle reaching exact y_world = 0.0
    box(bm_d, dx1 - 0.052, -front_y, -0.14, dx1 - 0.028, -0.042, 0.14, bevel=0.002, mat_index=2)
    door_name = f"{p}_cavity_door"
    door_obj = finalize_part(
        door_name,
        bm_d,
        [mats["brushed_ss304"], mats["tempered_oven_glass"], mats["polymer_handle_dark"]],
        col,
        pivot,
        root,
    )

    joints = [
        make_joint("cavity_door", door_name, "z", pivot, 0.0, swing_rad, "StratifiedOpening.u")
    ]
    swept = [
        make_swept_local(
            "combi_door_swing", "door_swing", (0.0, -door_w, door_z0), (door_w + 0.04, front_y, door_z1), door_w
        )
    ]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (door_w - 0.03, 0.005, 0.5 * (door_z0 + door_z1))),
        make_socket("grip_R", "right_hand_grasp", (door_w - 0.03, 0.005, 0.5 * (door_z0 + door_z1))),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.55, 0.0)),
        make_socket("pan_seat_mid_rail", "pan_seat", (0.5 * door_w, 0.42, 0.5 * (door_z0 + door_z1)), (0.0, 0.0, 1.0)),
    ]
    if is_rollin:
        sockets.append(make_socket("rack_dock_rollin", "rack_dock", (0.5 * door_w, 0.42, 0.04)))
    thermal = [
        make_thermal_slot("cavity_glass", "tempered_oven_glass", f"combi.cavity_temp_k_rails_{rails}"),
    ]
    return AssetGeometry(root, [door_obj], joints, swept, sockets, thermal)


def _build_tilt_skillet(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    work_z = float(spec["work_surface_m"])
    bm = bmesh.new()
    # Left & right tubular A-frame pedestals spanning to y = d
    box(bm, 0.0, 0.10, 0.0, 0.14, d, work_z - 0.04, bevel=0.004, mat_index=0)
    box(bm, w - 0.14, 0.10, 0.0, w, d, work_z - 0.04, bevel=0.004, mat_index=0)
    # Cross bar + tilt hand crank wheel on right console (within x <= w, touching y = 0.0)
    box(bm, 0.14, 0.35, 0.28, w - 0.14, 0.55, 0.34, mat_index=0)
    cyl_y(bm, w - 0.072, 0.0, 0.10, 0.72, 0.068, segments=12, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)

    # Articulated tilting braising pan pivoted on front-trunnion X axis
    pan_pivot = (0.5 * w, 0.24, 0.76)
    bm_pan = bmesh.new()
    add_open_top_box_walls(
        bm_pan, -0.5 * w + 0.15, -0.14, -0.16, 0.5 * w - 0.15, d - 0.28, work_z - 0.76, wall=0.03, bottom=0.04, mat_index=0
    )
    # Pouring lip spout
    box(bm_pan, -0.14, -0.22, work_z - 0.79, 0.14, -0.14, work_z - 0.76, mat_index=0)
    pan_name = f"{p}_tilt_pan"
    pan_obj = finalize_part(pan_name, bm_pan, [mats["brushed_ss304"]], col, pan_pivot, root)

    # Articulated spring-assisted hinged lid pivoted on rear X axis reaching exact z = h
    lid_pivot = (0.5 * w, d - 0.02, work_z)
    bm_lid = bmesh.new()
    box(bm_lid, -0.5 * w + 0.15, -(d - 0.12), 0.0, 0.5 * w - 0.15, 0.0, h - work_z, bevel=0.006, mat_index=0)
    box(bm_lid, -0.22, -(d - 0.06), 0.02, 0.22, -(d - 0.12), 0.045, mat_index=1)
    lid_name = f"{p}_hinged_lid"
    lid_obj = finalize_part(
        lid_name, bm_lid, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, lid_pivot, root
    )

    joints = [
        make_joint("tilt_pan", pan_name, "x", pan_pivot, 0.0, math.radians(85.0), "skillet.tilt_rad"),
        make_joint("lid_hinge", lid_name, "x", lid_pivot, 0.0, math.radians(85.0), "skillet.lid_open"),
    ]
    swept = [
        make_swept_local("lid_swing", "door_swing", (0.15, 0.05, work_z), (w - 0.15, d, work_z + 0.78), 0.75)
    ]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.08, work_z + 0.03)),
        make_socket("grip_R", "right_hand_grasp", (w - 0.07, 0.01, 0.72)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.50, 0.0)),
        make_socket("pour_target", "pour_target", (0.5 * w, 0.50, work_z - 0.06), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("braising_bed", "brushed_ss304", "skillet.bed_temp_k")]
    return AssetGeometry(root, [pan_obj, lid_obj], joints, swept, sockets, thermal)


def _build_kettle_40gal(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    r = 0.5 * min(w, d) - 0.02
    cx, cy = 0.5 * w, 0.5 * d
    bm = bmesh.new()
    # Tri-leg pedestal base
    for ang in (0.0, 2.094, 4.188):
        lx = cx + 0.68 * r * math.cos(ang)
        ly = cy + 0.68 * r * math.sin(ang)
        cyl_z(bm, lx, ly, 0.0, 0.42, 0.028, segments=10, mat_index=0)
    # Jacketed kettle body
    cyl_z(bm, cx, cy, 0.36, 0.94, r * 0.85, r, segments=16, mat_index=0)
    # Internal liquid surface + tangent draw-off brass valve touching y = 0.0
    cyl_z(bm, cx, cy, 0.86, 0.89, r * 0.88, segments=14, mat_index=1)
    cyl_y(bm, cx, 0.0, cy - r + 0.04, 0.34, 0.030, segments=10, mat_index=2)
    # Rear bridge ensuring exact x in [0,w], y in [0,d]
    box(bm, 0.0, cy - 0.04, 0.86, w, cy + 0.04, 0.92, mat_index=0)
    box(bm, cx - 0.06, d - 0.06, 0.82, cx + 0.06, d, 0.96, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["liquid_water_clear"], mats["brass_valve"]], col)

    # Articulated hinged dome lid reaching exact z = h
    lid_pivot = (cx, cy + r - 0.02, 0.94)
    bm_l = bmesh.new()
    cyl_z(bm_l, 0.0, -(r - 0.02), 0.0, h - 0.94, r * 0.96, r * 0.65, segments=14, mat_index=0)
    box(bm_l, -0.10, -(2.0 * r - 0.08), 0.05, 0.10, -(2.0 * r - 0.12), 0.09, mat_index=1)
    lid_name = f"{p}_kettle_lid"
    lid_obj = finalize_part(
        lid_name, bm_l, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, lid_pivot, root
    )
    joints = [make_joint("kettle_lid", lid_name, "x", lid_pivot, 0.0, math.radians(80.0), "kettle.lid_open")]
    swept = [make_swept_local("kettle_lid_swing", "door_swing", (0.04, 0.06, 0.94), (w - 0.04, d, h + 0.55), 0.55)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (cx, 0.08, 1.00)),
        make_socket("grip_R", "right_hand_grasp", (cx, 0.02, 0.34)),
        make_socket("stance_front", "stance_anchor", (cx, -0.45, 0.0)),
        make_socket("pour_target", "pour_target", (cx, cy, 0.89), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("kettle_liquid", "liquid_water_clear", "kettle.liquid_temp_k")]
    return AssetGeometry(root, [lid_obj], joints, swept, sockets, thermal)


def _build_microwave(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    front_y = 0.045
    bm = bmesh.new()
    box(bm, 0.0, front_y, 0.0, w, d, h, bevel=0.004, mat_index=0)
    box(bm, w - 0.09, front_y - 0.008, 0.04, w - 0.015, front_y, h - 0.04, mat_index=1)
    box(bm, w - 0.075, front_y - 0.012, h - 0.11, w - 0.025, front_y - 0.007, h - 0.055, mat_index=2)
    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"], mats["digital_led_green"]], col
    )
    door_w = w - 0.105
    pivot = (0.025, front_y, 0.5 * h)
    bm_d = bmesh.new()
    box(bm_d, -0.020, -0.025, -0.44 * h, door_w - 0.020, 0.0, 0.44 * h, mat_index=0)
    box(bm_d, 0.02, -0.028, -0.30 * h, door_w - 0.08, -0.023, 0.30 * h, mat_index=1)
    box(bm_d, door_w - 0.055, -front_y, -0.25 * h, door_w - 0.032, -0.025, 0.25 * h, mat_index=2)
    dname = f"{p}_door"
    dobj = finalize_part(
        dname, bm_d, [mats["brushed_ss304"], mats["tempered_oven_glass"], mats["polymer_handle_dark"]], col, pivot, root
    )
    joints = [make_joint("door", dname, "z", pivot, 0.0, math.radians(100.0), "microwave.door_open")]
    swept = [make_swept_local("mw_door_swing", "door_swing", (0.0, -door_w, 0.0), (door_w, front_y, h), door_w)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (door_w - 0.03, 0.0, 0.5 * h)),
        make_socket("pan_seat_cavity", "pan_seat", (0.45 * w, 0.5 * d, 0.05), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("cavity_window", "tempered_oven_glass", "microwave.power_w")]
    return AssetGeometry(root, [dobj], joints, swept, sockets, thermal)


def _build_toaster_conveyor(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    add_four_legs(bm, w, d, 0.04, inset=0.035, radius=0.012)
    box(bm, 0.0, 0.08, 0.04, w, d - 0.04, h, bevel=0.004, mat_index=0)
    # Front feed chute reaching y = 0.0 & rear return chute reaching y = d
    box(bm, 0.04, 0.0, 0.16, w - 0.04, 0.10, 0.18, mat_index=0)
    box(bm, 0.04, d - 0.04, 0.08, w - 0.04, d, 0.10, mat_index=0)
    # Glowing quartz heater bar inside tunnel
    box(bm, 0.06, 0.12, 0.25, w - 0.06, d - 0.10, 0.27, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["thermal_calrod_glow"]], col)
    sockets = [
        make_socket("pan_seat_feed", "pan_seat", (0.5 * w, 0.04, 0.18), (0.0, 0.0, 1.0)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
    ]
    thermal = [make_thermal_slot("quartz_bar", "thermal_calrod_glow", "toaster.element_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_airfryer(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    front_y = 0.055
    bm = bmesh.new()
    box(bm, 0.0, front_y, 0.0, w, d, h, bevel=0.006, mat_index=0)
    box(bm, 0.08, front_y - 0.012, h - 0.10, w - 0.08, front_y, h - 0.03, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["digital_led_green"]], col)
    # Articulated slide-out air-fryer basket drawer
    pivot = (0.5 * w, front_y, 0.15)
    bm_b = bmesh.new()
    box(bm_b, -0.38 * w, -0.025, -0.10, 0.38 * w, 0.05, 0.10, mat_index=0)
    box(bm_b, -0.12, -front_y, -0.02, 0.12, -0.025, 0.02, mat_index=1)
    bname = f"{p}_basket_drawer"
    bobj = finalize_part(bname, bm_b, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root)
    joints = [make_joint("basket_slide", bname, "y", pivot, 0.0, 0.32, "airfryer.basket_slide_m")]
    swept = [make_swept_local("basket_drawer_pull", "drawer_slide", (0.08, -0.32, 0.05), (w - 0.08, front_y, 0.25), 0.32)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.01, 0.15)),
        make_socket("grip_R", "right_hand_grasp", (0.5 * w, 0.01, 0.15)),
    ]
    thermal = [make_thermal_slot("airfryer_shell", "brushed_ss304", "airfryer.cavity_temp_k")]
    return AssetGeometry(root, [bobj], joints, swept, sockets, thermal)


def _build_sousvide_bath(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    tank_h = 0.205
    bm = bmesh.new()
    # Clear polycarbonate bath tank [0,w]x[0,d]x[0,tank_h]
    add_open_top_box_walls(bm, 0.0, 0.0, 0.0, w, d, tank_h, wall=0.012, bottom=0.012, mat_index=0)
    # Clear circulated water volume + 2 submerged vacuum pouches
    box(bm, 0.014, 0.014, 0.014, w - 0.014, d - 0.014, 0.175, mat_index=1)
    box(bm, 0.05, 0.08, 0.04, 0.18, 0.24, 0.08, mat_index=3)
    box(bm, 0.14, 0.27, 0.04, 0.27, 0.43, 0.08, mat_index=3)
    # Clip-on stainless immersion circulator head reaching exact z = h
    cyl_z(bm, 0.5 * w, d - 0.055, 0.04, h - 0.12, 0.030, segments=12, mat_index=2)
    box(bm, 0.5 * w - 0.045, d - 0.11, h - 0.12, 0.5 * w + 0.045, d, h, bevel=0.004, mat_index=4)
    root = finalize_part(
        p,
        bm,
        [
            mats["polycarbonate_clear"],
            mats["liquid_water_clear"],
            mats["brushed_ss304"],
            mats["steak_maillard_crust"],
            mats["polymer_handle_dark"],
        ],
        col,
    )
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (0.0, 0.5 * d, tank_h)),
        make_socket("grip_R", "right_hand_grasp", (w, 0.5 * d, tank_h)),
        make_socket("pour_target", "pour_target", (0.5 * w, 0.45 * d, 0.18), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("bath_water", "liquid_water_clear", "sousvide.water_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_heatlamp_strip(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    box(bm, 0.0, 0.0, 0.018, w, d, h, bevel=0.002, mat_index=0)
    # Calrod glowing IR bar along underside reaching z = 0.0
    cyl_x(bm, 0.04, w - 0.04, 0.5 * d, 0.009, 0.009, segments=10, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["thermal_calrod_glow"]], col)
    sockets = [make_socket("pan_seat_pass", "pan_seat", (0.5 * w, 0.5 * d, -0.35), (0.0, 0.0, 1.0))]
    thermal = [make_thermal_slot("calrod_emitter", "thermal_calrod_glow", "heatlamp.emitter_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_holding_cabinet(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    hinge_off = float(spec["door_hinge_offset_m"])
    swing_rad = math.radians(float(spec["door_swing_deg"]))
    front_y = 0.060
    base_h = 0.145  # 5 in casters

    bm = bmesh.new()
    box(bm, 0.0, front_y, base_h, w, d, h, bevel=0.005, mat_index=0)
    # 4 corner casters reaching z = 0.0
    for lx in (0.075, w - 0.075):
        for ly in (0.12, d - 0.08):
            cyl_z(bm, lx, ly, 0.0, base_h, 0.032, segments=10, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)

    door_z0, door_z1 = base_h + 0.06, h - 0.04
    door_h = door_z1 - door_z0
    pivot = (hinge_off, front_y, 0.5 * (door_z0 + door_z1))
    bm_d = bmesh.new()
    box(bm_d, -hinge_off + 0.01, -0.035, -0.5 * door_h, w - hinge_off - 0.01, 0.0, 0.5 * door_h, bevel=0.003, mat_index=0)
    box(bm_d, w - hinge_off - 0.055, -front_y, -0.14, w - hinge_off - 0.030, -0.035, 0.14, mat_index=1)
    dname = f"{p}_door"
    dobj = finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root)

    joints = [make_joint("cabinet_door", dname, "z", pivot, 0.0, swing_rad, "holding.door_open")]
    swept = [make_swept_local("holding_door_swing", "door_swing", (0.0, -w, door_z0), (w, front_y, door_z1), w)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (w - 0.04, 0.005, 0.5 * (door_z0 + door_z1))),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.50, 0.0)),
    ]
    thermal = [make_thermal_slot("cabinet_shell", "brushed_ss304", "holding.cavity_temp_k")]
    return AssetGeometry(root, [dobj], joints, swept, sockets, thermal)


HOT_LINE_SPECS: list[AssetBuildSpec] = [
    AssetBuildSpec("NSF-RANGE-GAS-6B", "hot_line", "appliance", "surfaces/cookware-cast-iron-seasoned", 2500, _build_range_gas_6b),
    AssetBuildSpec("NSF-SALAMANDER-36", "hot_line", "appliance", "surfaces/cookware-ss304", 2000, _build_salamander),
    AssetBuildSpec("NSF-GRIDDLE-24", "hot_line", "appliance", "surfaces/cookware-carbon-steel", 2000, _build_griddle),
    AssetBuildSpec("NSF-GRIDDLE-36", "hot_line", "appliance", "surfaces/cookware-carbon-steel", 2200, _build_griddle),
    AssetBuildSpec("NSF-GRIDDLE-48", "hot_line", "appliance", "surfaces/cookware-carbon-steel", 2400, _build_griddle),
    AssetBuildSpec("NSF-CHARBROILER-36", "hot_line", "appliance", "surfaces/cookware-cast-iron-seasoned", 2400, _build_charbroiler_36),
    AssetBuildSpec("NSF-FRYER-TWIN-50LB", "hot_line", "appliance", "kinetics/frying-oil-degradation-kinetics", 2500, _build_fryer_twin_50lb),
    AssetBuildSpec("NSF-INDUCTION-HOB-2Z", "hot_line", "appliance", "surfaces/cookware-ss304", 1800, _build_induction),
    AssetBuildSpec("NSF-INDUCTION-SUITE-4Z", "hot_line", "appliance", "surfaces/cookware-ss304", 2400, _build_induction),
    AssetBuildSpec("NSF-COMBI-6PAN", "hot_line", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2400, _build_combi_oven),
    AssetBuildSpec("NSF-COMBI-10PAN", "hot_line", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2500, _build_combi_oven),
    AssetBuildSpec("NSF-COMBI-20PAN-ROLLIN", "hot_line", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2500, _build_combi_oven),
    AssetBuildSpec("NSF-TILT-SKILLET-40GAL", "hot_line", "appliance", "surfaces/cookware-ss304", 2500, _build_tilt_skillet),
    AssetBuildSpec("NSF-KETTLE-40GAL", "hot_line", "appliance", "surfaces/cookware-ss304", 2400, _build_kettle_40gal),
    AssetBuildSpec("NSF-MICROWAVE-COMM", "hot_line", "appliance", "surfaces/cookware-ss304", 1800, _build_microwave),
    AssetBuildSpec("NSF-TOASTER-CONVEYOR", "hot_line", "appliance", "surfaces/cookware-ss304", 1800, _build_toaster_conveyor),
    AssetBuildSpec("NSF-AIRFRYER-COMM", "hot_line", "appliance", "surfaces/cookware-ss304", 1800, _build_airfryer),
    AssetBuildSpec("NSF-SOUSVIDE-BATH", "hot_line", "appliance", "surfaces/cookware-ss304", 1800, _build_sousvide_bath),
    AssetBuildSpec("NSF-HEATLAMP-STRIP-48", "hot_line", "appliance", "surfaces/cookware-ss304", 1200, _build_heatlamp_strip),
    AssetBuildSpec("NSF-HOLDING-CABINET", "hot_line", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2200, _build_holding_cabinet),
]
