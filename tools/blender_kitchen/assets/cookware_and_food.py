"""Cookware, utensils, mechanical prep & morph-target food Blender 5.3 builders (KM10.2).

28 dimension-accurate cookware, tool, mechanical-prep, and morph-target food assets:
- Cookware & utensils strictly <= 800 tris (mechanical bench appliances <= 2,200 tris).
- Explicit KM10.6 two-handed & tool grasp sockets (grip_L, grip_R, pinch_grip_R,
  claw_zone_L, handle_pull).
- Real glTF 2.0 morph targets (Blender shape keys) on ARCH-FOOD-STEAK-RIBEYE
  (cook_shrinkage) and ARCH-FOOD-SOURDOUGH-BOULE (oven_spring 0% -> +85% volume!).
"""

from __future__ import annotations

import math
from typing import Any

import bmesh

from ._common import (
    AssetBuildSpec,
    AssetGeometry,
    add_open_top_box_walls,
    box,
    cyl_x,
    cyl_y,
    cyl_z,
    finalize_part,
    lathe_z,
    make_joint,
    make_socket,
    make_swept_local,
    make_thermal_slot,
    node_prefix,
    uv_ellipsoid,
)


def _build_skillet(
    spec: dict[str, Any], mats: dict[str, Any], col: Any, mat_key: str, helper_handle: bool
) -> AssetGeometry:
    """Continuous watertight revolved commercial skillet bowl with flared walls, rolled rim & helper handle."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    r = 0.5 * w
    cx = r
    body_cy = d - r
    bm = bmesh.new()

    # Continuous 24-segment solid of revolution: flat base -> flared exterior wall ->
    # rolled lip -> sloped interior wall -> flat recessed sear floor (ZERO gaps!).
    wall_t = min(0.007, r * 0.055)
    base_r = r * 0.84
    mid_r = r * 0.94
    in_lip_r = r - wall_t
    in_mid_r = mid_r - wall_t * 1.05
    in_bot_r = base_r - wall_t * 1.1
    profile = [
        (base_r * 0.96, 0.0),
        (base_r, 0.002),
        (mid_r, h * 0.42),
        (r * 0.992, h * 0.84),
        (r, h * 0.96),
        (r - wall_t * 0.35, h),
        (in_lip_r, h * 0.95),
        (in_mid_r, h * 0.44),
        (in_bot_r, 0.008),
    ]
    lathe_z(bm, cx, body_cy, profile, segments=24, mat_index=0, smooth=True)

    # Ergonomic tapered handle rising subtly from rim to y = 0.0 with reinforced collar
    handle_y0 = 0.0
    handle_y1 = body_cy - r + 0.018
    handle_mid = handle_y0 + 0.55 * (handle_y1 - handle_y0)
    box(bm, cx - 0.014, handle_y0, h - 0.014, cx + 0.014, handle_mid, h - 0.003, bevel=0.002, mat_index=1)
    box(bm, cx - 0.018, handle_mid - 0.005, h - 0.018, cx + 0.018, handle_y1, h - 0.004, bevel=0.002, mat_index=1)
    # Teardrop grip bolster at handle end
    cyl_z(bm, cx, handle_y0 + 0.018, h - 0.015, h - 0.002, 0.018, 0.018, segments=12, mat_index=1)

    if helper_handle:
        # Curved opposing helper tab reaching exact y = d
        box(bm, cx - 0.044, d - 0.022, h - 0.017, cx + 0.044, d, h - 0.004, bevel=0.003, mat_index=0)

    root = finalize_part(p, bm, [mats[mat_key], mats["brushed_ss304"]], col)
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (cx, 0.05, h - 0.009)),
        make_socket("grip_L", "left_hand_grasp", (cx, d - 0.01 if helper_handle else 0.11, h - 0.009)),
        make_socket("pan_seat_interior", "pan_seat", (cx, body_cy, 0.008), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("cooking_surface", mat_key, "skillet.surface_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_stockpot(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Revolved stockpot with two welded stainless loop handles and an articulated domed lid."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    r = 0.5 * w
    cx, cy = 0.5 * w, 0.5 * d
    pot_h = h - 0.036

    bm = bmesh.new()
    # Heavy clad cylindrical body with beveled bottom edge and rolled top lip.
    pot_profile = [
        (r * 0.94, 0.0),
        (r * 0.985, 0.010),
        (r * 0.985, pot_h - 0.012),
        (r, pot_h - 0.004),
        (r * 0.99, pot_h),
        (r * 0.955, pot_h - 0.006),
        (r * 0.955, 0.012),
    ]
    lathe_z(bm, cx, cy, pot_profile, segments=20, mat_index=0, smooth=True)
    # The grip socket lies on the inner face of the crossbar. Two return arms
    # meet the bar at its ends and terminate in the pot wall at their own x.
    grip_z = pot_h - 0.046
    bar_radius = 0.005
    arm_offset = 0.042
    wall_at_arm = math.sqrt((0.970 * r) ** 2 - arm_offset ** 2)
    for side in (-1, 1):
        bar_y = cy + side * (cy - bar_radius)
        mount_y = cy + side * wall_at_arm
        cyl_x(bm, cx - 0.048, cx + 0.048, bar_y, grip_z, bar_radius, segments=12, smooth=True)
        for arm_x in (cx - arm_offset, cx + arm_offset):
            cyl_y(bm, arm_x, min(mount_y, bar_y), max(mount_y, bar_y), grip_z, 0.006,
                  segments=8, smooth=True)
    # Internal liquid surface + Bikerman boiling foam meniscus layer (KM2.2)
    cyl_z(bm, cx, cy, pot_h * 0.68, pot_h * 0.72, r * 0.94, segments=16, mat_index=1)
    cyl_z(bm, cx, cy, pot_h * 0.72, pot_h * 0.77, r * 0.93, segments=16, mat_index=2)
    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["liquid_water_clear"], mats["foam_bikerman_white"]], col
    )

    # Domed stainless lid with arched bridge handle reaching exact z = h
    lid_pivot = (cx, cy, pot_h)
    bm_l = bmesh.new()
    lid_profile = [
        (r * 0.99, 0.0),
        (r * 0.98, 0.006),
        (r * 0.72, 0.014),
        (r * 0.12, 0.016),
    ]
    lathe_z(bm_l, 0.0, 0.0, lid_profile, segments=16, mat_index=0, smooth=True)
    box(bm_l, -0.046, -0.008, 0.026, 0.046, 0.008, 0.036, mat_index=0)
    box(bm_l, -0.046, -0.008, 0.012, -0.034, 0.008, 0.026, mat_index=0)
    box(bm_l, 0.034, -0.008, 0.012, 0.046, 0.008, 0.026, mat_index=0)
    lname = f"{p}_lid"
    lobj = finalize_part(lname, bm_l, [mats["brushed_ss304"]], col, lid_pivot, root)

    joints = [make_joint("pot_lid_lift", lname, "z", lid_pivot, 0.0, 0.25, "stockpot.lid_lift_m")]
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (cx, 2 * bar_radius, grip_z)),
        make_socket("grip_R", "right_hand_grasp", (cx, d - 2 * bar_radius, grip_z), (0.0, -1.0, 0.0)),
        make_socket("handle_pull", "right_hand_grasp", (cx, cy, h - 0.01)),
        make_socket("pour_target", "pour_target", (cx, cy, pot_h * 0.78), (0.0, 0.0, 1.0)),
    ]
    thermal = [
        make_thermal_slot("liquid_level", "liquid_water_clear", "stockpot.liquid_temp_k"),
        make_thermal_slot("bikerman_foam", "foam_bikerman_white", "stockpot.foam_height_m"),
    ]
    return AssetGeometry(root, [lobj], joints, [], sockets, thermal)


def _build_hotel_pan(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Hollow GN stainless pan with flanged lip reaching [0,w]x[0,d]x[0,h]
    add_open_top_box_walls(bm, 0.014, 0.014, 0.0, w - 0.014, d - 0.014, h - 0.004, wall=0.004, bottom=0.003, mat_index=0)
    # Perimeter rolled stacking flange
    box(bm, 0.0, 0.0, h - 0.004, w, 0.016, h, mat_index=0)
    box(bm, 0.0, d - 0.016, h - 0.004, w, d, h, mat_index=0)
    box(bm, 0.0, 0.016, h - 0.004, 0.016, d - 0.016, h, mat_index=0)
    box(bm, w - 0.016, 0.016, h - 0.004, w, d - 0.016, h, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (0.008, 0.5 * d, h - 0.002), (1.0, 0.0, 0.0)),
        make_socket("grip_R", "right_hand_grasp", (w - 0.008, 0.5 * d, h - 0.002), (-1.0, 0.0, 0.0)),
        make_socket("pour_target", "pour_target", (0.5 * w, 0.5 * d, 0.5 * h), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("pan_wall", "brushed_ss304", "hotel_pan.temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_carrier_insulated(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Front-load rotomolded thermal catering carrier w/ hinged door, latches & vent cap."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    hinge_off = float(spec["door_hinge_offset_m"])
    front_y = 0.050

    bm = bmesh.new()
    box(bm, 0.0, front_y, 0.0, w, d, h - 0.014, bevel=0.008, mat_index=0)
    # Top recessed stacking rim & rotary steam vent cap reaching exact z = h
    box(bm, 0.02, front_y + 0.02, h - 0.014, w - 0.02, d - 0.02, h, bevel=0.003, mat_index=0)
    cyl_z(bm, 0.5 * w, front_y + 0.16, h - 0.016, h, 0.032, 0.028, segments=16, mat_index=1, smooth=True)
    # Molded structural bumper ribs + recessed side ergonomic carry handles
    for rz in (0.14, 0.30, 0.46):
        box(bm, 0.0, front_y + 0.04, rz, 0.014, d - 0.04, rz + 0.022, mat_index=0)
        box(bm, w - 0.014, front_y + 0.04, rz, w, d - 0.04, rz + 0.022, mat_index=0)
    box(bm, 0.0, 0.25, h - 0.16, 0.020, 0.42, h - 0.10, mat_index=1)
    box(bm, w - 0.020, 0.25, h - 0.16, w, 0.42, h - 0.10, mat_index=1)
    root = finalize_part(p, bm, [mats["carrier_poly_slate"], mats["polymer_handle_dark"]], col)

    # Articulated front insulated door w/ twin heavy compression latches + front steam vent cap
    pivot = (hinge_off, front_y, 0.5 * h)
    bm_d = bmesh.new()
    box(bm_d, -hinge_off + 0.008, -0.040, -0.45 * h, w - hinge_off - 0.008, 0.0, 0.45 * h, bevel=0.004, mat_index=0)
    # Twin nylon compression latches touching y_world = 0.0
    box(bm_d, w - hinge_off - 0.058, -front_y, 0.08, w - hinge_off - 0.024, -0.040, 0.22, mat_index=1)
    box(bm_d, w - hinge_off - 0.058, -front_y, -0.22, w - hinge_off - 0.024, -0.040, -0.08, mat_index=1)
    cyl_y(bm_d, 0.5 * w - hinge_off, -front_y, -0.038, 0.34 * h, 0.018, segments=12, mat_index=1)
    dname = f"{p}_door"
    dobj = finalize_part(dname, bm_d, [mats["carrier_poly_slate"], mats["polymer_handle_dark"]], col, pivot, root)

    joints = [make_joint("carrier_door", dname, "z", pivot, 0.0, math.radians(180.0), "carrier.door_open")]
    swept = [make_swept_local("carrier_door_swing", "door_swing", (0.0, -w, 0.02), (w, front_y, h - 0.02), w)]
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (0.01, 0.33, h - 0.13), (1.0, 0.0, 0.0)),
        make_socket("grip_R", "right_hand_grasp", (w - 0.01, 0.33, h - 0.13), (-1.0, 0.0, 0.0)),
        make_socket("handle_pull", "right_hand_grasp", (w - 0.04, 0.005, 0.5 * h)),
    ]
    thermal = [make_thermal_slot("carrier_vent", "polymer_handle_dark", "carrier.cavity_rh")]
    return AssetGeometry(root, [dobj], joints, swept, sockets, thermal)


def _build_cutting_board(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    box(bm, 0.0, 0.0, 0.0, w, d, h, bevel=0.002, mat_index=0)
    root = finalize_part(p, bm, [mats["hdpe_cutting_board"]], col)
    sockets = [
        make_socket("claw_zone_L", "left_hand_grasp", (0.42 * w, 0.50 * d, h)),
        make_socket("pan_seat_board", "pan_seat", (0.50 * w, 0.50 * d, h), (0.0, 0.0, 1.0)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_chef_knife(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Forged chef knife w/ exact pinch-grip socket & blade edge frame (KM5.1)."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    blade_len = 0.65 * d
    bm = bmesh.new()
    # Forged high-carbon stainless blade spanning [0, blade_len] along Y, heel height = w along X
    box(bm, 0.0, 0.0, 0.5 * h - 0.0018, w, blade_len, 0.5 * h + 0.0018, mat_index=0)
    # Forged steel bolster at balance point
    box(bm, 0.25 * w, blade_len, 0.15 * h, 0.78 * w, blade_len + 0.018, 0.85 * h, mat_index=0)
    # Ergonomic full-tang riveted polymer handle touching z in [0, h], y = d
    box(bm, 0.22 * w, blade_len + 0.018, 0.0, 0.82 * w, d, h, bevel=0.003, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)
    sockets = [
        make_socket("pinch_grip_R", "right_hand_grasp", (0.52 * w, blade_len + 0.012, 0.5 * h), (0.0, -1.0, 0.0)),
        make_socket("grip_R", "right_hand_grasp", (0.52 * w, blade_len + 0.075, 0.5 * h), (0.0, -1.0, 0.0)),
        make_socket("claw_zone_L", "left_hand_grasp", (0.50 * w, 0.35 * blade_len, 0.5 * h), (0.0, -1.0, 0.0)),
    ]
    thermal = [make_thermal_slot("blade_edge", "brushed_ss304", "knife.cutting_force_n")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_slicer_rotary(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """12 in gravity-feed rotary slicer w/ spinning blade, sliding carriage & gauge dial."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Cast anodized aluminum base + motor housing + gauge plate
    box(bm, 0.0, 0.0, 0.0, w, d, 0.14, bevel=0.006, mat_index=0)
    box(bm, 0.05, 0.24, 0.14, 0.24, d - 0.04, 0.38, bevel=0.004, mat_index=0)
    # Thickness index knob on front-left
    cyl_y(bm, 0.12, 0.0, 0.06, 0.18, 0.035, segments=10, mat_index=1)
    root = finalize_part(p, bm, [mats["anodized_aluminum"], mats["polymer_handle_dark"]], col)

    # Articulated spinning rotary steel blade (12 in / 0.304 m dia)
    blade_pivot = (0.30, 0.34, 0.30)
    bm_b = bmesh.new()
    cyl_x(bm_b, -0.006, 0.006, 0.0, 0.0, 0.152, segments=18, mat_index=0)
    bname = f"{p}_rotary_blade"
    bobj = finalize_part(bname, bm_b, [mats["brushed_ss304"]], col, blade_pivot, root)

    # Articulated sliding product carriage with vertical handle reaching exact z = h
    car_pivot = (0.42, 0.24, 0.20)
    bm_c = bmesh.new()
    box(bm_c, -0.08, -0.18, 0.0, 0.12, 0.18, 0.18, mat_index=0)
    cyl_z(bm_c, 0.06, -0.14, 0.18, h - 0.20, 0.016, segments=10, mat_index=1)
    cname = f"{p}_product_carriage"
    cobj = finalize_part(cname, bm_c, [mats["anodized_aluminum"], mats["polymer_handle_dark"]], col, car_pivot, root)

    joints = [
        make_joint("rotary_blade_spin", bname, "x", blade_pivot, 0.0, 2.0 * math.pi, "slicer.blade_rad"),
        make_joint("carriage_slide", cname, "y", car_pivot, -0.18, 0.18, "slicer.carriage_m"),
    ]
    swept = [make_swept_local("carriage_sweep", "slicer_carriage", (0.32, 0.0, 0.18), (w, d, h), 0.18)]
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (0.48, 0.10, 0.36)),
        make_socket("handle_pull", "right_hand_grasp", (0.48, 0.10, 0.36)),
        make_socket("grip_L", "left_hand_grasp", (0.12, 0.02, 0.18)),
    ]
    thermal = [make_thermal_slot("slicer_blade", "brushed_ss304", "slicer.cutting_power_w")]
    return AssetGeometry(root, [bobj, cobj], joints, swept, sockets, thermal)


def _build_grater_box(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    add_open_top_box_walls(bm, 0.0, 0.0, 0.0, w, d, h - 0.045, wall=0.005, bottom=0.004, mat_index=0)
    box(bm, 0.0, 0.0, h - 0.048, w, d, h - 0.040, mat_index=0)
    # Top arch carry handle reaching exact z = h
    box(bm, 0.18 * w, 0.36 * d, h - 0.040, 0.28 * w, 0.64 * d, h, mat_index=1)
    box(bm, 0.72 * w, 0.36 * d, h - 0.040, 0.82 * w, 0.64 * d, h, mat_index=1)
    box(bm, 0.18 * w, 0.36 * d, h - 0.015, 0.82 * w, 0.64 * d, h, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)
    sockets = [
        make_socket("grip_L", "left_hand_grasp", (0.5 * w, 0.5 * d, h - 0.008)),
        make_socket("grip_R", "right_hand_grasp", (0.5 * w, -0.02, 0.5 * h)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_processor_sblade(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Commercial S-blade food processor: motor base, clear polycarbonate bowl, rotating S-blade, pusher."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    cx, cy = 0.5 * w, 0.5 * d
    bm = bmesh.new()
    # Heavy motor base
    box(bm, 0.0, 0.0, 0.0, w, d, 0.16, bevel=0.006, mat_index=0)
    # Clear polycarbonate work bowl + lid
    cyl_z(bm, cx, cy, 0.16, 0.31, 0.095, 0.100, segments=14, mat_index=1)
    # Feed chute & pusher reaching exact z = h
    cyl_z(bm, cx, cy - 0.03, 0.31, h, 0.032, segments=10, mat_index=2)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polycarbonate_clear"], mats["polymer_handle_dark"]], col)

    # Rotating stainless S-blade child object inside bowl
    blade_pivot = (cx, cy, 0.20)
    bm_b = bmesh.new()
    cyl_z(bm_b, 0.0, 0.0, -0.02, 0.08, 0.012, segments=8, mat_index=0)
    box(bm_b, -0.082, -0.014, -0.005, 0.082, 0.014, 0.004, mat_index=0)
    bname = f"{p}_s_blade"
    bobj = finalize_part(bname, bm_b, [mats["brushed_ss304"]], col, blade_pivot, root)

    joints = [make_joint("s_blade_spin", bname, "z", blade_pivot, 0.0, 2.0 * math.pi, "processor.blade_rad")]
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (cx, cy - 0.03, h - 0.02)),
        make_socket("grip_L", "left_hand_grasp", (cx, 0.02, 0.10)),
    ]
    thermal = [make_thermal_slot("s_blade", "brushed_ss304", "processor.shaft_power_w")]
    return AssetGeometry(root, [bobj], joints, [], sockets, thermal)


def _build_tongs_12in(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Lower jaw arm + rear spring hinge block touching y = d
    box(bm, 0.0, 0.0, 0.0, w, d, 0.010, mat_index=0)
    box(bm, 0.25 * w, d - 0.024, 0.010, 0.75 * w, d, h, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    # Articulated upper jaw arm pivoted at rear spring hinge (X axis)
    pivot = (0.5 * w, d - 0.012, 0.5 * h)
    bm_u = bmesh.new()
    box(bm_u, -0.5 * w, -(d - 0.012), 0.5 * h - 0.010, 0.5 * w, 0.012, 0.5 * h, mat_index=0)
    uname = f"{p}_upper_arm"
    uobj = finalize_part(uname, bm_u, [mats["brushed_ss304"]], col, pivot, root)
    joints = [make_joint("tongs_pinch", uname, "x", pivot, 0.0, math.radians(30.0), "tongs.open_rad")]
    swept = [make_swept_local("tongs_jaw_arc", "door_swing", (0.0, 0.0, 0.0), (w, d, h + 0.08), 0.08)]
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (0.5 * w, 0.65 * d, 0.5 * h), (0.0, -1.0, 0.0)),
        make_socket("grip_L", "left_hand_grasp", (0.5 * w, 0.65 * d, 0.5 * h), (0.0, -1.0, 0.0)),
    ]
    return AssetGeometry(root, [uobj], joints, swept, sockets, [])


def _build_spatula(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Slotted flexible turner blade (3 parallel bars) + angled crank neck + handle
    for bx in (0.0, 0.38 * w, 0.76 * w):
        box(bm, bx, 0.0, 0.0, bx + 0.24 * w, 0.145, 0.004, mat_index=0)
    box(bm, 0.0, 0.0, 0.0, w, 0.018, 0.004, mat_index=0)
    box(bm, 0.0, 0.132, 0.0, w, 0.155, 0.006, mat_index=0)
    box(bm, 0.38 * w, 0.155, 0.004, 0.62 * w, 0.205, h - 0.008, mat_index=0)
    box(bm, 0.30 * w, 0.205, h - 0.018, 0.70 * w, d, h, bevel=0.002, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)
    sockets = [make_socket("grip_R", "right_hand_grasp", (0.5 * w, 0.80 * d, h - 0.009), (0.0, -1.0, 0.0))]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_whisk(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    cx, cz = 0.5 * w, 0.5 * h
    bm = bmesh.new()
    # Cylindrical sealed stainless handle [0.165, d]
    cyl_y(bm, cx, 0.165, d, cz, 0.013, segments=10, mat_index=0)
    # Balloon wire loops (12-seg ellipsoid touches exact x=0..w, z=0..h, y=0..0.170)
    uv_ellipsoid(bm, cx, 0.085, cz, 0.5 * w, 0.085, 0.5 * h, u_segs=12, v_rings=6, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [make_socket("grip_R", "right_hand_grasp", (cx, 0.78 * d, cz), (0.0, -1.0, 0.0))]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_ladle(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    r = 0.5 * w
    bm = bmesh.new()
    # Hemispherical bowl at y in [0, w], z in [0, 0.048]
    cyl_z(bm, r, r, 0.0, 0.048, r * 0.75, r, segments=12, mat_index=0)
    # Long one-piece stainless handle rising to z = h at y = d
    box(bm, r - 0.009, w - 0.01, 0.042, r + 0.009, d, h, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (r, 0.78 * d, h - 0.01), (0.0, -1.0, 0.0)),
        make_socket("pour_target", "pour_target", (r, r, 0.048), (0.0, 0.0, 1.0)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_deglaze_bottle(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Smooth 24-segment revolved Bordeaux deglazing wine bottle with punt, shoulder curve, neck lip & foil."""
    w, _depth, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    r = 0.5 * w
    bm = bmesh.new()
    # Continuous smooth Bordeaux glass bottle profile (24-gon hits exact x in [0,w], y in [0,w], z in [0,h])
    profile = [
        (r * 0.88, 0.0),
        (r * 0.99, 0.008),
        (r, 0.025),
        (r, 0.165),
        (r * 0.96, 0.190),
        (r * 0.78, 0.212),
        (r * 0.48, 0.232),
        (0.0145, 0.246),
        (0.0140, h - 0.014),
        (0.0168, h - 0.009),
        (0.0168, h - 0.003),
        (0.0135, h),
    ]
    lathe_z(bm, r, r, profile, segments=24, mat_index=0, smooth=True)
    # Dark foil neck collar ring just below pouring lip
    cyl_z(bm, r, r, h - 0.048, h - 0.012, 0.0152, 0.0148, segments=16, mat_index=1, smooth=True)
    root = finalize_part(p, bm, [mats["wine_burgundy_glass"], mats["polymer_handle_dark"]], col)
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (r, 0.0, 0.14)),
        make_socket("pour_target", "pour_target", (r, r, h), (0.0, 0.0, 1.0)),
    ]
    return AssetGeometry(root, [], [], [], sockets, [])


def _build_food_steak(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Sculpted organic ribeye steak w/ asymmetric spinalis lobe, beveled crust & cook_shrinkage morph."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()

    # Asymmetric organic ribeye contour normalized strictly to [0, w] x [0, d]
    segs = 20
    raw_pts: list[tuple[float, float]] = []
    for s in range(segs):
        a = 2.0 * math.pi * (s / segs)
        # Kidney / ribeye eye + spinalis cap modulation
        rmod = 1.0 + 0.14 * math.cos(a - 0.55) - 0.10 * math.cos(2.0 * a + 0.35) + 0.06 * math.sin(3.0 * a)
        raw_pts.append((math.cos(a) * rmod, math.sin(a) * rmod))
    min_rx = min(pt[0] for pt in raw_pts)
    max_rx = max(pt[0] for pt in raw_pts)
    min_ry = min(pt[1] for pt in raw_pts)
    max_ry = max(pt[1] for pt in raw_pts)
    contour = [
        (((pt[0] - min_rx) / (max_rx - min_rx)) * w, ((pt[1] - min_ry) / (max_ry - min_ry)) * d)
        for pt in raw_pts
    ]
    cx = 0.5 * w
    cy = 0.5 * d

    # 5-ring closed smooth loft for thick flat-seared ribeye slab (z in [0.002, h])
    z_layers = [
        (0.002, 0.88),
        (0.007, 0.99),
        (0.50 * h, 1.00),
        (h - 0.006, 0.95),
        (h - 0.001, 0.72),
    ]
    rings: list[list[Any]] = []
    for z_val, scale_xy in z_layers:
        ring = []
        for idx, (px, py) in enumerate(contour):
            a = 2.0 * math.pi * (idx / segs)
            # Subtle organic crown undulation on top surface without breaching z = h
            und = 0.0
            if z_val > 0.6 * h:
                und = -0.0014 * (0.5 + 0.5 * math.sin(2.0 * a + 0.6))
            vx = cx + (px - cx) * scale_xy
            vy = cy + (py - cy) * scale_xy
            ring.append(bm.verts.new((vx, vy, z_val + und)))
        rings.append(ring)

    v_bot = bm.verts.new((cx, cy, 0.002))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((v_bot, rings[0][sn], rings[0][s]))
        f.material_index = 0
        f.smooth = True
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = 0
            f.smooth = True
    v_top = bm.verts.new((cx, cy, h))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((v_top, rings[-1][s], rings[-1][sn]))
        f.material_index = 0
        f.smooth = True

    # Contoured pan-fond glaze pad tucked strictly beneath the ribeye footprint (z in [0.0, 0.0025])
    cyl_z(bm, cx, cy, 0.0, 0.0025, 0.36 * min(w, d), 0.34 * min(w, d), segments=16, mat_index=1, smooth=True)

    root = finalize_part(p, bm, [mats["steak_maillard_crust"], mats["steak_fond_brown"]], col)

    # Real Blender shape key -> glTF 2.0 morph target (22% radial & thickness cook shrinkage!)
    root.shape_key_add(name="Basis", from_mix=False)
    sk = root.shape_key_add(name="cook_shrinkage", from_mix=False)
    for v_idx, v in enumerate(root.data.vertices):
        co = v.co
        if co.z > 0.0026:
            sk.data[v_idx].co = (
                cx + (co.x - cx) * 0.82,
                cy + (co.y - cy) * 0.82,
                0.002 + (co.z - 0.002) * 0.78,
            )
    thermal = [
        make_thermal_slot("maillard_crust", "steak_maillard_crust", "steak.maillard_index"),
        make_thermal_slot("fond_residue", "steak_fond_brown", "steak.fond_mass_g"),
    ]
    return AssetGeometry(root, [], [], [], [], thermal, morph_target_names=["cook_shrinkage"])


def _build_food_fry_load(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Bed of 3/8 in (9.5 mm) straight-cut golden French fry prisms filling exact [0,w]x[0,d]x[0,h]
    box(bm, 0.0, 0.0, 0.0, w, d, h * 0.65, bevel=0.004, mat_index=0)
    for row in range(4):
        for col_i in range(4):
            fx0 = col_i * (w / 4.0) + 0.004
            fy0 = row * (d / 4.0) + 0.004
            box(bm, fx0, fy0, h * 0.60, min(w, fx0 + 0.026), min(d, fy0 + 0.060), h, mat_index=0)
    root = finalize_part(p, bm, [mats["fry_golden_crust"]], col)
    thermal = [make_thermal_slot("fry_crust_oil", "fry_golden_crust", "fries.crust_tg_k")]
    return AssetGeometry(root, [], [], [], [], thermal)


def _build_food_egg(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Spread albumen white + domed yolk center
    uv_ellipsoid(bm, 0.5 * w, 0.5 * d, 0.0035, 0.5 * w, 0.5 * d, 0.0035, 16, 8, mat_index=0)
    uv_ellipsoid(bm, 0.5 * w, 0.5 * d, 0.5 * h, 0.024, 0.024, 0.5 * h, 14, 8, mat_index=1)
    root = finalize_part(p, bm, [mats["egg_albumen_white"], mats["egg_yolk_gold"]], col)
    thermal = [
        make_thermal_slot("egg_albumen", "egg_albumen_white", "egg.albumen_gel_frac"),
        make_thermal_slot("egg_yolk", "egg_yolk_gold", "egg.yolk_coag_frac"),
    ]
    return AssetGeometry(root, [], [], [], [], thermal)


def _build_food_sourdough_boule(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Artisan hearth sourdough boule w/ flat hearth base, baker's lame ear slash & +85% oven_spring morph."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    rx, ry = 0.5 * w, 0.5 * d
    cx, cy = rx, ry
    bm = bmesh.new()

    segs = 24
    # Flat hearth bottom -> rounded belly -> high crown with sculpted asymmetric lame-slash ear ridge
    lat_spec = [
        (0.76, 0.000),
        (0.94, 0.14 * h),
        (1.00, 0.36 * h),
        (0.95, 0.58 * h),
        (0.80, 0.77 * h),
        (0.54, 0.90 * h),
        (0.24, 0.975 * h),
    ]
    rings: list[list[Any]] = []
    for r_frac, z_base in lat_spec:
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * (s / segs)
            ca, sa = math.cos(a), math.sin(a)
            px = cx + rx * r_frac * ca
            py = cy + ry * r_frac * sa
            pz = z_base
            # Sculpted baker's lame slash groove & raised oven-spring ear across upper dome
            if z_base > 0.52 * h:
                # Diagonal slash axis u = (x - cx)*0.78 + (y - cy)*0.62
                u = ((px - cx) / rx) * 0.78 + ((py - cy) / ry) * 0.62
                along = -((px - cx) / rx) * 0.62 + ((py - cy) / ry) * 0.78
                envelope = max(0.0, 1.0 - (along * 1.15) ** 2)
                # Negative crease on one side of slash, raised crispy ear lip on the opposite side
                crease = -0.075 * h * math.exp(-((u + 0.10) / 0.13) ** 2) * envelope
                ear = 0.055 * h * math.exp(-((u - 0.14) / 0.16) ** 2) * envelope
                pz = max(0.005, min(h, pz + crease + ear))
            ring.append(bm.verts.new((px, py, pz)))
        rings.append(ring)

    v_bot = bm.verts.new((cx, cy, 0.0))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((v_bot, rings[0][sn], rings[0][s]))
        f.material_index = 0
        f.smooth = False
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = 0
            f.smooth = True
    v_top = bm.verts.new((cx, cy, h))
    for s in range(segs):
        sn = (s + 1) % segs
        f = bm.faces.new((v_top, rings[-1][s], rings[-1][sn]))
        f.material_index = 0
        f.smooth = True

    root = finalize_part(p, bm, [mats["sourdough_crust_brown"]], col)

    # Real glTF 2.0 morph target: linear scale 1.2276^3 = 1.850 (+85% volume oven spring!)
    root.shape_key_add(name="Basis", from_mix=False)
    sk = root.shape_key_add(name="oven_spring", from_mix=False)
    scale = 1.85 ** (1.0 / 3.0)
    for v_idx, v in enumerate(root.data.vertices):
        co = v.co
        sk.data[v_idx].co = (cx + (co.x - cx) * scale, cy + (co.y - cy) * scale, co.z * scale)

    thermal = [make_thermal_slot("sourdough_crust", "sourdough_crust_brown", "boule.crust_browning")]
    return AssetGeometry(root, [], [], [], [], thermal, morph_target_names=["oven_spring"])


def _build_food_braised_portion(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Braising jus layer + 6 braised protein portions arranged across GN 1/1 bed
    box(bm, 0.0, 0.0, 0.0, w, d, 0.022, mat_index=1)
    pw = (w - 0.04) / 3.0
    pd = (d - 0.03) / 2.0
    for r in range(2):
        for c in range(3):
            x0 = 0.01 + c * (pw + 0.01)
            y0 = 0.01 + r * (pd + 0.01)
            box(bm, x0, y0, 0.018, x0 + pw, y0 + pd, h, bevel=0.008, mat_index=0)
    root = finalize_part(p, bm, [mats["braised_beef_dark"], mats["steak_fond_brown"]], col)
    thermal = [make_thermal_slot("braised_portions", "braised_beef_dark", "braise.core_temp_k")]
    return AssetGeometry(root, [], [], [], [], thermal)


COOKWARE_AND_FOOD_SPECS: list[AssetBuildSpec] = [
    AssetBuildSpec("NSF-SKILLET-8IN", "cookware_and_food", "cookware", "surfaces/cookware-cast-iron-seasoned", 800, lambda s, m, c: _build_skillet(s, m, c, "cast_iron_seasoned", False)),
    AssetBuildSpec("NSF-SKILLET-10IN", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, lambda s, m, c: _build_skillet(s, m, c, "brushed_ss304", False)),
    AssetBuildSpec("NSF-SKILLET-12IN", "cookware_and_food", "cookware", "surfaces/cookware-carbon-steel", 800, lambda s, m, c: _build_skillet(s, m, c, "carbon_steel_dark", True)),
    AssetBuildSpec("NSF-SKILLET-14IN", "cookware_and_food", "cookware", "surfaces/cookware-ptfe-nonstick", 800, lambda s, m, c: _build_skillet(s, m, c, "ptfe_nonstick", True)),
    AssetBuildSpec("NSF-STOCKPOT-8QT", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_stockpot),
    AssetBuildSpec("NSF-STOCKPOT-20QT", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_stockpot),
    AssetBuildSpec("NSF-STOCKPOT-40QT", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_stockpot),
    AssetBuildSpec("NSF-HOTEL-PAN-FULL-2IN", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_hotel_pan),
    AssetBuildSpec("NSF-HOTEL-PAN-FULL-4IN", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 420, _build_hotel_pan),
    AssetBuildSpec("NSF-HOTEL-PAN-FULL-6IN", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_hotel_pan),
    AssetBuildSpec("NSF-HOTEL-PAN-HALF-4IN", "cookware_and_food", "cookware", "surfaces/cookware-ss304", 800, _build_hotel_pan),
    AssetBuildSpec("NSF-CARRIER-INSULATED", "cookware_and_food", "cookware", "surfaces/doorway-gosney-olama-infiltration", 800, _build_carrier_insulated),
    AssetBuildSpec("NSF-CUTTING-BOARD-HDPE-24X18", "cookware_and_food", "utensil", "surfaces/atkins-blade-food-cutting", 120, _build_cutting_board),
    AssetBuildSpec("NSF-CHEF-KNIFE-8IN", "cookware_and_food", "utensil", "surfaces/atkins-blade-food-cutting", 800, _build_chef_knife),
    AssetBuildSpec("NSF-CHEF-KNIFE-10IN", "cookware_and_food", "utensil", "surfaces/atkins-blade-food-cutting", 360, _build_chef_knife),
    AssetBuildSpec("NSF-SLICER-ROTARY", "cookware_and_food", "appliance", "surfaces/atkins-blade-food-cutting", 2200, _build_slicer_rotary),
    AssetBuildSpec("NSF-GRATER-BOX", "cookware_and_food", "utensil", "surfaces/atkins-blade-food-cutting", 800, _build_grater_box),
    AssetBuildSpec("NSF-PROCESSOR-SBLADE", "cookware_and_food", "appliance", "surfaces/atkins-blade-food-cutting", 1800, _build_processor_sblade),
    AssetBuildSpec("NSF-TONGS-12IN", "cookware_and_food", "utensil", "surfaces/cookware-ss304", 800, _build_tongs_12in),
    AssetBuildSpec("NSF-SPATULA-SLOTTED", "cookware_and_food", "utensil", "surfaces/cookware-ss304", 800, _build_spatula),
    AssetBuildSpec("NSF-WHISK-12IN", "cookware_and_food", "utensil", "surfaces/cookware-ss304", 800, _build_whisk),
    AssetBuildSpec("NSF-LADLE-8OZ", "cookware_and_food", "utensil", "surfaces/cookware-ss304", 800, _build_ladle),
    AssetBuildSpec("NSF-DEGLAZE-BOTTLE", "cookware_and_food", "utensil", "surfaces/cookware-copper", 800, _build_deglaze_bottle),
    AssetBuildSpec("ARCH-FOOD-STEAK-RIBEYE", "cookware_and_food", "food", "kinetics/maillard-browning", 800, _build_food_steak, has_morph_targets=True),
    AssetBuildSpec("ARCH-FOOD-FRY-LOAD", "cookware_and_food", "food", "kinetics/crust-glass-transition-gordon-taylor", 800, _build_food_fry_load),
    AssetBuildSpec("ARCH-FOOD-EGG-FRIED", "cookware_and_food", "food", "kinetics/egg-albumen-two-stage", 800, _build_food_egg),
    AssetBuildSpec("ARCH-FOOD-SOURDOUGH-BOULE", "cookware_and_food", "food", "kinetics/yeast-rosso-fermentation", 800, _build_food_sourdough_boule, has_morph_targets=True),
    AssetBuildSpec("ARCH-FOOD-BRAISED-PAN-PORTION", "cookware_and_food", "food", "kinetics/meat-collagen-gelatin-hydrolysis", 800, _build_food_braised_portion),
]
