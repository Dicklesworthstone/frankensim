"""Cold-line, ventilation, dish-pit & transport parametric Blender 5.3 builders (KM10.2).

19 dimension-accurate articulated NSF-* infrastructure assets, each strictly <= 2,500 tris,
watertight with outward normals, physical hinge/caster pivots, and KM10.6 sockets.
"""

from __future__ import annotations

import math
from typing import Any

import bmesh

from ._common import (
    AssetBuildSpec,
    AssetGeometry,
    add_caster_wheel,
    add_four_legs,
    add_open_top_box_walls,
    add_tubular_leg,
    box,
    cyl_y,
    cyl_z,
    finalize_part,
    make_joint,
    make_socket,
    make_swept_local,
    make_thermal_slot,
    node_prefix,
)


def _build_walkin(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    wall_t = 0.102  # 4 in EISA polyurethane panel
    front_y = 0.075  # Cam-lift door handle inside [0, front_y]
    door_x0, door_w, door_h = 0.76, 0.914, 1.981

    bm = bmesh.new()
    # Diamond-plate insulated floor + ceiling + back/left/right panels
    box(bm, 0.0, front_y, 0.0, w, d, wall_t, mat_index=0)
    box(bm, 0.0, front_y, h - wall_t, w, d, h, mat_index=0)
    box(bm, 0.0, d - wall_t, wall_t, w, d, h - wall_t, mat_index=0)
    box(bm, 0.0, front_y, wall_t, wall_t, d - wall_t, h - wall_t, mat_index=0)
    box(bm, w - wall_t, front_y, wall_t, w, d - wall_t, h - wall_t, mat_index=0)
    # Front wall panels flanking clear doorway opening
    box(bm, wall_t, front_y, wall_t, door_x0, front_y + wall_t, h - wall_t, mat_index=0)
    box(bm, door_x0 + door_w, front_y, wall_t, w - wall_t, front_y + wall_t, h - wall_t, mat_index=0)
    box(bm, door_x0, front_y, door_h, door_x0 + door_w, front_y + wall_t, h - wall_t, mat_index=0)
    # Ceiling evaporator fan-coil unit with frost shader slot
    box(bm, 0.5 * w - 0.45, d - 0.55, h - wall_t - 0.30, 0.5 * w + 0.45, d - 0.18, h - wall_t - 0.04, mat_index=1)
    # Interior multi-tier wire shelving along left/right walls
    for sz in (0.30, 0.85, 1.40):
        box(bm, wall_t + 0.04, front_y + 0.35, sz, wall_t + 0.52, d - wall_t - 0.15, sz + 0.025, mat_index=0)
        box(bm, w - wall_t - 0.52, front_y + 0.35, sz, w - wall_t - 0.04, d - wall_t - 0.15, sz + 0.025, mat_index=0)

    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["frost_evaporator"]], col)

    # Articulated heavy cam-lift door w/ interior safety glow push-release
    hinge_x = door_x0 + 0.03
    pivot = (hinge_x, front_y, wall_t + 0.5 * (door_h - wall_t))
    dh = door_h - wall_t
    bm_d = bmesh.new()
    box(bm_d, -0.03, -0.045, -0.5 * dh, door_w - 0.03, 0.0, 0.5 * dh, bevel=0.004, mat_index=0)
    # Exterior cam-lift lever handle touching y_world = 0.0
    box(bm_d, door_w - 0.12, -front_y, -0.08, door_w - 0.07, -0.045, 0.12, mat_index=1)
    # Interior glow safety push-release mushroom button
    cyl_y(bm_d, door_w - 0.11, 0.0, 0.035, 0.05, 0.026, segments=10, mat_index=2)
    dname = f"{p}_cam_door"
    dobj = finalize_part(
        dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"], mats["digital_led_green"]], col, pivot, root
    )

    # Translucent PVC strip-curtain blades (individually articulated along top X axis)
    strips = []
    joints = [
        make_joint("cam_lift_door", dname, "z", pivot, 0.0, math.radians(110.0), "walkin.door_open")
    ]
    n_strips = 5
    sw = door_w / n_strips
    for idx in range(n_strips):
        spivot = (door_x0 + (idx + 0.5) * sw, front_y + wall_t + 0.015, door_h - 0.02)
        bm_s = bmesh.new()
        box(bm_s, -0.48 * sw, -0.004, -(dh - 0.06), 0.48 * sw, 0.004, 0.0, mat_index=0)
        sname = f"{p}_pvc_strip_{idx}"
        sobj = finalize_part(sname, bm_s, [mats["pvc_strip_clear"]], col, spivot, root)
        strips.append(sobj)
        joints.append(
            make_joint(f"pvc_strip_{idx}", sname, "x", spivot, -0.9, 0.9, f"walkin.strip_{idx}_rad")
        )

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


def _build_reachin_or_blast(
    spec: dict[str, Any], mats: dict[str, Any], col: Any, doors: int = 1
) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    hinge_off = float(spec["door_hinge_offset_m"])
    swing_rad = math.radians(float(spec["door_swing_deg"]))
    front_y = 0.065
    leg_h = 0.152 if h > 1.2 else 0.100

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.06, radius=0.020)
    box(bm, 0.0, front_y, leg_h, w, d, h, bevel=0.005, mat_index=0)
    # Upper louvered condenser panel + digital thermostat display
    if h > 1.2:
        box(bm, 0.05, front_y - 0.015, h - 0.19, w - 0.05, front_y, h - 0.03, mat_index=1)
        box(bm, 0.5 * w - 0.06, front_y - 0.020, h - 0.13, 0.5 * w + 0.06, front_y - 0.014, h - 0.07, mat_index=2)
    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"], mats["digital_led_green"]], col
    )

    door_z0 = leg_h + 0.04
    door_z1 = h - (0.22 if h > 1.2 else 0.04)
    door_h = door_z1 - door_z0
    door_objs = []
    joints = []
    swept = []
    sockets = [make_socket("stance_front", "stance_anchor", (0.5 * w, -0.50, 0.0))]

    if doors == 1:
        dw = w - 0.02
        pivot = (hinge_off, front_y, 0.5 * (door_z0 + door_z1))
        bm_d = bmesh.new()
        box(bm_d, -hinge_off + 0.01, -0.038, -0.5 * door_h, dw - hinge_off + 0.01, 0.0, 0.5 * door_h, bevel=0.003, mat_index=0)
        box(bm_d, dw - hinge_off - 0.045, -front_y, -0.14, dw - hinge_off - 0.022, -0.038, 0.14, mat_index=1)
        dname = f"{p}_door"
        door_objs.append(finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root))
        joints.append(make_joint("front_door", dname, "z", pivot, 0.0, swing_rad, "cabinet.door_open"))
        swept.append(make_swept_local("door_swing", "door_swing", (0.0, -dw, door_z0), (w, front_y, door_z1), dw))
        sockets.append(make_socket("handle_pull", "right_hand_grasp", (w - 0.04, 0.005, 0.5 * (door_z0 + door_z1))))
        sockets.append(make_socket("grip_R", "right_hand_grasp", (w - 0.04, 0.005, 0.5 * (door_z0 + door_z1))))
    else:
        dw = 0.5 * w - 0.015
        for side, px, dx0, dx1, hx, hmin, hmax in (
            ("left", hinge_off, -hinge_off + 0.01, dw - hinge_off + 0.01, dw - hinge_off - 0.04, 0.0, swing_rad),
            ("right", w - hinge_off, -(dw - hinge_off + 0.01), hinge_off - 0.01, -(dw - hinge_off) + 0.02, -swing_rad, 0.0),
        ):
            pivot = (px, front_y, 0.5 * (door_z0 + door_z1))
            bm_d = bmesh.new()
            box(bm_d, dx0, -0.038, -0.5 * door_h, dx1, 0.0, 0.5 * door_h, bevel=0.003, mat_index=0)
            box(bm_d, hx, -front_y, -0.12, hx + 0.022, -0.038, 0.12, mat_index=1)
            dname = f"{p}_door_{side}"
            door_objs.append(finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root))
            joints.append(make_joint(f"door_{side}", dname, "z", pivot, hmin, hmax, f"cabinet.door_{side}_open"))
        swept.append(make_swept_local("dual_door_swing", "door_swing", (0.0, -dw, door_z0), (w, front_y, door_z1), dw))
        sockets.append(make_socket("handle_pull", "right_hand_grasp", (0.5 * w + 0.04, 0.005, 0.5 * (door_z0 + door_z1))))
        sockets.append(make_socket("grip_L", "left_hand_grasp", (0.5 * w - 0.04, 0.005, 0.5 * (door_z0 + door_z1))))
        sockets.append(make_socket("grip_R", "right_hand_grasp", (0.5 * w + 0.04, 0.005, 0.5 * (door_z0 + door_z1))))

    if "BLAST" in spec["archetype_id"]:
        sockets.append(make_socket("rack_dock_blast", "rack_dock", (0.5 * w, 0.45, leg_h + 0.06)))
    thermal = [make_thermal_slot("thermostat_display", "digital_led_green", "cooler.cavity_temp_k")]
    return AssetGeometry(root, door_objs, joints, swept, sockets, thermal)


def _build_makeline_cold_72(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    front_y = 0.060
    leg_h = 0.130

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.065, radius=0.020)
    box(bm, 0.0, front_y, leg_h, w, d, work_z, bevel=0.004, mat_index=0)
    # Full-length front HDPE cutting board
    box(bm, 0.02, front_y, work_z, w - 0.02, front_y + 0.28, work_z + 0.022, mat_index=1)
    # Rear refrigerated GN 1/6 pan rail frame
    add_open_top_box_walls(bm, 0.04, front_y + 0.30, work_z - 0.04, w - 0.04, d - 0.04, work_z + 0.06, 0.025, 0.02, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["hdpe_cutting_board"]], col)

    # Articulated insulated stainless flip-lid pivoted at rear X axis reaching exact z = h
    lid_pivot = (0.5 * w, d - 0.04, work_z + 0.06)
    bm_l = bmesh.new()
    box(bm_l, -0.5 * w + 0.04, -(d - front_y - 0.34), 0.0, 0.5 * w - 0.04, 0.0, h - (work_z + 0.06), bevel=0.004, mat_index=0)
    lid_name = f"{p}_flip_lid"
    lid_obj = finalize_part(lid_name, bm_l, [mats["brushed_ss304"]], col, lid_pivot, root)

    # Dual undercounter doors reaching y_world = 0.0
    dw = 0.5 * w - 0.025
    door_z0, door_z1 = leg_h + 0.03, work_z - 0.05
    dh = door_z1 - door_z0
    door_objs = [lid_obj]
    joints = [make_joint("flip_lid", lid_name, "x", lid_pivot, 0.0, math.radians(105.0), "makeline.lid_open")]
    for side, px, dx0, dx1, hx, hmin, hmax in (
        ("left", 0.03, -0.02, dw - 0.02, dw - 0.055, 0.0, math.radians(110.0)),
        ("right", w - 0.03, -(dw - 0.02), 0.02, -(dw - 0.035), -math.radians(110.0), 0.0),
    ):
        dpiv = (px, front_y, 0.5 * (door_z0 + door_z1))
        bm_d = bmesh.new()
        box(bm_d, dx0, -0.035, -0.5 * dh, dx1, 0.0, 0.5 * dh, mat_index=0)
        box(bm_d, hx, -front_y, -0.10, hx + 0.022, -0.035, 0.10, mat_index=1)
        dname = f"{p}_door_{side}"
        door_objs.append(finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, dpiv, root))
        joints.append(make_joint(f"door_{side}", dname, "z", dpiv, hmin, hmax, f"makeline.door_{side}_open"))

    swept = [make_swept_local("makeline_doors", "door_swing", (0.0, -dw, door_z0), (w, front_y, door_z1), dw)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, front_y + 0.30, work_z + 0.10)),
        make_socket("claw_zone_L", "left_hand_grasp", (0.45 * w, front_y + 0.14, work_z + 0.022)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_rail", "pan_seat", (0.5 * w, 0.55, work_z + 0.02), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("cold_rail", "brushed_ss304", "makeline.rail_temp_k")]
    return AssetGeometry(root, door_objs, joints, swept, sockets, thermal)


def _build_steamtable_hot_60(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    add_four_legs(bm, w, d, 0.62, inset=0.055, radius=0.020)
    # Undershelf
    box(bm, 0.055, 0.055, 0.22, w - 0.055, d - 0.055, 0.25, mat_index=0)
    # Upper 4-well insulated steam body
    box(bm, 0.0, 0.18, 0.62, w, d, h - 0.04, bevel=0.003, mat_index=0)
    # Front HDPE plating shelf touching y = 0.0
    box(bm, 0.0, 0.0, h - 0.03, w, 0.20, h, mat_index=1)
    # 4 hot water wells along top
    well_w = (w - 0.18) / 4.0
    for i in range(4):
        wx0 = 0.04 + i * (well_w + 0.03)
        add_open_top_box_walls(bm, wx0, 0.24, h - 0.04, wx0 + well_w, d - 0.06, h, 0.015, 0.015, mat_index=0)
        box(bm, wx0 + 0.018, 0.26, h - 0.022, wx0 + well_w - 0.018, d - 0.08, h - 0.010, mat_index=2)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["hdpe_cutting_board"], mats["liquid_water_clear"]], col)
    sockets = [
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_well_0", "pan_seat", (0.20, 0.48, h), (0.0, 0.0, 1.0)),
    ]
    thermal = [make_thermal_slot("steam_wells", "liquid_water_clear", "steamtable.well_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_icemachine(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.152
    bin_top = 1.12
    front_y = 0.050

    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.055, radius=0.020)
    # Lower insulated storage bin with internal ice-bed plane
    box(bm, 0.0, front_y, leg_h, w, d, bin_top, bevel=0.004, mat_index=0)
    box(bm, 0.08, front_y + 0.06, bin_top - 0.25, w - 0.08, d - 0.10, bin_top - 0.18, mat_index=2)
    # Upper modular cuber head reaching z = h
    box(bm, 0.0, front_y + 0.08, bin_top, w, d, h, bevel=0.004, mat_index=0)
    # Side condenser louver grille slats (waste-heat plume visualization slot!)
    for idx in range(6):
        lz = bin_top + 0.10 + idx * 0.085
        box(bm, w - 0.018, 0.22, lz, w, d - 0.12, lz + 0.032, mat_index=1)
    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"], mats["ice_cube_translucent"]], col
    )

    # Articulated slanted bin flip-door on X axis
    pivot = (0.5 * w, front_y, bin_top - 0.04)
    bm_d = bmesh.new()
    box(bm_d, -0.45 * w, -0.032, -0.34, 0.45 * w, 0.0, 0.0, bevel=0.003, mat_index=0)
    box(bm_d, -0.18, -front_y, -0.28, 0.18, -0.032, -0.24, mat_index=1)
    dname = f"{p}_bin_door"
    dobj = finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root)

    joints = [make_joint("bin_flip_door", dname, "x", pivot, 0.0, math.radians(70.0), "icemachine.bin_open")]
    swept = [make_swept_local("ice_door_swing", "door_swing", (0.04, -0.32, bin_top - 0.36), (w - 0.04, front_y, bin_top + 0.12), 0.32)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.01, bin_top - 0.30)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
    ]
    thermal = [make_thermal_slot("condenser_louvers", "polymer_handle_dark", "icemachine.waste_heat_w")]
    return AssetGeometry(root, [dobj], joints, swept, sockets, thermal)


def _build_hood_canopy(
    spec: dict[str, Any], mats: dict[str, Any], col: Any, type1: bool = True
) -> AssetGeometry:
    """Hollow open-bottom stainless canopy hood with 45-deg grease baffle bank & vapor-tight LEDs."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # Hollow perimeter canopy skirt (front, back, left, right, roof) so underside cavity is visibly open!
    t = 0.042
    roof_z0 = h - 0.10
    box(bm, 0.0, 0.0, 0.0, w, t, roof_z0, bevel=0.002, mat_index=0)  # Front apron
    box(bm, 0.0, d - t, 0.0, w, d, roof_z0, bevel=0.002, mat_index=0)  # Rear back wall
    box(bm, 0.0, t, 0.0, t, d - t, roof_z0, mat_index=0)  # Left cheek
    box(bm, w - t, t, 0.0, w, d - t, roof_z0, mat_index=0)  # Right cheek
    box(bm, 0.0, 0.0, roof_z0, w, d, h - 0.055, bevel=0.004, mat_index=0)  # Upper plenum deck
    # Front makeup-air (MUA) perforated diffuser lip, stepped grease-baffle bank & recessed LEDs (Type I)
    if type1:
        box(bm, t, t, 0.0, w - t, 0.18, 0.12, mat_index=1)
        baffles = max(4, min(8, int(round(w / 0.48))))
        bw = (w - 0.18) / baffles
        for i in range(baffles):
            bx0 = 0.09 + i * bw + 0.012
            # Stepped baffle filter frame sloped toward rear grease trough
            box(bm, bx0, d - 0.36, 0.14, bx0 + bw - 0.024, d - 0.14, 0.24, mat_index=1)
            box(bm, bx0, d - 0.28, 0.24, bx0 + bw - 0.024, d - 0.06, roof_z0 - 0.02, mat_index=1)
        # Rear stainless grease drip gutter rail
        box(bm, t, d - 0.16, 0.04, w - t, d - t, 0.10, mat_index=0)
        for lx in (0.28 * w, 0.72 * w):
            box(bm, lx - 0.16, 0.40 * d, roof_z0 - 0.035, lx + 0.16, 0.54 * d, roof_z0, mat_index=2)
    # Top exhaust duct collar reaching exact z = h
    cw, cd = min(0.60, 0.35 * w), min(0.30, 0.30 * d)
    box(bm, 0.5 * (w - cw), 0.5 * (d - cd), h - 0.055, 0.5 * (w + cw), 0.5 * (d + cd), h, mat_index=0)
    root = finalize_part(
        p, bm, [mats["brushed_ss304"], mats["stainless_backsplash"], mats["digital_led_green"]], col
    )
    thermal = [make_thermal_slot("hood_plume_capture", "stainless_backsplash", "hood.exhaust_cfm")]
    return AssetGeometry(root, [], [], [], [], thermal)


def _build_dishwasher_door(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    leg_h = 0.18
    bm = bmesh.new()
    add_four_legs(bm, w, d, leg_h, inset=0.05, radius=0.020)
    box(bm, 0.0, 0.04, leg_h, w, d, work_z, bevel=0.004, mat_index=0)
    box(bm, 0.0, d - 0.08, work_z, w, d, h, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)

    # Articulated vertical-lift wash hood
    pivot = (0.5 * w, 0.5 * d, work_z)
    bm_h = bmesh.new()
    box(bm_h, -0.48 * w, -0.46 * d, 0.0, 0.48 * w, 0.42 * d, h - work_z, bevel=0.004, mat_index=0)
    # Wrap-around lift bail handle touching y_world = 0.0
    box(bm_h, -0.44 * w, -0.5 * d, 0.08, 0.44 * w, -0.46 * d, 0.11, mat_index=1)
    hname = f"{p}_lift_hood"
    hobj = finalize_part(hname, bm_h, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root)

    joints = [make_joint("hood_lift", hname, "z", pivot, 0.0, 0.44, "dishwasher.hood_lift_m")]
    swept = [make_swept_local("hood_lift_zone", "hood_lift", (0.0, 0.0, work_z), (w, d, h + 0.44), 0.44)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.5 * w, 0.01, work_z + 0.095)),
        make_socket("grip_L", "left_hand_grasp", (0.25 * w, 0.01, work_z + 0.095)),
        make_socket("grip_R", "right_hand_grasp", (0.75 * w, 0.01, work_z + 0.095)),
        make_socket("rack_dock_wash", "rack_dock", (0.5 * w, 0.5 * d, work_z)),
    ]
    thermal = [make_thermal_slot("wash_chamber", "brushed_ss304", "dishwasher.rinse_temp_k")]
    return AssetGeometry(root, [hobj], joints, swept, sockets, thermal)


def _build_dishwasher_conveyor(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    front_y = 0.055
    bm = bmesh.new()
    add_four_legs(bm, w, d, 0.18, inset=0.06, radius=0.022)
    box(bm, 0.0, front_y, 0.18, w, d, work_z, mat_index=0)
    box(bm, 0.04, front_y, work_z, w - 0.04, d, h - 0.14, bevel=0.004, mat_index=0)
    # Top steam vent cowls reaching exact z = h
    box(bm, 0.12, 0.20, h - 0.14, 0.36, d - 0.20, h, mat_index=0)
    box(bm, w - 0.36, 0.20, h - 0.14, w - 0.12, d - 0.20, h, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)

    # Front hinged inspection door
    dw = 0.52
    pivot = (0.28, front_y, work_z + 0.26)
    bm_d = bmesh.new()
    box(bm_d, 0.0, -0.032, -0.22, dw, 0.0, 0.22, mat_index=0)
    box(bm_d, dw - 0.06, -front_y, -0.08, dw - 0.035, -0.032, 0.08, mat_index=1)
    dname = f"{p}_inspect_door"
    dobj = finalize_part(dname, bm_d, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, pivot, root)

    joints = [make_joint("inspect_door", dname, "z", pivot, 0.0, math.radians(90.0), "conveyor.door_open")]
    swept = [make_swept_local("inspect_swing", "door_swing", (0.25, -dw, work_z), (0.85, front_y, work_z + 0.50), dw)]
    sockets = [
        make_socket("handle_pull", "right_hand_grasp", (0.76, 0.01, work_z + 0.26)),
        make_socket("rack_dock_entry", "rack_dock", (0.04, 0.5 * d, work_z)),
    ]
    thermal = [make_thermal_slot("conveyor_tunnel", "brushed_ss304", "conveyor.wash_temp_k")]
    return AssetGeometry(root, [dobj], joints, swept, sockets, thermal)


def _build_booster_heater(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    add_four_legs(bm, w, d, 0.06, inset=0.04, radius=0.014)
    box(bm, 0.0, 0.0, 0.06, w, d, h - 0.04, bevel=0.004, mat_index=0)
    # Brass hot-water inlet/outlet manifolds reaching z = h
    cyl_z(bm, 0.30 * w, 0.5 * d, h - 0.04, h, 0.018, segments=10, mat_index=1)
    cyl_z(bm, 0.70 * w, 0.5 * d, h - 0.04, h, 0.018, segments=10, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["brass_valve"]], col)
    thermal = [make_thermal_slot("booster_tank", "brushed_ss304", "booster.outlet_temp_k")]
    return AssetGeometry(root, [], [], [], [], thermal)


def _build_sink_3comp(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    bm = bmesh.new()
    # 4 corner tubular legs reach directly into left/right drainboard underside (zero floating gap)
    add_four_legs(bm, w, d, work_z - 0.05, inset=0.06, radius=0.020)
    # Left/right drainboards + 3 deep wash-rinse-sanitize basins
    box(bm, 0.0, 0.0, work_z - 0.05, 0.36, d, work_z, mat_index=0)
    box(bm, w - 0.36, 0.0, work_z - 0.05, w, d, work_z, mat_index=0)
    basin_w = (w - 0.72) / 3.0
    for i in range(3):
        bx0 = 0.36 + i * basin_w
        add_open_top_box_walls(bm, bx0, 0.02, 0.56, bx0 + basin_w, d - 0.06, work_z, 0.02, 0.02, mat_index=0)
    # Integral backsplash
    box(bm, 0.0, d - 0.04, work_z, w, d, work_z + 0.22, mat_index=0)
    # Overhead pre-rinse spring sprayer gooseneck riser reaching exact z = h
    cyl_z(bm, 0.5 * w, d - 0.06, work_z + 0.14, h - 0.04, 0.016, segments=10, mat_index=0)
    box(bm, 0.5 * w - 0.02, 0.38, h - 0.04, 0.5 * w + 0.02, d - 0.04, h, mat_index=0)
    cyl_z(bm, 0.5 * w, 0.40, h - 0.34, h - 0.04, 0.014, segments=10, mat_index=1)
    root = finalize_part(p, bm, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col)
    sockets = [
        make_socket("grip_R", "right_hand_grasp", (0.5 * w, 0.40, h - 0.32)),
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
    ]
    thermal = [make_thermal_slot("sink_basins", "brushed_ss304", "sink.wash_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_preptable(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    work_z = float(spec["work_surface_m"])
    p = node_prefix(spec["archetype_id"])
    top_z0 = work_z - 0.040
    bm = bmesh.new()
    box(bm, 0.0, 0.0, top_z0, w, d, work_z, bevel=0.004, mat_index=0)
    if h > work_z + 0.002:
        box(bm, 0.0, d - 0.022, work_z, w, d, h, bevel=0.002, mat_index=0)
    n_pairs = 3 if w >= 2.3 else 2
    xs = [0.055, 0.5 * w, w - 0.055] if n_pairs == 3 else [0.055, w - 0.055]
    for lx in xs:
        for ly in (0.055, d - 0.055):
            add_tubular_leg(bm, lx, ly, 0.0, top_z0, radius=0.0206, segments=10)
    box(bm, 0.055, 0.055, 0.22, w - 0.055, d - 0.055, 0.25, mat_index=0)
    root = finalize_part(p, bm, [mats["brushed_ss304"]], col)
    sockets = [
        make_socket("stance_front", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("pan_seat_center", "pan_seat", (0.5 * w, 0.5 * d, work_z), (0.0, 0.0, 1.0)),
        make_socket("grip_L", "left_hand_grasp", (0.35 * w, 0.20, work_z)),
        make_socket("grip_R", "right_hand_grasp", (0.65 * w, 0.20, work_z)),
    ]
    thermal = [make_thermal_slot("worktop", "brushed_ss304", "preptable.surface_temp_k")]
    return AssetGeometry(root, [], [], [], sockets, thermal)


def _build_speedrack_20pan(spec: dict[str, Any], mats: dict[str, Any], col: Any) -> AssetGeometry:
    """Exact 20.5x26 in (0.521x0.660x1.753 m) 20-tier aluminum rack on 4 articulated casters."""
    w, d, h = float(spec["width_m"]), float(spec["depth_m"]), float(spec["height_m"])
    p = node_prefix(spec["archetype_id"])
    caster_h = 0.147  # 5 in swivel caster overall height
    post = 0.025

    bm = bmesh.new()
    # 4 corner upright aluminum square tubes [caster_h, h]
    for px in (0.0, w - post):
        for py in (0.0, d - post):
            box(bm, px, py, caster_h, px + post, py + post, h, mat_index=0)
    # Top and bottom perimeter tie-bars
    for tz in (caster_h, h - post):
        box(bm, post, 0.0, tz, w - post, post, tz + post, mat_index=0)
        box(bm, post, d - post, tz, w - post, d, tz + post, mat_index=0)
        box(bm, 0.0, post, tz, post, d - post, tz + post, mat_index=0)
        box(bm, w - post, post, tz, w, d - post, tz + post, mat_index=0)
    # 20-tier pan runner rails (left & right angle ledges, pitch = 0.076 m)
    for tier in range(20):
        rz = caster_h + 0.055 + tier * 0.076
        if rz + 0.014 < h - post:
            box(bm, post, post, rz, post + 0.028, d - post, rz + 0.012, mat_index=0)
            box(bm, w - post - 0.028, post, rz, w - post, d - post, rz + 0.012, mat_index=0)

    root = finalize_part(p, bm, [mats["anodized_aluminum"]], col)

    # 4 articulated swivel casters pivoted around Z steering axis at each corner!
    caster_objs = []
    joints = []
    for idx, (cx, cy) in enumerate(((0.065, 0.075), (w - 0.065, 0.075), (0.065, d - 0.075), (w - 0.065, d - 0.075))):
        cpiv = (cx, cy, caster_h)
        bm_c = bmesh.new()
        add_caster_wheel(bm_c, 0.0, 0.0, -caster_h, wheel_radius=0.0635, wheel_width=0.030, mat_metal=0, mat_tread=1)
        cname = f"{p}_caster_{idx}"
        cobj = finalize_part(
            cname, bm_c, [mats["brushed_ss304"], mats["polymer_handle_dark"]], col, cpiv, root
        )
        caster_objs.append(cobj)
        joints.append(
            make_joint(f"caster_swivel_{idx}", cname, "z", cpiv, -math.pi, math.pi, f"speedrack.caster_{idx}_yaw")
        )

    sockets = [
        make_socket("push_bar_L", "left_hand_grasp", (0.012, 0.012, 1.05)),
        make_socket("push_bar_R", "right_hand_grasp", (w - 0.012, 0.012, 1.05)),
        make_socket("grip_L", "left_hand_grasp", (0.012, d - 0.012, 1.05), (0.0, -1.0, 0.0)),
        make_socket("grip_R", "right_hand_grasp", (w - 0.012, d - 0.012, 1.05), (0.0, -1.0, 0.0)),
        make_socket("stance_push", "stance_anchor", (0.5 * w, -0.45, 0.0)),
        make_socket("rack_dock_base", "rack_dock", (0.5 * w, 0.5 * d, 0.0)),
    ]
    thermal = [make_thermal_slot("rack_frame", "anodized_aluminum", "speedrack.frame_temp_k")]
    return AssetGeometry(root, caster_objs, joints, [], sockets, thermal)


COLD_AND_SUPPORT_SPECS: list[AssetBuildSpec] = [
    AssetBuildSpec("NSF-WALKIN-COOLER", "cold_and_support", "appliance", "surfaces/lumped-cooling-coil-walkin", 2500, _build_walkin),
    AssetBuildSpec("NSF-WALKIN-FREEZER", "cold_and_support", "appliance", "surfaces/lumped-cooling-coil-walkin", 2500, _build_walkin),
    AssetBuildSpec("NSF-BLAST-CHILLER-15PAN", "cold_and_support", "appliance", "surfaces/lumped-cooling-coil-blast-chiller", 2400, lambda s, m, c: _build_reachin_or_blast(s, m, c, doors=1)),
    AssetBuildSpec("NSF-REACHIN-1D", "cold_and_support", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2200, lambda s, m, c: _build_reachin_or_blast(s, m, c, doors=1)),
    AssetBuildSpec("NSF-REACHIN-2D", "cold_and_support", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2400, lambda s, m, c: _build_reachin_or_blast(s, m, c, doors=2)),
    AssetBuildSpec("NSF-UNDERCOUNTER-2D", "cold_and_support", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2200, lambda s, m, c: _build_reachin_or_blast(s, m, c, doors=2)),
    AssetBuildSpec("NSF-MAKELINE-COLD-72", "cold_and_support", "appliance", "surfaces/doorway-gosney-olama-infiltration", 2500, _build_makeline_cold_72),
    AssetBuildSpec("NSF-STEAMTABLE-HOT-60", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2200, _build_steamtable_hot_60),
    AssetBuildSpec("NSF-ICEMACHINE-AIRCOOLED", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2400, _build_icemachine),
    AssetBuildSpec("NSF-HOOD-TYPE1-CANOPY", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2400, lambda s, m, c: _build_hood_canopy(s, m, c, type1=True)),
    AssetBuildSpec("NSF-HOOD-TYPE2-CONDENSATE", "cold_and_support", "appliance", "surfaces/cookware-ss304", 1800, lambda s, m, c: _build_hood_canopy(s, m, c, type1=False)),
    AssetBuildSpec("NSF-DISHWASHER-DOOR", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2400, _build_dishwasher_door),
    AssetBuildSpec("NSF-DISHWASHER-CONVEYOR", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2500, _build_dishwasher_conveyor),
    AssetBuildSpec("NSF-BOOSTER-HEATER-36KW", "cold_and_support", "appliance", "surfaces/cookware-ss304", 1400, _build_booster_heater),
    AssetBuildSpec("NSF-SINK-3COMP", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2400, _build_sink_3comp),
    AssetBuildSpec("NSF-PREPTABLE-48", "cold_and_support", "appliance", "surfaces/cookware-ss304", 1600, _build_preptable),
    AssetBuildSpec("NSF-PREPTABLE-72", "cold_and_support", "appliance", "surfaces/cookware-ss304", 1800, _build_preptable),
    AssetBuildSpec("NSF-PREPTABLE-96", "cold_and_support", "appliance", "surfaces/cookware-ss304", 2000, _build_preptable),
    AssetBuildSpec("NSF-SPEEDRACK-20PAN", "cold_and_support", "appliance", "surfaces/cookware-aluminum-anodized", 2400, _build_speedrack_20pan),
]
