"""Exemplar #1: Small Mall Food-Court QSR (~400 sq ft / 4.88 x 7.62 x 2.743 m) (KM10.3).

Authentic tight-space mall kiosk layout with exact 0.965 m (38.0 in) cookline aisle,
stacked combi-6pan + microwave, real tight-aisle door-swing conflict between combi-6pan-1
and undercounter-1, 8 ft Type I hood + 2 ceiling MUA diffusers, 200A 208V 3ph panel,
1 in NG header, mall-corridor partition thermal envelope, and 1-to-1 .fsim.json parity.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ._scene_common import FixturePlacement, REPO_ROOT, build_and_export_exemplar

HALF_PI = 0.5 * math.pi


def build_mall_qsr_400(
    out_dir: Path | None = None,
    blend_dir: Path | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Build and export the Small Mall Food-Court QSR 3D exemplar + .fsim.json + PNGs."""
    dest = out_dir or (REPO_ROOT / "assets" / "kitchens" / "exemplars" / "mall_qsr_400")

    # 13 placed KM10.2 fixtures, 100% 1-to-1 with mall_qsr_400.fsim.json.
    # West Hot Line front edge: x = 0.813 m (griddle-24-1).
    # Central Cold Line front edge: x = 1.778 m -> EXACT 0.965 m (38.0 in) cramped aisle!
    placements = [
        # --- West Hot Line under 8 ft Type I Hood (yaw = +pi/2, facing +X) ---
        FixturePlacement(
            fixture_id="hood-type1-1",
            archetype_id="NSF-HOOD-TYPE1-CANOPY",
            x_m=1.219,
            y_m=1.100,
            z_m=1.981,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={
                "exhaust_cfm": 2200.0,
                "makeup_air_cfm": 1870.0,
                "mua_diffuser_offset_x_m": 0.231,
            },
        ),
        FixturePlacement(
            fixture_id="fryer-twin-1",
            archetype_id="NSF-FRYER-TWIN-50LB",
            x_m=0.762,
            y_m=1.180,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            cavity_class="FryerVat",
            gas_header_id="gas-ng-1in",
            matdb_cards={
                "oil_kinetics": "kinetics/frying-oil-degradation-kinetics",
                "oil_medium": "oils/oil-canola-refined",
                "vat_shell": "surfaces/cookware-ss304",
            },
            si_parameters={"oil_capacity_kg": 22.68, "setpoint_k": 455.37},
        ),
        FixturePlacement(
            fixture_id="griddle-24-1",
            archetype_id="NSF-GRIDDLE-24",
            x_m=0.813,
            y_m=1.600,
            z_m=0.533,
            yaw_rad=HALF_PI,
            heating_source="GasBurner",
            rated_power_w=17600.0,
            gas_header_id="gas-ng-1in",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
            si_parameters={"plate_thickness_m": 0.0254, "setpoint_k": 477.59},
        ),
        FixturePlacement(
            fixture_id="combi-6pan-1",
            archetype_id="NSF-COMBI-6PAN",
            x_m=0.776,
            y_m=2.230,
            z_m=0.533,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=10800.0,
            cavity_class="CombiOven",
            circuit_id="ckt-combi-3ph-50a",
            matdb_cards={
                "cavity": "surfaces/cookware-ss304",
                "door_infiltration": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"steam_boiler_w": 9000.0},
            cavity_dims_mm=(570.0, 540.0, 540.0),
            rack_pitch_mm=80.0,
        ),
        # Stacked microwave resting flush atop combi-6pan-1 (z = 0.533 + 0.782 = 1.315 m!)
        FixturePlacement(
            fixture_id="microwave-1",
            archetype_id="NSF-MICROWAVE-COMM",
            x_m=0.560,
            y_m=2.400,
            z_m=1.315,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=3200.0,
            circuit_id="ckt-hot-1ph-50a",
            matdb_cards={"cavity": "surfaces/cookware-ss304"},
            si_parameters={"rf_output_w": 2100.0, "frequency_ghz": 2.45},
        ),
        FixturePlacement(
            fixture_id="toaster-1",
            archetype_id="NSF-TOASTER-CONVEYOR",
            x_m=0.776,
            y_m=3.100,
            z_m=0.533,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=2700.0,
            circuit_id="ckt-hot-1ph-50a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"belt_transit_s": 22.0},
        ),
        FixturePlacement(
            fixture_id="prep-table-48-1",
            archetype_id="NSF-PREPTABLE-48",
            x_m=0.762,
            y_m=3.850,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
            si_parameters={"work_surface_m": 0.914},
        ),
        # --- Central Cold / Assembly Spine across 0.965 m (38 in) aisle (yaw = -pi/2, facing -X) ---
        FixturePlacement(
            fixture_id="undercounter-1",
            archetype_id="NSF-UNDERCOUNTER-2D",
            x_m=1.778,
            y_m=3.100,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=420.0,
            circuit_id="ckt-cold-1ph-30a",
            matdb_cards={
                "shell": "surfaces/cookware-ss304",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="heatlamp-1",
            archetype_id="NSF-HEATLAMP-STRIP-48",
            x_m=2.060,
            y_m=1.881,
            z_m=1.320,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-aux-1ph-20a",
            matdb_cards={"housing": "surfaces/cookware-ss304"},
            si_parameters={"mount_height_above_pass_m": 0.406},
        ),
        FixturePlacement(
            fixture_id="makeline-1",
            archetype_id="NSF-MAKELINE-COLD-72",
            x_m=1.778,
            y_m=5.100,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=740.0,
            circuit_id="ckt-cold-1ph-30a",
            matdb_cards={
                "shell": "surfaces/cookware-ss304",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"rail_setpoint_k": 276.15},
        ),
        # --- East Cold Storage, Ice & Warewash Wall (yaw = -pi/2, back at x = 4.880 m) ---
        FixturePlacement(
            fixture_id="reachin-2d-1",
            archetype_id="NSF-REACHIN-2D",
            x_m=4.067,
            y_m=2.200,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=680.0,
            circuit_id="ckt-cold-1ph-30a",
            matdb_cards={
                "shell": "surfaces/cookware-ss304",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="icemachine-1",
            archetype_id="NSF-ICEMACHINE-AIRCOOLED",
            x_m=4.016,
            y_m=3.250,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=1450.0,
            circuit_id="ckt-aux-1ph-20a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"condenser_reject_w": 2200.0},
        ),
        FixturePlacement(
            fixture_id="sink-3comp-1",
            archetype_id="NSF-SINK-3COMP",
            x_m=4.118,
            y_m=5.450,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basins": "surfaces/cookware-ss304"},
            si_parameters={"wash_temp_k": 316.48, "sanitize_temp_k": 355.37},
        ),
        FixturePlacement(
            fixture_id="handsink-1",
            archetype_id="NSF-HANDWASH-SINK-WALL-17IN",
            x_m=4.499,
            y_m=6.100,
            z_m=0.800,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basin": "surfaces/cookware-ss304"},
            si_parameters={"water_temp_k": 310.93},
        ),
    ]

    mua_diffusers = [
        {"diffuser_id": "mua-mall-1", "pos_m": [1.450, 1.700, 2.743], "offset_from_hood_face_m": 0.231, "cfm": 935.0},
        {"diffuser_id": "mua-mall-2", "pos_m": [1.450, 2.950, 2.743], "offset_from_hood_face_m": 0.231, "cfm": 935.0},
    ]

    shell_cfg = {
        "stainless_cladding_zones": [(0.0, 1.05, 0.0, 0.008, 3.60, 2.743)],
        "equipment_stands": [(0.0, 1.59, 0.0, 0.813, 3.50, 0.533)],
        "service_counters": [
            {"bounds": (0.20, 6.50, 0.0, 4.68, 7.30, 1.07), "sneeze_guard": True},
            # Overhead pass stanchion hanger posts anchoring heatlamp-1 cleanly to ceiling
            {"bounds": (1.976, 1.94, 1.384, 1.992, 1.96, 2.743), "sneeze_guard": False},
            {"bounds": (1.976, 3.02, 1.384, 1.992, 3.04, 2.743), "sneeze_guard": False},
        ],
        "floor_drains": [(0.98, 1.40), (3.85, 4.55)],
        "mua_diffusers": mua_diffusers,
        "breaker_panel": {"bounds": (0.35, 0.0, 1.15, 0.90, 0.06, 2.05), "rating": "200A-208V-3ph"},
        "gas_drop": {"bounds": (0.0, 0.95, 0.30, 0.05, 1.03, 2.40), "size": "1in-NG"},
        "openings": [
            {"id": "rear_service_door", "bounds": (1.80, 0.0, 0.0, 2.714, 0.025, 2.134), "glass": False},
            {"id": "mall_pickup_window", "bounds": (0.40, 7.60, 0.95, 4.48, 7.64, 2.20), "glass": True},
        ],
    }

    fsim_cfg = {
        "wall_u_value_w_m2_k": 0.52,  # Interior mall-corridor gypsum/metal-stud partition U-value
        "slab_temp_k": 293.15,
        "t_amb_k": 297.15,
        "rh_amb": 0.50,
        "hoods": [
            {
                "hood_id": "hood-type1-1",
                "hood_type": "TypeI",
                "x_min_mm": 0.0,
                "y_min_mm": 1100.0,
                "x_max_mm": 1219.0,
                "y_max_mm": 3538.0,
                "canopy_height_mm": 1981.0,
                "exhaust_cfm": 2200.0,
                "makeup_air_fraction": 0.85,
            }
        ],
        "circuits": [
            {"circuit_id": "ckt-combi-3ph-50a", "voltage_v": 208.0, "breaker_amps": 50.0, "phases": 3},
            {"circuit_id": "ckt-hot-1ph-50a", "voltage_v": 208.0, "breaker_amps": 50.0, "phases": 1},
            {"circuit_id": "ckt-cold-1ph-30a", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
            {"circuit_id": "ckt-aux-1ph-20a", "voltage_v": 208.0, "breaker_amps": 20.0, "phases": 1},
        ],
        "gas_headers": [
            {
                "header_id": "gas-ng-1in",
                "fuel": "NaturalGas",
                "manifold_pressure_pa": 996.35,
                "max_thermal_watts": 75000.0,
            }
        ],
        "vessels": [
            {
                "vessel_id": "pan-combi-chicken",
                "material": "StainlessCladMagnetic",
                "form": "Full2In",
                "diameter_or_width_mm": 325.0,
                "length_mm": 530.0,
                "height_mm": 65.0,
                "wall_thickness_mm": 0.9,
                "empty_mass_kg": 1.45,
                "lidded": False,
                "matdb_card": "surfaces/cookware-ss304",
            }
        ],
        "batches": [
            {
                "batch_id": "batch-lunch-chicken",
                "food_pack_id": "chicken-breast-skinless",
                "matdb_card": "foods/chicken-breast-skinless",
                "vessel_id": "pan-combi-chicken",
                "mass_kg": 2.4,
                "thickness_mm": 24.0,
                "initial_temp_k": 277.15,
                "initial_aw": 0.99,
            }
        ],
        "gestures": [
            {
                "gesture_id": "g01-load-combi",
                "trigger": {"kind": "AtTime", "time_s": 0.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "pan-combi-chicken",
                    "fixture_id": "combi-6pan-1",
                    "batch_id": "batch-lunch-chicken",
                },
            },
            {
                "gesture_id": "g02-set-combi",
                "trigger": {"kind": "AtTime", "time_s": 5.0},
                "action": {
                    "op": "SetCavity",
                    "fixture_id": "combi-6pan-1",
                    "cavity_class": "CombiOven",
                    "setpoint_k": 477.15,
                    "rh_fraction": 0.35,
                    "fan_speed_fraction": 0.85,
                },
            },
            {
                "gesture_id": "g03-open-combi-door",
                "trigger": {"kind": "AtTime", "time_s": 420.0},
                "action": {"op": "OpenDoor", "fixture_id": "combi-6pan-1", "open_fraction": 1.0},
            },
        ],
    }

    site_metadata = {
        "thermal_envelope": {
            "west_wall_u_w_m2_k": 0.52,
            "west_wall_type": "mall_partition_ss_cladding",
            "east_wall_u_w_m2_k": 0.52,
            "east_wall_type": "mall_partition_frp",
            "north_pass_u_w_m2_k": 2.40,
            "north_pass_type": "mall_concourse_open_pickup_counter",
            "south_corridor_u_w_m2_k": 0.58,
            "slab_r_value_m2_k_w": 1.76,
        },
        "mua_diffusers": mua_diffusers,
        "floor_drains_m": [{"x_m": x, "y_m": y} for x, y in shell_cfg["floor_drains"]],
        "utility_drops": {
            "breaker_panel": {"x_m": 0.625, "y_m": 0.0, "z_m": 1.60, "service": "200A-208V-3ph"},
            "gas_manifold": {"x_m": 0.0, "y_m": 0.99, "z_m": 1.20, "pipe_size": "1in-NG", "wc_in": 4.0},
        },
        "aisle_clearances_m": {
            "cookline_aisle_clear_m": 0.965,
            "east_corridor_clear_m": 1.374,
            "tight_aisle_door_conflict_pair": ["combi-6pan-1", "undercounter-1"],
        },
        "walk_mesh_corridors": [
            {"corridor_id": "cookline_aisle", "min_m": [0.813, 0.80, 0.0], "max_m": [1.778, 6.20, 2.20]},
            {"corridor_id": "east_service_aisle", "min_m": [2.642, 0.40, 0.0], "max_m": [4.016, 6.20, 2.20]},
            {"corridor_id": "front_expo_lane", "min_m": [0.40, 5.20, 0.0], "max_m": [4.40, 6.45, 2.20]},
        ],
    }

    interior_views = [
        ("view2_cookline_aisle", (1.30, 0.40, 1.65), (1.28, 3.60, 1.05)),
        ("view3_cold_and_dish", (3.30, 0.60, 1.70), (3.60, 4.40, 1.15)),
        ("view4_expo_overview", (3.80, 6.10, 2.15), (1.10, 2.30, 1.00)),
    ]

    return build_and_export_exemplar(
        scene_id="mall_qsr_400",
        archetype_id="ARCH-KITCHEN-MALL-QSR-400",
        placements=placements,
        shell_cfg=shell_cfg,
        fsim_cfg=fsim_cfg,
        site_metadata=site_metadata,
        interior_views=interior_views,
        out_dir=dest,
        blend_dir=blend_dir,
        render_views=render_views,
    )
