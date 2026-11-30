"""Exemplar #3: Fast-Casual Assembly-Line Kitchen (~1,100 sq ft / 7.315 x 14.021 x 3.048 m) (KM10.4).

High-visibility glass-shielded front hot/cold assembly line (steamtable + cold makeline +
heatlamp expo pass), exact 1.168 m (46.0 in) exhibition grill aisle, open hot backline under
12 ft Type I canopy hood (48 in flat-top plancha, 36 in charbroiler, 6-burner gas range,
40-gal kettle), half-height architectural partition with wide BOH-to-FOH pass-through,
rear BOH fresh-prep room (2x 8 ft prep tables w/ cutting boards, 8 in/10 in chef knives,
S-blade processor, box grater), 8x10 walk-in cooler, 2D reach-in, air-cooled ice machine,
20-pan speed rack, and dish pit (door dishwasher, 36 kW booster, 3-comp sink, Type II hood).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ._scene_common import FixturePlacement, REPO_ROOT, build_and_export_exemplar

HALF_PI = 0.5 * math.pi


def build_fast_casual_1100(
    out_dir: Path | None = None,
    blend_dir: Path | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Build and export the Fast-Casual Assembly-Line 3D exemplar + .fsim.json + PNGs."""
    dest = out_dir or (REPO_ROOT / "assets" / "kitchens" / "exemplars" / "fast_casual_1100")

    # Exact aisle clearances matching archetypes.tsv (<= 0.000 mm drift):
    # - Front Assembly Line crew edge: y = 2.764 m
    # - Exhibition Grill / Assembly Aisle: y in [2.764, 3.932] -> EXACT 1.168 m (46.0 in)!
    # - BOH Dual Prep Table Corridor: y in [6.962, 8.181] -> EXACT 1.219 m (48.0 in)!
    placements = [
        # --- Front Glass-Shielded Hot/Cold Assembly Line (yaw = pi, operator front at y = 2.764 facing +Y) ---
        FixturePlacement(
            fixture_id="steamtable-hot-1",
            archetype_id="NSF-STEAMTABLE-HOT-60",
            x_m=2.400,
            y_m=2.764,
            z_m=0.0,
            yaw_rad=math.pi,
            heating_source="ElectricResistance",
            rated_power_w=3000.0,
            circuit_id="ckt-line-1ph-50a",
            matdb_cards={"wells": "surfaces/cookware-ss304"},
            si_parameters={"well_setpoint_k": 344.26},
        ),
        FixturePlacement(
            fixture_id="makeline-cold-1",
            archetype_id="NSF-MAKELINE-COLD-72",
            x_m=4.290,
            y_m=2.764,
            z_m=0.0,
            yaw_rad=math.pi,
            heating_source="CompressorRefrigeration",
            rated_power_w=740.0,
            circuit_id="ckt-aux-1ph-40a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"rail_setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="heatlamp-expo-1",
            archetype_id="NSF-HEATLAMP-STRIP-48",
            x_m=2.250,
            y_m=2.550,
            z_m=1.320,
            yaw_rad=math.pi,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-aux-1ph-40a",
            matdb_cards={"housing": "surfaces/cookware-ss304"},
            si_parameters={"mount_height_above_line_m": 0.406},
        ),
        # --- Open Exhibition Hot Backline under 12 ft Type I Hood (yaw = 0, facing -Y) ---
        FixturePlacement(
            fixture_id="hood-type1-fc",
            archetype_id="NSF-HOOD-TYPE1-CANOPY-144IN",
            x_m=0.660,
            y_m=3.730,
            z_m=2.032,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 3600.0, "makeup_air_cfm": 3060.0},
        ),
        FixturePlacement(
            fixture_id="griddle-48-1",
            archetype_id="NSF-GRIDDLE-48",
            x_m=0.820,
            y_m=3.932,
            z_m=0.533,
            yaw_rad=0.0,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            gas_header_id="gas-ng-2in-fc",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
            si_parameters={"plate_thickness_m": 0.0254, "setpoint_k": 488.71},
        ),
        FixturePlacement(
            fixture_id="charbroiler-36-1",
            archetype_id="NSF-CHARBROILER-36",
            x_m=2.100,
            y_m=3.932,
            z_m=0.533,
            yaw_rad=0.0,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            gas_header_id="gas-ng-2in-fc",
            matdb_cards={"grates": "surfaces/cookware-cast-iron-seasoned"},
            si_parameters={"radiant_temp_k": 644.26},
        ),
        FixturePlacement(
            fixture_id="range-6b-1",
            archetype_id="NSF-RANGE-GAS-6B",
            x_m=3.100,
            y_m=3.932,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="GasBurner",
            rated_power_w=61500.0,
            gas_header_id="gas-ng-2in-fc",
            matdb_cards={"grates": "surfaces/cookware-cast-iron-seasoned"},
            si_parameters={"burner_count": 6.0},
        ),
        FixturePlacement(
            fixture_id="kettle-40gal-1",
            archetype_id="NSF-KETTLE-40GAL",
            x_m=4.100,
            y_m=3.932,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=18000.0,
            circuit_id="ckt-kettle-3ph-80a",
            matdb_cards={"bowl": "surfaces/cookware-ss304"},
            si_parameters={"capacity_l": 151.4},
        ),
        # --- Rear BOH Fresh-Prep Islands (2x 8 ft tables + boards, knives, processor, grater) ---
        FixturePlacement(
            fixture_id="preptable-boh-1",
            archetype_id="NSF-PREPTABLE-96",
            x_m=0.400,
            y_m=6.200,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
            si_parameters={"work_surface_m": 0.914},
        ),
        FixturePlacement(
            fixture_id="board-prep-1",
            archetype_id="NSF-CUTTING-BOARD-HDPE-24X18",
            x_m=0.600,
            y_m=6.320,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"cutting": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="knife-prep-1",
            archetype_id="NSF-CHEF-KNIFE-10IN",
            x_m=1.300,
            y_m=6.360,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="processor-prep-1",
            archetype_id="NSF-PROCESSOR-SBLADE",
            x_m=1.800,
            y_m=6.400,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-aux-1ph-40a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="grater-prep-1",
            archetype_id="NSF-GRATER-BOX",
            x_m=2.300,
            y_m=6.450,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"grate": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="preptable-boh-2",
            archetype_id="NSF-PREPTABLE-96",
            x_m=0.400,
            y_m=8.181,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
            si_parameters={"work_surface_m": 0.914},
        ),
        FixturePlacement(
            fixture_id="board-prep-2",
            archetype_id="NSF-CUTTING-BOARD-HDPE-24X18",
            x_m=0.650,
            y_m=8.300,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"cutting": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="knife-prep-2",
            archetype_id="NSF-CHEF-KNIFE-8IN",
            x_m=1.380,
            y_m=8.340,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        # --- BOH Cold Storage, Ice & Speed Rack ---
        FixturePlacement(
            fixture_id="walkin-cooler-fc",
            archetype_id="NSF-WALKIN-COOLER",
            x_m=4.877,
            y_m=6.200,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="CompressorRefrigeration",
            rated_power_w=2200.0,
            circuit_id="ckt-line-1ph-50a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-walkin",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"wall_r_value_m2_k_w": 4.93, "setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="speedrack-fc-1",
            archetype_id="NSF-SPEEDRACK-20PAN",
            x_m=3.400,
            y_m=6.300,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"frame": "surfaces/cookware-aluminum-anodized"},
        ),
        FixturePlacement(
            fixture_id="reachin-2d-fc",
            archetype_id="NSF-REACHIN-2D",
            x_m=0.813,
            y_m=9.500,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=680.0,
            circuit_id="ckt-aux-1ph-40a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="icemachine-fc",
            archetype_id="NSF-ICEMACHINE-AIRCOOLED",
            x_m=0.864,
            y_m=11.100,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=1450.0,
            circuit_id="ckt-line-1ph-50a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"condenser_reject_w": 2200.0},
        ),
        # --- North-East Warewashing Pit ---
        FixturePlacement(
            fixture_id="booster-36kw-fc",
            archetype_id="NSF-BOOSTER-HEATER-36KW",
            x_m=6.807,
            y_m=10.500,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=36000.0,
            circuit_id="ckt-booster-3ph-150a",
            matdb_cards={"tank": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="dishwasher-fc",
            archetype_id="NSF-DISHWASHER-DOOR",
            x_m=6.675,
            y_m=11.300,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=12500.0,
            circuit_id="ckt-dish-3ph-60a",
            matdb_cards={"chamber": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="hood-type2-fc",
            archetype_id="NSF-HOOD-TYPE2-CONDENSATE",
            x_m=6.248,
            y_m=11.750,
            z_m=2.032,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 1100.0},
        ),
        FixturePlacement(
            fixture_id="sink-3comp-fc",
            archetype_id="NSF-SINK-3COMP",
            x_m=6.553,
            y_m=13.650,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basins": "surfaces/cookware-ss304"},
        ),
    ]

    mua_diffusers = [
        {"diffuser_id": "mua-fc-1", "pos_m": [1.600, 3.450, 3.048], "offset_from_hood_face_m": 0.280, "cfm": 1530.0},
        {"diffuser_id": "mua-fc-2", "pos_m": [3.550, 3.450, 3.048], "offset_from_hood_face_m": 0.280, "cfm": 1530.0},
    ]

    shell_cfg = {
        "stainless_cladding_zones": [
            # Exhibition half-height stainless backline wall separating FOH grill from BOH prep
            (0.40, 4.95, 0.0, 5.15, 5.05, 2.05),
        ],
        "equipment_stands": [
            (0.80, 3.932, 0.0, 3.03, 4.745, 0.533),  # Heavy stand under 48 in griddle + 36 in charbroiler
        ],
        "service_counters": [
            # Customer-facing front assembly counter & glass sneeze guard (0.420 m glass height above 0.914 m line!)
            {"bounds": (0.60, 1.50, 0.0, 4.65, 1.88, 0.914), "sneeze_guard": True},
            # Ceiling suspension rods anchoring heatlamp-expo-1 cleanly
            {"bounds": (1.10, 2.46, 1.384, 1.12, 2.48, 3.048), "sneeze_guard": False},
            {"bounds": (2.18, 2.46, 1.384, 2.20, 2.48, 3.048), "sneeze_guard": False},
        ],
        "floor_drains": [(2.50, 3.40), (4.55, 4.40), (1.60, 7.55), (6.20, 11.20)],
        "mua_diffusers": mua_diffusers,
        "breaker_panel": {"bounds": (0.0, 12.20, 1.10, 0.07, 13.00, 2.15), "rating": "300A-208V-3ph"},
        "gas_drop": {"bounds": (0.0, 4.40, 0.30, 0.06, 4.50, 2.60), "size": "2in-NG"},
        "openings": [
            {"id": "customer_queue_glass", "bounds": (0.60, 0.0, 0.0, 6.70, 0.025, 2.20), "glass": True},
            {"id": "boh_receiving_door", "bounds": (2.80, 13.99, 0.0, 3.85, 14.02, 2.18), "glass": False},
        ],
    }

    fsim_cfg = {
        "wall_u_value_w_m2_k": 0.38,
        "slab_temp_k": 292.15,
        "t_amb_k": 296.65,
        "rh_amb": 0.48,
        "hoods": [
            {
                "hood_id": "hood-type1-fc",
                "hood_type": "TypeI",
                "x_min_mm": 660.0,
                "y_min_mm": 3730.0,
                "x_max_mm": 4318.0,
                "y_max_mm": 4949.0,
                "canopy_height_mm": 2032.0,
                "exhaust_cfm": 3600.0,
                "makeup_air_fraction": 0.85,
            },
            {
                "hood_id": "hood-type2-fc",
                "hood_type": "TypeII",
                "x_min_mm": 6248.0,
                "y_min_mm": 10226.0,
                "x_max_mm": 7315.0,
                "y_max_mm": 11750.0,
                "canopy_height_mm": 2032.0,
                "exhaust_cfm": 1100.0,
                "makeup_air_fraction": 0.80,
            },
        ],
        "circuits": [
            {"circuit_id": "ckt-booster-3ph-150a", "voltage_v": 208.0, "breaker_amps": 150.0, "phases": 3},
            {"circuit_id": "ckt-kettle-3ph-80a", "voltage_v": 208.0, "breaker_amps": 80.0, "phases": 3},
            {"circuit_id": "ckt-dish-3ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-line-1ph-50a", "voltage_v": 208.0, "breaker_amps": 50.0, "phases": 1},
            {"circuit_id": "ckt-aux-1ph-40a", "voltage_v": 120.0, "breaker_amps": 40.0, "phases": 1},
        ],
        "gas_headers": [
            {
                "header_id": "gas-ng-2in-fc",
                "fuel": "NaturalGas",
                "manifold_pressure_pa": 996.35,
                "max_thermal_watts": 180000.0,
            }
        ],
        "walk_ins": [
            {
                "walkin_id": "wi-cooler-fc-8x10",
                "fixture_id": "walkin-cooler-fc",
                "internal_volume_m3": 15.10,
                "wall_r_value_m2_k_w": 4.93,
                "door_area_m2": 1.81,
                "setpoint_k": 276.15,
                "evaporator_capacity_w": 2200.0,
                "refrigerant_card": "refrigerants/r448a-blend",
            }
        ],
        "vessels": [
            {
                "vessel_id": "pan-grilled-chicken",
                "material": "StainlessCladMagnetic",
                "form": "Full4In",
                "diameter_or_width_mm": 325.0,
                "length_mm": 530.0,
                "height_mm": 100.0,
                "wall_thickness_mm": 0.9,
                "empty_mass_kg": 1.65,
                "lidded": False,
                "matdb_card": "surfaces/cookware-ss304",
            }
        ],
        "batches": [
            {
                "batch_id": "batch-char-chicken",
                "food_pack_id": "chicken-thigh-skin-on",
                "matdb_card": "foods/chicken-thigh-skin-on",
                "vessel_id": "pan-grilled-chicken",
                "mass_kg": 3.2,
                "thickness_mm": 22.0,
                "initial_temp_k": 277.15,
                "initial_aw": 0.99,
            }
        ],
        "gestures": [
            {
                "gesture_id": "g01-sear-chicken",
                "trigger": {"kind": "AtTime", "time_s": 0.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "pan-grilled-chicken",
                    "fixture_id": "griddle-48-1",
                    "batch_id": "batch-char-chicken",
                },
            },
            {
                "gesture_id": "g02-fire-plancha",
                "trigger": {"kind": "AtTime", "time_s": 2.0},
                "action": {
                    "op": "SetBurner",
                    "fixture_id": "griddle-48-1",
                    "power_fraction": 0.88,
                    "target_surface_k": 488.71,
                },
            },
            {
                "gesture_id": "g03-dice-chicken",
                "trigger": {"kind": "AtTime", "time_s": 360.0},
                "action": {
                    "op": "CutOrComminute",
                    "batch_id": "batch-char-chicken",
                    "piece_thickness_mm": 18.0,
                    "piece_count": 48,
                },
            },
            {
                "gesture_id": "g04-transfer-steamtable",
                "trigger": {"kind": "AtTime", "time_s": 420.0},
                "action": {
                    "op": "TransferStation",
                    "vessel_id": "pan-grilled-chicken",
                    "from_fixture_id": "griddle-48-1",
                    "to_fixture_id": "steamtable-hot-1",
                    "transfer_duration_s": 12.0,
                },
            },
        ],
    }

    site_metadata = {
        "thermal_envelope": {
            "exterior_wall_u_w_m2_k": 0.38,
            "customer_front_glazing_u_w_m2_k": 2.65,
            "exhibition_half_wall_u_w_m2_k": 0.65,
            "walkin_cooler_panel_r_m2_k_w": 4.93,
            "slab_r_value_m2_k_w": 1.95,
        },
        "mua_diffusers": mua_diffusers,
        "floor_drains_m": [{"x_m": x, "y_m": y} for x, y in shell_cfg["floor_drains"]],
        "utility_drops": {
            "breaker_panel": {"x_m": 0.0, "y_m": 12.60, "z_m": 1.62, "service": "300A-208V-3ph"},
            "gas_manifold": {"x_m": 0.0, "y_m": 4.45, "z_m": 1.40, "pipe_size": "2in-NG", "wc_in": 4.0},
        },
        "front_line_spec": {
            "counter_height_m": 0.914,
            "sneeze_guard_top_m": 1.334,
            "sneeze_guard_clearance_m": 0.420,
            "exhibition_aisle_clear_m": 1.168,
            "boh_prep_corridor_m": 1.219,
        },
        "walk_mesh_corridors": [
            {"corridor_id": "foh_exhibition_aisle", "min_m": [0.60, 2.764, 0.0], "max_m": [6.80, 3.932, 2.20]},
            {"corridor_id": "boh_passthrough", "min_m": [5.15, 3.60, 0.0], "max_m": [7.10, 6.10, 2.20]},
            {"corridor_id": "boh_prep_corridor", "min_m": [0.40, 6.962, 0.0], "max_m": [4.80, 8.181, 2.20]},
        ],
    }

    interior_views = [
        ("view2_exhibition_grill_line", (5.80, 3.30, 1.80), (1.80, 3.90, 1.10)),
        ("view3_front_assembly_counter", (5.40, 0.90, 2.05), (2.40, 3.10, 1.00)),
        ("view4_boh_prep_and_dish", (3.80, 12.60, 2.20), (2.60, 6.80, 1.00)),
    ]

    return build_and_export_exemplar(
        scene_id="fast_casual_1100",
        archetype_id="ARCH-KITCHEN-FAST-CASUAL-1100",
        placements=placements,
        shell_cfg=shell_cfg,
        fsim_cfg=fsim_cfg,
        site_metadata=site_metadata,
        interior_views=interior_views,
        out_dir=dest,
        blend_dir=blend_dir,
        render_views=render_views,
        canonicalize_caps=True,
    )
