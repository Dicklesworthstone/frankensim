"""Exemplar #2: Large Freestanding Drive-Thru QSR (~1,450 sq ft / 9.754 x 13.716 x 3.048 m) (KM10.3).

Dual parallel hot-production lines under twin 14 ft Type I hoods (2x griddle-36,
2x twin-vat fryer, 2x conveyor toaster, 2x holding cabinets, central pass heatlamp strip),
dual back-to-back 72 in cold makelines, 8x10 walk-in cooler + 8x10 walk-in freezer with
PVC strip curtains and R-28/R-32 PU panels, air-cooled ice machine at drive-thru lane,
2x 20-pan speed racks, rear warewash bay (door dishwasher, 36 kW booster, 3-comp sink,
Type II hood), 400A 208V 3ph panel, 2 in NG manifold, and 4 ceiling MUA diffusers.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ._scene_common import FixturePlacement, REPO_ROOT, build_and_export_exemplar

HALF_PI = 0.5 * math.pi


def build_freestanding_qsr_1450(
    out_dir: Path | None = None,
    blend_dir: Path | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Build and export the Large Freestanding Drive-Thru QSR 3D exemplar + .fsim.json + PNGs."""
    dest = out_dir or (REPO_ROOT / "assets" / "kitchens" / "exemplars" / "freestanding_qsr_1450")

    # Exact aisle spacing matching archetypes.tsv (<= 0.000 mm drift):
    # - Hot Line 1 West front edge: x = 1.320 m
    # - Cook Aisle #1: 1.320..2.438 -> EXACT 1.118 m (44.0 in)!
    # - Central Dual Makeline Spine: x in [2.438, 4.166] (two 0.864 m tables back-to-back)
    # - Cook Aisle #2: 4.166..5.284 -> EXACT 1.118 m (44.0 in)!
    # - Hot Line 2 East back edge: x = 6.097 m
    # - Primary Corridor: 6.097..7.316 -> EXACT 1.219 m (48.0 in)!
    # - East Walk-In Cold Storage Bank: x in [7.316, 9.754] (8x10 cooler + 8x10 freezer)
    placements = [
        # --- Hot Production Line 1 (West Bank, yaw = +pi/2, facing +X) ---
        FixturePlacement(
            fixture_id="hood-type1-west",
            archetype_id="NSF-HOOD-TYPE1-CANOPY-168IN",
            x_m=1.726,
            y_m=3.200,
            z_m=2.032,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 3200.0, "makeup_air_cfm": 2720.0},
        ),
        FixturePlacement(
            fixture_id="griddle-west-1",
            archetype_id="NSF-GRIDDLE-36",
            x_m=1.320,
            y_m=3.300,
            z_m=0.533,
            yaw_rad=HALF_PI,
            heating_source="GasBurner",
            rated_power_w=26400.0,
            gas_header_id="gas-ng-2in-main",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
            si_parameters={"setpoint_k": 477.59, "plate_thickness_m": 0.0254},
        ),
        FixturePlacement(
            fixture_id="fryer-west-1",
            archetype_id="NSF-FRYER-TWIN-50LB",
            x_m=1.269,
            y_m=4.350,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            cavity_class="FryerVat",
            gas_header_id="gas-ng-2in-main",
            matdb_cards={
                "oil_kinetics": "kinetics/frying-oil-degradation-kinetics",
                "oil_medium": "oils/oil-canola-refined",
            },
            si_parameters={"setpoint_k": 455.37, "oil_capacity_kg": 22.68},
        ),
        FixturePlacement(
            fixture_id="toaster-west-1",
            archetype_id="NSF-TOASTER-CONVEYOR",
            x_m=1.269,
            y_m=4.950,
            z_m=0.533,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=2700.0,
            circuit_id="ckt-hotaux-1ph-60a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"belt_transit_s": 18.0},
        ),
        FixturePlacement(
            fixture_id="holding-west-1",
            archetype_id="NSF-HOLDING-CABINET",
            x_m=1.320,
            y_m=5.550,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=2000.0,
            circuit_id="ckt-hold-1ph-60a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"setpoint_k": 344.26},
        ),
        # --- Central Dual Cold-Assembly Makeline Spine + Overhead Pass Heatlamp ---
        FixturePlacement(
            fixture_id="makeline-west-1",
            archetype_id="NSF-MAKELINE-COLD-72",
            x_m=2.438,
            y_m=5.200,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=740.0,
            circuit_id="ckt-makeline-1ph-20a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"rail_setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="makeline-east-1",
            archetype_id="NSF-MAKELINE-COLD-72",
            x_m=4.166,
            y_m=3.371,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=740.0,
            circuit_id="ckt-makeline-1ph-20a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"rail_setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="heatlamp-pass-1",
            archetype_id="NSF-HEATLAMP-STRIP-48",
            x_m=3.378,
            y_m=3.650,
            z_m=1.320,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-hold-1ph-60a",
            matdb_cards={"housing": "surfaces/cookware-ss304"},
            si_parameters={"mount_height_above_pass_m": 0.406},
        ),
        # --- Hot Production Line 2 (East Bank, yaw = -pi/2, facing -X) ---
        FixturePlacement(
            fixture_id="hood-type1-east",
            archetype_id="NSF-HOOD-TYPE1-CANOPY-168IN",
            x_m=4.878,
            y_m=7.467,
            z_m=2.032,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 3200.0, "makeup_air_cfm": 2720.0},
        ),
        FixturePlacement(
            fixture_id="griddle-east-1",
            archetype_id="NSF-GRIDDLE-36",
            x_m=5.284,
            y_m=4.214,
            z_m=0.533,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=26400.0,
            gas_header_id="gas-ng-2in-main",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
            si_parameters={"setpoint_k": 477.59, "plate_thickness_m": 0.0254},
        ),
        FixturePlacement(
            fixture_id="fryer-east-1",
            archetype_id="NSF-FRYER-TWIN-50LB",
            x_m=5.335,
            y_m=4.744,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            cavity_class="FryerVat",
            gas_header_id="gas-ng-2in-main",
            matdb_cards={
                "oil_kinetics": "kinetics/frying-oil-degradation-kinetics",
                "oil_medium": "oils/oil-canola-refined",
            },
            si_parameters={"setpoint_k": 455.37, "oil_capacity_kg": 22.68},
        ),
        FixturePlacement(
            fixture_id="toaster-east-1",
            archetype_id="NSF-TOASTER-CONVEYOR",
            x_m=5.335,
            y_m=5.318,
            z_m=0.533,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=2700.0,
            circuit_id="ckt-hotaux-1ph-60a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"belt_transit_s": 18.0},
        ),
        FixturePlacement(
            fixture_id="holding-east-1",
            archetype_id="NSF-HOLDING-CABINET",
            x_m=5.284,
            y_m=6.210,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=2000.0,
            circuit_id="ckt-hold-1ph-60a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"setpoint_k": 344.26},
        ),
        # --- East Walk-In Cooler (8x10) & Walk-In Freezer (8x10) across 48 in Primary Corridor ---
        FixturePlacement(
            fixture_id="walkin-cooler-1",
            archetype_id="NSF-WALKIN-COOLER",
            x_m=7.316,
            y_m=2.000,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="CompressorRefrigeration",
            rated_power_w=2200.0,
            circuit_id="ckt-cold-1ph-40a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-walkin",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"wall_r_value_m2_k_w": 4.93, "setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="walkin-freezer-1",
            archetype_id="NSF-WALKIN-FREEZER-8X10",
            x_m=9.754,
            y_m=8.150,
            z_m=0.0,
            yaw_rad=math.pi,
            heating_source="CompressorRefrigeration",
            rated_power_w=3400.0,
            circuit_id="ckt-cold-1ph-40a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-walkin",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={"wall_r_value_m2_k_w": 5.64, "setpoint_k": 255.15},
        ),
        # --- Drive-Thru Beverage/Ice Lane & Mobile 20-Pan Speed Racks ---
        FixturePlacement(
            fixture_id="icemachine-dt-1",
            archetype_id="NSF-ICEMACHINE-AIRCOOLED",
            x_m=0.864,
            y_m=8.400,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=1450.0,
            circuit_id="ckt-hotaux-1ph-60a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"condenser_reject_w": 2400.0},
        ),
        FixturePlacement(
            fixture_id="speedrack-1",
            archetype_id="NSF-SPEEDRACK-20PAN",
            x_m=5.000,
            y_m=8.600,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"frame": "surfaces/cookware-aluminum-anodized"},
            si_parameters={"pan_capacity": 20.0},
        ),
        FixturePlacement(
            fixture_id="speedrack-2",
            archetype_id="NSF-SPEEDRACK-20PAN",
            x_m=5.650,
            y_m=8.600,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"frame": "surfaces/cookware-aluminum-anodized"},
            si_parameters={"pan_capacity": 20.0},
        ),
        # --- Rear/North-East Warewashing Bay (Door Dishwasher + 36 kW Booster + 3-Comp Sink + Type II Hood) ---
        FixturePlacement(
            fixture_id="booster-36kw-1",
            archetype_id="NSF-BOOSTER-HEATER-36KW",
            x_m=9.246,
            y_m=9.700,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=36000.0,
            circuit_id="ckt-booster-3ph-150a",
            matdb_cards={"tank": "surfaces/cookware-ss304"},
            si_parameters={"rinse_outlet_k": 355.37},
        ),
        FixturePlacement(
            fixture_id="dishwasher-1",
            archetype_id="NSF-DISHWASHER-DOOR",
            x_m=9.114,
            y_m=10.400,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=12500.0,
            circuit_id="ckt-dish-3ph-60a",
            matdb_cards={"chamber": "surfaces/cookware-ss304"},
            si_parameters={"wash_temp_k": 338.71, "rinse_temp_k": 355.37},
        ),
        FixturePlacement(
            fixture_id="hood-type2-dish",
            archetype_id="NSF-HOOD-TYPE2-CONDENSATE",
            x_m=8.687,
            y_m=10.850,
            z_m=2.032,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 1100.0},
        ),
        FixturePlacement(
            fixture_id="sink-3comp-dt-1",
            archetype_id="NSF-SINK-3COMP",
            x_m=8.992,
            y_m=12.600,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basins": "surfaces/cookware-ss304"},
            si_parameters={"wash_temp_k": 316.48},
        ),
    ]

    mua_diffusers = [
        {"diffuser_id": "mua-west-1", "pos_m": [1.980, 4.100, 3.048], "offset_from_hood_face_m": 0.254, "cfm": 1360.0},
        {"diffuser_id": "mua-west-2", "pos_m": [1.980, 6.400, 3.048], "offset_from_hood_face_m": 0.254, "cfm": 1360.0},
        {"diffuser_id": "mua-east-1", "pos_m": [4.624, 4.100, 3.048], "offset_from_hood_face_m": 0.254, "cfm": 1360.0},
        {"diffuser_id": "mua-east-2", "pos_m": [4.624, 6.400, 3.048], "offset_from_hood_face_m": 0.254, "cfm": 1360.0},
    ]

    shell_cfg = {
        "stainless_cladding_zones": [
            (0.48, 3.15, 0.0, 0.50, 7.50, 3.048),  # West hot-line dwarf partition wall cladding
            (6.097, 3.15, 0.0, 6.13, 7.50, 2.05),  # East hot-line back stainless divider screen
        ],
        "equipment_stands": [
            (0.507, 3.28, 0.0, 1.320, 4.25, 0.533),  # Under West griddle
            (0.800, 4.92, 0.0, 1.269, 5.36, 0.533),  # Under West toaster
            (5.284, 3.28, 0.0, 6.097, 4.25, 0.533),  # Under East griddle
            (5.335, 4.92, 0.0, 5.800, 5.36, 0.533),  # Under East toaster
        ],
        "service_counters": [
            {"bounds": (1.40, 12.60, 0.0, 6.40, 13.40, 1.07), "sneeze_guard": True},  # Front pickup counter
            {"bounds": (0.0, 9.45, 0.0, 0.72, 11.45, 0.94), "sneeze_guard": False},  # Drive-thru presenter counter
            {"bounds": (0.0, 0.0, 0.0, 1.35, 0.80, 0.45), "sneeze_guard": False},  # Mop/chemical alcove basin
            # Ceiling suspension rods anchoring central pass heatlamp-pass-1 cleanly
            {"bounds": (3.294, 3.72, 1.384, 3.310, 3.74, 3.048), "sneeze_guard": False},
            {"bounds": (3.294, 4.78, 1.384, 3.310, 4.80, 3.048), "sneeze_guard": False},
        ],
        "floor_drains": [(1.60, 4.50), (4.95, 4.50), (8.60, 10.10), (0.75, 0.95)],
        "mua_diffusers": mua_diffusers,
        "breaker_panel": {"bounds": (2.20, 0.0, 1.10, 3.10, 0.07, 2.20), "rating": "400A-208V-3ph"},
        "gas_drop": {"bounds": (3.25, 0.0, 0.30, 3.35, 0.07, 2.60), "size": "2in-NG"},
        "openings": [
            {"id": "rear_receiving_door", "bounds": (4.20, 0.0, 0.0, 5.40, 0.025, 2.18), "glass": False},
            {"id": "drive_thru_presenter_window", "bounds": (0.0, 9.50, 0.96, 0.025, 11.40, 2.08), "glass": True},
            {"id": "front_lobby_pass", "bounds": (1.40, 13.70, 0.95, 6.40, 13.74, 2.25), "glass": True},
        ],
    }

    fsim_cfg = {
        "wall_u_value_w_m2_k": 0.32,  # Exterior freestanding insulated masonry/stud wall U-value
        "slab_temp_k": 291.15,
        "t_amb_k": 297.15,
        "rh_amb": 0.48,
        "hoods": [
            {
                "hood_id": "hood-type1-west",
                "hood_type": "TypeI",
                "x_min_mm": 507.0,
                "y_min_mm": 3200.0,
                "x_max_mm": 1726.0,
                "y_max_mm": 7467.0,
                "canopy_height_mm": 2032.0,
                "exhaust_cfm": 3200.0,
                "makeup_air_fraction": 0.85,
            },
            {
                "hood_id": "hood-type1-east",
                "hood_type": "TypeI",
                "x_min_mm": 4878.0,
                "y_min_mm": 3200.0,
                "x_max_mm": 6097.0,
                "y_max_mm": 7467.0,
                "canopy_height_mm": 2032.0,
                "exhaust_cfm": 3200.0,
                "makeup_air_fraction": 0.85,
            },
            {
                "hood_id": "hood-type2-dish",
                "hood_type": "TypeII",
                "x_min_mm": 8687.0,
                "y_min_mm": 9326.0,
                "x_max_mm": 9754.0,
                "y_max_mm": 10850.0,
                "canopy_height_mm": 2032.0,
                "exhaust_cfm": 1100.0,
                "makeup_air_fraction": 0.80,
            },
        ],
        "circuits": [
            {"circuit_id": "ckt-booster-3ph-150a", "voltage_v": 208.0, "breaker_amps": 150.0, "phases": 3},
            {"circuit_id": "ckt-dish-3ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-hotaux-1ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 1},
            {"circuit_id": "ckt-hold-1ph-60a", "voltage_v": 120.0, "breaker_amps": 60.0, "phases": 1},
            {"circuit_id": "ckt-cold-1ph-40a", "voltage_v": 208.0, "breaker_amps": 40.0, "phases": 1},
            {"circuit_id": "ckt-makeline-1ph-20a", "voltage_v": 120.0, "breaker_amps": 20.0, "phases": 1},
        ],
        "gas_headers": [
            {
                "header_id": "gas-ng-2in-main",
                "fuel": "NaturalGas",
                "manifold_pressure_pa": 996.35,
                "max_thermal_watts": 180000.0,
            }
        ],
        "walk_ins": [
            {
                "walkin_id": "wi-cooler-8x10",
                "fixture_id": "walkin-cooler-1",
                "internal_volume_m3": 15.10,
                "wall_r_value_m2_k_w": 4.93,  # R-28 polyurethane panel
                "door_area_m2": 1.81,
                "setpoint_k": 276.15,
                "evaporator_capacity_w": 2200.0,
                "refrigerant_card": "refrigerants/r448a-blend",
            },
            {
                "walkin_id": "wi-freezer-8x10",
                "fixture_id": "walkin-freezer-1",
                "internal_volume_m3": 15.10,
                "wall_r_value_m2_k_w": 5.64,  # R-32 polyurethane freezer panel
                "door_area_m2": 1.81,
                "setpoint_k": 255.15,
                "evaporator_capacity_w": 3400.0,
                "refrigerant_card": "refrigerants/r448a-blend",
            },
        ],
        "vessels": [
            {
                "vessel_id": "tray-patty-rush",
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
                "batch_id": "batch-burger-patties",
                "food_pack_id": "beef-ground-80-20-patty",
                "matdb_card": "foods/beef-ground-80-20-patty",
                "vessel_id": "tray-patty-rush",
                "mass_kg": 1.8,
                "thickness_mm": 12.0,
                "initial_temp_k": 276.15,
                "initial_aw": 0.99,
            }
        ],
        "gestures": [
            {
                "gesture_id": "g01-load-griddle-west",
                "trigger": {"kind": "AtTime", "time_s": 0.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "tray-patty-rush",
                    "fixture_id": "griddle-west-1",
                    "batch_id": "batch-burger-patties",
                },
            },
            {
                "gesture_id": "g02-fire-griddle-west",
                "trigger": {"kind": "AtTime", "time_s": 1.0},
                "action": {
                    "op": "SetBurner",
                    "fixture_id": "griddle-west-1",
                    "power_fraction": 0.90,
                    "target_surface_k": 477.59,
                },
            },
            {
                "gesture_id": "g03-open-walkin-cooler",
                "trigger": {"kind": "AtTime", "time_s": 180.0},
                "action": {"op": "OpenDoor", "fixture_id": "walkin-cooler-1", "open_fraction": 1.0},
            },
        ],
    }

    site_metadata = {
        "thermal_envelope": {
            "exterior_wall_u_w_m2_k": 0.32,
            "exterior_wall_type": "insulated_masonry_frp_liner",
            "walkin_cooler_panel_r_m2_k_w": 4.93,
            "walkin_freezer_panel_r_m2_k_w": 5.64,
            "drive_thru_window_u_w_m2_k": 2.85,
            "slab_r_value_m2_k_w": 2.11,
        },
        "mua_diffusers": mua_diffusers,
        "floor_drains_m": [{"x_m": x, "y_m": y} for x, y in shell_cfg["floor_drains"]],
        "utility_drops": {
            "breaker_panel": {"x_m": 2.65, "y_m": 0.0, "z_m": 1.65, "service": "400A-208V-3ph"},
            "gas_manifold": {"x_m": 3.30, "y_m": 0.0, "z_m": 1.40, "pipe_size": "2in-NG", "wc_in": 4.0},
        },
        "aisle_clearances_m": {
            "cook_aisle_west_clear_m": 1.118,
            "cook_aisle_east_clear_m": 1.118,
            "primary_corridor_clear_m": 1.219,
        },
        "walk_mesh_corridors": [
            {"corridor_id": "cook_aisle_west", "min_m": [1.320, 2.20, 0.0], "max_m": [2.438, 7.60, 2.20]},
            {"corridor_id": "cook_aisle_east", "min_m": [4.166, 2.20, 0.0], "max_m": [5.284, 7.60, 2.20]},
            {"corridor_id": "primary_corridor", "min_m": [6.097, 0.60, 0.0], "max_m": [7.316, 12.60, 2.20]},
            {"corridor_id": "drive_thru_expo_lane", "min_m": [0.90, 7.80, 0.0], "max_m": [4.80, 12.40, 2.20]},
        ],
    }

    interior_views = [
        ("view2_dual_cooklines", (3.30, 0.90, 2.10), (3.30, 5.60, 1.10)),
        ("view3_primary_corridor_walkins", (6.70, 0.80, 1.85), (6.70, 8.80, 1.25)),
        ("view4_drivethru_and_dish", (2.60, 11.80, 2.25), (6.80, 6.20, 1.15)),
    ]

    return build_and_export_exemplar(
        scene_id="freestanding_qsr_1450",
        archetype_id="ARCH-KITCHEN-FREESTANDING-QSR-1450",
        placements=placements,
        shell_cfg=shell_cfg,
        fsim_cfg=fsim_cfg,
        site_metadata=site_metadata,
        interior_views=interior_views,
        out_dir=dest,
        blend_dir=blend_dir,
        render_views=render_views,
    )
