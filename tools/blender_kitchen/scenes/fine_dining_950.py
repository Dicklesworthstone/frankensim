"""Exemplar #4: Michelin Fine-Dining Brigade Kitchen (~950 sq ft / 6.706 x 13.106 x 3.048 m) (KM10.4).

Central Euro island cooking suite under 12 ft double-island Type I canopy hood contrasting
open-flame gas (6-burner range + overhead salamander + charbroiler) against precision
4-zone electromagnetic induction in the exact same room; overhead pot rack stocked with
cast iron, tri-ply SS, carbon steel, and PTFE skillets + 20 qt stockpot; perimeter combi
sourdough oven, dual immersion sous-vide baths, radiatively-shielded garde-manger & pastry
enclave (2D cold retarder, 72 in marble bench, undercounter fridge, rotary slicer, S-blade
processor), central plating pass with dual 48 in heatlamps at exact 12 in (0.305 m) height,
compact scullery + walk-in cooler, and explicit brigade stance anchors (saucier, poissonnier,
rotisseur, garde-manger, pastry, expediter).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ._scene_common import FixturePlacement, REPO_ROOT, build_and_export_exemplar

HALF_PI = 0.5 * math.pi


def build_fine_dining_950(
    out_dir: Path | None = None,
    blend_dir: Path | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Build and export the Michelin Fine-Dining Brigade 3D exemplar + .fsim.json + PNGs."""
    dest = out_dir or (REPO_ROOT / "assets" / "kitchens" / "exemplars" / "fine_dining_950")

    # Euro Island Suite bounds: floor bank x in [2.100, 3.994], overhead rack to 4.456, y in [4.500, 6.260]
    # Perimeter aisle clearances (ALL >= 42 in = 1.067 m!):
    # - West aisle (combi-pastry-10pan x_max=0.776 to island x_min=2.100): 1.324 m (52.1 in)
    # - East aisle (island floor x_max=3.994 to garde/retarder x_min=5.893): 1.899 m (74.8 in; 1.437 m from pot-rack)
    # - South aisle (plating pass y_max=3.200 to island y_min=4.500): 1.300 m (51.2 in)
    # - North aisle (island y_max=6.260 to retarder y_min=7.628): 1.368 m (53.9 in)
    placements = [
        # --- Central Euro Island Suite under 12 ft Double-Island Type I Canopy ---
        FixturePlacement(
            fixture_id="hood-island-1",
            archetype_id="NSF-HOOD-TYPE1-ISLAND-144IN",
            x_m=1.524,
            y_m=4.300,
            z_m=2.057,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 5200.0, "makeup_air_cfm": 4420.0},
        ),
        FixturePlacement(
            fixture_id="range-saucier-1",
            archetype_id="NSF-RANGE-GAS-6B",
            x_m=2.100,
            y_m=4.500,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="GasBurner",
            rated_power_w=61500.0,
            gas_header_id="gas-ng-1p5in-fd",
            matdb_cards={
                "grates": "surfaces/cookware-cast-iron-seasoned",
                "copper_pan_ref": "surfaces/cookware-copper",
            },
            si_parameters={"station_role_id": 1.0},
        ),
        FixturePlacement(
            fixture_id="salamander-1",
            archetype_id="NSF-SALAMANDER-36",
            x_m=2.100,
            y_m=4.907,
            z_m=1.473,
            yaw_rad=0.0,
            heating_source="GasBurner",
            rated_power_w=10300.0,
            gas_header_id="gas-ng-1p5in-fd",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"emitter_temp_k": 920.0},
        ),
        FixturePlacement(
            fixture_id="induction-poisson-1",
            archetype_id="NSF-INDUCTION-SUITE-4Z",
            x_m=3.080,
            y_m=4.500,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="InductionCoil",
            rated_power_w=14000.0,
            circuit_id="ckt-ind-3ph-60a",
            hob_diameter_mm=280.0,
            matdb_cards={
                "coil_surface": "surfaces/cookware-ss304",
                "ptfe_compat": "surfaces/cookware-ptfe-nonstick",
            },
            si_parameters={"zone_count": 4.0, "coil_efficiency": 0.86},
        ),
        FixturePlacement(
            fixture_id="stockpot-saucier-20qt",
            archetype_id="NSF-STOCKPOT-20QT",
            x_m=3.180,
            y_m=4.620,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"vessel": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="charbroiler-rotisseur-1",
            archetype_id="NSF-CHARBROILER-36",
            x_m=3.014,
            y_m=6.260,
            z_m=0.533,
            yaw_rad=math.pi,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            gas_header_id="gas-ng-1p5in-fd",
            matdb_cards={"grates": "surfaces/cookware-cast-iron-seasoned"},
        ),
        FixturePlacement(
            fixture_id="griddle-garnish-1",
            archetype_id="NSF-GRIDDLE-36",
            x_m=3.994,
            y_m=6.260,
            z_m=0.533,
            yaw_rad=math.pi,
            heating_source="GasBurner",
            rated_power_w=26400.0,
            gas_header_id="gas-ng-1p5in-fd",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
        ),
        # --- Overhead Island Cookware Pot Rack (z = 1.650 m shelf above induction/garnish bank) ---
        FixturePlacement(
            fixture_id="skillet-ci-8",
            archetype_id="NSF-SKILLET-8IN",
            x_m=3.120,
            y_m=5.200,
            z_m=1.650,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"vessel": "surfaces/cookware-cast-iron-seasoned"},
        ),
        FixturePlacement(
            fixture_id="skillet-ss-10",
            archetype_id="NSF-SKILLET-10IN",
            x_m=3.400,
            y_m=5.160,
            z_m=1.650,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"vessel": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="skillet-cs-12",
            archetype_id="NSF-SKILLET-12IN",
            x_m=3.720,
            y_m=5.120,
            z_m=1.650,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"vessel": "surfaces/cookware-carbon-steel"},
        ),
        FixturePlacement(
            fixture_id="skillet-ptfe-14",
            archetype_id="NSF-SKILLET-14IN",
            x_m=4.100,
            y_m=5.080,
            z_m=1.650,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"vessel": "surfaces/cookware-ptfe-nonstick"},
        ),
        # --- Central Plating Pass w/ Dual 48 in Heatlamps at EXACT 12 in (0.305 m) above pass ---
        FixturePlacement(
            fixture_id="pass-table-1",
            archetype_id="NSF-PREPTABLE-96",
            x_m=1.800,
            y_m=2.438,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
            si_parameters={"work_surface_m": 0.914},
        ),
        FixturePlacement(
            fixture_id="heatlamp-pass-left",
            archetype_id="NSF-HEATLAMP-STRIP-48",
            x_m=1.800,
            y_m=2.743,
            z_m=1.219,  # 0.914 + 0.305 m = exact 12 in mount height!
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-cold-1ph-40a",
            matdb_cards={"housing": "surfaces/cookware-ss304"},
            si_parameters={"mount_height_above_pass_m": 0.305},
        ),
        FixturePlacement(
            fixture_id="heatlamp-pass-right",
            archetype_id="NSF-HEATLAMP-STRIP-48",
            x_m=3.019,
            y_m=2.743,
            z_m=1.219,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-cold-1ph-40a",
            matdb_cards={"housing": "surfaces/cookware-ss304"},
            si_parameters={"mount_height_above_pass_m": 0.305},
        ),
        # --- West Precision Thermal & Sous-Vide Perimeter (yaw = +pi/2, facing +X) ---
        FixturePlacement(
            fixture_id="combi-pastry-10pan",
            archetype_id="NSF-COMBI-10PAN",
            x_m=0.776,
            y_m=4.200,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=18900.0,
            cavity_class="CombiOven",
            circuit_id="ckt-combi-3ph-80a",
            matdb_cards={
                "door": "surfaces/doorway-gosney-olama-infiltration",
                "yeast_kinetics": "kinetics/yeast-rosso-fermentation",
            },
            cavity_dims_mm=(580.0, 550.0, 720.0),
            rack_pitch_mm=80.0,
        ),
        FixturePlacement(
            fixture_id="preptable-sousvide",
            archetype_id="NSF-PREPTABLE-48",
            x_m=0.762,
            y_m=5.500,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="sousvide-protein-1",
            archetype_id="NSF-SOUSVIDE-BATH",
            x_m=0.700,
            y_m=5.620,
            z_m=0.914,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-sousvide-1ph-30a",
            matdb_cards={"myosin": "kinetics/meat-myosin-denaturation"},
            si_parameters={"bath_setpoint_k": 328.15},
        ),
        FixturePlacement(
            fixture_id="sousvide-veg-2",
            archetype_id="NSF-SOUSVIDE-BATH",
            x_m=0.700,
            y_m=6.180,
            z_m=0.914,
            yaw_rad=HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-sousvide-1ph-30a",
            matdb_cards={"pectin": "kinetics/vegetable-pectin-softening"},
            si_parameters={"bath_setpoint_k": 358.15},
        ),
        # --- East Radiatively-Shielded Garde-Manger & Pastry Enclave (yaw = -pi/2, back at x = 6.706) ---
        FixturePlacement(
            fixture_id="reachin-retarder-1",
            archetype_id="NSF-REACHIN-2D",
            x_m=5.893,
            y_m=9.000,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=680.0,
            circuit_id="ckt-garde-1ph-30a",
            matdb_cards={
                "door": "surfaces/doorway-gosney-olama-infiltration",
                "cold_retard": "kinetics/lab-cold-retarding",
            },
            si_parameters={"setpoint_k": 277.15},
        ),
        FixturePlacement(
            fixture_id="preptable-garde-1",
            archetype_id="NSF-PREPTABLE-72",
            x_m=5.944,
            y_m=11.000,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
            si_parameters={"marble_slab_thickness_m": 0.030},
        ),
        FixturePlacement(
            fixture_id="undercounter-garde-1",
            archetype_id="NSF-UNDERCOUNTER-2D",
            x_m=5.944,
            y_m=12.300,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=420.0,
            circuit_id="ckt-garde-1ph-30a",
            matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
            si_parameters={"setpoint_k": 276.15},
        ),
        FixturePlacement(
            fixture_id="slicer-garde-1",
            archetype_id="NSF-SLICER-ROTARY",
            x_m=6.000,
            y_m=11.720,
            z_m=0.914,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=420.0,
            circuit_id="ckt-garde-1ph-30a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="processor-garde-1",
            archetype_id="NSF-PROCESSOR-SBLADE",
            x_m=6.120,
            y_m=12.200,
            z_m=0.914,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-garde-1ph-30a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        # --- North-West Compact Scullery & Walk-In Cold Box ---
        FixturePlacement(
            fixture_id="walkin-cooler-fd",
            archetype_id="NSF-WALKIN-COOLER",
            x_m=0.000,
            y_m=9.900,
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
            fixture_id="dishwasher-fd",
            archetype_id="NSF-DISHWASHER-DOOR",
            x_m=2.800,
            y_m=12.466,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=12500.0,
            circuit_id="ckt-dish-3ph-60a",
            matdb_cards={"chamber": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="sink-scullery-fd",
            archetype_id="NSF-SINK-3COMP",
            x_m=3.600,
            y_m=12.344,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basins": "surfaces/cookware-ss304"},
        ),
    ]

    mua_diffusers = [
        {"diffuser_id": "mua-fd-south-1", "pos_m": [2.400, 3.950, 3.048], "offset_from_hood_face_m": 0.350, "cfm": 1105.0},
        {"diffuser_id": "mua-fd-south-2", "pos_m": [4.300, 3.950, 3.048], "offset_from_hood_face_m": 0.350, "cfm": 1105.0},
        {"diffuser_id": "mua-fd-north-1", "pos_m": [2.400, 6.780, 3.048], "offset_from_hood_face_m": 0.346, "cfm": 1105.0},
        {"diffuser_id": "mua-fd-north-2", "pos_m": [4.300, 6.780, 3.048], "offset_from_hood_face_m": 0.346, "cfm": 1105.0},
    ]

    shell_cfg = {
        "stainless_cladding_zones": [
            (0.0, 4.00, 0.0, 0.01, 7.20, 3.048),  # West thermal bay stainless liner
            # Line-of-sight insulated radiative baffle shielding East garde-manger/pastry from hot island suite!
            (5.10, 7.20, 0.0, 5.18, 10.60, 2.25),
        ],
        "equipment_stands": [
            (2.10, 5.447, 0.0, 3.994, 6.260, 0.533),  # Euro island North bank heavy stainless base
        ],
        "service_counters": [
            # Overhead island pot-rack shelf + hanger posts (z = 1.62..1.65 m supporting skillets cleanly!)
            {"bounds": (3.08, 5.05, 1.62, 4.50, 5.65, 1.65), "sneeze_guard": False},
            {"bounds": (3.10, 5.34, 1.65, 3.12, 5.36, 2.057), "sneeze_guard": False},
            {"bounds": (4.46, 5.34, 1.65, 4.48, 5.36, 2.057), "sneeze_guard": False},
            # Ceiling suspension rods anchoring dual plating-pass heatlamps cleanly at 12 in height
            {"bounds": (1.88, 2.81, 1.283, 1.90, 2.83, 3.048), "sneeze_guard": False},
            {"bounds": (3.01, 2.81, 1.283, 3.03, 2.83, 3.048), "sneeze_guard": False},
            {"bounds": (4.16, 2.81, 1.283, 4.18, 2.83, 3.048), "sneeze_guard": False},
        ],
        "floor_drains": [(2.55, 4.10), (3.55, 6.60), (4.20, 11.80), (1.40, 8.80)],
        "mua_diffusers": mua_diffusers,
        "breaker_panel": {"bounds": (0.0, 0.60, 1.15, 0.07, 1.40, 2.15), "rating": "400A-208V-3ph"},
        "gas_drop": {"bounds": (0.0, 3.60, 0.30, 0.06, 3.68, 2.60), "size": "1.5in-NG"},
        "openings": [
            {"id": "chefs_table_pass_window", "bounds": (1.20, 0.0, 0.92, 5.40, 0.025, 2.25), "glass": True},
            {"id": "scullery_rear_door", "bounds": (5.60, 13.08, 0.0, 6.50, 13.11, 2.18), "glass": False},
        ],
    }

    fsim_cfg = {
        "wall_u_value_w_m2_k": 0.35,
        "slab_temp_k": 292.15,
        "t_amb_k": 296.15,
        "rh_amb": 0.46,
        "hoods": [
            {
                "hood_id": "hood-island-1",
                "hood_type": "TypeI",
                "x_min_mm": 1524.0,
                "y_min_mm": 4300.0,
                "x_max_mm": 5182.0,
                "y_max_mm": 6434.0,
                "canopy_height_mm": 2057.0,
                "exhaust_cfm": 5200.0,
                "makeup_air_fraction": 0.85,
            }
        ],
        "circuits": [
            {"circuit_id": "ckt-combi-3ph-80a", "voltage_v": 208.0, "breaker_amps": 80.0, "phases": 3},
            {"circuit_id": "ckt-ind-3ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-dish-3ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-cold-1ph-40a", "voltage_v": 208.0, "breaker_amps": 40.0, "phases": 1},
            {"circuit_id": "ckt-sousvide-1ph-30a", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
            {"circuit_id": "ckt-garde-1ph-30a", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
        ],
        "gas_headers": [
            {
                "header_id": "gas-ng-1p5in-fd",
                "fuel": "NaturalGas",
                "manifold_pressure_pa": 996.35,
                "max_thermal_watts": 150000.0,
            }
        ],
        "walk_ins": [
            {
                "walkin_id": "wi-cooler-fd-8x10",
                "fixture_id": "walkin-cooler-fd",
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
                "vessel_id": "vessel-copper-saucier",
                "material": "CopperNonMagnetic",
                "form": "RoundSkillet",
                "diameter_or_width_mm": 254.0,
                "length_mm": 254.0,
                "height_mm": 52.0,
                "wall_thickness_mm": 2.5,
                "empty_mass_kg": 1.75,
                "lidded": False,
                "matdb_card": "surfaces/cookware-copper",
            },
            {
                "vessel_id": "vessel-triply-poisson",
                "material": "StainlessCladMagnetic",
                "form": "RoundSkillet",
                "diameter_or_width_mm": 254.0,
                "length_mm": 254.0,
                "height_mm": 52.0,
                "wall_thickness_mm": 2.6,
                "empty_mass_kg": 1.45,
                "lidded": False,
                "matdb_card": "surfaces/cookware-ss304",
            },
            {
                "vessel_id": "vessel-ptfe-emulsion",
                "material": "PtfeCoatedStainless",
                "form": "RoundSkillet",
                "diameter_or_width_mm": 254.0,
                "length_mm": 254.0,
                "height_mm": 52.0,
                "wall_thickness_mm": 2.2,
                "empty_mass_kg": 1.20,
                "lidded": False,
                "matdb_card": "surfaces/cookware-ptfe-nonstick",
            },
            {
                "vessel_id": "vessel-pan-sourdough",
                "material": "StainlessCladMagnetic",
                "form": "Full2In",
                "diameter_or_width_mm": 325.0,
                "length_mm": 530.0,
                "height_mm": 65.0,
                "wall_thickness_mm": 0.9,
                "empty_mass_kg": 1.45,
                "lidded": False,
                "matdb_card": "surfaces/cookware-ss304",
            },
        ],
        "batches": [
            {
                "batch_id": "batch-ribeye-saucier",
                "food_pack_id": "beef-ribeye-steak",
                "matdb_card": "foods/beef-ribeye-steak",
                "vessel_id": "vessel-copper-saucier",
                "mass_kg": 0.34,
                "thickness_mm": 32.0,
                "initial_temp_k": 291.15,
                "initial_aw": 0.99,
            },
            {
                "batch_id": "batch-sourdough-boule",
                "food_pack_id": "bread-dough-lean-70pct",
                "matdb_card": "foods/bread-dough-lean-70pct",
                "vessel_id": "vessel-pan-sourdough",
                "mass_kg": 0.75,
                "thickness_mm": 88.0,
                "initial_temp_k": 281.15,
                "initial_aw": 0.97,
            },
        ],
        "gestures": [
            # Copper skillet strictly on GasBurner range (non-magnetic copper allowed on gas!)
            {
                "gesture_id": "g01-load-copper-gas",
                "trigger": {"kind": "AtTime", "time_s": 0.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "vessel-copper-saucier",
                    "fixture_id": "range-saucier-1",
                    "batch_id": "batch-ribeye-saucier",
                },
            },
            {
                "gesture_id": "g02-fire-gas-range",
                "trigger": {"kind": "AtTime", "time_s": 2.0},
                "action": {
                    "op": "SetBurner",
                    "fixture_id": "range-saucier-1",
                    "power_fraction": 0.85,
                    "target_surface_k": 513.15,
                },
            },
            # Magnetic tri-ply & PTFE-clad-SS vessels on precision 4-zone induction (<= 260 C PTFE limit!)
            {
                "gesture_id": "g03-load-ptfe-induction",
                "trigger": {"kind": "AtTime", "time_s": 10.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "vessel-ptfe-emulsion",
                    "fixture_id": "induction-poisson-1",
                    "batch_id": None,
                },
            },
            {
                "gesture_id": "g04-set-induction-safe-ptfe",
                "trigger": {"kind": "AtTime", "time_s": 12.0},
                "action": {
                    "op": "SetBurner",
                    "fixture_id": "induction-poisson-1",
                    "power_fraction": 0.45,
                    "target_surface_k": 453.15,  # 180 C <= 260 C PTFE max
                },
            },
            # Steam-injected sourdough baking in 10-pan combi oven
            {
                "gesture_id": "g05-load-sourdough-combi",
                "trigger": {"kind": "AtTime", "time_s": 20.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "vessel-pan-sourdough",
                    "fixture_id": "combi-pastry-10pan",
                    "batch_id": "batch-sourdough-boule",
                },
            },
            {
                "gesture_id": "g06-bake-sourdough",
                "trigger": {"kind": "AtTime", "time_s": 25.0},
                "action": {
                    "op": "SetCavity",
                    "fixture_id": "combi-pastry-10pan",
                    "cavity_class": "CombiOven",
                    "setpoint_k": 508.15,
                    "rh_fraction": 0.65,
                    "fan_speed_fraction": 0.70,
                },
            },
        ],
    }

    site_metadata = {
        "thermal_envelope": {
            "exterior_wall_u_w_m2_k": 0.35,
            "chefs_table_glazing_u_w_m2_k": 2.40,
            "walkin_cooler_panel_r_m2_k_w": 4.93,
            "slab_r_value_m2_k_w": 2.11,
        },
        "radiative_zoning": {
            "shield_wall_bounds_m": [5.10, 7.20, 0.0, 5.18, 10.60, 2.25],
            "shield_emissivity": 0.14,
            "hot_source_fixtures": ["range-saucier-1", "salamander-1", "charbroiler-rotisseur-1"],
            "protected_cold_fixtures": ["preptable-garde-1", "reachin-retarder-1", "undercounter-garde-1"],
            "heatlamp_pass_mount_height_m": 0.305,
        },
        "mua_diffusers": mua_diffusers,
        "floor_drains_m": [{"x_m": x, "y_m": y} for x, y in shell_cfg["floor_drains"]],
        "utility_drops": {
            "breaker_panel": {"x_m": 0.0, "y_m": 1.00, "z_m": 1.65, "service": "400A-208V-3ph"},
            "gas_manifold": {"x_m": 0.0, "y_m": 3.64, "z_m": 1.40, "pipe_size": "1.5in-NG", "wc_in": 4.0},
        },
        "island_perimeter_aisles_m": {
            "west_aisle_m": 1.324,
            "east_aisle_m": 1.899,
            "east_aisle_from_potrack_m": 1.437,
            "south_aisle_m": 1.300,
            "north_aisle_m": 1.368,
            "min_required_m": 1.067,
        },
        "brigade_stance_anchors": {
            "saucier": {"pos_m": [2.557, 4.000, 0.0], "facing": [0.0, 1.0, 0.0]},
            "poissonnier": {"pos_m": [3.537, 4.000, 0.0], "facing": [0.0, 1.0, 0.0]},
            "rotisseur": {"pos_m": [2.557, 6.760, 0.0], "facing": [0.0, -1.0, 0.0]},
            "garde_manger": {"pos_m": [5.444, 10.100, 0.0], "facing": [1.0, 0.0, 0.0]},
            "pastry": {"pos_m": [1.300, 4.620, 0.0], "facing": [-1.0, 0.0, 0.0]},
            "expediter": {"pos_m": [3.019, 1.950, 0.0], "facing": [0.0, 1.0, 0.0]},
        },
        "walk_mesh_corridors": [
            {"corridor_id": "island_south_line", "min_m": [0.90, 3.20, 0.0], "max_m": [5.80, 4.50, 2.20]},
            {"corridor_id": "island_west_aisle", "min_m": [0.776, 3.20, 0.0], "max_m": [2.10, 8.80, 2.20]},
            {"corridor_id": "island_east_aisle", "min_m": [4.46, 3.20, 0.0], "max_m": [5.89, 7.20, 2.20]},
            {"corridor_id": "island_north_aisle", "min_m": [0.90, 6.26, 0.0], "max_m": [5.00, 9.60, 2.20]},
        ],
    }

    interior_views = [
        ("view2_euro_island_and_pass", (3.20, 0.75, 1.95), (3.10, 5.20, 1.15)),
        ("view3_island_gas_vs_induction", (1.35, 3.30, 1.65), (3.40, 5.20, 1.10)),
        ("view4_garde_manger_and_scullery", (5.50, 6.95, 1.85), (6.15, 11.20, 1.00)),
    ]

    return build_and_export_exemplar(
        scene_id="fine_dining_950",
        archetype_id="ARCH-KITCHEN-FINE-DINING-BRIGADE-950",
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
