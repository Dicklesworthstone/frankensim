"""Exemplar #5: Large Commercial Catering Commissary (~3,200 sq ft / 15.240 x 19.507 x 3.658 m) (KM10.5).

Multi-zone central production kitchen integrating all five tightly coupled commissary zones:
  1. Receiving & Cold Chain: 14x16 ft walk-in cooler (R-28, twin evaporators, 48-pan racking,
     42 in speed-rack door), 10x14 ft walk-in freezer (R-32, 42 in door), roll-in 15-pan blast
     chiller, high-capacity air-cooled ice machine, dry receiving wire shelving;
  2. Mechanical Prep & Butchery: 6x instanced 8 ft prep tables across 3 parallel 54 in aisles,
     2x rotary slicers, 2x S-blade food processors, 2x box graters, cutting boards, chef knives,
     8x instanced GN 1/1 hotel pans, vegetable prep sink, wall handwashing sinks;
  3. High-Capacity Hot Production Bank: 24 ft Type I canopy hood + 4 ceiling MUA diffusers over
     3x instanced roll-in 20-pan combi ovens, 2x 6-burner gas ranges, 48 in flat-top griddle,
     50 lb twin deep fryer, plus companion 12 ft Type I canopy over 40-gal tilt skillet and
     40-gal steam-jacketed kettle;
  4. Speed-Rack Staging & Dock-Out Corridor: 60 in (1.524 m) primary speed-rack spine intersecting
     a deliberate 44 in (1.118 m) combi-oven staging contention lane, 8x instanced 20.5x26 in
     20-pan speed racks, 3x instanced heated holding cabinets, 6x instanced vented/sealed catering
     carriers, dual digital staging scales, and dry pack-out shelving;
  5. High-Volume Warewashing Dish Pit: 44 in rack-conveyor dishmachine under Type II condensate
     hood, 36 kW sanitizing booster heater, 3-compartment sink, soiled/clean landing tables.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ._scene_common import FixturePlacement, REPO_ROOT, build_and_export_exemplar

HALF_PI = 0.5 * math.pi


def build_commissary_catering_3200(
    out_dir: Path | None = None,
    blend_dir: Path | None = None,
    render_views: bool = True,
) -> dict[str, Any]:
    """Build and export the 3,200 sq ft Commercial Catering Commissary exemplar + .fsim + 6 PNGs."""
    dest = out_dir or (REPO_ROOT / "assets" / "kitchens" / "exemplars" / "commissary_catering_3200")

    # Verified spatial geometry (room: 15.240 x 19.507 x 3.658 m):
    # - South Receiving/Dock Double Doors: X in [6.450, 8.280] -> 1.830 m clear width (>= 654 mm/side margin)
    # - Primary Speed-Rack Spine: X in [6.600, 8.124] -> EXACT 1.524 m (60.0 in) clear spine!
    # - Prep Room Row Aisles: Y gaps [12.362..13.734] & [14.496..15.868] -> EXACT 1.372 m (54.0 in)!
    # - Combi-Oven Staging Contention Lane: X in [13.280, 14.398] -> EXACT 1.118 m (44.0 in) where
    #   open roll-in combi doors (0.689 m swing) + rolling 20.5x26 in speed racks (0.521 m) contend!
    placements: list[FixturePlacement] = [
        # =====================================================================
        # ZONE 1 — Receiving & Cold Chain (West-South Quadrant)
        # =====================================================================
        FixturePlacement(
            fixture_id="walkin-cooler-14x16",
            archetype_id="NSF-WALKIN-COOLER-14X16",
            x_m=4.877,
            y_m=0.500,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=4200.0,
            circuit_id="ckt-cold-208v-1ph-60a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-walkin",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={
                "wall_r_value_m2_k_w": 4.93,
                "setpoint_k": 276.15,
                "evaporator_count": 2.0,
                "pan_rack_capacity": 48.0,
                "door_clear_width_m": 1.067,
            },
        ),
        FixturePlacement(
            fixture_id="walkin-freezer-10x14",
            archetype_id="NSF-WALKIN-FREEZER-10X14",
            x_m=4.267,
            y_m=5.200,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=3800.0,
            circuit_id="ckt-cold-208v-1ph-60a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-walkin",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            si_parameters={
                "wall_r_value_m2_k_w": 5.64,
                "setpoint_k": 255.15,
                "door_clear_width_m": 1.067,
            },
        ),
        FixturePlacement(
            fixture_id="blast-chiller-15pan",
            archetype_id="NSF-BLAST-CHILLER-15PAN",
            x_m=5.480,
            y_m=8.600,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=5200.0,
            circuit_id="ckt-blast-208v-3ph-30a",
            matdb_cards={
                "evaporator": "surfaces/lumped-cooling-coil-blast-chiller",
                "door": "surfaces/doorway-gosney-olama-infiltration",
            },
            cavity_dims_mm=(660.0, 660.0, 1360.0),
            rack_pitch_mm=76.0,
            si_parameters={"air_setpoint_k": 243.15, "door_clear_width_m": 0.660},
        ),
        FixturePlacement(
            fixture_id="icemachine-comm-1",
            archetype_id="NSF-ICEMACHINE-AIRCOOLED",
            x_m=5.464,
            y_m=9.650,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="CompressorRefrigeration",
            rated_power_w=1450.0,
            circuit_id="ckt-cold-208v-1ph-60a",
            matdb_cards={"chassis": "surfaces/cookware-ss304"},
            si_parameters={"condenser_reject_w": 2400.0, "ice_production_kg_day": 450.0},
        ),
        FixturePlacement(
            fixture_id="shelving-cold-1",
            archetype_id="NSF-WIRE-SHELVING-48IN",
            x_m=0.610,
            y_m=8.600,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"shelves": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="shelving-cold-2",
            archetype_id="NSF-WIRE-SHELVING-48IN",
            x_m=0.610,
            y_m=9.900,
            z_m=0.0,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"shelves": "surfaces/cookware-ss304"},
        ),
        # =====================================================================
        # ZONE 2 — Mechanical Prep & Butchery Room (West-North Quadrant)
        # =====================================================================
        FixturePlacement(
            fixture_id="preptable-prep-1",
            archetype_id="NSF-PREPTABLE-96",
            x_m=1.200,
            y_m=11.600,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="preptable-prep-2",
            archetype_id="NSF-PREPTABLE-96",
            x_m=4.162,
            y_m=11.600,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="preptable-prep-3",
            archetype_id="NSF-PREPTABLE-96",
            x_m=1.200,
            y_m=13.734,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="preptable-prep-4",
            archetype_id="NSF-PREPTABLE-96",
            x_m=4.162,
            y_m=13.734,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="preptable-prep-5",
            archetype_id="NSF-PREPTABLE-96",
            x_m=1.200,
            y_m=15.868,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="preptable-prep-6",
            archetype_id="NSF-PREPTABLE-96",
            x_m=4.162,
            y_m=15.868,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        # Mechanical comminution & Atkins knife workstations on prep tables (z = 0.914 m)
        FixturePlacement(
            fixture_id="slicer-prep-1",
            archetype_id="NSF-SLICER-ROTARY",
            x_m=1.350,
            y_m=11.650,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=420.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="slicer-prep-2",
            archetype_id="NSF-SLICER-ROTARY",
            x_m=4.300,
            y_m=11.650,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=420.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="processor-prep-1",
            archetype_id="NSF-PROCESSOR-SBLADE",
            x_m=2.200,
            y_m=11.800,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="processor-prep-2",
            archetype_id="NSF-PROCESSOR-SBLADE",
            x_m=5.150,
            y_m=11.800,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=1100.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="grater-prep-1",
            archetype_id="NSF-GRATER-BOX",
            x_m=2.750,
            y_m=11.850,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"grate": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="grater-prep-2",
            archetype_id="NSF-GRATER-BOX",
            x_m=5.700,
            y_m=11.850,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"grate": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="board-prep-1",
            archetype_id="NSF-CUTTING-BOARD-HDPE-24X18",
            x_m=1.450,
            y_m=13.850,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"board": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="knife-prep-1",
            archetype_id="NSF-CHEF-KNIFE-10IN",
            x_m=2.180,
            y_m=13.900,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="board-prep-2",
            archetype_id="NSF-CUTTING-BOARD-HDPE-24X18",
            x_m=4.400,
            y_m=13.850,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"board": "surfaces/atkins-blade-food-cutting"},
        ),
        FixturePlacement(
            fixture_id="knife-prep-2",
            archetype_id="NSF-CHEF-KNIFE-10IN",
            x_m=5.130,
            y_m=13.900,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"blade": "surfaces/atkins-blade-food-cutting"},
        ),
        # 8x Instanced GN 1/1 4 in Hotel Pans staged across Row C batch pan-up tables
        *[
            FixturePlacement(
                fixture_id=f"hotelpan-prep-{idx + 1}",
                archetype_id="NSF-HOTEL-PAN-FULL-4IN",
                x_m=px,
                y_m=16.050,
                z_m=0.914,
                yaw_rad=0.0,
                heating_source="PassiveInsulated",
                rated_power_w=0.0,
                matdb_cards={"pan": "surfaces/cookware-ss304"},
            )
            for idx, px in enumerate((1.280, 1.860, 2.440, 3.020, 4.240, 4.820, 5.400, 5.980))
        ],
        FixturePlacement(
            fixture_id="veg-sink-prep-1",
            archetype_id="NSF-VEG-PREP-SINK-48IN",
            x_m=1.200,
            y_m=18.745,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basin": "surfaces/cookware-ss304"},
        ),
        # =====================================================================
        # ZONE 3 — High-Capacity Hot Production Bank (East Wall under 24 ft + 12 ft Type I Hoods)
        # =====================================================================
        FixturePlacement(
            fixture_id="hood-kettle-12ft",
            archetype_id="NSF-HOOD-TYPE1-CANOPY-144IN",
            x_m=14.021,
            y_m=5.500,
            z_m=2.134,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 3200.0, "makeup_air_cfm": 2720.0},
        ),
        FixturePlacement(
            fixture_id="hood-hotline-24ft",
            archetype_id="NSF-HOOD-TYPE1-CANOPY-288IN",
            x_m=14.021,
            y_m=13.000,
            z_m=2.134,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 6800.0, "makeup_air_cfm": 5780.0},
        ),
        FixturePlacement(
            fixture_id="kettle-40gal-1",
            archetype_id="NSF-KETTLE-40GAL",
            x_m=14.275,
            y_m=3.450,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=18000.0,
            circuit_id="ckt-braise-kettle-208v-3ph-150a",
            matdb_cards={"bowl": "surfaces/cookware-ss304"},
            si_parameters={"capacity_l": 151.4},
        ),
        FixturePlacement(
            fixture_id="tilt-skillet-40gal-1",
            archetype_id="NSF-TILT-SKILLET-40GAL",
            x_m=14.249,
            y_m=4.820,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="ElectricResistance",
            rated_power_w=18000.0,
            cavity_class="TiltSkillet",
            circuit_id="ckt-braise-kettle-208v-3ph-150a",
            matdb_cards={"pan_bed": "surfaces/cookware-ss304"},
            si_parameters={"capacity_l": 151.4},
        ),
        FixturePlacement(
            fixture_id="fryer-twin-1",
            archetype_id="NSF-FRYER-TWIN-50LB",
            x_m=14.478,
            y_m=6.320,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            cavity_class="FryerVat",
            gas_header_id="gas-ng-2in-comm",
            matdb_cards={"oil": "oils/oil-canola-refined"},
            si_parameters={"setpoint_k": 455.37},
        ),
        FixturePlacement(
            fixture_id="griddle-48-1",
            archetype_id="NSF-GRIDDLE-48",
            x_m=14.427,
            y_m=7.640,
            z_m=0.533,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=35200.0,
            gas_header_id="gas-ng-2in-comm",
            matdb_cards={"platen": "surfaces/cookware-carbon-steel"},
            si_parameters={"setpoint_k": 477.59},
        ),
        FixturePlacement(
            fixture_id="range-6b-1",
            archetype_id="NSF-RANGE-GAS-6B",
            x_m=14.376,
            y_m=8.650,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=61500.0,
            gas_header_id="gas-ng-2in-comm",
            matdb_cards={"grates": "surfaces/cookware-cast-iron-seasoned"},
        ),
        FixturePlacement(
            fixture_id="range-6b-2",
            archetype_id="NSF-RANGE-GAS-6B",
            x_m=14.376,
            y_m=9.650,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="GasBurner",
            rated_power_w=61500.0,
            gas_header_id="gas-ng-2in-comm",
            matdb_cards={"grates": "surfaces/cookware-cast-iron-seasoned"},
        ),
        # 3x Instanced Roll-In 20-Pan Combi Ovens (480V 3-phase 60A each)
        *[
            FixturePlacement(
                fixture_id=f"combi-rollin-{idx + 1}",
                archetype_id="NSF-COMBI-20PAN-ROLLIN",
                x_m=14.398,
                y_m=cy,
                z_m=0.0,
                yaw_rad=-HALF_PI,
                heating_source="ElectricResistance",
                rated_power_w=37200.0,
                cavity_class="CombiOven",
                circuit_id=f"ckt-combi-{idx + 1}-480v-3ph-60a",
                matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
                cavity_dims_mm=(640.0, 700.0, 1680.0),
                rack_pitch_mm=76.0,
                si_parameters={"door_clear_width_m": 0.689, "pan_capacity": 20.0},
            )
            for idx, cy in enumerate((10.680, 11.680, 12.680))
        ],
        # =====================================================================
        # ZONE 4 — Speed-Rack Staging, Holding Cabinets & Insulated Carrier Dock-Out
        # =====================================================================
        # 3x Instanced Holding Cabinets forming the West face of the exact 1.118 m (44 in) combi lane
        *[
            FixturePlacement(
                fixture_id=f"holding-cab-{idx + 1}",
                archetype_id="NSF-HOLDING-CABINET",
                x_m=12.467,
                y_m=hy,
                z_m=0.0,
                yaw_rad=-HALF_PI,
                heating_source="ElectricResistance",
                rated_power_w=2000.0,
                circuit_id=f"ckt-holding-120v-1ph-30a-{idx + 1}",
                matdb_cards={"door": "surfaces/doorway-gosney-olama-infiltration"},
                si_parameters={"setpoint_k": 344.26},
            )
            for idx, hy in enumerate((10.600, 11.500, 12.400))
        ],
        # 8x Instanced 20.5x26 in Rolling Speed Racks (Bank 1 dock-out + Bank 2 hot-line staging)
        *[
            FixturePlacement(
                fixture_id=f"speedrack-{idx + 1}",
                archetype_id="NSF-SPEEDRACK-20PAN",
                x_m=rx,
                y_m=ry,
                z_m=0.0,
                yaw_rad=0.0,
                heating_source="PassiveInsulated",
                rated_power_w=0.0,
                matdb_cards={"frame": "surfaces/cookware-aluminum-anodized"},
                si_parameters={"width_in": 20.5, "depth_in": 26.0, "tier_count": 20.0},
            )
            for idx, (rx, ry) in enumerate(
                (
                    (8.124, 2.400),
                    (8.124, 3.250),
                    (8.124, 4.100),
                    (8.124, 4.950),
                    (10.500, 6.200),
                    (10.500, 7.050),
                    (10.500, 7.900),
                    (10.500, 10.000),
                )
            )
        ],
        # 6x Instanced Insulated Catering Transit Carriers (3 vented crispness + 3 sealed hot-hold)
        # Oriented east (yaw=+HALF_PI, x_m=8.759 -> body x in [8.124, 8.759]) so front-loading doors
        # open cleanly (+X to 9.219 m) into the 1.92 m dock-out aisle clear of speedrack-5..8 (x=10.500).
        *[
            FixturePlacement(
                fixture_id=f"carrier-vented-{idx + 1}",
                archetype_id="NSF-CARRIER-INSULATED",
                x_m=8.759,
                y_m=cy,
                z_m=0.0,
                yaw_rad=HALF_PI,
                heating_source="PassiveInsulated",
                rated_power_w=0.0,
                matdb_cards={"shell": "surfaces/cookware-ss304"},
                si_parameters={"vent_open_fraction": 1.0, "ua_w_per_k": 1.95},
            )
            for idx, cy in enumerate((6.300, 7.050, 7.800))
        ],
        *[
            FixturePlacement(
                fixture_id=f"carrier-sealed-{idx + 1}",
                archetype_id="NSF-CARRIER-INSULATED",
                x_m=8.759,
                y_m=cy,
                z_m=0.0,
                yaw_rad=HALF_PI,
                heating_source="PassiveInsulated",
                rated_power_w=0.0,
                matdb_cards={"shell": "surfaces/cookware-ss304"},
                si_parameters={"vent_open_fraction": 0.0, "ua_w_per_k": 1.15},
            )
            for idx, cy in enumerate((8.550, 9.300, 10.050))
        ],
        # Pack-out staging scale bench + 2x digital staging scales
        FixturePlacement(
            fixture_id="preptable-staging-scale",
            archetype_id="NSF-PREPTABLE-48",
            x_m=8.124,
            y_m=11.400,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="scale-staging-1",
            archetype_id="NSF-PORTION-SCALE-DIGI",
            x_m=8.250,
            y_m=11.580,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=20.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"platter": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="scale-staging-2",
            archetype_id="NSF-PORTION-SCALE-DIGI",
            x_m=8.850,
            y_m=11.580,
            z_m=0.914,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=20.0,
            circuit_id="ckt-prep-120v-1ph-40a",
            matdb_cards={"platter": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="shelving-pack-1",
            archetype_id="NSF-WIRE-SHELVING-48IN",
            x_m=10.200,
            y_m=2.400,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"shelves": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="shelving-pack-2",
            archetype_id="NSF-WIRE-SHELVING-48IN",
            x_m=11.600,
            y_m=2.400,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"shelves": "surfaces/cookware-ss304"},
        ),
        # =====================================================================
        # ZONE 5 — High-Volume Warewashing Dish Pit + Dedicated Handwashing Sinks
        # =====================================================================
        FixturePlacement(
            fixture_id="dish-soiled-table",
            archetype_id="NSF-PREPTABLE-48",
            x_m=9.350,
            y_m=18.745,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="dishwasher-conveyor-1",
            archetype_id="NSF-DISHWASHER-CONVEYOR",
            x_m=10.650,
            y_m=18.720,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=26000.0,
            circuit_id="ckt-conveyor-480v-3ph-50a",
            matdb_cards={"tunnel": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="hood-type2-dish",
            archetype_id="NSF-HOOD-TYPE2-CONDENSATE",
            x_m=10.447,
            y_m=18.440,
            z_m=2.134,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"canopy": "surfaces/cookware-ss304"},
            si_parameters={"exhaust_cfm": 1500.0},
        ),
        FixturePlacement(
            fixture_id="dish-clean-table",
            archetype_id="NSF-PREPTABLE-48",
            x_m=11.850,
            y_m=18.745,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"worktop": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="booster-36kw-comm",
            archetype_id="NSF-BOOSTER-HEATER-36KW",
            x_m=13.300,
            y_m=18.999,
            z_m=0.0,
            yaw_rad=0.0,
            heating_source="ElectricResistance",
            rated_power_w=36000.0,
            circuit_id="ckt-booster-208v-3ph-150a",
            matdb_cards={"tank": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="sink-3comp-comm",
            archetype_id="NSF-SINK-3COMP",
            x_m=14.478,
            y_m=18.500,
            z_m=0.0,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basins": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="handwash-sink-prep",
            archetype_id="NSF-HANDWASH-SINK-WALL-17IN",
            x_m=0.381,
            y_m=11.400,
            z_m=0.700,
            yaw_rad=HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basin": "surfaces/cookware-ss304"},
        ),
        FixturePlacement(
            fixture_id="handwash-sink-dish",
            archetype_id="NSF-HANDWASH-SINK-WALL-17IN",
            x_m=14.859,
            y_m=15.200,
            z_m=0.700,
            yaw_rad=-HALF_PI,
            heating_source="PassiveInsulated",
            rated_power_w=0.0,
            matdb_cards={"basin": "surfaces/cookware-ss304"},
        ),
    ]

    mua_diffusers = [
        {"diffuser_id": "mua-comm-kettle-1", "pos_m": [13.650, 3.650, 3.658], "offset_from_hood_face_m": 0.371, "cfm": 2720.0},
        {"diffuser_id": "mua-comm-hot-1", "pos_m": [13.650, 6.600, 3.658], "offset_from_hood_face_m": 0.371, "cfm": 1445.0},
        {"diffuser_id": "mua-comm-hot-2", "pos_m": [13.650, 8.400, 3.658], "offset_from_hood_face_m": 0.371, "cfm": 1445.0},
        {"diffuser_id": "mua-comm-hot-3", "pos_m": [13.650, 10.200, 3.658], "offset_from_hood_face_m": 0.371, "cfm": 1445.0},
        {"diffuser_id": "mua-comm-hot-4", "pos_m": [13.650, 12.000, 3.658], "offset_from_hood_face_m": 0.371, "cfm": 1445.0},
    ]

    shell_cfg = {
        "stainless_cladding_zones": [
            # Full-height East hot-production stainless wall protection behind 24 ft + 12 ft hoods
            (15.23, 1.80, 0.0, 15.24, 13.50, 3.658),
            # Dish-pit North stainless splash protection
            (9.20, 19.497, 0.0, 15.24, 19.507, 2.60),
        ],
        "equipment_stands": [
            (14.427, 6.421, 0.0, 15.240, 7.640, 0.533),  # Heavy stainless stand under 48 in flat-top griddle
        ],
        "service_counters": [],
        "floor_drains": [
            (5.60, 2.60),
            (5.60, 6.70),
            (5.80, 9.20),
            (3.80, 13.05),
            (3.80, 15.18),
            (13.85, 4.10),
            (13.85, 8.20),
            (13.85, 11.20),
            (11.20, 17.60),
            (13.90, 17.60),
        ],
        "mua_diffusers": mua_diffusers,
        "breaker_panel": {
            "bounds": (15.14, 13.70, 1.00, 15.24, 14.70, 2.40),
            "rating": "600A-480V-208V-3ph-demand-meter",
        },
        "gas_drop": {
            "bounds": (15.16, 5.45, 0.35, 15.24, 5.58, 3.20),
            "size": "2in-NG",
        },
        "openings": [
            # South double insulated receiving/loading dock swing doors (1.830 m clear width!)
            {"id": "receiving_dock_double_doors", "bounds": (6.450, 0.0, 0.0, 8.280, 0.035, 2.286), "glass": False},
            # North dispatch air-curtain roll-out doorway (1.830 m clear width)
            {"id": "north_dispatch_door", "bounds": (6.450, 19.475, 0.0, 8.280, 19.507, 2.286), "glass": False},
        ],
    }

    fsim_cfg = {
        "wall_u_value_w_m2_k": 0.34,
        "slab_temp_k": 291.15,
        "t_amb_k": 295.15,
        "rh_amb": 0.48,
        "hoods": [
            {
                "hood_id": "hood-kettle-12ft",
                "hood_type": "TypeI",
                "x_min_mm": 14021.0,
                "y_min_mm": 1842.0,
                "x_max_mm": 15240.0,
                "y_max_mm": 5500.0,
                "canopy_height_mm": 2134.0,
                "exhaust_cfm": 3200.0,
                "makeup_air_fraction": 0.85,
            },
            {
                "hood_id": "hood-hotline-24ft",
                "hood_type": "TypeI",
                "x_min_mm": 14021.0,
                "y_min_mm": 5685.0,
                "x_max_mm": 15240.0,
                "y_max_mm": 13000.0,
                "canopy_height_mm": 2134.0,
                "exhaust_cfm": 6800.0,
                "makeup_air_fraction": 0.85,
            },
            {
                "hood_id": "hood-type2-dish",
                "hood_type": "TypeII",
                "x_min_mm": 10447.0,
                "y_min_mm": 18440.0,
                "x_max_mm": 11971.0,
                "y_max_mm": 19507.0,
                "canopy_height_mm": 2134.0,
                "exhaust_cfm": 1500.0,
                "makeup_air_fraction": 0.80,
            },
        ],
        "circuits": [
            {"circuit_id": "ckt-combi-1-480v-3ph-60a", "voltage_v": 480.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-combi-2-480v-3ph-60a", "voltage_v": 480.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-combi-3-480v-3ph-60a", "voltage_v": 480.0, "breaker_amps": 60.0, "phases": 3},
            {"circuit_id": "ckt-conveyor-480v-3ph-50a", "voltage_v": 480.0, "breaker_amps": 50.0, "phases": 3},
            {"circuit_id": "ckt-booster-208v-3ph-150a", "voltage_v": 208.0, "breaker_amps": 150.0, "phases": 3},
            {"circuit_id": "ckt-braise-kettle-208v-3ph-150a", "voltage_v": 208.0, "breaker_amps": 150.0, "phases": 3},
            {"circuit_id": "ckt-blast-208v-3ph-30a", "voltage_v": 208.0, "breaker_amps": 30.0, "phases": 3},
            {"circuit_id": "ckt-cold-208v-1ph-60a", "voltage_v": 208.0, "breaker_amps": 60.0, "phases": 1},
            {"circuit_id": "ckt-holding-120v-1ph-30a-1", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
            {"circuit_id": "ckt-holding-120v-1ph-30a-2", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
            {"circuit_id": "ckt-holding-120v-1ph-30a-3", "voltage_v": 120.0, "breaker_amps": 30.0, "phases": 1},
            {"circuit_id": "ckt-prep-120v-1ph-40a", "voltage_v": 120.0, "breaker_amps": 40.0, "phases": 1},
        ],
        "gas_headers": [
            {
                "header_id": "gas-ng-2in-comm",
                "fuel": "NaturalGas",
                "manifold_pressure_pa": 996.35,
                "max_thermal_watts": 250000.0,
            }
        ],
        "walk_ins": [
            {
                "walkin_id": "wi-cooler-comm-14x16",
                "fixture_id": "walkin-cooler-14x16",
                "internal_volume_m3": 46.85,
                "wall_r_value_m2_k_w": 4.93,
                "door_area_m2": 2.22,
                "setpoint_k": 276.15,
                "evaporator_capacity_w": 4200.0,
                "refrigerant_card": "refrigerants/r448a-blend",
            },
            {
                "walkin_id": "wi-freezer-comm-10x14",
                "fixture_id": "walkin-freezer-10x14",
                "internal_volume_m3": 28.40,
                "wall_r_value_m2_k_w": 5.64,
                "door_area_m2": 2.22,
                "setpoint_k": 255.15,
                "evaporator_capacity_w": 3800.0,
                "refrigerant_card": "refrigerants/r448a-blend",
            },
        ],
        "carriers": [
            *[
                {
                    "carrier_id": f"carrier-vented-{idx + 1}",
                    "archetype_id": "ARCH-CARRIER-FRONTLOAD-11IN",
                    "internal_volume_m3": 0.115,
                    "ua_w_per_k": 1.95,
                    "initial_interior_k": 344.15,
                    "transit_duration_s": 2700.0,
                    "prior_door_open_stops": 1,
                    "door_open_duration_s": 25.0,
                }
                for idx in range(3)
            ],
            *[
                {
                    "carrier_id": f"carrier-sealed-{idx + 1}",
                    "archetype_id": "ARCH-CARRIER-FRONTLOAD-11IN",
                    "internal_volume_m3": 0.115,
                    "ua_w_per_k": 1.15,
                    "initial_interior_k": 348.15,
                    "transit_duration_s": 3600.0,
                    "prior_door_open_stops": 2,
                    "door_open_duration_s": 20.0,
                }
                for idx in range(3)
            ],
        ],
        "vessels": [
            {
                "vessel_id": "pan-combi-roast-2in",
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
            {
                "vessel_id": "pan-braise-4in",
                "material": "StainlessCladMagnetic",
                "form": "Full4In",
                "diameter_or_width_mm": 325.0,
                "length_mm": 530.0,
                "height_mm": 100.0,
                "wall_thickness_mm": 0.9,
                "empty_mass_kg": 1.65,
                "lidded": True,
                "matdb_card": "surfaces/cookware-ss304",
            },
        ],
        "batches": [
            {
                "batch_id": "batch-catering-chicken-20pan",
                "food_pack_id": "chicken-thigh-skin-on",
                "matdb_card": "foods/chicken-thigh-skin-on",
                "vessel_id": "pan-combi-roast-2in",
                "mass_kg": 4.2,
                "thickness_mm": 24.0,
                "initial_temp_k": 277.15,
                "initial_aw": 0.99,
            },
            {
                "batch_id": "batch-braised-chuck-bulk",
                "food_pack_id": "beef-ribeye-steak",
                "matdb_card": "foods/beef-ribeye-steak",
                "vessel_id": "pan-braise-4in",
                "mass_kg": 5.5,
                "thickness_mm": 40.0,
                "initial_temp_k": 277.15,
                "initial_aw": 0.99,
            },
        ],
        "gestures": [
            {
                "gesture_id": "g01-load-combi-1",
                "trigger": {"kind": "AtTime", "time_s": 0.0},
                "action": {
                    "op": "LoadVessel",
                    "vessel_id": "pan-combi-roast-2in",
                    "fixture_id": "combi-rollin-1",
                    "batch_id": "batch-catering-chicken-20pan",
                },
            },
            {
                "gesture_id": "g02-roast-combi-1",
                "trigger": {"kind": "AtTime", "time_s": 5.0},
                "action": {
                    "op": "SetCavity",
                    "fixture_id": "combi-rollin-1",
                    "cavity_class": "CombiOven",
                    "setpoint_k": 463.15,
                    "rh_fraction": 0.40,
                    "fan_speed_fraction": 0.85,
                },
            },
            {
                "gesture_id": "g03-open-combi-unload",
                "trigger": {"kind": "AtTime", "time_s": 1200.0},
                "action": {
                    "op": "OpenDoor",
                    "fixture_id": "combi-rollin-1",
                    "open_fraction": 0.95,
                },
            },
            {
                "gesture_id": "g04-roll-to-blast-chiller",
                "trigger": {"kind": "AtTime", "time_s": 1220.0},
                "action": {
                    "op": "TransferStation",
                    "vessel_id": "pan-combi-roast-2in",
                    "from_fixture_id": "combi-rollin-1",
                    "to_fixture_id": "blast-chiller-15pan",
                    "transfer_duration_s": 30.0,
                },
            },
            {
                "gesture_id": "g05-pack-vented-carrier",
                "trigger": {"kind": "AtTime", "time_s": 1260.0},
                "action": {
                    "op": "HoldInCarrier",
                    "vessel_id": "pan-combi-roast-2in",
                    "carrier_id": "carrier-vented-1",
                    "duration_s": 2700.0,
                },
            },
            {
                "gesture_id": "g06-pack-sealed-carrier",
                "trigger": {"kind": "AtTime", "time_s": 1300.0},
                "action": {
                    "op": "HoldInCarrier",
                    "vessel_id": "pan-braise-4in",
                    "carrier_id": "carrier-sealed-1",
                    "duration_s": 3600.0,
                },
            },
        ],
    }

    site_metadata = {
        "thermal_envelope": {
            "exterior_wall_u_w_m2_k": 0.34,
            "walkin_cooler_14x16_r_m2_k_w": 4.93,
            "walkin_freezer_10x14_r_m2_k_w": 5.64,
            "slab_r_value_m2_k_w": 2.11,
            "ceiling_r_value_m2_k_w": 5.28,
        },
        "electrical_service": {
            "main_panel_amps": 600.0,
            "primary_voltage_v": 480.0,
            "subpanel_voltage_v": 208.0,
            "phases": 3,
            "rolling_demand_window_min": 15,
            "connected_load_kw": 233.33,
            "nec_continuous_bus_limit_kw": 399.06,
        },
        "mua_diffusers": mua_diffusers,
        "floor_drains_m": [{"x_m": x, "y_m": y} for x, y in shell_cfg["floor_drains"]],
        "utility_drops": {
            "main_breaker_panel": {"x_m": 15.24, "y_m": 14.20, "z_m": 1.70, "service": "600A-480V-208V-3ph"},
            "gas_manifold": {"x_m": 15.24, "y_m": 5.51, "z_m": 1.75, "pipe_size": "2in-NG", "wc_in": 4.0},
        },
        "speed_rack_corridor_proof": {
            "rack_width_m": 0.521,
            "rack_depth_m": 0.660,
            "rack_turning_diameter_m": 0.841,
            "min_door_margin_per_side_m": 0.050,
            "primary_spine_width_m": 1.524,
            "combi_contention_lane_m": 1.118,
            "prep_row_aisle_m": 1.372,
            "doorways_clear_width_m": {
                "receiving_dock_double_doors": 1.830,
                "walkin_cooler_14x16": 1.067,
                "walkin_freezer_10x14": 1.067,
                "blast_chiller_15pan": 0.660,
                "combi_rollin_1_to_3": 0.689,
            },
            "waypoints_m": [
                {"node": "receiving_dock_entry", "pos_m": [7.362, 0.400, 0.0]},
                {"node": "walkin_cooler_apron", "pos_m": [5.750, 2.633, 0.0]},
                {"node": "walkin_freezer_apron", "pos_m": [5.750, 6.724, 0.0]},
                {"node": "blast_chiller_dock", "pos_m": [6.100, 9.020, 0.0]},
                {"node": "spine_mid_junction", "pos_m": [7.362, 10.600, 0.0]},
                {"node": "combi_staging_north_entry", "pos_m": [13.839, 13.500, 0.0]},
                {"node": "combi_rollin_1_dock", "pos_m": [13.839, 10.240, 0.0]},
                {"node": "combi_staging_south_exit", "pos_m": [13.839, 9.100, 0.0]},
                {"node": "carrier_packout_apron", "pos_m": [9.550, 8.200, 0.0]},
                {"node": "dish_pit_return", "pos_m": [10.000, 17.400, 0.0]},
            ],
        },
        "walk_mesh_corridors": [
            {"corridor_id": "primary_speedrack_spine", "min_m": [6.600, 0.0, 0.0], "max_m": [8.124, 19.507, 2.40]},
            {"corridor_id": "combi_contention_lane", "min_m": [13.280, 9.800, 0.0], "max_m": [14.398, 13.400, 2.40]},
            {"corridor_id": "prep_aisle_south", "min_m": [0.800, 12.362, 0.0], "max_m": [6.600, 13.734, 2.40]},
            {"corridor_id": "prep_aisle_north", "min_m": [0.800, 14.496, 0.0], "max_m": [6.600, 15.868, 2.40]},
            {"corridor_id": "staging_packout_hall", "min_m": [8.645, 5.800, 0.0], "max_m": [10.500, 11.300, 2.40]},
            {"corridor_id": "dish_pit_lane", "min_m": [8.200, 15.800, 0.0], "max_m": [14.400, 18.700, 2.40]},
        ],
    }

    # 6-angle inspection views: View 1 Ortho Floorplan + 5 Zone Perspectives!
    interior_views = [
        ("view2_zone1_cold_chain_and_spine", (7.40, 0.80, 2.45), (3.80, 6.20, 1.25)),
        ("view3_zone2_mechanical_prep_room", (7.30, 17.80, 2.55), (3.20, 13.20, 1.05)),
        ("view4_zone3_hot_production_bank", (11.60, 14.20, 2.40), (14.40, 8.20, 1.25)),
        ("view5_zone4_speedrack_staging_corridor", (9.55, 1.40, 2.35), (10.20, 9.60, 1.15)),
        ("view6_zone5_warewash_dish_pit", (8.20, 14.80, 2.35), (12.20, 18.60, 1.15)),
    ]

    return build_and_export_exemplar(
        scene_id="commissary_catering_3200",
        archetype_id="ARCH-KITCHEN-COMMISSARY-3200",
        placements=placements,
        shell_cfg=shell_cfg,
        fsim_cfg=fsim_cfg,
        site_metadata=site_metadata,
        interior_views=interior_views,
        out_dir=dest,
        blend_dir=blend_dir,
        render_views=render_views,
        canonicalize_caps=True,
        enable_instancing=True,
    )
