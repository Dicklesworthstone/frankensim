// 9 Guided Physics Experiments for the Steam Turbine Simulation.
// Every preset injects genuine boundary conditions or physical faults into the
// 12-component fs-system convergence graph; all responses are emergent.

import type { SteamTurbineSim } from "./wasm-pkg/fs_steam_turbine";

export type CutawayMode = "half" | "open" | "closed";
export type ShaderMode = "pbr" | "temp" | "stress" | "pressure" | "mach" | "wetcreep";
export type CameraPreset = "overview" | "lp_stage" | "hp_valves" | "seals" | "exhaust" | "top_open";

export interface ExperimentSpec {
  id: string;
  title: string;
  tag: string;
  summary: string;
  whatToWatch: string;
  camera: CameraPreset;
  cutaway: CutawayMode;
  shader: ShaderMode;
  rightTab: "thermo" | "rotor" | "audio" | "ledger";
  apply: (sim: SteamTurbineSim) => void;
}

/** Live steam for a cold start. On rated steam (110 bar, 525 °C) the governor holds the run-up,
 * because the cold rotor's surface would be overstressed; cooler steam lets it through. */
export const COLD_START_STEAM = { bar: 40, celsius: 340 };

export const EXPERIMENTS: ExperimentSpec[] = [
  {
    id: "nominal",
    title: "Nominal 50 MW CHP Design Point",
    tag: "DESIGN",
    summary:
      "110 bar / 525 °C live steam synchronized at 3,000 rpm with 12-bar CHP process extraction, condensing at about 8.6 kPa.",
    whatToWatch:
      "The engine settles at about 51 MW output, 42% CHP utilization (53% in CHP Swing) against 29.5% electric efficiency, and 91% dryness at the LP exhaust, with the energy ledger closed at every step.",
    camera: "overview",
    cutaway: "half",
    shader: "pbr",
    rightTab: "thermo",
    apply: (sim) => {
      sim.reset(false);
    },
  },
  {
    id: "load_rejection",
    title: "Full Load Rejection (11 kV Breaker Trip)",
    tag: "TRANSIENT",
    summary:
      "Opens the 11 kV synchronous generator tie breaker at full 50 MW load, unloading 160 kN·m of electromagnetic braking torque instantaneously.",
    whatToWatch:
      "Watch shaft speed surge to about 3,140 rpm, below the 3,300 rpm overspeed trip, while the 4% droop + fs-control SpeedController slams the HP control valve shut. Friction and windage then bring it slowly back.",
    camera: "hp_valves",
    cutaway: "half",
    shader: "pbr",
    rightTab: "thermo",
    apply: (sim) => {
      sim.reset(false);
      sim.set_grid_breaker(false);
    },
  },
  {
    id: "air_ingress",
    title: "Condenser Air In-Leakage (Colburn-Hougen)",
    tag: "MULTIPHASE",
    summary:
      "Injects 18% non-condensable air into the vacuum condenser shell, blanketing the 3,600 tube bundle via fs-multiphase CondensationModelV1.",
    whatToWatch:
      "The shell-side condensation HTC falls by half, condenser pressure climbs from about 8.6 to 13 kPa, the Mollier end-point lifts, and output falls by about 1 MW.",
    camera: "exhaust",
    cutaway: "half",
    shader: "pbr",
    rightTab: "thermo",
    apply: (sim) => {
      sim.reset(false);
      sim.set_condenser_air_fraction(0.18);
    },
  },
  {
    id: "oil_whip",
    title: "Sub-Synchronous Oil Whip & Unbalance",
    tag: "ROTORDYNAMICS",
    summary:
      "Degrades tilting-pad bearing preload & oil supply pressure while adding 75,000 g·mm blade fouling unbalance on the 8-DOF gyroscopic rotor.",
    whatToWatch:
      "The 8-DOF fs-mbd spectral abscissa max Re(λ) jumps past zero and the vibration trip fires within a second. The breaker stays closed, so the grid holds the shaft at 3,000 rpm: over the next ten seconds the whirl settles at about half running speed, and the audio growls at about 25 Hz.",
    camera: "seals",
    cutaway: "half",
    shader: "pbr",
    rightTab: "rotor",
    apply: (sim) => {
      sim.reset(false);
      sim.set_oil_whip_destabilize(1.95);
      sim.set_lube_oil_pressure_frac(0.42);
      sim.set_rotor_unbalance_g_mm(75_000);
      sim.refresh_campbell();
    },
  },
  {
    id: "cold_start",
    title: "Cold Start Roll-Up on Cooler Steam",
    tag: "THERMOMECH",
    summary:
      "Starts from the turning gear with the breaker open and about 40 °C metal, on 40 bar / 340 °C steam: rated steam would overstress the cold rotor.",
    whatToWatch:
      "The governor slows the run-up as the rotor's thermal stress grows: a few hundred rpm per minute, so 3,000 rpm takes more than ten minutes (the fast-forward buttons help). The Campbell tab puts the first critical speed at about 3,200 rpm, above running speed, and the rotor warms and expands ahead of the thick cast HP casing.",
    camera: "overview",
    cutaway: "half",
    shader: "temp",
    rightTab: "rotor",
    apply: (sim) => {
      sim.reset(true);
      sim.set_live_steam_bar(COLD_START_STEAM.bar);
      sim.set_live_steam_temp_c(COLD_START_STEAM.celsius);
      sim.set_load_setpoint(0.28);
      sim.set_rotor_unbalance_g_mm(18_000);
      sim.refresh_campbell();
    },
  },
  {
    id: "wet_steam",
    title: "Wet Steam & Baumann LP Erosion Regime",
    tag: "IF97 WET",
    summary:
      "Drops boiler superheat temperature from 525 °C down to 365 °C at 125 bar so expansion dives deep into the IAPWS-IF97 Region 4 wet dome.",
    whatToWatch:
      "LP last-stage dryness falls from 91% to about 81.5%, the Baumann moisture penalty cuts IP/LP efficiency from 79% to 73%, dense wet-mist particles fill the blue exhaust diffuser, and crackle hiss rises.",
    camera: "lp_stage",
    cutaway: "half",
    shader: "wetcreep",
    rightTab: "thermo",
    apply: (sim) => {
      sim.reset(false);
      sim.set_live_steam_bar(125);
      sim.set_live_steam_temp_c(365);
      sim.set_extraction_demand(0.05);
    },
  },
  {
    id: "labyrinth_rub",
    title: "Severe Blade-Loss Unbalance & Labyrinth Rub",
    tag: "FAULT",
    summary:
      "Injects 280,000 g·mm single-blade-loss unbalance + bearing degradation so shaft excursion strikes the 175 µm Inconel balance-piston labyrinth teeth.",
    whatToWatch:
      "Watch rub sparks at the balance piston, Stribeck rub normal force & braking torque spike, fs-eproc ISO 7919 e-value surges, and vibration trip latches the ESV.",
    camera: "seals",
    cutaway: "open",
    shader: "pbr",
    rightTab: "rotor",
    apply: (sim) => {
      sim.reset(false);
      sim.set_rotor_unbalance_g_mm(280_000);
      sim.set_oil_whip_destabilize(1.8);
      sim.set_lube_oil_pressure_frac(0.50);
      sim.refresh_campbell();
    },
  },
  {
    id: "chp_swing",
    title: "High-Extraction Industrial CHP Swing",
    tag: "CHP",
    summary:
      "Opens the 12-bar controlled extraction valve to 90% at 102% admission to supply maximum district/process steam while maintaining 50 Hz sync.",
    whatToWatch:
      "Extraction flow rises from 7.6 to 17.5 kg/s, condensing duty drops from 100 to 91 MW, and combined heat and power utilization climbs from 42% to 53%.",
    camera: "overview",
    cutaway: "half",
    shader: "pbr",
    rightTab: "thermo",
    apply: (sim) => {
      sim.reset(false);
      sim.set_load_setpoint(1.02);
      sim.set_extraction_demand(0.90);
    },
  },
  {
    id: "lube_failure",
    title: "Lube Oil Cooler Loss & Thermal Derating",
    tag: "THERMAL",
    summary:
      "Starves lube oil pressure/cooler flow to 24% with warm cooling water so thin-film viscous shear heats the Babbitt journal bearings past 110 °C.",
    whatToWatch:
      "Watch the oil film thin from 145 to about 30 µm and the Babbitt temperature climb past the 110 °C alarm after about 20 s. fs-control::ThermalDeratingPolicy cuts the output to about half within 40 s and to nothing within about seven minutes, yet the bearing still creeps up to its 120 °C trip.",
    camera: "exhaust",
    cutaway: "half",
    shader: "temp",
    rightTab: "ledger",
    apply: (sim) => {
      sim.reset(false);
      sim.set_lube_oil_pressure_frac(0.24);
      sim.set_cw_inlet_temp_c(35.0);
      sim.refresh_campbell();
    },
  },
];
