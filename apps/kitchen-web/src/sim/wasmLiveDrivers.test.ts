import { describe, expect, test } from "bun:test";
import { EXEMPLARS } from "./exemplars";
import {
  FAT_PROPS,
  createInitialCarrierState,
  createInitialOvenState,
  createInitialStoveState,
  createInitialWalkinState,
  fatFire,
  type CarrierConfig,
  type OvenConfig,
  type StoveConfig,
  type WalkinConfig,
} from "./physicsKernels";
import { loadKitchenWasmRuntime } from "./wasmBridge";
import {
  WasmColdChainDriver,
  WasmOvenDriver,
  WasmStoveDriver,
  evaluateFleetRowWithWasm,
} from "./wasmLiveDrivers";

describe("apps/kitchen-web live compiled Rust/WASM chapter & fleet drivers", () => {
  test("a cast-iron pan left on the page's own setting passes the oil's flash point, then self-ignition", async () => {
    const rt = await loadKitchenWasmRuntime();
    const cfg: StoveConfig = { source: "induction", pan: "cast_iron", fat: "canola", powerFrac: 0.72, steakMassG: 340, ambientC: 23 };
    const driver = new WasmStoveDriver(rt, cfg);
    const state = createInitialStoveState(cfg);
    const seen: (string | null)[] = [];
    try {
      for (let t = 0; t < 600; t += 10) {
        driver.step(10, cfg, state);
        const now = fatFire(FAT_PROPS.canola, state.pan_surface_c);
        if (now !== seen.at(-1)) seen.push(now);
      }
    } finally {
      driver.dispose();
    }
    expect(seen).toEqual([null, "flash", "ignites"]);
  }, 30_000);

  test(
    "WasmStoveDriver runs compiled 21-crate stove physics, genuine aluminum induction cutout, wine NRTL quench, and deterministic digests",
    async () => {
      const rt = await loadKitchenWasmRuntime();
      const cfg: StoveConfig = {
        source: "induction",
        pan: "cast_iron",
        fat: "canola",
        powerFrac: 0.72,
        steakMassG: 340,
        ambientC: 23,
      };
      const driverA = new WasmStoveDriver(rt, cfg);
      const driverB = new WasmStoveDriver(rt, cfg);
      const stateA = createInitialStoveState(cfg);
      const stateB = createInitialStoveState(cfg);
      try {
        // Sear for 120 s so the 2.25 kW induction burner recovers pan temperature after the cold 340 g steak lands.
        let metaA = driverA.step(120, cfg, stateA);
        const metaB = driverB.step(120, cfg, stateB);

        expect(metaA.engine).toBe("rust-wasm");
        expect(metaA.stateDigestHex).toBe(metaB.stateDigestHex);
        expect(stateA.net_power_in_w).toBeGreaterThan(1500);
        expect(stateA.pan_surface_c).toBeGreaterThan(110.0);
        expect(stateA.core_temp_c).toBeGreaterThan(18.0);
        expect(Math.abs(metaA.ledgerEnergyResidualJ)).toBeLessThan(1e-5);
        expect(metaA.ledgerEntropyGenJK).toBeGreaterThan(0);
        expect(metaA.porousMassDefect).toBeLessThan(1e-10);

        // Ballistic wine pour onto the hot skillet drives real 13% ABV NRTL deglaze quench & vapor flash:
        // initial net temperature drop at +1 s even under 2.27 kW induction, and sustained > 5 g flash +
        // > 5 C cooling relative to the identical dry control (driverB) by +6 s.
        const panBefore = stateA.pan_surface_c;
        driverA.addDeglazeGrams(120);
        metaA = driverA.step(1, cfg, stateA);
        driverB.step(1, cfg, stateB);
        expect(stateA.pan_surface_c).toBeLessThan(panBefore);
        metaA = driverA.step(5, cfg, stateA);
        driverB.step(5, cfg, stateB);
        expect(stateA.vapor_released_g).toBeGreaterThan(5.0);
        expect(stateA.pan_surface_c).toBeLessThan(stateB.pan_surface_c - 5.0);
        expect(metaA.wineSuppressionFactor).toBeLessThan(0.92);

        // Pure aluminum on induction triggers genuine Rust CutoutLowImpedance (code 3, 0 W).
        const alCfg: StoveConfig = { ...cfg, pan: "aluminum" };
        driverA.syncConfig(alCfg, true);
        const alMeta = driverA.step(2, alCfg, stateA);
        expect(alMeta.inductionStatusCode).toBe(3);
        expect(stateA.net_power_in_w).toBe(0);
      } finally {
        driverA.dispose();
        driverB.dispose();
      }
    },
    30_000,
  );

  test(
    "WasmOvenDriver advances physical bake time accurately, produces emergent oven spring, and conserves porous mass/enthalpy",
    async () => {
      const rt = await loadKitchenWasmRuntime();
      const cfg: OvenConfig = {
        cavityTempC: 235,
        steamRh: 0.65,
        fanSpeed: 0.55,
        hydration: 0.76,
        initialMassG: 850,
      };
      const driver = new WasmOvenDriver(rt, cfg);
      const state = createInitialOvenState(cfg);
      try {
        const meta = driver.step(120, cfg, state);
        expect(meta.engine).toBe("rust-wasm");
        expect(state.time_s).toBeCloseTo(120, 1);
        expect(state.oven_spring_ratio).toBeGreaterThan(1.01);
        expect(state.crust_temp_c).toBeGreaterThan(state.core_temp_c);
        expect(state.effective_h_w_m2_k).toBeGreaterThan(15);
        expect(meta.porousMassDefect).toBeLessThan(1e-9);
        expect(meta.porousEnthalpyDefect).toBeLessThan(1e-9);
      } finally {
        driver.dispose();
      }
    },
    30_000,
  );

  test(
    "WasmColdChainDriver runs Peng-Robinson walk-in cooling, Gosney-Olama infiltration, Gordon-Taylor carrier crispness, and exact time scaling",
    async () => {
      const rt = await loadKitchenWasmRuntime();
      const wiCfg: WalkinConfig = {
        panCount: 25,
        panDepthIn: 4,
        doorOpenFrac: 0.30,
        kitchenAmbientC: 32,
        ratedEvapW: 3800,
      };
      const carCfg: CarrierConfig = {
        ventFraction: 0.0,
        foodMassKg: 4.5,
        ambientC: 22,
        initialFoodC: 84,
      };
      const driverA = new WasmColdChainDriver(rt, wiCfg, carCfg);
      const driverB = new WasmColdChainDriver(rt, wiCfg, carCfg);
      const wiA = createInitialWalkinState();
      const wiB = createInitialWalkinState();
      const carSealed = createInitialCarrierState(carCfg);
      const carVented = createInitialCarrierState({ ...carCfg, ventFraction: 0.6 });
      try {
        const packed = driverA.readCarrierInto(carSealed);
        expect(packed.cycleAvailable).toBe(false);
        expect(carSealed.minutes_until_soggy).toBeNull();
        expect(carSealed.minutes_until_below_135f).toBeNull();
        expect(packed.remainingMinutesUntilSoggy).toBeNull();
        expect(packed.remainingMinutesUntil135f).toBeNull();
        for (const doorOpenFrac of [-0.01, 0.56, 1, NaN]) {
          expect(() => driverA.syncConfig({ ...wiCfg, doorOpenFrac }, carCfg, false)).toThrow(RangeError);
        }
        // Step physical walk-in time in increments and verify active loads at t = 30 s
        // (before the 25 hot pans saturate the 145 kJ/K box air to 32 C ambient),
        // then continue to t = 180 s against a single coarse call on driverB.
        let metaA = driverA.readWalkinInto(wiA);
        for (let i = 0; i < 2; i += 1) {
          metaA = driverA.stepWalkin(15.0, wiCfg, carCfg, wiA);
        }
        expect(metaA.engine).toBe("rust-wasm");
        expect(wiA.time_s).toBeCloseTo(30.0, 1);
        expect(metaA.cycleAvailable).toBe(true);
        expect(wiA.infiltration_w).toBeGreaterThan(500.0);
        expect(wiA.pan_load_w).toBeGreaterThan(10_000.0);
        expect(wiA.evap_cooling_w).toBeGreaterThan(1000.0);
        expect(wiA.box_excursion_41f).toBe(true);
        expect(metaA.copCooling).toBeGreaterThan(1.5);
        expect(metaA.copCooling).toBeLessThan(metaA.copCarnot);
        expect(metaA.evapGlideK).toBeGreaterThan(4.0);

        for (let i = 0; i < 10; i += 1) {
          metaA = driverA.stepWalkin(15.0, wiCfg, carCfg, wiA);
        }
        driverB.stepWalkin(180.0, wiCfg, carCfg, wiB);
        expect(wiA.time_s).toBeCloseTo(180.0, 1);
        expect(wiB.time_s).toBeCloseTo(180.0, 1);

        // Change one input at a time at the same elapsed time, then try CO2 at 38 C.
        driverA.syncConfig(wiCfg, carCfg, true);
        driverA.stepWalkin(6.0, wiCfg, carCfg, wiA);
        const baseInfil = wiA.infiltration_w;
        expect(baseInfil).toBeGreaterThan(500.0);
        const unshielded = wiA.box_air_c;
        const curtain = { stripCurtain: true };
        driverA.syncConfig(wiCfg, carCfg, true, curtain);
        driverA.stepWalkin(6.0, wiCfg, carCfg, wiA, curtain);
        expect(wiA.infiltration_w).toBeLessThan(baseInfil * 0.5);
        expect(wiA.box_air_c).toBeLessThan(unshielded);
        const propane = { refrigerantCode: 1 };
        driverA.syncConfig(wiCfg, carCfg, true, propane);
        const r290 = driverA.stepWalkin(6.0, wiCfg, carCfg, wiA, propane);
        expect(r290.cycleAvailable).toBe(true);
        expect(r290.evapGlideK).toBeCloseTo(0, 3);
        expect(wiA.infiltration_w).toBe(baseInfil);
        const maxDoor = { ...wiCfg, doorOpenFrac: 0.55 };
        driverA.syncConfig(maxDoor, carCfg, true);
        driverA.stepWalkin(6.0, maxDoor, carCfg, wiA);
        expect(wiA.infiltration_w).toBeGreaterThan(baseInfil);

        const hotWiCfg: WalkinConfig = { ...wiCfg, kitchenAmbientC: 38 };
        driverA.syncConfig(hotWiCfg, carCfg, true, {
          refrigerantCode: 2,
          stripCurtain: true,
        });
        const co2Meta = driverA.stepWalkin(6.0, hotWiCfg, carCfg, wiA, {
          refrigerantCode: 2,
          stripCurtain: true,
        });
        expect(co2Meta.isSupercriticalCo2).toBe(true);
        expect(co2Meta.cycleAvailable).toBe(true);
        expect(wiA.infiltration_w).toBeGreaterThan(0.0);
        // Delivery carrier: sealed (vent=0) builds higher RH and lower Tg/crispness than vented (vent=0.6).
        const ventedCfg: CarrierConfig = { ...carCfg, ventFraction: 0.6 };
        driverA.syncConfig(wiCfg, carCfg, true);
        driverB.syncConfig(wiCfg, ventedCfg, true);
        driverA.stepCarrier(300.0, wiCfg, carCfg, carSealed);
        const firstSoft = carSealed.minutes_until_soggy;
        expect(firstSoft).toBeGreaterThan(0);
        expect(firstSoft).toBeLessThanOrEqual(5);
        driverA.stepCarrier(300.0, wiCfg, carCfg, carSealed);
        expect(carSealed.minutes_until_soggy).toBe(firstSoft);
        expect(carSealed.minutes_until_below_135f).toBeNull();
        driverB.stepCarrier(600.0, wiCfg, ventedCfg, carVented);
        expect(carSealed.headspace_rh).toBeGreaterThan(carVented.headspace_rh + 0.15);
        expect(carSealed.crust_tg_c).toBeLessThan(carVented.crust_tg_c);
        expect(carVented.crispness_index).toBeGreaterThan(carSealed.crispness_index);
        expect(carVented.food_temp_c).toBeLessThan(carSealed.food_temp_c);
        driverA.syncConfig(wiCfg, carCfg, true);
        driverA.readCarrierInto(carSealed);
        expect(carSealed.time_s).toBe(0);
        expect(carSealed.minutes_until_soggy).toBeNull();
      } finally {
        driverA.dispose();
        driverB.dispose();
      }
    },
    30_000,
  );

  test(
    "evaluateFleetRowWithWasm runs StudioKitchenKernel across all 5 canonical kitchens with zero fallback and physical induction cooling gain",
    async () => {
      const rt = await loadKitchenWasmRuntime();
      const kernel = rt.createStudioKernel();
      try {
        for (const spec of EXEMPLARS) {
          const gas = evaluateFleetRowWithWasm(kernel, spec, 1.0, 15, 26);
          const elec = evaluateFleetRowWithWasm(kernel, spec, 1.0, 100, 26);
          expect(gas.fallbackMask).toBe(0);
          expect(elec.fallbackMask).toBe(0);
          expect(gas.thermalKw).toBeGreaterThan(0);
          expect(elec.thermalKw).toBeLessThan(gas.thermalKw);
          expect(elec.hvacCoolingKw).toBeLessThan(gas.hvacCoolingKw);
          expect(elec.thermalComfortC).toBeLessThan(gas.thermalComfortC);
          expect(gas.hoodCaptureEff).toBeGreaterThan(0.15);
          expect(gas.r448aCop).toBeGreaterThan(1.0);
        }
      } finally {
        kernel.free();
      }
    },
    30_000,
  );
});
