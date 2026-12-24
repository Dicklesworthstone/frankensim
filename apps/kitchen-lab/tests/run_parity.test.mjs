/**
 * WASM side of the browser build's parity (bead frankensim-hzfis.17).
 *
 * Loads the preview server's kitchen-run package (fs-cli's kitchen modules,
 * compiled unchanged for wasm32) in Node, runs kitchen-run and kitchen-whatif on the exemplar
 * fixtures in crates/fs-cli/tests/kitchen_wasm_parity/, and checks every output's SHA-256 against
 * parity.json, the digests crates/fs-cli/tests/kitchen_wasm_parity.rs checks the native binary's
 * files against. Equal digests mean byte-identical reports. Also checks the module's size against
 * the kitchen twin module the lab page already loads.
 *
 * One log line per exemplar: native digest, WASM digest, bytes, ms, and what each appliance
 * model ran. Equal digests alone could certify the same fallback on both sides
 * (frankensim-jm0o9.2.1), so `commissary_models_3200` (the commissary with its twin fryer made
 * electric and an appliance-day model for it and for a six-burner range) must show both models
 * running in the WASM build's own report, by the rule kitchen_wasm_parity.rs applies natively: on
 * every day type a row with the model's step count (the whole day on the schedule's grid) and its
 * energy books (preheat, idle, cooking and standby kWh) closing on the metered electricity and gas,
 * and on some day a preheat and a thermostat or burner cycle. A model declared but never switched
 * on fails that rule, and more oil in the fryer moves the digest and its preheat.
 * `commissary_fried_3200` adds baskets of frozen fries to that fryer, run from the food cards
 * compiled into the module (frankensim-jm0o9.2.2); a model with loads on a day type must show
 * cooking energy that day. `commissary_lpg_3200` puts the range on infrared heads burning propane
 * (frankensim-jm0o9.2.11): a gas hob's row must carry its burner's exhaust, ungraded, with carbon
 * dioxide on any day it fired, and a burner or fuel no reference measured must not carry its
 * family's grade. `commissary_induction_3200` replaces that range with a six-zone induction range
 * under cast-iron pans (frankensim-jm0o9.2.10): the induction family's own fixture, and a pan no
 * reference measured is ungraded too. `commissary_oven_3200` runs one of the commissary's roll-in
 * combination ovens on the convection oven's appliance-day model (frankensim-hzfis.4.5), with a
 * load of whole russets on its racks: the oven family's own fixture. `commissary_griddle_3200`
 * makes the commissary's 48 in gas griddle electric and runs it on the electric griddle's
 * appliance-day model (frankensim-hzfis.4.6) with six lunch loads of frozen patties: the griddle
 * family's own fixture. `commissary_cabinet_3200` runs the commissary's three holding cabinets on
 * the holding cabinet's appliance-day model (frankensim-hzfis.4.7) as the F2140 calibration
 * cabinet, with door openings through the busy periods: the cabinet family's own fixtures.
 * `commissary_combi_3200` gives the oven exemplar's roll-in its steam generator and runs it on
 * steam for its first two hours (frankensim-hzfis.4.8): a combination oven's steam mode.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { kitchenRunPackage } from "../tools/serve-native-kitchen.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const LIVE = path.resolve(HERE, "../public/live");
const LIVE_PKG = path.join(LIVE, "wasm-pkg-run");
const PKG = kitchenRunPackage(LIVE);
const FIXTURES = path.resolve(HERE, "../../../crates/fs-cli/tests/kitchen_wasm_parity");
const MANIFEST = path.join(LIVE, "wasm-manifest.json");
const EXEMPLARS = [
  "mall_qsr_400",
  "mall_fan_400",
  "freestanding_qsr_1450",
  "fast_casual_1100",
  "fine_dining_950",
  "commissary_catering_3200",
  "commissary_models_3200",
  "commissary_fried_3200",
  "commissary_lpg_3200",
  "commissary_induction_3200",
  "commissary_oven_3200",
  "commissary_griddle_3200",
  "commissary_cabinet_3200",
  "commissary_combi_3200",
  "commissary_frost_3200",
];
const PHYSICS_EXEMPLAR = "commissary_models_3200";
const LPG_EXEMPLAR = "commissary_lpg_3200";
const INDUCTION_EXEMPLAR = "commissary_induction_3200";
const OVEN_EXEMPLAR = "commissary_oven_3200";
const GRIDDLE_EXEMPLAR = "commissary_griddle_3200";
const CABINET_EXEMPLAR = "commissary_cabinet_3200";
const COMBI_EXEMPLAR = "commissary_combi_3200";
const FROST_EXEMPLAR = "commissary_frost_3200";
const PHYSICS_EXEMPLARS = [
  PHYSICS_EXEMPLAR,
  "commissary_fried_3200",
  LPG_EXEMPLAR,
  INDUCTION_EXEMPLAR,
  OVEN_EXEMPLAR,
  GRIDDLE_EXEMPLAR,
  CABINET_EXEMPLAR,
  COMBI_EXEMPLAR,
  FROST_EXEMPLAR,
];
// One therm [kWh], and the report's three-decimal rounding over a book of four phases and the
// electric meter (half a Wh each) and the gas meter (half a millitherm), as natively.
const THERM_KWH = 105_505_585.2576 / 3.6e6;
const BOOK_SLACK_KWH = 5 * 0.0005 + 0.0005 * THERM_KWH;
const DAY_S = 86_400;

/** What each appliance model the request schedules did, or throws why one did not run. */
function physicsCoverage(request, report) {
  const schedule = request?.operation?.schedule;
  const models = schedule?.models;
  if (!models) return [];
  if (typeof schedule.step_s !== "number") throw new Error("the request's schedule has no step_s");
  const daySteps = Math.ceil(DAY_S / schedule.step_s);
  const days = report?.bill?.day_types;
  if (!Array.isArray(days)) throw new Error("the report has no bill.day_types");
  const ran = [];
  for (const id of Object.keys(models).sort()) {
    const model = models[id];
    const gasHob = model.kind === "gas_hob";
    const fryer = model.kind === "fryer";
    const unmeasured =
      ![undefined, "open_top"].includes(model.burner) ||
      ![undefined, "natural_gas"].includes(model.fuel) ||
      ![undefined, "tri_ply_stainless"].includes(model.pan) ||
      model.pan_base_diameter_m !== undefined;
    let [operated, steps, cycles, preheatKwh, meteredKwh] = [false, 0, 0, 0, 0];
    let [loads, cookingKwh, co2Kg, steamKg, oilTakenKg] = [0, 0, 0, 0, 0];
    for (const day of days) {
      if (typeof day.day_type !== "string") throw new Error("a bill day type has no name");
      if (!Array.isArray(day.appliances)) throw new Error("a bill day type has no appliances");
      const row = day.appliances.find((r) => r.fixture_id === id);
      if (!row) throw new Error(`${id}: no appliance row on a day type`);
      const book = (k) => {
        if (typeof row[k] !== "number") throw new Error(`${id}: its row has no ${k}, so no model ran it`);
        return row[k];
      };
      const dayTypeSteps = book("steps");
      if (Math.abs(dayTypeSteps - daySteps) > 0.5) {
        throw new Error(`${id}: its model ran ${dayTypeSteps} steps of a ${daySteps}-step day`);
      }
      const [p, i, c, s, n] = ["preheat_kwh", "idle_kwh", "cooking_kwh", "standby_kwh", "cycles"].map(book);
      const metered = book("electric_kwh") + book("gas_therm") * THERM_KWH;
      const phases = p + i + c + s;
      if (Math.abs(phases - metered) > BOOK_SLACK_KWH) {
        throw new Error(`${id}: its phases add to ${phases.toFixed(3)} kWh against ${metered.toFixed(3)} kWh metered`);
      }
      const dayLoads = schedule.day_types?.[day.day_type]?.appliances?.[id]?.loads?.length ?? 0;
      if (dayLoads > 0 && c <= 0) {
        throw new Error(`${id}: ${dayLoads} loads on ${day.day_type} but no cooking energy, so no food ran`);
      }
      if (unmeasured && row.basis !== "ungraded") {
        throw new Error(
          `${id}: no reference measured its burner or pan, but its row is labelled ${JSON.stringify(row.basis)}`,
        );
      }
      if (gasHob) {
        const x = row.burner_exhaust;
        if (!x) throw new Error(`${id}: a gas hob's row has no burner_exhaust`);
        if (x.basis !== "ungraded") {
          throw new Error(`${id}: its burner exhaust is labelled ${JSON.stringify(x.basis)}, not ungraded`);
        }
        if (typeof x.co2_kg !== "number") throw new Error(`${id}: its burner exhaust has no co2_kg`);
        if (p > 0 && x.co2_kg <= 0) {
          throw new Error(`${id}: its burner fired on ${day.day_type} but its exhaust carries no CO2`);
        }
        co2Kg += x.co2_kg;
      }
      // frankensim-jm0o9.2.8: a fried load's steam goes into the vat's oil and the oil it takes
      // comes out, so a day with loads shows both, and a day without shows neither.
      if (fryer) {
        const x = row.fry_streams;
        if (!x) throw new Error(`${id}: a fryer's row has no fry_streams`);
        if (x.basis !== "ungraded") {
          throw new Error(`${id}: its food streams are labelled ${JSON.stringify(x.basis)}, not ungraded`);
        }
        if (typeof x.steam_kg !== "number" || typeof x.oil_taken_kg !== "number") {
          throw new Error(`${id}: its food streams have no steam_kg or oil_taken_kg`);
        }
        // Each stream on its own: steam with no food, or oil taken with no food, is as wrong as
        // food with neither.
        if (dayLoads > 0 !== x.steam_kg > 0 || dayLoads > 0 !== x.oil_taken_kg > 0) {
          throw new Error(
            `${id}: ${dayLoads} loads on ${day.day_type}, but ${x.steam_kg} kg of steam into its oil ` +
              `and ${x.oil_taken_kg} kg of oil taken out`,
          );
        }
        steamKg += x.steam_kg;
        oilTakenKg += x.oil_taken_kg;
      }
      operated ||= p > 0 && n > 0;
      steps += dayTypeSteps;
      loads += dayLoads;
      cycles += n;
      preheatKwh += p;
      cookingKwh += c;
      meteredKwh += metered;
    }
    if (!operated) {
      throw new Error(`${id}: its model is declared but never ran (no preheat and no cycle on any day type)`);
    }
    ran.push(
      `${id}:steps=${steps}:cycles=${cycles}:loads=${loads}:preheat_kwh=${preheatKwh.toFixed(3)}` +
        `:cooking_kwh=${cookingKwh.toFixed(3)}:metered_kwh=${meteredKwh.toFixed(3)}` +
        (gasHob ? `:co2_kg=${co2Kg.toFixed(3)}` : "") +
        (fryer ? `:steam_kg=${steamKg.toFixed(3)}:oil_taken_kg=${oilTakenKg.toFixed(3)}` : ""),
    );
  }
  return ran;
}

const fixtureRequest = (name) => JSON.parse(readFileSync(path.join(FIXTURES, `${name}.request.json`), "utf8"));

const sha256 = (text) => createHash("sha256").update(text).digest("hex");
const bytes = (text) => Buffer.byteLength(text, "utf8");

let modPromise = null;
function load() {
  if (!modPromise) {
    modPromise = (async () => {
      const mod = await import(pathToFileURL(path.join(PKG, "fs_kitchen_run.js")));
      await mod.default({ module_or_path: readFileSync(path.join(PKG, "fs_kitchen_run_bg.wasm")) });
      return mod;
    })();
  }
  return modPromise;
}

function publishedSize(entry, file) {
  assert.equal(entry?.wasm, file, `${file} manifest path`);
  const binding = file.replace(/_bg\.wasm$/, ".js");
  assert.equal(entry.js, binding, `${file} binding path`);
  assert.ok(statSync(path.resolve(LIVE, binding)).isFile(), `${binding} must be a file`);
  const binary = readFileSync(path.resolve(path.dirname(MANIFEST), file));
  assert.equal(binary.length, entry.bytes, `${file} manifest bytes`);
  assert.equal(sha256(binary), entry.sha256, `${file} manifest sha256`);
  return binary.length;
}

test("the kitchen twin matches the manifest", () => {
  const { engines } = JSON.parse(readFileSync(MANIFEST, "utf8"));
  publishedSize(engines.kitchen_twin, "./wasm-pkg/fs_kitchen_engine_bg.wasm");
});

test("kitchen-run matches the manifest when bundled and stays within its size budget", () => {
  const { engines } = JSON.parse(readFileSync(MANIFEST, "utf8"));
  // Growing the twin must not relax the original kitchen-run download budget.
  const budget = Math.min(engines.kitchen_twin.bytes, 1_942_402);
  // Preview-only checkouts have neither a bundled binary nor a manifest entry.
  // A missing half of a published pair is always an error, even during preview.
  if (PKG === LIVE_PKG || kitchenRunPackage(LIVE, "") === LIVE_PKG) {
    const run = publishedSize(engines.kitchen_run, "./wasm-pkg-run/fs_kitchen_run_bg.wasm");
    console.log(`case=kitchen-wasm-size run_bytes=${run} twin_bytes=${engines.kitchen_twin.bytes} budget=${budget}`);
    assert.ok(run < budget, `published module ${run} bytes must be below ${budget}`);
  }
  if (PKG !== LIVE_PKG) {
    const candidate = readFileSync(path.join(PKG, "fs_kitchen_run_bg.wasm"));
    console.log(`case=kitchen-wasm-preview run_bytes=${candidate.length} sha256=${sha256(candidate)} budget=${budget}`);
    assert.ok(candidate.length < budget, `preview module ${candidate.length} bytes must be below ${budget}`);
  }
});

for (const name of EXEMPLARS) {
  test(`${name}: kitchen-run and kitchen-whatif bytes equal the native binary's`, async () => {
    const { kitchenRun, kitchenWhatIf } = await load();
    const parity = JSON.parse(readFileSync(path.join(FIXTURES, "parity.json"), "utf8"));
    const want = parity.cases[name];
    const request = readFileSync(path.join(FIXTURES, `${name}.request.json`), "utf8");
    const changes = readFileSync(path.join(FIXTURES, `${name}.changes.json`), "utf8");
    assert.equal(sha256(request), want.request_sha256, "fixture changed since parity.json");
    assert.equal(sha256(changes), want.changes_sha256, "fixture changed since parity.json");

    let t = performance.now();
    const run = kitchenRun(request);
    const runMs = performance.now() - t;
    t = performance.now();
    const whatif = kitchenWhatIf(request, changes);
    const [json, html] = [whatif.json, whatif.html];
    whatif.free();
    const whatifMs = performance.now() - t;

    const got = {
      kitchen_run_sha256: sha256(run),
      kitchen_whatif_sha256: sha256(json),
      report_html_sha256: sha256(html),
    };
    const report = JSON.parse(run);
    const physics = physicsCoverage(JSON.parse(request), report);
    if (name === PHYSICS_EXEMPLAR) {
      // G0, hzfis.4. Rebuild the modeled commissary's bill from the appliance rows.
      // Its tariff charges electric demand once at the month's peak, even on a tie.
      const { tariff } = JSON.parse(request).operation;
      const { day_types, month } = report.bill;
      assert.equal(month.gas_demand_cost, 0);
      let energy = 0;
      for (const day of day_types) {
        let daily = 0;
        for (const a of day.appliances) {
          assert.ok(Number.isFinite(a.energy_cost), a.fixture_id);
          daily += a.energy_cost;
        }
        // Each appliance and each of the two fuel totals is rounded to 0.001.
        assert.ok(Math.abs(daily - day.energy_cost - day.gas_cost) <= (day.appliances.length + 2) * 0.0005, day.day_type);
        energy += daily * day.days_per_month;
      }
      const peak = day_types.find(d => d.day_type === month.peak_day_type);
      assert.equal(month.peak_15min_kw, Math.max(...day_types.filter(d => d.days_per_month > 0).map(d => d.peak_15min_kw)));
      const shares = peak.appliances.filter(a => a.peak_share_kw > 0).map(a => [a.fixture_id, a.peak_share_kw]);
      assert.deepEqual(month.peak_attribution.map(a => [a.fixture_id, a.kw]), shares);
      const kw = shares.reduce((sum, [, share]) => sum + share, 0);
      assert.ok(Math.abs(kw - month.peak_15min_kw) < 0.001, `appliance shares sum to ${kw} kW`);
      const demand = kw * tariff.demand_per_kw_month;
      const total = energy + demand + tariff.fixed_per_month;
      // For this fixed input the rounded components reconcile to within one cent.
      assert.equal(month.fixed_cost, tariff.fixed_per_month);
      assert.ok(Math.abs(energy - month.energy_cost - month.gas_cost) < 0.01, `appliance energy ${energy}`);
      assert.ok(Math.abs(demand - month.demand_cost) < 0.01, `demand ${demand} vs ${month.demand_cost}`);
      assert.ok(Math.abs(total - month.total_cost) < 0.01, `appliances and fixed charges ${total} vs ${month.total_cost}`);
      console.log(`case=commissary-bill kwh=${month.electric_kwh} therms=${month.gas_therm} peak_kw=${kw}` +
        ` currency=${tariff.currency} electric=${month.energy_cost} gas=${month.gas_cost} demand=${month.demand_cost}` +
        ` fixed=${month.fixed_cost} total=${month.total_cost} from_appliances=${total.toFixed(4)}`);
    }
    if (name === "mall_fan_400") {
      const { hood_id, exhaust_fan: fan } = report.ventilation.hoods[0];
      const card = JSON.parse(request).operation.ventilation.hoods[hood_id].exhaust_fan;
      assert.ok(fan, `missing installed fan for ${hood_id}`);
      assert.equal(fan.basis, "ungraded");
      assert.ok(Math.abs(fan.volume_flow_m3_s - 2) < 1e-9 && fan.electrical_power_w > 0);
      // G0. Air power, motor input and the two heat paths must agree independently
      // of the native hashes. Options carry only the readings that changed.
      const checkPower = (f) => {
        const air = f.total_pressure_pa * f.volume_flow_m3_s;
        assert.ok(Math.abs(air - f.electrical_power_w * card.total_efficiency * card.motor_efficiency) < 1e-9);
        assert.ok(Math.abs(f.electrical_power_w - f.gas_heat_w - f.rejected_heat_w) < 1e-9);
      };
      checkPower(fan);
      const prefix = `ventilation.hoods[${hood_id}].exhaust_fan.`;
      const [loaded, hotter] = JSON.parse(json).options.map(({ metric_changes }) => {
        const next = { ...fan };
        for (const change of metric_changes) {
          if (!change.path.startsWith(prefix)) continue;
          assert.equal(change.basis, "ungraded");
          const field = change.path.slice(prefix.length);
          assert.equal(change.before, fan[field]);
          next[field] = change.after;
        }
        checkPower(next);
        return next;
      });
      // G3. The filter restricts flow. Hotter air carries less mass at the same volume flow.
      assert.ok(loaded.volume_flow_m3_s < fan.volume_flow_m3_s && loaded.current_shortfall_cfm > 0);
      assert.equal(hotter.volume_flow_m3_s, fan.volume_flow_m3_s);
      assert.ok(hotter.mass_flow_kg_s < fan.mass_flow_kg_s && hotter.electrical_power_w < fan.electrical_power_w);
    }
    if (name === FROST_EXEMPLAR) {
      const days = report.cold_rooms.rooms[0].door_discipline.days;
      const planned = days.find(d => d.variant === "as_planned").frost;
      assert.equal(planned.basis, "ungraded");
      assert.equal(planned.steps, 1440);
      assert.ok(planned.captured_kg > 0 && planned.drained_kg > 0);
      assert.ok(planned.min_air_capacity_w <= planned.before_defrost_air_capacity_w);
      assert.ok(planned.before_defrost_air_capacity_w < planned.after_defrost_air_capacity_w);
      assert.ok(planned.energy_defect_j < 1e-4 && planned.water_defect_kg < 1e-10);
      assert.equal(days.find(d => d.variant === "doors_shut").frost.captured_kg, 0);
    }
    if (PHYSICS_EXEMPLARS.includes(name)) {
      const models =
        name === CABINET_EXEMPLAR ? 5 : [OVEN_EXEMPLAR, GRIDDLE_EXEMPLAR, COMBI_EXEMPLAR].includes(name) ? 3 : 2;
      assert.equal(
        physics.length,
        models,
        `a fryer and a range model (and the oven and griddle exemplars their oven's and griddle's, the cabinet exemplar its three cabinets'): ${physics}`,
      );
    }
    console.log(
      `case=kitchen-wasm-parity side=wasm exemplar=${name}` +
        ` kitchen_run native=${want.kitchen_run_sha256} wasm=${got.kitchen_run_sha256} bytes=${bytes(run)}` +
        ` whatif native=${want.kitchen_whatif_sha256} wasm=${got.kitchen_whatif_sha256} bytes=${bytes(json)}` +
        ` report_html native=${want.report_html_sha256} wasm=${got.report_html_sha256} bytes=${bytes(html)}` +
        ` run_ms=${runMs.toFixed(1)} whatif_ms=${whatifMs.toFixed(1)}` +
        ` physics=${physics.length ? physics.join(",") : "duty-fractions-only"}`,
    );
    assert.equal(bytes(run), want.kitchen_run_bytes, "kitchen_run.json bytes");
    assert.equal(bytes(json), want.kitchen_whatif_bytes, "kitchen_whatif.json bytes");
    assert.equal(bytes(html), want.report_html_bytes, "report.html bytes");
    assert.equal(got.kitchen_run_sha256, want.kitchen_run_sha256, "kitchen_run.json");
    assert.equal(got.kitchen_whatif_sha256, want.kitchen_whatif_sha256, "kitchen_whatif.json");
    assert.equal(got.report_html_sha256, want.report_html_sha256, "report.html");
  });
}

test("a malformed request is refused with kitchen-run's own message", async () => {
  const { kitchenRun } = await load();
  assert.throws(() => kitchenRun("{}"), /request schema must be/);
  assert.throws(() => kitchenRun("not json"), /request JSON/);
});

test("a declared model that never runs fails the physics check", async () => {
  const { kitchenRun } = await load();
  const request = fixtureRequest(PHYSICS_EXEMPLAR);
  const schedule = request.operation.schedule;
  schedule.models["range-6b-2"] = structuredClone(schedule.models["range-6b-1"]);
  delete schedule.day_types.production.typed_duty.fixtures["range-6b-2"];
  const report = JSON.parse(kitchenRun(JSON.stringify(request)));
  assert.throws(
    () => physicsCoverage(request, report),
    (e) => {
      console.log(`case=kitchen-wasm-parity-negative side=wasm error=${e.message}`);
      // The model's own reason, not another of the rule's (a missing row or a step-count
      // mismatch would also start with the model's id).
      return e.message.startsWith("range-6b-2: ") && e.message.includes("declared but never ran");
    },
  );
});

test("loads without cooking energy fail the physics check", async () => {
  const { kitchenRun } = await load();
  const fried = fixtureRequest("commissary_fried_3200");
  const plain = fixtureRequest(PHYSICS_EXEMPLAR);
  const report = JSON.parse(kitchenRun(JSON.stringify(plain)));
  assert.throws(
    () => physicsCoverage(fried, report),
    (e) => {
      console.log(`case=kitchen-wasm-parity-negative-food side=wasm error=${e.message}`);
      return e.message.startsWith("fryer-twin-1: 32 loads on production but no cooking energy");
    },
  );
  // The food-stream rule's (frankensim-jm0o9.2.8): steam booked into a fryer's oil on a day it
  // fried nothing.
  physicsCoverage(plain, report);
  const planted = structuredClone(report);
  const production = planted.bill.day_types.find((d) => d.day_type === "production");
  production.appliances.find((r) => r.fixture_id === "fryer-twin-1").fry_streams.steam_kg = 0.5;
  assert.throws(
    () => physicsCoverage(plain, planted),
    (e) => {
      console.log(`case=kitchen-wasm-parity-negative-steam side=wasm error=${e.message}`);
      return e.message.startsWith("fryer-twin-1: 0 loads on production, but 0.5 kg of steam");
    },
  );
});

test("more fryer oil moves the digest and the fryer preheat", async () => {
  const { kitchenRun } = await load();
  const base = fixtureRequest(PHYSICS_EXEMPLAR);
  const more = structuredClone(base);
  const kg = more.operation.schedule.models["fryer-twin-1"].active_oil_kg;
  more.operation.schedule.models["fryer-twin-1"].active_oil_kg = kg * 1.25;
  const preheat = (report) =>
    report.bill.day_types
      .map((d) => d.appliances.find((r) => r.fixture_id === "fryer-twin-1")?.preheat_kwh ?? 0)
      .reduce((a, b) => a + b, 0);
  const [a, b] = [kitchenRun(JSON.stringify(base)), kitchenRun(JSON.stringify(more))];
  const [pa, pb] = [preheat(JSON.parse(a)), preheat(JSON.parse(b))];
  console.log(
    `case=kitchen-wasm-parity-magnitude side=wasm oil_kg=${kg}->${kg * 1.25}` +
      ` sha256=${sha256(a)}->${sha256(b)} fryer_preheat_kwh=${pa}->${pb}`,
  );
  assert.notEqual(sha256(a), sha256(b));
  assert.ok(pb > pa * 1.05, `preheat ${pa} kWh -> ${pb} kWh with a quarter more oil`);
});

test("the range exhaust carries its fuel's carbon and an unmeasured burner is ungraded", async () => {
  const { kitchenRun } = await load();
  const rowsOf = (report, id) =>
    report.bill.day_types.map((d) => d.appliances.find((r) => r.fixture_id === id)).filter(Boolean);
  // 44.009 g of CO2 per mole of carbon over the fuel's standard gross heat of combustion at 25 C.
  const cases = [
    [PHYSICS_EXEMPLAR, 1, 890.6e3],
    [LPG_EXEMPLAR, 3, 2_219.2e3],
  ];
  const seen = [];
  for (const [name, carbons, grossJMol] of cases) {
    const request = fixtureRequest(name);
    const report = JSON.parse(kitchenRun(JSON.stringify(request)));
    const range = request.operation.schedule.models["range-6b-1"];
    const pilotsKwhPerDay = (range.units * range.pilot_hhv_w * DAY_S) / 3.6e6;
    let [burnedKwh, firedKwh, co2Kg] = [0, 0, 0];
    const rows = rowsOf(report, "range-6b-1");
    for (const row of rows) {
      burnedKwh += row.gas_therm * THERM_KWH;
      firedKwh += row.gas_therm * THERM_KWH - pilotsKwhPerDay;
      co2Kg += row.burner_exhaust.co2_kg;
    }
    // Every kWh of gas the range burns, its standing pilots' included, carries its carbon out as
    // carbon dioxide.
    const perKwh = co2Kg / burnedKwh;
    const expected = ((carbons * 44.009e-3) / grossJMol) * 3.6e6;
    console.log(
      `case=kitchen-wasm-burner-carbon side=wasm exemplar=${name} fired_kwh=${firedKwh.toFixed(3)}` +
        ` co2_kg=${co2Kg.toFixed(3)} co2_kg_per_kwh=${perKwh.toFixed(5)} stoichiometric=${expected.toFixed(5)}` +
        ` range_basis=${JSON.stringify(rows[0].basis)}`,
    );
    assert.ok(firedKwh > 1, `${name}: the range fired ${firedKwh} kWh`);
    assert.ok(Math.abs(perKwh / expected - 1) < 0.01, `${name}: ${perKwh} kg CO2/kWh against the fuel's ${expected}`);
    seen.push({ request, report, basis: rows[0].basis });
  }
  const [open, lpg] = seen;
  assert.ok(open.basis.startsWith("graded ("), open.basis);
  assert.equal(lpg.basis, "ungraded");
  assert.deepEqual(rowsOf(open.report, "fryer-twin-1"), rowsOf(lpg.report, "fryer-twin-1"));
  assert.throws(
    () => physicsCoverage(lpg.request, open.report),
    (e) => {
      console.log(`case=kitchen-wasm-parity-negative-burner side=wasm error=${e.message}`);
      return e.message.startsWith("range-6b-1: no reference measured its burner");
    },
  );
});

test("the induction range heats on electricity alone and an unmeasured pan is ungraded", async () => {
  const { kitchenRun } = await load();
  const rowsOf = (report, id) =>
    report.bill.day_types.map((d) => d.appliances.find((r) => r.fixture_id === id)).filter(Boolean);
  const sum = (rows, k) => rows.map((r) => r[k]).reduce((a, b) => a + b, 0);
  const castRequest = fixtureRequest(INDUCTION_EXEMPLAR);
  const triRequest = structuredClone(castRequest);
  assert.ok(triRequest.operation.schedule.models["range-6b-1"].pan, "the fixture names its pan");
  delete triRequest.operation.schedule.models["range-6b-1"].pan;
  const run = (request) => JSON.parse(kitchenRun(JSON.stringify(request)));
  const [cast, tri, gas] = [run(castRequest), run(triRequest), run(fixtureRequest(PHYSICS_EXEMPLAR))];
  const range = castRequest.operation.schedule.models["range-6b-1"];
  // The first law's floor: the heat the water and the pots absorb over 60 K of the rise.
  const heatPerK = range.pot.water_kg * 4_186 + range.pot.vessel_kg * range.pot.vessel_cp_j_kg_k;
  const floorKwh = (range.units * heatPerK * 60) / 3.6e6;
  const gasPreheat = sum(rowsOf(gas, "range-6b-1"), "preheat_kwh");
  for (const [name, report] of [
    ["cast-iron", cast],
    ["tri-ply", tri],
  ]) {
    const rows = rowsOf(report, "range-6b-1");
    const preheat = sum(rows, "preheat_kwh");
    console.log(
      `case=kitchen-wasm-induction-range side=wasm pan=${name} basis=${JSON.stringify(rows[0].basis)}` +
        ` electric_kwh=${sum(rows, "electric_kwh").toFixed(3)} gas_therm=${sum(rows, "gas_therm").toFixed(3)}` +
        ` preheat_kwh=${preheat.toFixed(3)} first_law_floor_kwh=${floorKwh.toFixed(3)}` +
        ` gas_range_preheat_kwh=${gasPreheat.toFixed(3)} ratio=${(preheat / gasPreheat).toFixed(3)}`,
    );
    assert.ok(sum(rows, "electric_kwh") > 0, `${name}: no electricity`);
    assert.equal(sum(rows, "gas_therm"), 0, `${name}: an induction range burned gas`);
    assert.ok(
      rows.every((r) => r.burner_exhaust === undefined),
      `${name}: an induction range has burner exhaust`,
    );
    assert.ok(preheat >= floorKwh, `${name}: ${preheat} kWh brought the pots to the boil, under ${floorKwh} kWh`);
    assert.ok(preheat < 0.7 * gasPreheat, `${name}: induction preheat ${preheat} kWh against the gas range's ${gasPreheat}`);
  }
  assert.equal(rowsOf(cast, "range-6b-1")[0].basis, "ungraded");
  const triBasis = rowsOf(tri, "range-6b-1")[0].basis;
  assert.ok(triBasis.startsWith("graded ("), triBasis);
  // The fryer's own books; its share of the kitchen's demand peak moves with the range's load.
  const books = (report) =>
    rowsOf(report, "fryer-twin-1").map((r) =>
      ["electric_kwh", "preheat_kwh", "idle_kwh", "cooking_kwh", "standby_kwh", "cycles"].map((k) => r[k]),
    );
  assert.deepEqual(books(cast), books(gas));
  assert.throws(
    () => physicsCoverage(castRequest, tri),
    (e) => {
      console.log(`case=kitchen-wasm-parity-negative-pan side=wasm error=${e.message}`);
      return e.message.startsWith("range-6b-1: no reference measured its burner or pan");
    },
  );
});
