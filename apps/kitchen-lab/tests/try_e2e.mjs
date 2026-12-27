/**
 * Headless Chrome run of public/live/try-your-kitchen.html (bead frankensim-hzfis.17).
 *
 * Uses the same loopback preview as npm run try and checks, with 0 console and page errors:
 *   - phone (375x812, touch, CPU throttled 4x): the engine loads; the load time is logged; no
 *     horizontal overflow; an edited bill matches a native option and replays byte for byte;
 *   - desktop: the commissary request and change set run in the page's worker, and the report.html
 *     in the sandboxed frame has the digest the native binary's report.html has (parity.json);
 *   - desktop: the mall kitchen's request alone shows kitchen-run's report sections.
 * One log line per case.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";
import { createKitchenRunServer } from "../tools/serve-native-kitchen.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(HERE, "../../../crates/fs-cli/tests/kitchen_wasm_parity");
const CHROME = [process.env.CHROME_PATH, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"].filter(Boolean);

async function open(context, { mobile = false, offlineFile, url = base } = {}) {
  const page = await browser.newPage();
  const errors = [];
  context.after(async () => {
    await page.close();
    assert.deepEqual(errors, [], "unexpected console or page errors");
  });
  page.on("console", (m) => { if (m.type() === "error") errors.push(`console: ${m.text()}`); });
  page.on("pageerror", (e) => errors.push(`page: ${e.message}`));
  if (mobile) {
    await page.setViewport({ width: 375, height: 812, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
    await page.emulateCPUThrottling(4);
  } else {
    await page.setViewport({ width: 1440, height: 900 });
  }
  if (offlineFile) {
    await page.setCacheEnabled(false);
    await page.setOfflineMode(true);
    page.on("request", req => {
      if (/^https?:/.test(req.url())) errors.push(`offline request: ${req.url()}`);
    });
  }
  const t = Date.now();
  await page.goto(offlineFile ? pathToFileURL(offlineFile).href : url, { waitUntil: "load" });
  await page.waitForSelector("body[data-load-ms]", { timeout: 60_000 });
  const engineMs = Number(await page.$eval("body", (b) => b.dataset.loadMs));
  return { page, engineMs, readyMs: Date.now() - t };
}

async function run(page, request, changes) {
  await (await page.$("#request")).uploadFile(path.join(FIXTURES, request));
  if (changes) await (await page.$("#changes")).uploadFile(path.join(FIXTURES, changes));
  await page.waitForSelector("#run:not([disabled])");
  await page.click("#run");
  const timeout = await page.$("body[data-native]") ? 630_000 : 120_000;
  await page.waitForSelector("body[data-kind], #status.bad", { timeout });
  const error = await page.$("#status.bad");
  if (error) throw new Error(await error.evaluate((el) => el.textContent));
  return page.$eval("body", (b) => ({ kind: b.dataset.kind, ms: Number(b.dataset.runMs) }));
}

async function dropRequest(page, request) {
  await page.evaluate((input) => {
    const drop = new DataTransfer();
    drop.items.add(new File([JSON.stringify(input)], "edited.json"));
    document.querySelector("#request-drop").dispatchEvent(new DragEvent("drop", { dataTransfer: drop }));
  }, request);
  await page.click("#run");
  await page.waitForSelector('body[data-kind="run"]');
  return page.$eval("#result", (el) => el.innerText);
}

const downloadText = (page, name) => page.$eval(`a[download="${name}"]`, async (a) => (await fetch(a.href)).text());
async function reportDigests(page, metric) {
  for (const file of ["kitchen_whatif.json", "report.html"]) {
    const hash = createHash("sha256").update(await downloadText(page, file)).digest("hex");
    console.log("case=no-prices metric=%s file=%s sha256=%s", metric, file, hash);
  }
}
async function selectEstimate(page, selector, json) {
  await page.$eval(selector, (input, text) => {
    const selection = new DataTransfer();
    for (const [name, bytes] of Array.isArray(text) ? text : [["saved.json", text]])
      selection.items.add(new File([bytes], name, { type: "application/json" }));
    input.files = selection.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, json);
}
async function review(page, json) {
  await selectEstimate(page, "#saved-report", json);
  await page.waitForSelector('body[data-kind="saved"], #status.bad');
}
async function replayChanges(page, changes) {
  await page.evaluate((text) => {
    const drop = new DataTransfer();
    drop.items.add(new File([text], "kitchen_changes.json"));
    document.querySelector("#changes-drop").dispatchEvent(new DragEvent("drop", { dataTransfer: drop }));
  }, changes);
  assert.equal(await page.$("#bill-editor"), null);
  await page.click("#run");
  await page.waitForSelector('body[data-kind="whatif"]');
}

async function billChanges(page) {
  const text = await downloadText(page, "kitchen_changes.json");
  const changes = JSON.parse(text);
  assert.equal(changes.schema, "frankensim.kitchen_changes.v1", "the download must be a replayable change set");
  assert.equal(changes.options.length, 1);
  return { text, ops: changes.options[0].ops };
}

const edit = (page, name, value) => page.$eval(`#bill-editor input[name="${name}"]`, (input, v) => {
  input.value = v;
  input.dispatchEvent(new Event("input", { bubbles: true }));
}, value);

const exe = CHROME.find((p) => existsSync(p));
assert.ok(exe, "Chrome not found (set CHROME_PATH)");
const parity = JSON.parse(readFileSync(path.join(FIXTURES, "parity.json"), "utf8"));
const server = createKitchenRunServer();
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;
async function nativePreview(t) {
  const directory = mkdtempSync(path.join(tmpdir(), "kitchen-results-"));
  const local = createKitchenRunServer(undefined, { directory, bin: path.resolve(process.env.FSIM_NATIVE_BIN) });
  await new Promise(r => local.listen(0, "127.0.0.1", r));
  t.after(() => local.close());
  return { local, directory, url: `http://127.0.0.1:${local.address().port}` };
}
const browser = await puppeteer.launch({ executablePath: exe, headless: true, protocolTimeout: 1_250_000, args: ["--no-sandbox"] });
try {
  assert.equal((await fetch(base + "/api/status")).status, 404);
  assert.equal((await fetch(base + "/api/run-fsim", { method: "POST" })).status, 405);
  assert.equal((await fetch(base + "/api/kitchen-run", { method: "POST" })).status, 405);
  assert.equal((await fetch(base + "/live/wasm-manifest.json")).status, 404);
  const requests = [];
  server.on("request", (req) => requests.push([req.method, req.url]));
  if (process.env.FSIM_NATIVE_BIN) await test("native preview saves a heater run and a comparison without WASM", async (t) => {
    const { local, directory, url } = await nativePreview(t);
    const post = { method: "POST", headers: { "Content-Type": "application/json", "X-Kitchen-Run": "1" } };
    assert.equal((await fetch(url + "/api/kitchen-run", post)).status, 403);
    post.headers.Origin = url;
    const request = JSON.stringify({ schema: "frankensim.kitchen_run_request.v1", climate: { csv: "local.csv" } });
    const refused = await fetch(url + "/api/kitchen-run", { ...post, body: JSON.stringify({ request }) });
    assert.equal(refused.status, 422);
    assert.match((await refused.json()).error, /external CSV/);
    assert.equal((await fetch(url + "/live/kitchen-offline.html")).status, 404);
    const { page } = await open(t, { url });
    assert.equal(await page.$eval("#native-storage", el => el.hidden), false);
    assert.equal(await page.$eval("#offline-copy", el => el.hidden), true);
    const folder = () => page.$eval("#status", el => el.textContent.match(/Saved in (run-[\w-]+)/)[1]);
    const warm = "../kitchen_warm/fast_casual_warm_side.json";
    await (await page.$("#request")).uploadFile(path.join(FIXTURES, "commissary_models_3200.request.json"));
    await page.waitForSelector("#run:enabled");
    const posted = once(local, "request", { signal: AbortSignal.timeout(30_000) });
    await page.click("#run");
    const [req, res] = await posted;
    assert.equal(req.url, "/api/kitchen-run");
    assert.equal(req.headers.accept, "application/x-ndjson");
    assert.match(await page.$eval("#elapsed", el => el.textContent), /s elapsed · 180 s limit/);
    const stopped = once(res, "close", { signal: AbortSignal.timeout(30_000) });
    await page.click("#cancel");
    await stopped;
    assert.equal(await page.$eval("#elapsed", el => el.textContent), "");
    assert.equal(res.writableEnded, false, "canceling closes the in-flight request");
    assert.equal((await run(page, warm)).kind, "run");
    const first = await folder();
    const stored = (...parts) => readFileSync(path.join(directory, ...parts), "utf8");
    assert.equal(stored(first, "request.json"), readFileSync(path.join(FIXTURES, warm), "utf8"));
    assert.equal(await downloadText(page, "kitchen_run.json"), stored(first, "report", "kitchen_run.json"));
    assert.match(await page.$eval("#result", el => el.textContent), /160 rinses/);
    assert.equal((await fetch(`${url}/${first}/request.json`)).status, 404);
    await page.setViewport({ width: 375, height: 812 });
    await page.$eval("#seconds", el => { el.value = 600; });
    await page.click("#element-limits summary");
    const booster = "models.booster-36kw-fc.element_w";
    assert.equal(await page.$$eval("#element-fields input", fields => fields.length), 3);
    for (const watts of [0, 36001, 36000]) {
      await edit(page, booster, watts);
      assert.ok(await page.$("#compare:disabled"));
    }
    const compare = async (watts, ready) => {
      await edit(page, booster, watts);
      await edit(page, "option_name", watts / 1000 + " kW");
      await page.click("#compare");
      await page.waitForSelector("#elapsed[hidden]", { timeout: 630_000 });
      assert.ok(await page.$(ready), await page.$eval("#bill-status", el => el.textContent));
    };
    await compare(6000, "#keep-option");
    await page.click("#keep-option");
    assert.equal(await page.$eval(`[name="${booster}"]`, el => el.valueAsNumber), 36000);
    await compare(12000, "#bill-ranking");
    const caps = JSON.parse(await downloadText(page, "kitchen_changes.json"));
    assert.deepEqual(caps.options.map(o => o.ops), [6000, 12000].map(element_w =>
      [{ op: "set_operation", patch: { schedule: { models: { "booster-36kw-fc": { element_w } } } } }]));
    assert.equal(caps.objective.metric, "bill.month.total_cost");
    await page.waitForSelector("#bill-comparison .native-cases + div table");
    assert.deepEqual(await page.$$eval(".native-cases select", picks => picks.map(p => p.selectedIndex)), [1, 2]);
    for (const [n, below] of [["01",159], ["02",0]]) {
      const run = JSON.parse(await downloadText(page, `option-${n}.kitchen_run.json`));
      assert.equal(run.bill.day_types[0].appliances.find(a => a.fixture_id === "booster-36kw-fc").draws.below_180f, below);
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    assert.equal((await run(page, "mall_qsr_400.request.json", "mall_qsr_400.changes.json")).kind, "whatif");
    const second = await folder();
    assert.notEqual(first, second);
    for (const file of ["kitchen_whatif.json", "report.html"])
      assert.equal(await downloadText(page, file), stored(second, "report", file));
    assert.equal(JSON.parse(stored(second, "report", "kitchen_whatif.json")).options.length, 2);
    await page.setViewport({ width: 375, height: 812 });
    await page.click("details.compare-files summary");
    await page.waitForSelector(".native-cases + div table");
    const picks = await page.$$(".native-cases select");
    await picks[1].select("2");
    await picks[0].select("1");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    for (const option of ["option-01", "option-02"]) {
      for (const suffix of ["request.json", "kitchen_run.json"]) {
        const file = option + "." + suffix;
        assert.equal(await downloadText(page, file), stored(second, "report", file));
      }
    }
    const monthly = await page.$$eval(".native-cases + div tbody tr", rows =>
      Array.from(rows.find(row => row.cells[0].textContent === "Monthly cost").cells, cell => cell.textContent));
    assert.deepEqual(monthly.slice(1), ["01", "02"].map(n =>
      JSON.parse(stored(second, "report", `option-${n}.kitchen_run.json`)).bill.month.total_cost + " USD"));
    await page.$$eval("details.compare-files button", buttons => buttons[1].click());
    assert.equal(await page.$eval("#changes", input => input.files.length), 0);
    assert.equal(await page.$eval("#request", input => input.files[0].text()), stored(second, "report", "option-02.request.json"));
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.equal(await downloadText(page, "kitchen_run.json"), stored(second, "report", "option-02.kitchen_run.json"));
    await selectEstimate(page, "#second-report", stored(second, "report", "option-01.kitchen_run.json"));
    await page.waitForSelector("#saved-comparison table");
    assert.equal(await downloadText(page, "second_kitchen_run.json"), stored(second, "report", "option-01.kitchen_run.json"));
    await page.$eval("#seconds", el => { el.value = 600; });
    assert.equal((await run(page, "../kitchen_warm/sandwich_counter.json")).kind, "run");
    assert.match(await page.$eval("#result", el => el.textContent), /airfryer-1/);
    const bath = "models.bath-1.open_share", standby = '[name="models.toaster-1.always_on"]';
    const baseDay = JSON.parse(await downloadText(page, "kitchen_run.json")).bill.day_types[0];
    const level = "levels.open.microwave-1.-1", underside = "models.microwave-1.underside_share";
    await page.click("#microwave-settings summary");
    for (const key of [level, underside]) {
      await edit(page, key, 101);
      assert.ok(await page.$("#compare:disabled"));
      await page.click("#bill-editor button[type=reset]");
    }
    await page.click("#idle-settings summary");
    for (const share of [-1, 101, 0]) {
      await edit(page, bath, share);
      assert.ok(await page.$("#compare:disabled"));
    }
    await page.select(standby, "false");
    await page.click("#bill-editor button[type=reset]");
    assert.equal(await page.$eval(standby, el => el.value), "true");
    await edit(page, bath, 25);
    await edit(page, level, 75);
    await edit(page, underside, 25);
    await edit(page, "models.bath-1.element_w", 1050);
    await page.select(standby, "false");
    await page.click("#compare");
    await page.waitForSelector("#elapsed[hidden]", { timeout: 630_000 });
    const changes = JSON.parse(await downloadText(page, "kitchen_changes.json"));
    assert.deepEqual(changes.options[0].ops[0].patch.schedule.models, {
      "bath-1": { element_w: 1050, open_share: 0.25 }, "toaster-1": { always_on: false },
      "microwave-1": { underside_share: 0.25 },
    });
    assert.deepEqual(changes.options[0].ops[0].patch.schedule.day_types, {
      open: { appliances: { "microwave-1": { settings: [[0, 0.75]] } } },
    });
    await page.click("#bill-comparison details.compare-files summary");
    await page.waitForSelector("#bill-comparison .native-cases + div table");
    const day = JSON.parse(await downloadText(page, "option-01.kitchen_run.json")).bill.day_types[0];
    const appliance = (day, id) => day.appliances.find(a => a.fixture_id === id);
    const before = appliance(baseDay, "toaster-1"), after = appliance(day, "toaster-1");
    assert.ok(after.electric_kwh < before.electric_kwh);
    assert.ok(after.cooked[0].centre_k < before.cooked[0].centre_k);
    assert.ok(appliance(day, "bath-1").electric_kwh > appliance(baseDay, "bath-1").electric_kwh);
    const oven = appliance(day, "microwave-1");
    // Three loads total eight minutes at 75% of the rated 1.5 kW input.
    assert.equal(oven.electric_kwh, 0.15);
    assert.ok(oven.reheated[0].mean_k < appliance(baseDay, "microwave-1").reheated[0].mean_k);
    assert.equal(oven.reheated[2].coldest_k, null);
    assert.match(oven.reheated[2].known_gap, /evenly/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
  });
  await test("browser reruns preserve both utilities even on an engine without missing gas flags", async t => {
    const { page } = await open(t, { mobile: true });
    const original = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    const both = structuredClone(original);
    const fryer = both.assembly.fixtures.find(f => f.fixture_id === "fryer-twin-1");
    const oven = both.assembly.fixtures.find(f => f.fixture_id === "microwave-1");
    const header = fryer.gas_header_id, circuit = oven.circuit_id;
    fryer.gas_header_id = null;
    delete oven.circuit_id;
    await dropRequest(page, both);
    const before = JSON.parse(await downloadText(page, "kitchen_run.json"));
    assert.equal(before.gas_headers[0].connected_firing_w, 17600);
    assert.deepEqual(before.powered_fixtures_without_circuit, ["microwave-1"]);
    const panel = await page.$eval("#utility-loads", el => el.innerText);
    assert.match(panel, /Incomplete gas load/);
    if (!before.gas_fixtures_without_header) assert.match(panel, /warning comes from your request/);
    assert.ok(await page.$("#connect-utilities button:disabled"));
    await page.select("#connect-utilities [name=gas_header_id]", header);
    await page.select("#connect-utilities [name=circuit_id]", circuit);
    await page.click("#connect-utilities button");
    await page.waitForSelector('a[download="utilities_request.json"]');
    assert.deepEqual(JSON.parse(await downloadText(page, "utilities_request.json")), original);
    const result = JSON.parse(await downloadText(page, "kitchen_run.json"));
    assert.equal(result.gas_headers[0].connected_firing_w, 52800);
    assert.equal(result.circuits.find(c => c.circuit_id === circuit).connected_w, 5900);
    assert.equal(await page.$("#connect-utilities"), null);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    fryer.circuit_id = circuit;
    await selectEstimate(page, "#request", JSON.stringify(both));
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.match(await page.$eval("#status", n => n.textContent), /fryer-twin-1.*circuit_id/);
    assert.equal(await page.$("#downloads a"), null);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("assigning a missing gas line restores the full load and preserves the kitchen", async t => {
    const { url } = await nativePreview(t);
    const { page } = await open(t, { url, mobile: true });
    const original = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    const disconnected = structuredClone(original);
    const fryer = disconnected.assembly.fixtures.find(f => f.fixture_id === "fryer-twin-1");
    const header = fryer.gas_header_id;
    delete fryer.gas_header_id;
    await dropRequest(page, disconnected);
    const before = await downloadText(page, "kitchen_run.json");
    assert.equal(JSON.parse(before).gas_headers[0].connected_firing_w, 17600);
    assert.match(await page.$eval("#utility-loads", el => el.innerText), /fryer-twin-1 · 35200 W/);
    assert.ok(await page.$("#connect-gas button:disabled"));
    await page.select("#connect-gas select", header);
    await page.click("#connect-gas button");
    await page.waitForSelector('a[download="gas_request.json"]');
    assert.deepEqual(JSON.parse(await downloadText(page, "gas_request.json")), original);
    const after = JSON.parse(await downloadText(page, "kitchen_run.json"));
    assert.equal(after.gas_headers[0].connected_firing_w, 52800);
    assert.equal(after.gas_fixtures_without_header, undefined);
    assert.equal(await page.$("#connect-gas"), null);
    await review(page, before);
    assert.match(await page.$eval("#utility-loads", el => el.innerText), /Incomplete gas load/);
    assert.equal(await page.$("#connect-gas"), null);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  });

  if (process.env.FSIM_NATIVE_BIN) await test("a missing circuit affects the branch total while the service includes the appliance", async t => {
    const { url } = await nativePreview(t);
    const { page } = await open(t, { url, mobile: true });
    const original = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    const disconnected = structuredClone(original);
    const oven = disconnected.assembly.fixtures.find(f => f.fixture_id === "microwave-1");
    const branch = oven.circuit_id;
    oven.circuit_id = null;
    await dropRequest(page, disconnected);
    const before = await downloadText(page, "kitchen_run.json");
    const load = report => report.circuits.find(c => c.circuit_id === branch).connected_w;
    assert.equal(load(JSON.parse(before)), 2700);
    assert.match(await page.$eval("#utility-loads", el => el.innerText), /microwave-1 · 3200 W/);
    assert.ok(await page.$("#connect-circuit button:disabled"));
    await page.select("#connect-circuit select", branch);
    await page.click("#connect-circuit button");
    await page.waitForSelector('a[download="circuit_request.json"]');
    assert.deepEqual(JSON.parse(await downloadText(page, "circuit_request.json")), original);
    const after = JSON.parse(await downloadText(page, "kitchen_run.json"));
    assert.equal(load(after), 5900);
    assert.equal(after.service.demand_w, JSON.parse(before).service.demand_w);
    assert.deepEqual(after.powered_fixtures_without_circuit, []);
    await review(page, before);
    assert.match(await page.$eval("#utility-loads", el => el.innerText), /Incomplete circuit loads/);
    assert.equal(await page.$("#connect-circuit"), null);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  });

  if (process.env.FSIM_NATIVE_BIN) await test("native hob exhaust retains the mixture, oxygen basis and uncomputed burners", async t => {
    const { url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.click("#examples summary");
    await page.select("#kitchen-choice", "commissary_models_3200");
    await page.click("#load-kitchen");
    await page.waitForSelector("#burner-settings", { visible: true });
    assert.deepEqual(await page.$$eval("#burner-id option", opts => opts.map(o => o.value)), ["range-6b-1"]);
    await page.click("#estimate-burner");
    const runHob = async (phi, skipped = 2) => {
      await page.$eval("#burner-phi", (input, value) => {
        input.value = String(value);
        input.dispatchEvent(new Event("input", { bubbles: true }));
      }, phi);
      assert.equal(await page.$(".burner-exhaust"), null);
      await page.click("#run");
      await page.waitForSelector(".burner-exhaust, #status.bad", { timeout: 205_000 });
      assert.equal(await page.$("#status.bad"), null, await page.$eval("#status", el => el.textContent));
      const request = JSON.parse(await downloadText(page, "burner_request.json"));
      assert.equal(request.operation.burner_emissions.fixtures["range-6b-1"].equivalence_ratio, phi);
      const json = await downloadText(page, "kitchen_run.json");
      const { burners: [row], uncomputed_combustion_fixtures } = JSON.parse(json).burner_emissions;
      const view = await page.$eval(".burner-exhaust", el => el.innerText);
      assert.match(view, /ungraded/);
      assert.match(view, /Soot is not computed/);
      assert.match(view, /ppm dry at 3% O₂/);
      if (row.sea_level_rating_lhv_w!=null) {
        assert.match(view, /Sea-level burner rating/);
        assert.ok(view.includes(String(Number(row.sea_level_rating_lhv_w.toPrecision(6)))));
      }
      assert.ok(view.includes(String(Number(row.nox_ppm_dry_at_ref_o2.toPrecision(6)))));
      assert.equal(uncomputed_combustion_fixtures.length, skipped);
      assert.match(view, /emissions not computed for/);
      for (const item of uncomputed_combustion_fixtures) assert.ok(view.includes(item.fixture_id));
      return json;
    };
    const a = await runHob(.78);
    const saved = JSON.parse(await downloadText(page, "burner_request.json"));
    await page.setViewport({ width: 375, height: 812 });
    const b = await runHob(.93);
    await review(page, [["first.json", a], ["second.json", b]]);
    await page.waitForSelector("#saved-comparison .burner-exhaust");
    const output = await page.$eval("#saved-comparison .burner-exhaust", el => el.innerText);
    assert.match(output, /0\.78 → 0\.93/);
    for (const key of ["nox_ppm_dry_at_ref_o2", "co_ppm_dry_at_ref_o2", "pressure_pa", "inlet_temp_k", "residence_time_s"]) {
      const values = [a, b].map(s => Number(JSON.parse(s).burner_emissions.burners[0][key].toPrecision(6)));
      assert.ok(output.includes(values.join(" → ")));
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);

    const points = saved.operation.burner_emissions.fixtures;
    points["range-6b-1"].rated_input_w = 8432;
    points["range-6b-2"] = { fuel: "methane", burner: "infrared", equivalence_ratio: .86,
      inlet_temp_k: 312.15, residence_time_s: .0035 };
    await selectEstimate(page, "#request", JSON.stringify(saved));
    await page.waitForSelector("#burner-saved", { visible: true });
    assert.equal(await page.$eval("#estimate-burner", n => n.checked), false);
    await page.click("#estimate-burner");
    assert.match(await page.$eval("#burner-fixed", n => n.textContent), /8432 W/);
    await page.select("#burner-id", "range-6b-2");
    assert.equal(await page.$eval("#burner-phi", n => n.value), "0.86");
    assert.match(await page.$eval("#burner-fixed", n => n.textContent), /312.15 K.*0.0035 s/);
    await page.select("#burner-id", "range-6b-1");
    assert.equal(await page.$eval("#burner-phi", n => n.value), "0.78");
    const pair = JSON.parse(await runHob(.81, 1)).burner_emissions.burners;
    points["range-6b-1"].equivalence_ratio = .81;
    assert.deepEqual(JSON.parse(await downloadText(page, "burner_request.json")), saved);
    assert.equal(pair[0].equivalence_ratio, .81);
    assert.equal(pair[1].residence_time_s, .0035);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("panel voltages reuse only the native terminal request and reopen offline", async t => {
    const { directory, url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.setViewport({ width: 375, height: 812 });
    const file = async (id, name) => (await page.$("#" + id)).uploadFile(path.join(FIXTURES, name));
    await file("changes", "mall_fan_400.changes.json");
    await page.select("#study", "service");
    await file("request", "commissary_models_3200.request.json");
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.match(await page.$eval("#status", el => el.textContent), /wiring JSON/);
    await file("wiring", "../kitchen_service/commissary_models_3200.wiring.json");
    await page.click("#run");
    await page.waitForSelector("body[data-kind], #status.bad", { timeout: 210_000 });
    const message = await page.$eval("#status", el => el.textContent);
    assert.equal(await page.$eval("body", el => el.dataset.kind), "service", message);
    const folder = path.join(directory, message.match(/Saved in (run-[\w-]+)/)[1]);
    assert.equal(existsSync(path.join(folder, "changes.json")), false);
    const report = await downloadText(page, "kitchen_service.json");
    const adjusted = await downloadText(page, "request_at_terminal_voltage.json");
    assert.equal(report, readFileSync(path.join(folder, "report/kitchen_service.json"), "utf8"));
    assert.equal(adjusted, readFileSync(path.join(folder, "report/request_at_terminal_voltage.json"), "utf8"));
    const { updated_models: [fryer], circuits } = JSON.parse(report);
    assert.equal(fryer.previous_supply_v, 208);
    assert.equal(fryer.terminal_supply_v.toFixed(3), "193.556");
    assert.equal(JSON.parse(adjusted).operation.schedule.models[fryer.fixture_id].supply_v, fryer.terminal_supply_v);
    const view = () => page.$eval(".voltages", el => el.textContent);
    const text = await view();
    for (const c of circuits) assert.ok(text.includes(c.circuit_id));
    assert.match(text, /208 V → 193\.556 V[\s\S]*Alone 201\.615 V[\s\S]*All on 193\.556 V/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    await page.click(".voltages button");
    assert.equal(await page.$eval("#study", el => el.value), "");
    assert.equal(await page.$eval("#changes", el => el.files.length), 0);
    assert.equal(await page.$eval("#request", el => el.files[0].text()), adjusted);
    assert.equal(await page.$(".voltages, #downloads a"), null);
    await page.setOfflineMode(true);
    await review(page, report);
    assert.equal(await page.$(".voltages button"), null);
    assert.match(await view(), /208 V → 193\.556 V/);
    assert.equal(await downloadText(page, "kitchen_service.json"), report);
    await review(page, JSON.stringify({ ...JSON.parse(report), basis: "certified" }));
    assert.equal(await page.$(".voltages"), null);
    assert.match(await page.$eval("#status", el => el.textContent), /ungraded kitchen-service/);
  });
  if (process.env.FSIM_NATIVE_BIN) await test("probe readings and a cold-room log preserve the CLI reports", async t => {
    const { directory, url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.setViewport({ width: 375, height: 812 });
    const file = async (id, name) => (await page.$("#" + id)).uploadFile(path.join(FIXTURES, "..", name));
    const status = () => page.$eval("#status", el => el.textContent);
    async function report(task) {
      await page.click("#run");
      await page.waitForSelector("body[data-kind], #status.bad", { timeout: 630_000 });
      const message = await status();
      assert.equal(await page.$eval("body", el => el.dataset.kind), task, message);
      const folder = path.join(directory, message.match(/Saved in (run-[\w-]+)/)[1]);
      const saved = name => readFileSync(path.join(folder, name), "utf8");
      const json = `kitchen_${task}.json`;
      for (const name of [json, "report.html"])
        assert.equal(await downloadText(page, name), saved("report/" + name));
      assert.equal(await page.$eval("#result iframe[sandbox]", el => el.srcdoc), saved("report/report.html"));
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
      return { saved, result: JSON.parse(saved("report/" + json)) };
    }
    await page.select("#study", "checkup");
    await file("request", "kitchen_checkup/fryer-240v-elements.spec.json");
    await page.click("#run");
    assert.match(await status(), /probe readings/);
    await file("readings", "kitchen_checkup/fryer-240v-elements.readings.json");
    const fryer = await report("checkup");
    assert.equal(fryer.result.fit.delivered_fraction.value.toFixed(4), "0.7523");
    assert.equal(await downloadText(page, "observations.json"), fryer.saved("report/observations.json"));

    await page.select("#study", "coldwatch");
    assert.equal(await page.$eval("#readings", el => el.files.length), 0);
    const room = "kitchen_coldwatch/walk_in_cooler.request.json";
    const request = readFileSync(path.join(FIXTURES, "..", room), "utf8");
    const refused = await fetch(url + "/api/kitchen-run", { method: "POST",
      headers: { "Content-Type": "application/json", Origin: url, "X-Kitchen-Run": "1" },
      body: JSON.stringify({ task: "coldwatch", request, readings: "log", climate: "outside" }) });
    assert.equal(refused.status, 422);
    assert.match((await refused.json()).error, /external CSV/);
    await file("request", room);
    const log = "kitchen_coldwatch/walk_in_cooler.made_up_log.csv";
    await file("readings", log);
    for (const wrong of [false, true]) {
      if (wrong) await file("climate", log);
      await page.click("#run");
      await page.waitForSelector("#status.bad");
      assert.match(await status(), /climate_two_season\.csv/);
    }
    await page.click("#clear-climate");
    await file("climate", "kitchen_vent/climate_two_season.csv");
    await page.$eval("#seconds", el => { el.value = "600"; });
    const cooler = await report("coldwatch");
    assert.equal(cooler.result.learned.days.length, 7);
    assert.equal(cooler.result.alarms.length, 1);
    assert.equal(await downloadText(page, "coldwatch.request.json"), cooler.saved("request.json"));
    assert.equal(await downloadText(page, "climate.csv"), cooler.saved("climate.csv"));
    assert.equal(JSON.parse(cooler.saved("request.json")).operation.cold_rooms.climate.csv, "climate.csv");
    assert.equal(cooler.saved("log.csv"), readFileSync(path.join(FIXTURES, "..", log), "utf8"));
    await page.setOfflineMode(true);
    const summary = () => page.$eval(".diagnostics", el => el.innerText);
    for (const [name, run, expected] of [
      ["kitchen_checkup.json", fryer, /75\.23%[\s\S]*72\.36%–78\.09%[\s\S]*Probe 212\.0 °F[\s\S]*240 V/],
      ["kitchen_coldwatch.json", cooler, /4608 readings[\s\S]*7 days[\s\S]*65\.5%[\s\S]*-34\.5% since 2026-06-12/],
    ]) {
      const text = run.saved("report/" + name);
      await review(page, text);
      assert.match(await summary(), expected);
      assert.equal(await downloadText(page, name), text);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    }
    await review(page, JSON.stringify({ ...cooler.result, learned: null }));
    assert.ok(await page.$("#status.bad"), "drift needs a learned reference");
    await review(page, JSON.stringify({ ...cooler.result, learned: null, alarms: [], drift: undefined,
      not_computed: ["Insufficient history"] }));
    assert.match(await summary(), /No baseline established[\s\S]*Drift estimate unavailable[\s\S]*Insufficient history/);
    await review(page, JSON.stringify({ ...fryer.result, fit: null }));
    assert.ok(await page.$("#status.bad"));
  });

  if (process.env.FSIM_NATIVE_BIN) await test("purchase prices and switch-on times use the submitted kitchen and bill", async t => {
    const { directory, url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.setViewport({ width: 375, height: 812 });
    const request = "mall_qsr_400.request.json", changes = "../kitchen_capex/changes.json";
    assert.equal((await run(page, request, changes)).kind, "whatif");
    await page.click(".price-plans");
    await page.waitForSelector("#price-fields input");
    const edit = values => page.$$eval("#price-fields input", (fields, values) => {
      for (const [i, value] of Object.entries(values)) {
        fields[i].value = value;
        fields[i].dispatchEvent(new Event("input", { bubbles: true }));
      }
    }, values);
    const solve = async (task, file) => {
      await page.click("#run");
      await page.waitForSelector("body[data-kind], #status.bad", { timeout: 210_000 });
      const message = await page.$eval("#status", el => el.textContent);
      assert.equal(await page.$eval("body", el => el.dataset.kind), task, message);
      const folder = path.join(directory, message.match(/Saved in (run-[\w-]+)/)[1]);
      const raw = await downloadText(page, file);
      assert.equal(raw, readFileSync(path.join(folder, "report", file), "utf8"));
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
      return JSON.parse(raw);
    };
    await edit({ 0: 36, 1: -1, 4: 400 });
    assert.equal(await page.$eval("#prices", el => el.checkValidity()), false);
    await edit({ 1: 1500 });
    const payback = () => solve("purchase", "capex_audit_report.json");
    const [oven, toaster] = (await payback()).options;
    assert.deepEqual([oven.name, oven.saved_per_month, oven.payback_months, toaster.payback_months], ["smaller oven", 119.9, 12.51, null]);
    assert.match(await page.$eval("#result", el => el.innerText), /12.51 months[\s\S]*No payback/);
    const ask = JSON.parse(await downloadText(page, "purchase.json"));
    assert.equal(await downloadText(page, ask.kitchen), readFileSync(path.join(FIXTURES, request), "utf8"));
    assert.equal(await downloadText(page, ask.changes), readFileSync(path.join(FIXTURES, changes), "utf8"));
    await edit({ 2: 5, 3: 12 });
    assert.equal(await page.$("body[data-kind], #downloads a"), null);
    const adjusted = (await payback()).options[0];
    assert.deepEqual([adjusted.saved_per_month, adjusted.months_counted, adjusted.ahead_after_those_months], [114.9, 12, -121.2]);
    assert.match(await page.$eval("#result", el => el.innerText), /121.2 USD short after 12 months/);
    const savedPurchase = await downloadText(page, "capex_audit_report.json");
    await page.select("#study", "");
    await page.click("#clear-changes");
    await run(page, "../kitchen_capex/quick_service_day.json");
    await page.click("#startup-card summary");
    await page.click("#startup-card button");
    const start = await solve("startup", "demand_shaver_report.json");
    assert.equal(start.appliances[0].your_switch_on, "07:00");
    assert.equal(start.appliances[0].switch_on, "09:10");
    assert.equal(start.your_month_peak_15min_kw, start.month_peak_15min_kw);
    assert.equal(start.saved_per_month, 15.059);
    const savedStart = await downloadText(page, "demand_shaver_report.json");
    await page.setOfflineMode(true);
    await review(page, savedPurchase);
    assert.equal(await downloadText(page, "capex_audit_report.json"), savedPurchase);
    assert.equal(await page.$('a[download="purchase.json"],a[download="request.json"]'), null);
    await review(page, savedStart);
    assert.equal(await downloadText(page, "demand_shaver_report.json"), savedStart);
    assert.match(await page.$eval("#result", el => el.innerText), /Scheduled 07:00[\s\S]*Start 09:10/);
    await review(page, JSON.stringify({ ...start, is_commitment: true }));
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#downloads a"), null);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("tolerance bands and container readings replay on a phone", async t => {
    const { directory, url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.setViewport({ width: 375, height: 812 });
    await page.$eval("#seconds", el => { el.value = "600"; });
    const study = async (task, file) => {
      await page.select("#study", task);
      assert.equal((await run(page, file)).kind, task);
      const folder = await page.$eval("#status", el => el.textContent.match(/Saved in (run-[\w-]+)/)[1]);
      const name = `kitchen_${task}.json`;
      const json = await downloadText(page, name);
      assert.equal(json, readFileSync(path.join(directory, folder, "report", name), "utf8"));
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
      return JSON.parse(json);
    };
    const fryer = await study("uq", "../kitchen_uq/fryer.spec.json");
    assert.equal(fryer.samples, 64);
    assert.match(await page.$eval(".tolerances", el => el.innerText), /5 min 47\.45 s[\s\S]*6 min 26 s[\s\S]*model-form/);
    const delivery = await study("delivery", "../kitchen_delivery/fries_and_drumsticks.json");
    assert.equal(delivery.items[0].containers.length, 3);
    await page.click(".delivery summary");
    const result = () => page.$eval(".delivery details", el => el.innerText);
    assert.match(await result(), /0\.887 min[\s\S]*1\.171 min[\s\S]*Centre 102\.365 °C/);
    await page.focus(".delivery input");
    await page.keyboard.press("ArrowRight");
    assert.match(await result(), /Minute 1[\s\S]*Centre 56\.77 °C[\s\S]*margin 4\.503 K/);
    await page.setOfflineMode(true);
    await review(page, JSON.stringify(delivery));
    assert.equal(await page.$eval(".delivery", el => el.querySelectorAll("input").length), 6);
    delivery.items[0].containers[0].trace.centre_c.pop();
    await review(page, JSON.stringify(delivery));
    assert.ok(await page.$("#status.bad"));
    const row = fryer.results[0];
    row.band_withheld = "Beyond the sampled domain";
    delete row.p05;
    await review(page, JSON.stringify(fryer));
    assert.match(await page.$eval(".tolerances", el => el.innerText), /Range withheld · Beyond the sampled domain/);
    assert.doesNotMatch(await page.$eval(".tolerances", el => el.innerText), /5 min 47\.45 s/);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("batch yield shows when removing the broiler rules out every option", async t => {
    const { url, directory } = await nativePreview(t);
    const { page } = await open(t, { url, mobile: true });
    await page.select("#study", "yield");
    await page.$eval("#seconds", el => { el.value = 600; });
    const file = "../kitchen_cook_yield/chicken_breasts.json";
    const original = readFileSync(path.resolve(FIXTURES, file), "utf8");
    const request = "batch.request.json", report = "kitchen_cook_yield.json";
    const calculate = async () => {
      await page.waitForSelector("#run:enabled");
      await page.click("#run");
      await page.waitForSelector('body[data-kind="yield"], #status.bad', { timeout: 630_000 });
      const msg = await page.$eval("#status", el => el.textContent);
      assert.match(msg, /Saved in run-/);
      const folder = path.join(directory, msg.match(/Saved in (run-[\w-]+)/)[1]);
      const text = await downloadText(page, report);
      assert.equal(text, readFileSync(path.join(folder, "report", report), "utf8"));
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
      return JSON.parse(text);
    };
    await (await page.$("#request")).uploadFile(path.resolve(FIXTURES, file));
    const full = await calculate();
    assert.equal(await downloadText(page, request), original);
    assert.ok(full.recommended.stages.some(s => s.mode === "broil"));
    assert.match(await page.$eval("#result", el => el.innerText), /Check available equipment.*broil/);
    await page.click("#no-finish");
    assert.equal(await page.$("body[data-kind], #downloads a"), null);
    const limited = await calculate();
    const expected = JSON.parse(original);
    expected.search.finish = [];
    assert.deepEqual(JSON.parse(await downloadText(page, request)), expected);
    assert.deepEqual(limited.current, full.current);
    assert.equal(limited.recommended, null);
    assert.equal(limited.savings_usd_per_batch, null);
    assert.match(await page.$eval("#result", el => el.innerText), /No program met all constraints/);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("native motion follows the recorded rack and reopens without a solver", async t => {
    const { url, directory } = await nativePreview(t);
    const { page } = await open(t, { url, mobile: true });
    await page.select("#study", "motion");
    const file = "../kitchen_motion/speed_rack.json";
    assert.equal((await run(page, file)).kind, "motion");
    const name = "sim_replay.v2.json", text = await downloadText(page, name);
    const folder = await page.$eval("#status", el => el.textContent.match(/Saved in (run-[\w-]+)/)[1]);
    assert.equal(text, readFileSync(path.join(directory, folder, "report", name), "utf8"));
    const replay = JSON.parse(text), last = replay.frames.at(-1);
    assert.ok(last.racks[0].x_mm > replay.frames[0].racks[0].x_mm + 3000);
    await page.waitForSelector(".crew .fixtures rect title");
    await page.$eval(".crew input[type=range]", el => { el.value = el.max; el.dispatchEvent(new Event("input")); });
    const view = await page.$eval(".crew", el => el.innerText);
    assert.ok(view.includes(last.t_ms / 1000 + " s") && view.includes(last.racks[0].x_mm + ", " + last.racks[0].y_mm + " mm"));
    assert.match(view, /speed_rack_1[\s\S]*18 pans/);
    assert.doesNotMatch(view, /0 delays|Jump to a delay/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    const offline = (await open(t)).page;
    await offline.setOfflineMode(true);
    await review(offline, [["scene.json", readFileSync(path.resolve(FIXTURES, file), "utf8")], [name, text]]);
    await offline.waitForSelector(".crew .fixtures rect title");
    assert.equal(await downloadText(offline, name), text);
    replay.frames[1].t_ms = replay.frames[0].t_ms;
    await review(offline, JSON.stringify(replay));
    assert.match(await offline.$eval("#status.bad", el => el.innerText), /kitchen-motion recording/);
    assert.equal(await offline.$(".crew"), null);
  });

  if (process.env.FSIM_NATIVE_BIN) await test("native service runs keep the room, jobs and ticket queues distinct", async t => {
    const { url } = await nativePreview(t);
    const { page } = await open(t, { url });
    await page.setViewport({ width: 375, height: 812 });
    await page.$eval("#seconds", el => { el.value = 600; });
    await page.select("#study", "crew");
    assert.equal((await run(page, "../kitchen_spatial/morning_prep.json")).kind, "crew");
    const prep = JSON.parse(await downloadText(page, "crew_report.json"));
    assert.ok(await page.$("#elapsed[hidden]"));
    assert.equal(await page.$('a[download="crew.request.json"]'), null);
    assert.equal(prep.runs[0].jobs_done, 122);
    assert.equal(prep.runs[0].last_job_done_s - prep.runs.find(r => r.run === "one more grill").last_job_done_s, 103);
    const replay = JSON.parse(await downloadText(page, "sim_replay.v1.json"));
    assert.equal(replay.scenario_id, prep.assembly_id);
    await page.waitForSelector(".crew .fixtures rect title");
    const grid = JSON.parse(await downloadText(page, "congestion_contour.v1.json"));
    assert.equal(grid.conflict_counts.reduce((sum, n) => sum + n * replay.dt_ms, 0), prep.runs[0].in_the_way_s * 1000);
    assert.ok(await page.$(".crew .congestion rect"));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    await page.select("#study", "rush");
    assert.equal(await page.$("body[data-kind], #downloads a, .crew"), null);
    await page.$eval("#seconds", el => { el.value = 1200; });
    const select = (key, file) => page.$("#" + key).then(input => input.uploadFile(path.join(FIXTURES, "../kitchen_rush", file)));
    const lunch = JSON.parse(readFileSync(path.join(FIXTURES, "../kitchen_rush/mall_lunch.request.json"), "utf8"));
    await select("request", "mall_lunch.request.json");
    await select("tickets", "mall_lunch.tickets.csv");
    await select("routes", "menu_routes.json");
    const solve = async kind => {
      await page.click("#run");
      await page.waitForSelector("body[data-kind], #status.bad", { timeout: 1_230_000 });
      assert.equal(await page.$eval("body", el => el.dataset.kind), kind, await page.$eval("#status", el => el.textContent));
    };
    await solve("rush");
    const rush = JSON.parse(await downloadText(page, "kitchen_rush.json"));
    assert.deepEqual([rush.tickets.completed, rush.tickets.p90_min], [140, 6.55]);
    await page.select("#study", "crew");
    await solve("crew");
    const staff = JSON.parse(await downloadText(page, "crew_report.json"));
    assert.equal(staff.runs[0].tickets.done, rush.tickets.completed);
    assert.deepEqual(JSON.parse(await page.$eval("#request", el => el.files[0].text())), lunch);
    lunch.operation.crew = { tickets: "mall_lunch.tickets.csv", routes: "menu_routes.json" };
    assert.deepEqual(JSON.parse(await downloadText(page, "crew.request.json")), lunch);
    assert.equal(await page.$('a[download="kitchen_rush.json"]'), null);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    await page.select("#study", "");
    assert.equal(await page.$eval("#seconds", el => el.validity.rangeOverflow), true);
    lunch.operation.crew.tickets = "../mall_lunch.tickets.csv";
    const post = await fetch(url + "/api/kitchen-run", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Kitchen-Run": "1", Origin: url },
      body: JSON.stringify({ task: "crew", request: JSON.stringify(lunch), tickets: { name: lunch.operation.crew.tickets, text: "order" },
        routes: { name: "menu_routes.json", text: JSON.stringify({ schema: "frankensim-kitchen-menu-routes-v1" }) } }),
    });
    assert.equal(post.status, 422);
    assert.match((await post.json()).error, /plain filenames/);
  });
  await test("the offline copy starts disconnected, cancels and replays the native comparison", async (t) => {
    const { page: preview } = await open(t);
    const url = await preview.$eval("#offline-copy:not([hidden]) a", link => link.href);
    const response = await fetch(url);
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-disposition"), /attachment; filename="kitchen-offline.html"/);
    const offlineFile = path.join(mkdtempSync(path.join(tmpdir(), "kitchen-copy-")), "kitchen-offline.html");
    writeFileSync(offlineFile, new Uint8Array(await response.arrayBuffer()), { flag: "wx" });
    requests.length = 0;
    const { page } = await open(t, { offlineFile });
    assert.ok(await page.$("#offline-copy[hidden]"));
    const select = async id => {
      await page.click(id);
      await page.waitForSelector(id + ":enabled");
      await page.waitForSelector("#run:enabled");
    };
    await select("#fryer-example");
    await page.click("#run");
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Running…");
    await page.click("#cancel");
    await page.waitForSelector("#run:enabled");
    assert.equal(await page.$("#downloads a, #result > *"), null);
    await select("#fan-example");
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    const digest = async name => createHash("sha256").update(await downloadText(page, name)).digest("hex");
    assert.equal(await digest("kitchen_run.json"), parity.cases.mall_fan_400.kitchen_run_sha256);
    await select("#example");
    const name = "commissary_catering_3200";
    const reference = parity.cases[name];
    assert.equal(await digest(name + ".request.json"), reference.request_sha256);
    const changes = await downloadText(page, name + ".changes.json");
    assert.equal(createHash("sha256").update(changes).digest("hex"), reference.changes_sha256);
    await page.click("#run");
    await page.waitForSelector('body[data-kind="whatif"]');
    assert.equal(await digest("kitchen_whatif.json"), reference.kitchen_whatif_sha256);
    assert.equal(await digest("report.html"), reference.report_html_sha256);
    await page.click("#clear-changes");
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.equal(await digest("kitchen_run.json"), reference.kitchen_run_sha256);
    await replayChanges(page, changes);
    assert.equal(await digest("report.html"), reference.report_html_sha256);
    await page.click("#examples summary");
    const choices = await page.$$eval("#kitchen-choice option", options => options.map(o => o.value));
    assert.deepEqual(choices.sort(), Object.keys(parity.cases).sort());
    for (const item of choices) {
      await page.select("#kitchen-choice", item);
      await select("#load-comparison");
      assert.equal(await digest(item + ".request.json"), parity.cases[item].request_sha256);
      assert.equal(await digest(item + ".changes.json"), parity.cases[item].changes_sha256);
    }
    await page.select("#kitchen-choice", "fast_casual_1100");
    await select("#load-kitchen");
    assert.equal(await page.$eval("#changes", input => input.files.length), 0);
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.equal(await digest("kitchen_run.json"), parity.cases.fast_casual_1100.kitchen_run_sha256);
    assert.deepEqual(requests, []);
  });
  await test("monthly bill on a phone matches the native option and replays offline", async (t) => {
    const { page, engineMs, readyMs } = await open(t, { mobile: true });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    console.log(`case=try-your-kitchen viewport=375x812 cpu=4x engine_load_ms=${engineMs} page_ready_ms=${readyMs} overflow_px=${overflow}`);
    assert.ok(overflow <= 0, `horizontal overflow ${overflow}px`);
    await page.click("#example");
    await page.waitForSelector("#run:not([disabled])");
    await page.click("#run");
    await page.waitForSelector('body[data-kind="whatif"]');
    const example = await page.$eval("#result iframe", (f) => f.srcdoc);
    assert.equal(createHash("sha256").update(example).digest("hex"), parity.cases.commissary_catering_3200.report_html_sha256);
    const reference = await downloadText(page, "kitchen_whatif.json");
    assert.equal(createHash("sha256").update(reference).digest("hex"), parity.cases.commissary_catering_3200.kitchen_whatif_sha256);
    requests.length = 0;
    await page.click("#clear-changes");
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.ok(await page.$("#bill-editor"), "a priced request can be edited without a second file");
    const original = await downloadText(page, "kitchen_run.json");
    const { bill: originalBill } = JSON.parse(original);
    const month = originalBill.month;
    const peakDay = originalBill.day_types.find((d) => d.day_type === month.peak_day_type);
    const peak = await page.$eval("#peak-load summary", (el) => el.innerText);
    assert.ok(peak.includes(month.peak_day_type) && peak.includes(peakDay.peak_window_end), peak);
    await page.click("#peak-load summary");
    const sources = await page.$$eval("#peak-load li", (rows) => rows.map((item) => item.innerText));
    const contributions = month.peak_attribution.toSorted((a, b) => b.kw - a.kw);
    assert.equal(sources.length, contributions.length);
    for (const [i, { fixture_id, basis, kw }] of contributions.entries()) {
      assert.ok(sources[i].includes(fixture_id) && sources[i].includes(basis) && sources[i].includes(kw + " kW"), sources[i]);
    }
    console.log("case=peak-load day=%s end=%s leading_fixture=%s load_kw=%d", month.peak_day_type, peakDay.peak_window_end,
      contributions[0].fixture_id, contributions[0].kw);
    assert.ok(await page.$("#compare:disabled"));
    await page.$eval('#bill-editor input[name="demand_per_kw_month"]', (input) => input.select());
    await page.keyboard.type("25");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const changes = await billChanges(page);
    const fixture = JSON.parse(readFileSync(path.join(FIXTURES, "commissary_catering_3200.changes.json"), "utf8"));
    assert.deepEqual(changes.ops, fixture.options[0].ops, "only the changed rate is sent");
    const adjusted = await downloadText(page, "kitchen_whatif.json");
    const option = JSON.parse(adjusted).options[0];
    const expected = JSON.parse(reference).options[0];
    assert.equal(option.request_blake3, expected.request_blake3);
    assert.deepEqual(option.objective, expected.objective);
    const amounts = await page.$$eval("#bill-status strong", (cells) => cells.map((cell) => cell.innerText));
    assert.deepEqual(amounts, ["4640.561 USD", "5308.748 USD", "+668.187 USD"]);
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    assert.equal(await page.$eval("#bill-comparison iframe", (f) => f.getAttribute("sandbox")), "");
    const report = await downloadText(page, "report.html");
    assert.equal(await page.$eval("#bill-comparison iframe", (f) => f.srcdoc), report);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    // Feed the exact download back through the ordinary file path.
    await replayChanges(page, changes.text);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), adjusted);
    assert.equal(await downloadText(page, "report.html"), report);
    assert.deepEqual(requests, [], "editing and replaying the bill must stay on device");
    console.log("case=bill-editor viewport=375x812 native_option=match replay=json+html server_requests=0");
  });
  await test("monthly bill ranks two independent edits against the native commissary pair on a phone", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const id = "commissary_catering_3200";
    const fixture = JSON.parse(readFileSync(path.join(FIXTURES, id + ".changes.json"), "utf8"));
    await run(page, id + ".request.json");
    const original = await downloadText(page, "kitchen_run.json");
    assert.ok(await page.$("#option-name"), "name the first comparison before keeping it");
    await edit(page, "option_name", fixture.options[0].name);
    await edit(page, "demand_per_kw_month", "25");
    await page.click("#compare");
    await page.waitForSelector("#keep-option", { visible: true });
    await page.click("#keep-option");
    assert.equal(await page.$("#bill-comparison a"), null);
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "days.production", "20");
    await edit(page, "option_name", fixture.options[0].name);
    assert.ok(await page.$("#compare:disabled"), "two options need distinct names");
    await edit(page, "option_name", fixture.options[1].name);
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const changes = await downloadText(page, "kitchen_changes.json");
    assert.deepEqual(JSON.parse(changes), fixture, "the second plan must start from the original tariff");
    const json = await downloadText(page, "kitchen_whatif.json");
    const html = await downloadText(page, "report.html");
    const sha = (text) => createHash("sha256").update(text).digest("hex");
    assert.equal(sha(json), parity.cases[id].kitchen_whatif_sha256);
    assert.equal(sha(html), parity.cases[id].report_html_sha256);
    const { ranking, options } = JSON.parse(json);
    const rows = await page.$$eval("#bill-ranking li", (list) => list.map((e) => e.innerText));
    assert.equal(rows.length, 2);
    assert.equal(ranking[0], fixture.options[1].name);
    assert.match(rows[0], /-244\.891 USD from original/);
    assert.match(rows[1], /\+668\.187 USD from original/);
    for (const { name, objective, rank } of options) {
      assert.ok(rows[rank - 1].includes(name) && rows[rank - 1].includes(objective.after + " USD"), rows);
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    await page.click("#bill-editor button[type=reset]");
    assert.equal(await page.$("#bill-ranking"), null);
    await edit(page, "fixed_per_month", "42");
    await page.click("#compare");
    await page.waitForSelector("#keep-option");
    assert.equal((await billChanges(page)).ops.length, 1);
    await page.click("#keep-option");
    await run(page, "mall_qsr_400.request.json");
    assert.ok(await page.$("#kept-option[hidden]"), "a new kitchen drops the previous option");
    await run(page, id + ".request.json");
    await replayChanges(page, changes);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), json);
    assert.equal(await downloadText(page, "report.html"), html);
    assert.deepEqual(requests, []);
    console.log("case=bill-ranking first=%s native=json+html replay=match server_requests=0", ranking[0]);
  });
  // G3. Prices must not change the physical ranking of the same two schedules.
  for (const [priced, title] of [
    [true, "ranking by emissions reverses the cheapest plan and peak demand selects the later oven"],
    [false, "without a tariff, peak demand and emissions still rank the same plans"],
  ]) await test(title, async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "commissary_catering_3200.request.json"), "utf8"));
    if (!priced) delete request.operation.tariff;
    await dropRequest(page, request);
    const carbon = "bill.carbon.total_kg_per_month";
    const peak = "bill.month.peak_15min_kw";
    const chosen = () => page.$eval("#rank-by", select => select.value);
    const initial = priced ? "bill.month.total_cost" : "";
    assert.equal(await chosen(), initial);
    if (!priced) {
      assert.equal(await page.$('#rank-by option[value="bill.month.total_cost"]'), null);
      await edit(page, "currency", "CA");
      await edit(page, "energy_per_kwh", "12");
      assert.ok(await page.$('#bill-editor input[name="days.production"]:disabled'));
    }
    await page.select("#rank-by", carbon);
    assert.ok(await page.$("#compare:disabled"), "choosing a metric alone does not make a plan");
    if (!priced) {
      assert.ok(await page.$('#bill-editor input[name="currency"]:disabled'));
      assert.ok(await page.$('#bill-editor input[name="days.production"]:enabled'));
      assert.ok(await page.$("#load-shifts:not([hidden])"));
    }
    await edit(page, "option_name", "Later oven");
    await edit(page, "shift.combi-rollin-1", "120");
    await page.click("#compare");
    await page.waitForSelector("#keep-option");
    assert.deepEqual(await page.$$eval("#bill-status strong", list => list.map(el => el.innerText)), ["9178.759 kg", "9178.759 kg", "0 kg"]);
    await page.click("#keep-option");
    assert.equal(await chosen(), carbon);
    await edit(page, "option_name", "Short month");
    await edit(page, "days.production", "21");
    const rows = () => page.$$eval("#bill-ranking li", list => list.map(el => el.innerText));
    await page.click("#compare");
    await page.waitForSelector("#bill-ranking");
    assert.match((await rows())[0], /Short month[\s\S]*-417\.217 kg[\s\S]*8761\.542 kg/);
    assert.match((await rows())[1], /Later oven[\s\S]*0 kg from original/);
    const changes = await downloadText(page, "kitchen_changes.json");
    const result = await downloadText(page, "kitchen_whatif.json");
    assert.equal(JSON.parse(changes).objective.metric, carbon);
    assert.equal(JSON.parse(result).ranking[0], "Short month");
    const comparison = await page.$eval("#bill-comparison", el => el.innerText);
    if (priced) assert.match(comparison, /4426\.289 USD/);
    else {
      assert.doesNotMatch(comparison, /USD|CAD|null|undefined/);
      assert.doesNotMatch(changes, /tariff|currency|energy_per_kwh/);
      assert.equal(await page.$('a[download="priced_request.json"]'), null);
      await reportDigests(page, carbon);
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    const goals = [[peak, "89.778 kW"]];
    if (priced) goals.push(["bill.month.total_cost", "4426.289 USD"]);
    for (const [metric, value] of goals) {
      await page.select("#rank-by", metric);
      assert.equal(await page.$("#bill-ranking, #bill-comparison a"), null);
      await page.click("#compare");
      await page.waitForSelector("#bill-ranking");
      const [first] = await rows();
      assert.ok(first.includes("Later oven") && first.includes(value), first);
      assert.equal(JSON.parse(await downloadText(page, "kitchen_changes.json")).objective.metric, metric);
      if (!priced) await reportDigests(page, peak);
    }
    if (!priced) {
      await page.select("#rank-by", "");
      assert.equal(await page.$("#bill-ranking, #bill-comparison a"), null);
      assert.ok(await page.$("#compare:disabled"));
      assert.equal(await page.$eval('input[name="currency"]', el => el.value), "CA");
      assert.equal(await page.$eval('input[name="energy_per_kwh"]', el => el.value), "12");
    }
    await page.select("#rank-by", peak);
    await page.click("#bill-editor button[type=reset]");
    assert.equal(await chosen(), initial);
    assert.ok(await page.$("#kept-option[hidden]"));
    if (!priced) assert.equal(await page.$eval('input[name="energy_per_kwh"]', el => el.value), "");
    await replayChanges(page, changes);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), result);
    await page.click("#clear-changes");
    delete request.operation.carbon;
    await dropRequest(page, request);
    assert.equal(await page.$(`#rank-by option[value="${carbon}"]`), null);
    await page.setOfflineMode(true);
    await review(page, result);
    assert.match(await page.$eval("#result", el => el.innerText), /Short month · Rank 1[\s\S]*Monthly CO₂ · 9178\.759 kg → 8761\.542 kg/);
    assert.deepEqual(requests, []);
  });
  await test("moving peak loads preserves energy and matches a separately scheduled kitchen", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "commissary_catering_3200.request.json"), "utf8"));
    const duty = request.operation.schedule.day_types.production.typed_duty.fixtures;
    duty["holding-cab-1"].fill(0.25); // Continuous load, no room to move within the day.
    await dropRequest(page, request);
    const original = await downloadText(page, "kitchen_run.json");
    const base = JSON.parse(original).bill.month;
    assert.ok(await page.$("#load-shifts"), "offer shifts for typed loads at the monthly peak");
    await page.click("#load-shifts summary");
    assert.equal(await page.$('input[name="shift.holding-cab-1"], input[name="shift.booster-36kw-comm"]'), null);
    const field = "shift.combi-rollin-1";
    for (const minutes of ["1", "-345", "555"]) {
      await edit(page, field, minutes);
      assert.ok(await page.$("#compare:disabled"), `invalid offset ${minutes}`);
    }
    await edit(page, field, "120");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    // G3. Insert eight quarter-hours before this profile, removing only trailing zeroes.
    const delayed = [...Array(8).fill(0), ...duty["combi-rollin-1"].slice(0, -8)];
    const production = { typed_duty: { fixtures: { "combi-rollin-1": delayed } } };
    assert.deepEqual((await billChanges(page)).ops, [
      { op: "set_operation", patch: { schedule: { day_types: { production } } } },
    ]);
    const option = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0];
    const peak = option.metric_changes.find((m) => m.path === "bill.month.peak_15min_kw");
    assert.equal(peak.before, base.peak_15min_kw);
    assert.ok(peak.after < peak.before);
    const summary = await page.$eval("#bill-comparison", (el) => el.innerText);
    assert.ok(summary.includes(`${peak.before} kW → ${peak.after} kW`), summary);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await downloadText(page, "kitchen_run.json"), original);

    await edit(page, "shift.combi-rollin-2", "-330");
    assert.equal(await page.$("#bill-comparison a"), null);
    await edit(page, "days.production", "17");
    await edit(page, "fixed_per_month", "40");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    production.days_per_month = 17;
    production.typed_duty.fixtures["combi-rollin-2"] = [...duty["combi-rollin-2"].slice(22), ...Array(22).fill(0)];
    assert.deepEqual((await billChanges(page)).ops, [{ op: "set_operation", patch: {
      tariff: { fixed_per_month: 40 }, schedule: { day_types: { production } },
    } }]);
    await page.click("#bill-editor button[type=reset]");
    assert.ok(await page.$("#compare:disabled"));
    assert.equal(await page.$eval('input[name="shift.combi-rollin-2"]', (e) => e.value), "0");
    duty["combi-rollin-1"] = delayed;
    await dropRequest(page, request);
    const direct = JSON.parse(await downloadText(page, "kitchen_run.json")).bill.month;
    assert.equal(direct.electric_kwh, base.electric_kwh);
    assert.equal(direct.gas_therm, base.gas_therm);
    assert.equal(direct.peak_15min_kw, peak.after);
    assert.equal(direct.total_cost, option.objective.after);
    assert.deepEqual(requests, []);
    console.log("case=shift-load peak_kw=%d->%d USD=%d->%d kWh=%d therms=%d", peak.before, peak.after,
      base.total_cost, direct.total_cost, direct.electric_kwh, direct.gas_therm);
  });
  await test("saved reports reopen offline as read-only estimates and keep the original bytes", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const fixture = "commissary_catering_3200";
    await run(page, fixture + ".request.json");
    const original = await downloadText(page, "kitchen_run.json");
    const cost = JSON.parse(original).bill.month.total_cost;
    await run(page, fixture + ".request.json", fixture + ".changes.json");
    const comparison = await downloadText(page, "kitchen_whatif.json");
    const plan = JSON.parse(comparison).options[0];
    const visible = () => page.$eval("#result", el => el.innerText);
    assert.ok((await visible()).includes(plan.name));
    await review(page, original);
    assert.ok((await visible()).includes(String(cost)));
    assert.match(await visible(), /Unverified/);
    const report = JSON.parse(original);
    await page.click("#utility-loads summary");
    const loads = await page.$eval("#utility-loads", el => el.innerText);
    for (const circuit of report.circuits) {
      for (const value of [circuit.circuit_id, circuit.connected_w + " W", circuit.continuous_limit_w + " W", ...circuit.fixtures])
        assert.ok(loads.includes(value), value);
    }
    for (const header of report.gas_headers) {
      for (const value of [header.header_id, header.connected_firing_w + " W", header.capacity_w + " W", ...header.fixtures])
        assert.ok(loads.includes(value), value);
    }
    assert.ok(loads.includes(report.service.headroom_w + " W"));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.equal(await page.$("#bill-editor, iframe"), null);
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    const partial = JSON.stringify({ ...report, bill: null, schema: "frankensim.kitchen_run.partial.v1", not_run: ["schedule", "tariff"] });
    await review(page, partial);
    assert.match(await visible(), /Incomplete estimate.*schedule, tariff/);
    assert.equal(await page.$("#bill-editor, #second-report, iframe"), null);
    assert.equal(await downloadText(page, "kitchen_run.partial.json"), partial);
    const unfinished = { ...JSON.parse(comparison), schema: "frankensim.kitchen_whatif.partial.v1", options: [plan], not_run: ["Slower option"] };
    await review(page, JSON.stringify(unfinished));
    assert.match(await visible(), /Slower option[\s\S]*No overall ranking/);
    assert.doesNotMatch(await visible(), /Rank \d/);
    await review(page, JSON.stringify({ ...unfinished, not_run: [] }));
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#result *, #downloads a"), null);
    await review(page, JSON.stringify({ ...report, service:null, circuits:[], gas_headers:[] }));
    assert.equal(await page.$("#utility-loads"), null);
    await review(page, comparison);
    assert.ok((await visible()).includes(`${plan.name} · Rank ${plan.rank}`));
    assert.match(await visible(), /Monthly cost/);
    assert.ok((await visible()).includes(String(plan.objective.after)));
    assert.equal(await page.$("#bill-editor, iframe"), null);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), comparison);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0);
    await review(page, JSON.stringify({ ...JSON.parse(original), is_commitment: true }));
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#result *, #downloads a"), null);
    await page.click("#run");
    await page.waitForSelector('body[data-kind="whatif"]');
    assert.equal(await downloadText(page, "kitchen_whatif.json"), comparison);
    await replayChanges(page, JSON.stringify({
      schema: "frankensim.kitchen_changes.v1", objective: { metric: "bill.month.total_cost" },
      options: [{ name: "Rates withheld", ops: [{ op: "set_operation", patch: { tariff: null } }] }],
    }));
    const unpriced = await downloadText(page, "kitchen_whatif.json");
    assert.equal(JSON.parse(unpriced).options[0].objective.after, null);
    assert.match(await visible(), /Monthly cost .*→ Unavailable/);
    assert.doesNotMatch(await visible(), /Rank 1/);
    // A local copy of the page must also work with neither an engine nor a server.
    await page.setOfflineMode(true);
    await page.goto(new URL("../public/live/try-your-kitchen.html", import.meta.url).href);
    assert.equal(await page.$("#run:not([hidden])"), null);
    await review(page, original);
    const { day_types, currency } = JSON.parse(original).bill;
    const days = day_types.filter(day => day.appliances?.length);
    const panels = await page.$$(".appliance-day");
    assert.ok(days.length > 0);
    assert.equal(panels.length, days.length);
    for (const [i, day] of days.entries()) {
      const panel = panels[i];
      await (await panel.$("summary")).click();
      const title = await panel.$eval("summary", el => el.innerText);
      assert.ok(title.includes(day.day_type) && title.includes(day.days_per_month + " days"), title);
      assert.ok((await panel.$eval("p", el => el.innerText)).includes(day.peak_window_end));
      const rows = await panel.$$eval("li", items => items.map(item => item.innerText));
      assert.equal(rows.length, day.appliances.length);
      for (const [j, a] of day.appliances.entries()) {
        for (const value of [a.fixture_id, a.basis, a.electric_kwh + " kWh", a.gas_therm + " therms",
          a.peak_share_kw + " kW", a.energy_cost + " " + currency]) assert.ok(rows[j].includes(value), rows[j]);
      }
    }
    // Saved files can include newer appliance results than the installed engine.
    const appliances = [
      { fixture_id: "kettle", units: 2, batches: [{ kg: 130, filled_s: 27000, emptied_s: 41400, heat_up_s: 2685, heat_up_kwh: 13.425, water_lost_kg: 0 },
        { kg: 65, filled_s: 50400, emptied_s: 86400, heat_up_s: null }] },
      { fixture_id: "booster", draws: { count: 160, below_180f: 0, coldest_out_k: 356.192, water_kg: 793.6 } },
      { fixture_id: "lamp", held: [{ food: "chicken", placed_s: 43200, taken_s: 43800, centre_k: 337.934, water_lost: 0.023 }] },
      { fixture_id: "bath", cooked: [{ food: "fish", centre_at_bath_after_s: 135, known_gap: "Centre temperature lags" }] },
      { fixture_id: "microwave", reheated: [{ food: "soup", mean_k: 350, in_s: 1, out_s: 180.9999,
        absorbed_kwh: .025, coldest_k: null, known_gap: "No cold spot estimate" }] },
    ].map(row => ({ ...row, basis: "ungraded" }));
    const newer = JSON.stringify({ ...report, bill: { ...report.bill, day_types: [{ ...days[0], appliances }] } });
    await review(page, newer);
    await page.click(".appliance-day summary");
    for (const link of await page.$$(".servings summary")) await link.click();
    const results = await visible();
    assert.match(results, /2 batches per unit[\s\S]*Heat-up 44 min 45 s · 13\.425 kWh to heat · Water lost 0 kg[\s\S]*Heat-up time unavailable/);
    assert.match(results, /160 rinses[\s\S]*793\.6 kg drawn · Coldest draw mean 181\.5 °F · 0 below 180 °F/);
    assert.match(results, /chicken · Held 10 min · Centre 148\.6 °F · Water lost 2\.3%/);
    assert.match(results, /Placed at 12:00 · Taken at 12:10/);
    assert.match(results, /Filled at 07:30 · Emptied at 11:30[\s\S]*Emptied at 24:00/);
    assert.match(results, /Loaded at 00:00:01 · Removed at 00:03:01/);
    assert.match(results, /fish · Centre near bath setting after 2 min 15 s[\s\S]*Centre temperature lags/);
    assert.match(results, /soup · 0\.025 kWh absorbed · Time in appliance 3 min · Mean 170\.3 °F[\s\S]*No cold spot estimate/);
    assert.doesNotMatch(results, /Coldest 0|NaN|undefined|null/);
    assert.equal(await downloadText(page, "kitchen_run.json"), newer);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0);
    const next = JSON.parse(newer);
    const other = next.bill.day_types[0].appliances;
    other[0].batches[1].heat_up_s = 1900;
    other[0].batches[0].filled_s = 0;
    other[0].batches[1].emptied_s = null;
    other[1].draws.below_180f = 159;
    other.reverse();
    next.bill.currency = "EUR";
    await selectEstimate(page, "#second-report", JSON.stringify(next));
    await page.waitForSelector("#saved-comparison a");
    const compared = await page.$eval("#saved-comparison", el => el.innerText);
    assert.match(compared, /Rinses below 180 °F\s+0\s+159/);
    assert.match(compared, /Heat-up time\s+Unavailable\s+31 min 40 s/);
    assert.match(compared, /Filled at\s+07:30\s+00:00/);
    assert.match(compared, /Emptied at\s+24:00\s+Unavailable/);
    assert.match(compared, /Costs are omitted/);
    assert.doesNotMatch(compared, /Monthly cost|daily energy cost/i);
    assert.equal(await downloadText(page, "second_kitchen_run.json"), JSON.stringify(next));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0);
    await selectEstimate(page, "#second-report", JSON.stringify({ ...next, assembly_id: "other kitchen" }));
    await page.waitForFunction(() => document.querySelector(".compare-files").innerText.includes("Could not compare"));
    assert.equal(await page.$("#saved-comparison a, #saved-comparison table"), null);
    assert.equal(await downloadText(page, "kitchen_run.json"), newer);
    await page.click(".compare-files button");
    assert.equal(await page.$eval("#second-report", el => el.files.length), 0);
    await review(page, [["before.json", newer], ["after.json", JSON.stringify(next)]]);
    assert.match(await page.$eval(".compare-files", el => el.innerText), /First · before\.json\s+Second · after\.json/);
    assert.equal(await page.$eval("#saved-comparison", el => el.innerText), compared);
    assert.equal(await downloadText(page, "kitchen_run.json"), newer);
    assert.equal(await downloadText(page, "second_kitchen_run.json"), JSON.stringify(next));
    await review(page, [["run.json", newer], ["comparison.json", comparison]]);
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#downloads a, .compare-files"), null);
    const fixturePath = "bill.day_types[open].appliances[booster].draws.";
    const objective = { metric: fixturePath + "below_180f", unit: "count" };
    const option = { ...plan, objective: { before: 0, after: 12 }, metric_changes: [
      { path: fixturePath + "coldest_out_k", unit: "K", before: 356.192, after: 345, basis: "ungraded, per unit" },
      { path: "bill.day_types[open].appliances[kettle].batches[2].heat_up_s", unit: "s", before: 780, after: null },
      { path: "bill.day_types[open].appliances[kettle].batches[1].filled_s", unit: "s", before: 27000, after: 28803.5 },
    ] };
    await review(page, JSON.stringify({ ...JSON.parse(comparison), objective, options: [option] }));
    const changes = await visible();
    assert.match(changes, /Rinses below 180 °F · booster · open · 0 → 12/);
    assert.match(changes, /Coldest draw mean[\s\S]*Original 181\.5 °F · ungraded, per unit[\s\S]*161\.3 °F/);
    assert.match(changes, /batch 2 · Original 13 min[\s\S]*Unavailable/);
    assert.match(changes, /Filled at[\s\S]*batch 1 · Original 07:30[\s\S]*08:00:03\.5/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), 0);
    await review(page, comparison);
    assert.ok((await visible()).includes(plan.name));
    assert.equal(await downloadText(page, "kitchen_whatif.json"), comparison);
    assert.equal(await page.$("#bill-editor, iframe"), null);
    await review(page, unpriced);
    assert.match(await visible(), /Monthly cost .*→ Unavailable/);
    assert.doesNotMatch(await visible(), /Rank 1/);
    assert.deepEqual(requests, []);
  });
  await test("standalone appliances keep their footprint, stated fronts and saved assumptions", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const fryer = path.resolve(HERE, "../../../data/kitchens/descriptions/commercial-deep-fryers/f1361_electric_fryer_17kw_50lb.fsim");
    await (await page.$("#request")).uploadFile(fryer);
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.match(await page.$eval("#status", e => e.innerText),
      /Observatory.*Run assembly → Open \.fsim….*frankensim run <file\.fsim>.*\.fsim\.json/);
    assert.equal(await page.$("#downloads a, #result *"), null);
    assert.deepEqual(requests, []);
    const input = JSON.parse(readFileSync(path.resolve(HERE,
      "../../../data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json"), "utf8"));
    const result = await dropRequest(page, input);
    assert.match(result, /fryer-gas-50lb \+y/);
    assert.match(result, /Connected electrical load · 34 kW/);
    const report = await downloadText(page, "kitchen_run.json");
    const request = JSON.parse(await downloadText(page, "kitchen_request.json"));
    assert.deepEqual(request.assembly.fixtures[0], { ...input.fixtures[0], front_facing: "+y", x_mm: 1594, y_mm: 1464 });
    await review(page, report);
    assert.match(await page.$eval("#result", el => el.innerText), /Assumed · .*fryer-gas-50lb \+y/);
    await dropRequest(page, request);
    assert.equal(await page.$('a[download="kitchen_request.json"]'), null);
    const { assumed, ...screen } = JSON.parse(report);
    assert.deepEqual(JSON.parse(await downloadText(page, "kitchen_run.json")), screen);

    input.fixtures[0].front_facing = "-x";
    input.fixtures[1].y_mm = 5200;
    await dropRequest(page, input);
    const { fixtures } = JSON.parse(await downloadText(page, "kitchen_request.json")).assembly;
    assert.deepEqual(fixtures[0], input.fixtures[0]);
    assert.deepEqual(fixtures[1], { ...input.fixtures[1], front_facing: "-y" });
    delete input.fixtures[0].rated_power_w;
    await selectEstimate(page, "#request", JSON.stringify(input));
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.match(await page.$eval("#status", e => e.innerText), /fryer-gas-50lb.*rated_power_w/);
    assert.equal(await page.$("#downloads a, #result *"), null);
    assert.deepEqual(requests, []);
  });

  await test("recipes show the food at each step and a worker cannot silently drop the batch", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const fixture = path.join(FIXTURES, "../kitchen_recipe/fries.json");
    const request = JSON.parse(readFileSync(fixture, "utf8"));
    const base = { ...request, operation: { ...request.operation } };
    delete base.operation.recipe;
    await dropRequest(page, base);
    const report = JSON.parse(await downloadText(page, "kitchen_run.json"));
    // A shortened saved result from the native fries example. The last step's
    // food mass excludes the surface oil already counted at serving.
    report.recipe = { took_s: 1920, batches: [{
      batch_id: "potatoes", known_gap: "Ungraded <batch>",
      served: { took_s: 720, weight_kg: 0.435032, surface_oil_kg: 0.012513, core_k: 319.682 },
      steps: [{ step: "transfer", from_s: 1900, to_s: 1920, before: { mass_kg: 0.423853 }, after: { mass_kg: 0.42252 } }],
    }] };
    await review(page, JSON.stringify(report));
    await page.click(".recipe details summary");
    const text = await page.$eval(".recipe", el => el.innerText);
    assert.match(text, /Recipe time 32 min[\s\S]*Ungraded <batch>[\s\S]*12 min/);
    assert.match(text, /0\.435032 kg[\s\S]*115\.8 °F[\s\S]*Unavailable[\s\S]*0\.012513 kg/);
    assert.match(text, /transfer[\s\S]*20 s[\s\S]*Start 0\.423853 kg[\s\S]*0\.42252 kg/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);

    const runRecipe = async (input, patch) => {
      await selectEstimate(page, "#request", JSON.stringify(input));
      if (patch) await selectEstimate(page, "#changes", JSON.stringify({ schema: "frankensim.kitchen_changes.v1",
        options: [{ name: "Fry", ops: [{ op: "set_operation", patch }] }] }));
      await page.click("#run");
      await page.waitForSelector("body[data-kind], #status.bad", { timeout: 120_000 });
      if (await page.$("#status.bad")) {
        assert.match(await page.$eval("#status", s => s.textContent), /no recipe result.*kitchen-run/);
        assert.equal(await page.$("#downloads a, #result iframe, .recipe"), null);
      } else if (patch) {
        assert.ok(await page.$('ul[aria-label="Recipe changes"]'), "comparison omitted the recipe results");
      } else {
        assert.match(await page.$eval(".recipe", el => el.innerText), /potatoes[\s\S]*Serving weight/);
      }
    };
    await runRecipe(request);
    await runRecipe(request, { recipe: { models: { "fryer-twin-1": { rated_w: 14000 } } } });
    await runRecipe(base, { recipe: request.operation.recipe });
    assert.deepEqual(requests, []);
  });
  await test("rush reports keep unfinished orders and portion waits distinct from ticket time", async (t) => {
    const { page } = await open(t, { mobile: true });
    await page.setOfflineMode(true);
    requests.length = 0;
    const rush = {
      schema: "frankensim-kitchen-rush-v1", authority: "PreOperationalDesignScreen/NoRegulatoryCertification",
      evidence_color: "Estimated", service: { first_ticket: "12:00", last_ticket: "12:28", end: "12:30" },
      tickets: { count: 11, completed: 10, unfinished: 1, basis: "ungraded", p90_min: 7, p90_target_min: 8, max_min: null },
      intervals: [
        { start: "12:00", tickets: 10, unfinished: 0, p90_min: 7, binding_wait_min: 30, binding_station: "griddle" },
        { start: "12:15", tickets: 1, unfinished: 1, p90_min: null, binding_wait_min: 0, binding_station: null, p90_over_target: true },
      ],
      cooks: [], stations: [], unfinished: [{ ticket: "A11", where: "Fries (waiting for fryer)" }],
      not_computed: ["covers per hour"], achievable: { basis: "ungraded", tickets_per_hour: null, tickets_per_hour_missed: 20 },
    };
    const bytes = JSON.stringify(rush);
    await review(page, bytes);
    await page.click(".crew summary");
    const view = await page.$eval(".crew", el => el.innerText);
    assert.match(view, /10\/11 tickets completed[\s\S]*P90 7 min[\s\S]*queue did not clear[\s\S]*A11 · Fries/);
    assert.match(view, /griddle at 12:00[\s\S]*30 portion-minutes waiting[\s\S]*P90 Unavailable · Over target/);
    assert.match(view, /No passing rate reported · Missed at 20 tickets\/h/);
    assert.doesNotMatch(view, /undefined|null|NaN/);
    assert.equal(await downloadText(page, "kitchen_rush.json"), bytes);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await review(page, JSON.stringify({ ...rush, unfinished: [] }));
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#downloads a, .crew"), null);
    const lunch = JSON.parse(readFileSync(path.join(FIXTURES, "../kitchen_rush/mall_lunch.request.json")));
    lunch.operation.crew = { tickets: "mall_lunch.tickets.csv", routes: "menu_routes.json" };
    const advice = await dropRequest(page, lunch);
    assert.match(advice, /Crew movement was not simulated[\s\S]*crew_report\.json/);
    assert.match(advice, /Ticket queues were not simulated[\s\S]*kitchen_rush\.json/);
    await selectEstimate(page, "#changes", JSON.stringify({
      schema: "frankensim.kitchen_changes.v1",
      options: [{ name: "Another cook", ops: [{ op: "set_operation", patch: { rush: { cooks: { grill: 2 } } } }] }],
    }));
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.match(await page.$eval("#status", el => el.innerText), /cannot evaluate crew or rush changes/);
    assert.equal(await page.$("#downloads a, .crew"), null);
    assert.deepEqual(requests, []);
  });
  await test("an oven batch without a tariff keeps missing costs distinct from zero", async t => {
    const { page } = await open(t, { mobile: true });
    const current = { id: "current", feasible: true, why_not: [], stages: [{ mode: "dry" }], cook_min: 15,
      yield_pct: 90, loss_kg: .8, energy_kwh: 1.4, usd_cook_loss: 4, usd_energy: null, usd_oven_time: 0, usd_per_batch: 4 };
    const report = { schema: "frankensim-kitchen-cook-yield-v1", model: "porous", basis: "ungraded", evidence_color: "Estimated",
      authority: "PreOperationalDesignScreen/NoRegulatoryCertification", product: { id: "example", batch_kg: 8 },
      current, programs: [], recommended: current, recommendation_status: "current-is-best",
      objective_terms: ["cook loss", "oven time"], not_computed: ["No tariff supplied"] };
    const text = JSON.stringify(report);
    await review(page, text);
    assert.match(await page.$eval("#result", el => el.innerText), /1\.4 kWh[\s\S]*Unpriced[\s\S]*15 min[\s\S]*\$0\.00[\s\S]*No tariff supplied/);
    assert.equal(await downloadText(page, "kitchen_cook_yield.json"), text);
    const alternative = { ...current, id: "alternate", rest_min: 0, pull_core_c: 69.513, stages: [
      { mode: "combi", cavity_c: 170, steam_fraction: .35, until_core_c: 50, min: 13 },
      { mode: "broil", cavity_c: 260, irradiance_w_m2: 9000, min: 2 },
    ] };
    const selected = { ...report, programs: [alternative], recommended: alternative, recommendation_status: "recommended" };
    await review(page, JSON.stringify(selected));
    const stages = await page.$eval('[aria-label="Modeled alternative stages"]', el => el.innerText);
    assert.match(stages, /170 °C.*Steam fraction 35%.*Core at change 50 °C[\s\S]*13 min/);
    assert.match(stages, /Irradiance 9000 W\/m².*Modeled core at pull 69\.513 °C[\s\S]*2 min[\s\S]*Rest[\s\S]*0 min/);
    alternative.stages[0].min = -1;
    await review(page, JSON.stringify(selected));
    await page.waitForSelector("#status.bad");
    assert.equal(await page.$('[aria-label="Modeled alternative stages"]'), null);
    await review(page, JSON.stringify({ ...report, recommended: { ...current, feasible: false } }));
    assert.match(await page.$eval("#status.bad", el => el.innerText), /selection outcome/);
    assert.equal(await page.$("#downloads a"), null);
  });

  await test("staffing and sampled replays keep completion and conflict times distinct offline", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const assembly = "fast_casual_1100";
    const first = { run: "as planned", jobs: 122, jobs_done: 122, people: 4, last_job_done_s: 5655,
      walked_m: 842, in_the_way_times: 189, in_the_way_s: 237, each_person: [], in_the_way_at: [] };
    const extra = { ...first, run: "one more grill", people: 5, last_job_done_s: 5552, in_the_way_s: 276.75 };
    await review(page, JSON.stringify({ schema: "frankensim.kitchen_crew.v1", assembly_id: assembly,
      authority: "PreOperationalDesignScreen/NoRegulatoryCertification", assumed: ["No measured waits"],
      runs: [first, extra, { ...extra, run: "interrupted", jobs_done: 117, tickets: {
        done: 10, open: 2, done_after_closing: 1, p90_min: 7, p90_without_walking_min: 6.55,
      } }] }));
    const cards = await page.$$eval(".crew summary", items => items.map(el => el.innerText));
    assert.match(cards[1], /1 min 43 s earlier.*39\.75 s more/);
    assert.match(cards[2], /117\/122 jobs · unfinished/);
    assert.doesNotMatch(cards[2], /earlier|later/);
    await page.click(".crew details:nth-of-type(3) summary");
    assert.match(await page.$eval(".crew", el => el.innerText),
      /10 done · 2 open · 1 after closing[\s\S]*Open tickets are excluded[\s\S]*Crew simulation[\s\S]*P90 7 min[\s\S]*Ticket rush[\s\S]*P90 6\.55 min/);

    const actor = { id: "prep-1", active_task_id: "fetch vegetables", x_mm: 6983, y_mm: 5860 };
    const replay = { schema: "fldt.catering.sim_replay.v1", scenario_id: assembly, room_width_mm: 7315, room_depth_mm: 14021, dt_ms: 250,
      ergonomic_disclaimer: "PreOperationalDesignScreen/NoClinicalOrOshaCertification",
      ergonomic_evidence_color: "Color::Estimated", no_pii: true, no_video_bytes: true,
      frames: [0, 5000].map(t_ms => ({ t_ms, actors: [{ ...actor, x_mm: actor.x_mm - t_ms }] })),
      conflict_events: [{ actor_id: "prep-1", kind: "aisle_yield", duration_ms: 250, t_ms: 3000, x_mm: 4550, y_mm: 8737 }] };
    await review(page, JSON.stringify(replay));
    await page.select(".crew select", "0");
    assert.match(await page.$eval(".crew", el => el.innerText), /at 3 s for 0.25 s[\s\S]*Sample 1 of 2 · 0 s/);
    assert.deepEqual(await page.$$eval(".crew circle", ns => ns.map(c => [c.cx.baseVal.value,c.cy.baseVal.value])), [[6983,8161],[4550,5284]]);
    await page.focus(".crew input[type=range]");
    await page.keyboard.press("ArrowRight");
    assert.equal(await page.$(".crew circle[stroke]"), null);
    assert.equal(await page.$eval(".crew circle", c => c.cx.baseVal.value), 1983);
    const fixture = path.join(FIXTURES, "../kitchen_spatial/morning_prep.json");
    await (await page.$(".crew input[type=file]")).uploadFile(fixture);
    await page.waitForSelector(".floor rect title");
    assert.equal(await page.$eval(".floor rect:has(title)", r => r.x.baseVal.value), 876);
    const grid = { schema: "fldt.catering.congestion_contour.v1", scenario_id: assembly, nx: 15, ny: 29,
      cell_size_mm: 500, origin_x_mm: 0, origin_y_mm: 0, conflict_counts: Array(435).fill(0), flux_milli_agent_s_per_m2: Array(435).fill(0) };
    grid.conflict_counts[17 * 15 + 9] = 1;
    grid.flux_milli_agent_s_per_m2[434] = 12500;
    const overlay = data => page.$eval(".crew label:last-child input[type=file]", (el, data) => {
      const dt = new DataTransfer();
      dt.items.add(new File([JSON.stringify(data)], "grid.json"));
      el.files = dt.files;
      return el.onchange();
    }, data);
    await overlay(grid);
    const rect = () => page.$eval(".congestion rect", r => ["x","y","width","height"].map(k => Number(r.getAttribute(k))));
    assert.deepEqual(await rect(), [4500,5021,500,500]);
    assert.match(await page.$eval(".map-key", el => el.innerText), /0.25 s at 4500, 8500 mm/);
    await page.select(".map-mode", "occupancy");
    assert.deepEqual(await rect(), [7000,0,315,21]);
    assert.match(await page.$eval(".map-key", el => el.innerText), /12.5 person·s\/m²/);
    await overlay({ ...grid, conflict_counts: Array(435).fill(0) });
    assert.equal(await page.$(".congestion rect"), null);
    assert.match(await page.$eval(".map-key", el => el.innerText), /same run/);
    assert.ok(await page.$(".fixtures rect"));
    const group = [["waits.json", JSON.stringify(grid)], ["layout.json", readFileSync(fixture, "utf8")],
      ["shift.json", JSON.stringify(replay)]];
    await review(page, group);
    await page.waitForSelector(".fixtures rect");
    assert.deepEqual(await rect(), [4500,5021,500,500]);
    assert.equal(await downloadText(page, "sim_replay.v1.json"), JSON.stringify(replay));
    await review(page, [group[2], ["other.json", JSON.stringify({ ...grid, scenario_id: "other" })]]);
    assert.equal(await page.$(".congestion rect"), null);
    assert.match(await page.$eval(".map-key", el => el.innerText), /same run/);
    await overlay(grid);
    assert.ok(await page.$(".congestion rect"));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await review(page, JSON.stringify({ ...replay, frames: [] }));
    assert.ok(await page.$("#status.bad"));
    assert.equal(await page.$("#downloads a, .crew"), null);
    assert.deepEqual(requests, []);
  });
  await test("commissary uploads match native reports and discard stale results", async (t) => {
    const { page, engineMs } = await open(t);
    requests.length = 0;
    const name = "commissary_catering_3200";
    const r = await run(page, `${name}.request.json`, `${name}.changes.json`);
    assert.equal(r.kind, "whatif");
    const html = await page.$eval("#result iframe", (f) => f.srcdoc);
    const sandbox = await page.$eval("#result iframe", (f) => f.getAttribute("sandbox"));
    const digest = createHash("sha256").update(html).digest("hex");
    console.log(`case=try-your-kitchen viewport=1440x900 exemplar=${name} engine_load_ms=${engineMs} whatif_ms=${r.ms} report_html_sha256=${digest} native=${parity.cases[name].report_html_sha256}`);
    assert.equal(sandbox, "", "the report frame is fully sandboxed");
    assert.equal(digest, parity.cases[name].report_html_sha256, "report.html in the page equals the native binary's");
    assert.ok(html.includes("Demand charge rises to 25 USD per kW"), "the option is in the report");
    const links = await page.$$eval("#downloads a", (as) => as.map((a) => a.download));
    assert.deepEqual(links, ["kitchen_whatif.json", "report.html"]);

    // Replace the file after posting the retry, before its worker reply can arrive.
    await page.evaluate(() => new Promise((resolve) => {
      const status = document.querySelector("#status");
      const observer = new MutationObserver(() => {
        if (status.textContent !== "Running…") return;
        observer.disconnect();
        const drop = new DataTransfer();
        drop.items.add(new File(["{"], "incomplete.json"));
        document.querySelector("#changes-drop").dispatchEvent(new DragEvent("drop", { dataTransfer: drop }));
        resolve();
      });
      observer.observe(status, { childList: true });
      document.querySelector("#run").click();
    }));
    const outputs = () => page.$$eval("body[data-kind], #downloads a, #result > *", (xs) => xs.length);
    assert.equal(await outputs(), 0, "changing a file invalidates the old report and downloads");
    await page.waitForSelector("#run:not([disabled])");
    await page.click("#run");
    await page.waitForSelector("#status.bad");
    assert.equal(await outputs(), 0, "a failed request cannot leave another report on screen");
    await page.click("#clear-changes");
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.deepEqual(await page.$$eval("#downloads a", (as) => as.map((a) => a.download)), ["kitchen_run.json"]);

    const frost = "commissary_frost_3200";
    const changed = await run(page, `${frost}.request.json`, `${frost}.changes.json`);
    assert.equal(changed.kind, "whatif");
    const report = await page.$eval("#result iframe", (f) => f.srcdoc);
    assert.equal(createHash("sha256").update(report).digest("hex"), parity.cases[frost].report_html_sha256);
    assert.deepEqual(requests, [], "running uploaded files must not contact the preview server");
    console.log(`case=try-your-kitchen exemplar=${frost} whatif_ms=${changed.ms} stale_reports=0`);
  });
  await test("the pan study distinguishes the centre, warmest point, shared loads and holding", async t => {
    const { page } = await open(t);
    await page.setViewport({ width: 375, height: 812 });
    await page.click("#cooling-example");
    await page.waitForSelector("#run:enabled");
    const sample = JSON.parse(await downloadText(page, "pan-cooling.request.json"));
    assert.equal(sample.operation.cooling.containers.length, 3);
    await page.setOfflineMode(true);
    await page.click("#run");
    await page.waitForSelector(".cooling, #status.bad", { timeout: 180_000 });
    assert.equal(await page.$("#status.bad"), null, await page.$eval("#status", el => el.innerText));
    const bytes = await downloadText(page, "kitchen_run.json");
    const { cooling } = JSON.parse(bytes);
    const [openPan, covered, sheet] = cooling.runs;
    assert.ok(openPan.worst.stage1_min > openPan.core.stage1_min && covered.worst.stage1_min > openPan.worst.stage1_min);
    assert.ok(sheet.worst.stage1_min < openPan.worst.stage1_min);
    assert.equal(openPan.worst.total_min, null);
    assert.equal(sheet.passes, true);
    assert.equal(covered.passes, false);
    const read = () => page.$eval(".cooling", el => el.textContent);
    const text = await read();
    assert.ok(text.includes("Centre · " + openPan.core.stage1_min + " min"));
    assert.ok(text.includes("Warmest · " + openPan.worst.stage1_min + " min"));
    assert.ok(text.includes(-openPan.stage1_margin_min + " min over"));
    assert.ok(text.includes(sheet.total_margin_min + " min to spare"));
    assert.match(text, /No crossing recorded[\s\S]*two-pans[\s\S]*2 pans[\s\S]*Hot holding[\s\S]*Entire modeled period/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await review(page, bytes);
    assert.equal(await read(), text);
    assert.equal(await downloadText(page, "kitchen_run.json"), bytes);
    sample.operation.cooling.devices.push({ id: "walk-in", kind: "walk_in", room_id: "missing-room", air_speed_m_s: 0.5 });
    await selectEstimate(page, "#request", JSON.stringify(sample));
    await page.click("#run");
    await page.waitForSelector(".cooling, #status.bad", { timeout: 180_000 });
    assert.equal(await page.$("#status.bad"), null, await page.$eval("#status", el => el.innerText));
    const second = JSON.parse(await downloadText(page, "kitchen_run.json")).cooling;
    assert.deepEqual(second.runs, cooling.runs);
    assert.ok(second.not_computed.length);
    for (const reason of second.not_computed) assert.ok((await read()).includes("Not computed · " + reason));
  });
  await test("door time changes only the selected walk-in and reports its daily use offline", async (t) => {
    const { page } = await open(t);
    await page.setViewport({ width: 375, height: 812, isMobile: true, hasTouch: true });
    await page.setOfflineMode(true);
    const id = "commissary_frost_3200";
    await run(page, id + ".request.json");
    const saved = await downloadText(page, "kitchen_run.json");
    assert.equal(createHash("sha256").update(saved).digest("hex"), parity.cases[id].kitchen_run_sha256);
    const editor = ".door-editor";
    const time = v => page.$eval(editor + " input", (field, value) => {
      field.value = value;
      field.dispatchEvent(new Event("input", { bubbles: true }));
    }, v);
    assert.equal(await page.$eval(editor + " input", el => el.value), "10");
    await time(-1);
    assert.ok(await page.$(editor + " button:disabled"));
    await time(5);
    await page.click(editor + " button");
    await page.waitForSelector(".door-comparison iframe", { timeout: 120_000 });
    const actual = JSON.parse(await downloadText(page, "kitchen_changes.json"));
    const example = JSON.parse(readFileSync(path.join(FIXTURES, id + ".changes.json"), "utf8"));
    assert.deepEqual(actual.options[0].ops, example.options[0].ops);
    assert.deepEqual(actual.objective, example.objective);
    const result = await page.$eval(".door-day", e => e.innerText);
    assert.match(result, /2348\.004 W → 2825\.469 W/);
    assert.match(result, /32\.134 kWh/);
    assert.match(result, /4\.829 → 4\.454 USD/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 375);
    await time(7);
    assert.equal(await page.$(".door-comparison *"), null);
    const report = JSON.parse(saved);
    const frost = report.cold_rooms.rooms[0].door_discipline.days.find(d => d.variant === "as_planned").frost;
    frost.before_defrost_air_capacity_w = frost.after_defrost_air_capacity_w = null;
    await review(page, JSON.stringify(report));
    assert.match(await page.$eval(".door-day", e => e.innerText), /No completed defrost window/);
    assert.equal(await page.$(editor), null);
  });
  await test("replacing a slow solve offline lets the next kitchen run immediately", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    await page.setOfflineMode(true);
    const select = async (name) => {
      await (await page.$("#request")).uploadFile(path.join(FIXTURES, `${name}.request.json`));
      await page.waitForSelector("#run:enabled");
      await page.click("#run");
    };
    await select("commissary_models_3200");
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Running…");
    // The all-day appliance simulation is synchronous inside the worker. A
    // revision check alone still leaves the smaller job queued behind it.
    await select("mall_qsr_400");
    await page.waitForSelector('body[data-kind="run"]', { timeout: 10_000 });
    const report = await downloadText(page, "kitchen_run.json");
    assert.equal(createHash("sha256").update(report).digest("hex"), parity.cases.mall_qsr_400.kitchen_run_sha256);
    assert.equal(await page.$("#cancel:not([hidden])"), null);

    await select("commissary_models_3200");
    await page.waitForFunction(() => document.querySelector("#status").textContent === "Running…");
    await page.click("#cancel");
    await page.waitForSelector("#run:enabled");
    assert.equal(await page.$("body[data-kind], #downloads a, #result > *, #cancel:not([hidden])"), null);
    assert.equal(await page.$eval("#request", input => input.files[0].name), "commissary_models_3200.request.json");
    await select("mall_qsr_400");
    await page.waitForSelector('body[data-kind="run"]', { timeout: 10_000 });
    assert.equal(await downloadText(page, "kitchen_run.json"), report);
    assert.deepEqual(requests, []);
  });
  await test("monthly bill handles zero, reset, omitted appliances and missing tariffs", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    const name = "mall_qsr_400";
    const r = await run(page, `${name}.request.json`, null);
    assert.match(await page.$eval('[aria-label="Design flags"]', el => el.innerText), /IMC_CANOPY_OVERHANG_SHORT/);
    assert.equal(r.kind, "run");
    const sections = await page.$$eval("#result details summary", (s) => s.map((x) => x.textContent));
    console.log(`case=try-your-kitchen viewport=1440x900 exemplar=${name} run_ms=${r.ms} sections=${sections.length}`);
    for (const s of ["circuits", "bill", "service"]) assert.ok(sections.includes(s), `section ${s}`);
    const json = await page.$eval("#downloads a", async (a) => (await fetch(a.href)).text());
    assert.equal(createHash("sha256").update(json).digest("hex"), parity.cases[name].kitchen_run_sha256);
    const { bill, evidence_color, authority } = JSON.parse(json);
    const summary = await page.$eval("#result", (el) => el.innerText);
    for (const value of [evidence_color, authority, bill.basis, `${bill.month.total_cost} ${bill.currency}`,
      `${bill.month.electric_kwh} kWh`, `${bill.month.gas_therm} therms`, `${bill.month.peak_15min_kw} kW`]) {
      assert.ok(summary.includes(value), `expected visible ${value}`);
    }
    const loads = await page.$$eval(".appliance-day li", rows => rows.map(row => row.textContent));
    // Mall tariff, 15-minute duty samples. Combi: 10.8 kW × 0.25 h × (9.3 × 0.11 + 7.1 × 0.24).
    // Fryer: 35,200 W × 900 s × 16.4 / 105,505,585.262 J per therm × 1.35 USD per therm.
    assert.match(loads.find(r => r.includes("combi-6pan-1")), /44\.28 kWh.*7\.363 USD/);
    assert.match(loads.find(r => r.includes("fryer-twin-1")), /4\.924 therms.*6\.648 USD/);
    assert.doesNotMatch(loads.join(" "), /Preheat [\d.]|Steam from food/, "a duty schedule has no modeled phases");
    await edit(page, "demand_per_kw_month", "");
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "demand_per_kw_month", "0");
    await edit(page, "days.open", "32");
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "days.open", "28");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const { ops } = await billChanges(page);
    assert.deepEqual(ops, [{ op: "set_operation", patch: {
      tariff: { demand_per_kw_month: 0 }, schedule: { day_types: { open: { days_per_month: 28 } } },
    } }]);
    await edit(page, "days.open", "29");
    assert.equal(await page.$("#bill-comparison a, #result iframe"), null);
    // Reset before the worker can return, then run the next comparison.
    await page.evaluate(() => {
      document.querySelector("#compare").click();
      document.querySelector("#bill-editor button[type=reset]").click();
    });
    assert.equal(await page.$eval('input[name="days.open"]', (i) => i.value), "30");
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "days.open", "0");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const closed = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0];
    assert.equal(closed.objective.after, bill.month.fixed_cost, "an idle month leaves only the fixed charge");
    const partialLoad = JSON.parse(readFileSync(path.join(FIXTURES, `${name}.request.json`), "utf8"));
    delete partialLoad.operation.schedule.day_types.open.typed_duty.fixtures["combi-6pan-1"];
    const estimate = await dropRequest(page, partialLoad);
    assert.match(estimate, /combi-6pan-1: .*not in the bill[\s\S]*Compare monthly bills/);
    assert.doesNotMatch(await page.$eval(".appliance-day", el => el.textContent), /combi-6pan-1/);
    assert.equal(await page.$("#bill-comparison a, #result iframe"), null);
    const unpriced = JSON.parse(readFileSync(path.join(FIXTURES, `${name}.request.json`), "utf8"));
    delete unpriced.operation.tariff;
    const updated = await dropRequest(page, unpriced);
    assert.match(updated, /bill costs: needs operation\.tariff/);
    assert.doesNotMatch(updated, /priced at/i);
    assert.ok(!updated.includes(bill.currency), "no stale charge or default currency without a tariff");
    assert.ok(updated.includes(`${bill.month.electric_kwh} kWh`), "unpriced consumption remains visible");
    const daily = await page.$eval(".appliance-day", el => el.textContent);
    assert.match(daily, /combi-6pan-1.*44\.28 kWh/);
    assert.doesNotMatch(daily, /USD|null|undefined/);
    assert.ok(await page.$("#peak-load"), "physical demand is available before the tariff");
    assert.equal(await page.$("#load-shifts:not([hidden])"), null, "load shifts stay hidden while entering rates");
    assert.doesNotMatch(updated, /Exhaust fan ·/);
    assert.ok(await page.$('#bill-editor input[name="currency"]'), "a schedule without a tariff can be priced");
    assert.equal(await page.$("#bill-lines"), null);
    assert.ok(await page.$("#compare:disabled"));
    const rates = { currency: "CAD", fixed_per_month: 0, energy_per_kwh: 0.18, gas_per_therm: 1.13, demand_per_kw_month: 12 };
    for (const [name, value] of Object.entries(rates)) {
      assert.ok(await page.$("#compare:disabled"), "every rate must be supplied, even zero");
      await edit(page, name, String(value));
    }
    await edit(page, "currency", "CA");
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "currency", "CAD");
    await page.evaluate(() => {
      document.querySelector("#compare").click();
      document.querySelector("#bill-editor button[type=reset]").click();
    });
    assert.equal(await page.$eval('#bill-editor input[name="currency"]', (e) => e.value), "");
    assert.equal(await page.$('a[download="priced_request.json"]'), null);
    for (const [key, value] of Object.entries(rates)) await edit(page, key, String(value));
    await page.click("#compare");
    await page.waitForSelector('a[download="priced_request.json"]');
    const saved = JSON.parse(await downloadText(page, "priced_request.json"));
    assert.deepEqual(saved, { ...unpriced, operation: { ...unpriced.operation, tariff: rates } });
    const quote = await downloadText(page, "kitchen_run.json");
    const priced = JSON.parse(quote).bill;
    assert.equal(priced.currency, "CAD");
    assert.equal(priced.month.fixed_cost, 0);
    assert.equal(priced.month.electric_kwh, bill.month.electric_kwh);
    assert.ok(priced.month.total_cost > 0);
    await edit(page, "fixed_per_month", "25");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const adjusted = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0].objective;
    assert.equal(adjusted.before, priced.month.total_cost, "the new tariff is the comparison baseline");
    assert.equal(adjusted.delta, 25);
    assert.deepEqual((await billChanges(page)).ops, [{ op: "set_operation", patch: { tariff: { fixed_per_month: 25 } } }]);
    assert.equal(await downloadText(page, "kitchen_run.json"), quote);
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"]');
    assert.equal(await downloadText(page, "kitchen_run.json"), quote, "run again uses the priced request");
    await dropRequest(page, saved);
    assert.equal(await downloadText(page, "kitchen_run.json"), quote, "a fresh upload reproduces the price");
    assert.equal(await page.$('a[download="priced_request.json"]'), null);
    assert.deepEqual(requests, [], "adjusted schedules stay on the device");
    console.log("case=bill-editor viewport=1440x900 zero+days=ok reset=ok unpriced=ok priced_CAD=%s delta_CAD=%s", adjusted.before, adjusted.delta);
  });
  await test("monthly bill itemizes energy windows and reprices their rates and gas demand", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    const tariff = request.operation.tariff;
    tariff.tou.push({ name: "morning", from_h: 6, to_h: 11, per_kwh: 0.15, day_types: ["open"] });
    tariff.gas_demand = { window_s: 1800, per_therm_hour_month: 9 };
    await dropRequest(page, request);
    const { bill } = JSON.parse(await downloadText(page, "kitchen_run.json"));
    const items = await page.$$eval("#bill-lines li", (lines) => lines.map((li) => li.innerText));
    assert.equal(items.length, bill.lines.length);
    for (const [index, line] of bill.lines.entries()) {
      for (const value of [line.line, String(line.rate), line.unit, line.amount + " USD"]) {
        assert.ok(items[index].includes(value), items[index]);
      }
    }
    await edit(page, "tou.1.per_kwh", "101");
    assert.ok(await page.$("#compare:disabled"));
    await edit(page, "tou.1.per_kwh", "0.31");
    await edit(page, "gas_demand.per_therm_hour_month", "15");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const { ops } = await billChanges(page);
    tariff.tou[1].per_kwh = 0.31;
    tariff.gas_demand.per_therm_hour_month = 15;
    assert.deepEqual(ops, [{ op: "set_operation", patch: { tariff: {
      tou: tariff.tou, gas_demand: { per_therm_hour_month: 15 },
    } } }]);
    const option = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0];
    assert.ok(option.objective.after > option.objective.before);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await dropRequest(page, request);
    const direct = JSON.parse(await downloadText(page, "kitchen_run.json")).bill;
    assert.equal(direct.month.total_cost, option.objective.after);
    assert.deepEqual(requests, []);
    console.log("case=price-windows before=%s after=%s line_items=%d", bill.month.total_cost, direct.month.total_cost, items.length);
  });
  await test("electric replacement keeps entered duty and shows service and bill consequences", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    request.operation.service.rating_a = 150; // Between the base and replacement demands.
    await dropRequest(page, request);
    const original = await downloadText(page, "kitchen_run.json");
    assert.ok(await page.$("#replacement:not([hidden])"), "offer a typed replacement");
    await page.click("#replacement summary");
    assert.deepEqual(await page.$$eval("#gas-load option", (opts) => opts.map((o) => o.value).sort()),
      ["", "fryer-twin-1", "griddle-24-1"]);
    await page.select("#gas-load", "fryer-twin-1");
    await edit(page, "fixed_per_month", "12");
    assert.ok(await page.$("#compare:disabled"), "no partial option even when rates change");
    await page.select("#heat-source", "ElectricResistance");
    await edit(page, "archetype_id", "NSF-FRYER-ELEC-TWIN-50LB");
    await edit(page, "rated_power_w", "28000");
    await edit(page, "voltage_v", "208");
    assert.ok(await page.$("#compare:disabled"), "do not infer phases from the kitchen service");
    await page.select("#phases", "3");
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const { ops } = await billChanges(page);
    assert.deepEqual(ops, [{ op: "electrify", voltage_v: 208, phases: 3, fixtures: {
      "fryer-twin-1": { heating_source: "ElectricResistance", archetype_id: "NSF-FRYER-ELEC-TWIN-50LB", rated_power_w: 28000 },
    } }, { op: "set_operation", patch: { tariff: { fixed_per_month: 12 } } }]);
    const option = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0];
    assert.match(option.electrified[0].input_basis, /typed/);
    const metric = (path) => option.metric_changes.find((m) => m.path === path);
    assert.equal(metric("service.demand_w").after, 68800, "two largest appliances plus the site's other demand");
    assert.ok(metric("bill.month.gas_therm").delta < 0);
    assert.ok(metric("bill.month.electric_kwh").delta > 0);
    const visible = await page.$eval("#bill-comparison", (el) => el.innerText);
    for (const text of ["SERVICE_CAPACITY_EXCEEDED", "68800 W", metric("bill.carbon.total_kg_per_month").after + " kg"]) {
      assert.ok(visible.includes(text), visible);
    }
    const changes = await page.$eval('#bill-comparison [aria-label="Utility changes"]', el => el.innerText);
    for (const path of ["service.headroom_w", "gas_headers[gas-ng-1in].connected_firing_w",
      "circuits[ckt-electrify-fryer-twin-1].connected_w", "circuits[ckt-electrify-fryer-twin-1].continuous_limit_w"]) {
      const {before, after} = metric(path);
      assert.ok(changes.includes(after + " W"), path);
      assert.ok(changes.includes(before == null ? "New" : before + " W"), path);
    }
    assert.match(changes, /Service headroom[\s\S]*-14760\.015 W/);
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await edit(page, "fixed_per_month", String(request.operation.tariff.fixed_per_month));
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    const swap = await billChanges(page);
    assert.deepEqual(swap.ops, [ops[0]], "a replacement alone needs no schedule or rate patch");
    const json = await downloadText(page, "kitchen_whatif.json");
    const html = await downloadText(page, "report.html");
    await page.click("#keep-option");
    await edit(page, "fixed_per_month", "12");
    await page.click("#compare");
    await page.waitForSelector("#bill-ranking");
    const ranked = JSON.parse(await downloadText(page, "kitchen_whatif.json"));
    assert.equal(ranked.options[0].rank, 2);
    const warnings = await page.$$eval("#bill-comparison section", (nodes) =>
      nodes.filter((s) => s.innerText.includes("SERVICE_CAPACITY_EXCEEDED")).map((s) => s.querySelector("h3").textContent));
    assert.deepEqual(warnings, [ranked.options[0].name], "the service warning belongs to the retained fryer alternative");
    await page.select("#rank-by", "service.demand_w");
    await page.click("#compare");
    await page.waitForSelector("#bill-ranking");
    const byService = JSON.parse(await downloadText(page, "kitchen_whatif.json"));
    assert.equal(byService.objective.metric, "service.demand_w");
    const order = await page.$$eval("#bill-ranking li", rows => rows.map(row => row.innerText));
    assert.ok(order[0].includes("44000 W") && order[1].includes("68800 W"), order);
    await page.select("#gas-load", "griddle-24-1");
    assert.equal(await page.$("#bill-comparison a"), null);
    assert.ok(await page.$("#compare:disabled"), "a second appliance needs its own replacement details");
    await page.click("#bill-editor button[type=reset]");
    assert.equal(await page.$eval("#gas-load", (el) => el.value), "");
    assert.ok(await page.$("#compare:disabled"));
    await replayChanges(page, swap.text);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), json);
    assert.equal(await downloadText(page, "report.html"), html);
    assert.deepEqual(requests, []);
    console.log("case=electric-swap USD=%d->%d service_W=%d replay=json+html", option.objective.before,
      JSON.parse(json).options[0].objective.after, metric("service.demand_w").after);
  });
  await test("paired replacements recalculate service and keep the first plan independent", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    request.operation.service.rating_a = 200;
    await dropRequest(page, request);
    const original = await downloadText(page, "kitchen_run.json");
    await page.select("#rank-by", "service.demand_w");
    await page.click("#replacement summary");
    async function replace(id, archetype, watts, phases) {
      await page.select("#gas-load", id);
      await page.select("#heat-source", "ElectricResistance");
      await edit(page, "archetype_id", archetype);
      await edit(page, "rated_power_w", watts);
      await edit(page, "voltage_v", "208");
      await page.select("#phases", phases);
    }
    await replace("fryer-twin-1", "NSF-FRYER-ELEC-TWIN-50LB", "28000", "3");
    await edit(page, "fixed_per_month", "12");
    await page.click("#compare");
    await page.waitForSelector("#keep-option");
    await page.click("#keep-option");
    await replace("griddle-24-1", "ARCH-EXAMPLE-ELECTRIC-GRIDDLE", "16000", "1");
    assert.ok(await page.$("#include-kept:enabled:not(:checked)"), "independent unless requested");
    await page.click("#compare");
    await page.waitForSelector("#bill-ranking");
    const alone = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[1];
    assert.deepEqual(alone.electrified.map(e => e.fixture_id), ["griddle-24-1"]);
    await page.click("#include-kept");
    assert.equal(await page.$("#bill-ranking"), null);
    await page.click("#compare");
    await page.waitForSelector("#bill-ranking");
    const changes = await downloadText(page, "kitchen_changes.json");
    const [first, both] = JSON.parse(changes).options;
    assert.deepEqual(first.ops.map(op => op.op), ["electrify", "set_operation"]);
    assert.deepEqual(both.ops.map(op => op.op), ["electrify", "electrify"], "only carry the equipment");
    assert.deepEqual(both.ops[0], first.ops[0]);
    const json = await downloadText(page, "kitchen_whatif.json");
    const html = await downloadText(page, "report.html");
    const { options } = JSON.parse(json);
    assert.deepEqual(options.map(o => o.objective.after), [68800, 74000]);
    assert.deepEqual(options[1].electrified.map(e => [e.fixture_id, e.circuit.phases]),
      [["fryer-twin-1", 3], ["griddle-24-1", 1]]);
    assert.equal(options[1].metric_changes.find(m => m.path === "gas_headers[gas-ng-1in].connected_firing_w").after, 0);
    const panels = await page.$$eval("#bill-comparison section", nodes => nodes.map(n => n.innerText));
    assert.doesNotMatch(panels[0], /SERVICE_CAPACITY_EXCEEDED/);
    assert.match(panels[0], /3253\.314 W/);
    assert.match(panels[1], /SERVICE_CAPACITY_EXCEEDED/);
    assert.match(panels[1], /-1946\.686 W/);
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.select("#gas-load", "fryer-twin-1");
    assert.ok(await page.$("#include-kept:disabled:not(:checked)"), "never repeat a fixture");
    assert.equal(await page.$("#bill-ranking"), null);
    await page.click("#bill-editor button[type=reset]");
    await page.select("#gas-load", "griddle-24-1");
    assert.ok(await page.$("#include-kept:disabled"), "reset drops the kept replacement");
    await replayChanges(page, changes);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), json);
    assert.equal(await downloadText(page, "report.html"), html);
    assert.deepEqual(requests, []);
    console.log("case=paired-replacements service_W=68800->74000 gas_W=0 replay=json+html");
  });
  await test("a service upgrade clears the overload and leaves the original hood warning", async (t) => {
    const { page } = await open(t, { mobile: true });
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "mall_qsr_400.request.json"), "utf8"));
    request.operation.service.rating_a = 50;
    assert.match(await dropRequest(page, request), /SERVICE_CAPACITY_EXCEEDED/);
    const base = JSON.parse(await downloadText(page, "kitchen_run.json"));
    assert.ok(base.service.headroom_w < 0);
    assert.ok((await page.$eval("#utility-loads summary", el => el.innerText)).includes(base.service.headroom_w + " W"));
    await replayChanges(page, JSON.stringify({
      schema: "frankensim.kitchen_changes.v1",
      options: [{ name: "Restore service", ops: [{ op: "set_operation", patch: { service: { rating_a: 400 } } }] }],
    }));
    const result = await downloadText(page, "kitchen_whatif.json");
    assert.ok(JSON.parse(result).options[0].flags.some(f => f.code === "IMC_CANOPY_OVERHANG_SHORT"));
    const margin = JSON.parse(result).options[0].metric_changes.find(m => m.path === "service.headroom_w");
    assert.ok(margin.before < 0 && margin.after > 0);
    const readChange = () => page.$eval('#result [aria-label="Utility changes"]', el => el.innerText);
    const live = await readChange();
    for (const n of [margin.before, margin.after]) assert.ok(live.includes(n + " W"));
    await review(page, result);
    assert.equal(await readChange(), live);
    const flags = label => page.$eval(`ul[aria-label="${label}"]`, el => el.innerText);
    assert.match(await flags("Original design flags"), /IMC_CANOPY_OVERHANG_SHORT/);
    const cleared = await flags("Flags cleared by this option");
    assert.match(cleared, /SERVICE_CAPACITY_EXCEEDED/);
    assert.doesNotMatch(cleared, /IMC_CANOPY_OVERHANG_SHORT/);
    assert.equal(await page.$('ul[aria-label="New flags"]'), null);
    // Removing the service data loses the estimate, even though circuit loads remain.
    await replayChanges(page, JSON.stringify({
      schema: "frankensim.kitchen_changes.v1",
      options: [{ name: "Without service", ops: [{ op: "set_operation", patch: { service: null } }] }],
    }));
    const missing = await readChange();
    assert.ok(missing.includes(base.service.headroom_w + " W"));
    assert.match(missing, /Service headroom[\s\S]*No longer reported/);
    await page.click("#clear-changes");
    delete request.operation.service;
    await dropRequest(page, request);
    assert.equal(await page.$('#rank-by option[value="service.demand_w"]'), null);
    assert.equal(await page.$('#utility-loads [aria-label="Electrical service"]'), null);
    assert.ok(await page.$('#utility-loads [aria-label^="Circuits"]'));
    assert.deepEqual(requests, []);
  });
  await test("a fan added only in an option must produce a power result or refuse comparison", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    const base = JSON.parse(readFileSync(path.join(FIXTURES, "mall_fan_400.request.json"), "utf8"));
    const hood = "hood-type1-1";
    const { exhaust_fan, ...withoutFan } = base.operation.ventilation.hoods[hood];
    base.operation.ventilation.hoods[hood] = withoutFan;
    await dropRequest(page, base);
    const fanPatch = (fan) => ({ op: "set_operation", patch: { ventilation: { hoods: { [hood]: { exhaust_fan: fan } } } } });
    const compare = async (ops) => {
      await page.evaluate((changes) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([JSON.stringify(changes)], "fan-option.json"));
        document.querySelector("#changes-drop").dispatchEvent(new DragEvent("drop", { dataTransfer: transfer }));
      }, { schema: "frankensim.kitchen_changes.v1", options: [{ name: "Ventilation", ops }] });
      await page.click("#run");
      await page.waitForSelector('body[data-kind="whatif"], #status.bad');
    };
    await compare([fanPatch(exhaust_fan)]);
    if (await page.$("#status.bad")) {
      assert.match(await page.$eval("#status", (s) => s.textContent), /No exhaust fan result for hood-type1-1/);
      assert.equal(await page.$("#downloads a, #result iframe"), null);
    } else {
      const option = JSON.parse(await downloadText(page, "kitchen_whatif.json")).options[0];
      const power = option.metric_changes.find((m) => m.path === `ventilation.hoods[${hood}].exhaust_fan.electrical_power_w`);
      assert.ok(power?.after > 0, "the engine silently ignored the option's fan");
    }
    await compare([fanPatch(exhaust_fan), fanPatch(null)]);
    assert.ok(await page.$("#result iframe"), "the last merge patch removed the fan");
    assert.deepEqual(requests, []);
  });
  await test("the fryer example reports the native day's energy and ungraded flows offline", async (t) => {
    const { page } = await open(t);
    await page.setViewport({ width: 375, height: 812 });
    await page.click("#example");
    await page.waitForSelector("#clear-changes:not([hidden])");
    requests.length = 0;
    await page.click("#fryer-example");
    const name = "commissary_fried_3200.request.json";
    await page.waitForSelector(`#example-files a[download="${name}"]`);
    const example = await downloadText(page, name);
    assert.equal(example, readFileSync(path.join(FIXTURES, name), "utf8"));
    assert.deepEqual(requests.splice(0), [["GET", "/live/" + name]]);
    assert.equal(await page.$eval("#changes", el => el.files.length), 0);
    await page.setOfflineMode(true);
    await page.click("#run");
    await page.waitForSelector('body[data-kind="run"], #status.bad', { timeout: 480_000 });
    assert.equal(await page.$("#status.bad"), null, await page.$eval("#status", el => el.textContent));
    const report = await downloadText(page, "kitchen_run.json");
    assert.equal(createHash("sha256").update(report).digest("hex"), parity.cases.commissary_fried_3200.kitchen_run_sha256);
    const rows = async () => page.$$eval(".appliance-day", panels => {
      for (const panel of panels) panel.open = true;
      return panels.map(panel => panel.innerText);
    });
    const daily = await rows();
    const production = daily.find(text => text.includes("Appliances · production"));
    assert.match(production, /fryer-twin-1 × 2[\s\S]*Preheat 3\.494 kWh · Idle 20\.494 kWh · Cooking 22\.95 kWh · Standby 0 kWh/);
    assert.match(production, /Steam from food 19\.327 kg · Oil carried out 2\.194 kg · ungraded/);
    assert.match(production, /range-6b-1[\s\S]*Burner and pilot CO₂ 16\.337 kg · ungraded/);
    assert.match(daily.find(text => text.includes("Appliances · closed")), /Steam from food 0 kg · Oil carried out 0 kg · ungraded/);
    await review(page, report);
    assert.deepEqual(await rows(), daily, "saved reports preserve the live energy breakdown");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    assert.deepEqual(requests, []);
  });
  await test("start times and idle options separate energy savings from higher demand charges", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    const input = JSON.parse(readFileSync(path.join(FIXTURES, "commissary_fried_3200.request.json"), "utf8"));
    const op = input.operation;
    op.schedule.day_types.production.appliances["fryer-twin-1"].loads.length = 1;
    op.startup = { day_type: "production", staff_arrive_s: 19800, ready_by: { "fryer-twin-1": 23400 } };
    op.setback = { min_gap_s: 1800, appliances: {
      "fryer-twin-1": { setback_k: 380 }, "range-6b-1": { setback_setting: 0.05 },
    } };
    await dropRequest(page, input);
    const original = await downloadText(page, "kitchen_run.json");
    const read = async id => {
      const section = await page.$(id);
      assert.ok(section, id);
      await (await section.$("summary")).click();
      return section.evaluate(el => el.innerText);
    };
    // Native kitchen-run for these inputs. Less electricity still costs more
    // when the fryer returns to temperature during an expensive demand peak.
    const startup = await read("#startup-card");
    assert.match(startup, /05:30[\s\S]*fryer-twin-1[\s\S]*05:50[\s\S]*05:56[\s\S]*06:30/);
    assert.match(startup, /1\.371 USD less per month/);
    assert.match(startup, /monthly peak stays at 107\.331 kW/);
    const idle = await read("#idle-options");
    assert.match(idle, /863\.691 USD/);
    assert.match(idle, /1196\.8 kWh[\s\S]*0\.667 min[\s\S]*1048\.968 USD more per year/);
    assert.match(idle, /fryer-twin-1 · off[\s\S]*1570\.8 kWh[\s\S]*0\.167 min[\s\S]*2349\.695 USD more per year/);
    assert.match(idle, /idle-energy-rate: outside/);
    assert.match(idle, /range-6b-1.*no idle gap/);
    delete op.tariff;
    await dropRequest(page, input);
    const unpriced = (await read("#startup-card")) + (await read("#idle-options"));
    assert.match(unpriced, /1196\.8 kWh/);
    assert.doesNotMatch(unpriced, /USD|undefined|null/);
    await page.setViewport({ width: 375, height: 812 });
    await page.setOfflineMode(true);
    await page.goto(new URL("../public/live/try-your-kitchen.html", import.meta.url).href);
    await review(page, original);
    assert.equal(await read("#startup-card"), startup);
    assert.equal(await read("#idle-options"), idle);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    assert.deepEqual(requests, []);
  });
  await test("filter and temperature edits on a phone reproduce the native fan comparison", async (t) => {
    const { page } = await open(t, { mobile: true });
    // Switching examples cannot leave the commissary's change set attached to this hood.
    await page.click("#example");
    await page.waitForSelector("#clear-changes:not([hidden])");
    for (const kind of ["request", "changes"]) {
      const name = `commissary_catering_3200.${kind}.json`;
      assert.equal(await downloadText(page, name), readFileSync(path.join(FIXTURES, name), "utf8"));
    }
    requests.length = 0;
    await page.click("#fan-example");
    await page.waitForSelector("#clear-changes[hidden]");
    assert.equal(await page.$$eval("#example-files a", links => links.length), 1);
    assert.equal(await downloadText(page, "mall_fan_400.request.json"),
      readFileSync(path.join(FIXTURES, "mall_fan_400.request.json"), "utf8"));
    assert.deepEqual(requests.splice(0), [["GET", "/live/mall_fan_400.request.json"]]);
    await page.click("#run");
    await page.waitForSelector(".fan-editor");
    const original = await downloadText(page, "kitchen_run.json");
    const form = '.fan-editor[data-hood="hood-type1-1"]';
    const compare = form + ' button[type="submit"]';
    const change = (name, value) => page.$eval(form + ' [name="' + name + '"]', (field, v) => {
      field.value = v;
      field.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);
    assert.ok(await page.$(compare + ":disabled"));
    await change("filter_pa_s2_m6", "0");
    assert.ok(await page.$(compare + ":disabled"));
    assert.ok(await page.$(form + " .bad"));
    await change("filter_pa_s2_m6", "2000");
    await change("exhaust_k", "352");
    await page.click(compare);
    await page.waitForSelector(".fan-comparison iframe");
    const changes = await downloadText(page, "kitchen_changes.json");
    const fixture = "mall_fan_400";
    assert.deepEqual(JSON.parse(changes), JSON.parse(readFileSync(path.join(FIXTURES, fixture + ".changes.json"), "utf8")));
    const json = await downloadText(page, "kitchen_whatif.json");
    const html = await downloadText(page, "report.html");
    assert.equal(createHash("sha256").update(json).digest("hex"), parity.cases[fixture].kitchen_whatif_sha256);
    assert.equal(createHash("sha256").update(html).digest("hex"), parity.cases[fixture].report_html_sha256);
    assert.match(await page.$eval(".fan-comparison", el => el.innerText), /948\.619 cfm/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    assert.equal(await downloadText(page, "kitchen_run.json"), original);
    await change("filter_pa_s2_m6", "1000000");
    assert.equal(await page.$(".fan-comparison *"), null);
    await page.click(compare);
    await page.waitForSelector(".fan-editor .bad");
    assert.match(await page.$eval(".fan-editor .bad", el => el.textContent), /No operating point.*Fan\(NoOperatingPoint/);
    assert.equal(await page.$(".fan-comparison a, .fan-comparison iframe"), null);
    await change("filter_pa_s2_m6", "10");
    await page.click(compare);
    await page.waitForSelector(".fan-comparison iframe");
    assert.deepEqual(JSON.parse(await downloadText(page, "kitchen_changes.json")).options, [JSON.parse(changes).options[1]]);
    await page.click(form + ' button[type="reset"]');
    assert.ok(await page.$(compare + ":disabled"));
    assert.equal(await page.$(".fan-editor .bad"), null);
    assert.equal(await page.$(".fan-comparison *"), null);
    await replayChanges(page, changes);
    assert.equal(await downloadText(page, "kitchen_whatif.json"), json);
    assert.equal(await downloadText(page, "report.html"), html);
    await review(page, original);
    assert.equal(await page.$(".fan-editor"), null);
    assert.deepEqual(requests, []);
  });
  await test("combined fan edits preserve partial results and ignore a reset while solving", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    const request = JSON.parse(readFileSync(path.join(FIXTURES, "mall_fan_400.request.json"), "utf8"));
    delete request.operation.heat_release;
    await dropRequest(page, request);
    const form = ".fan-editor";
    const compare = form + " button[type=submit]";
    await page.$eval(form, f => {
      f.elements.filter_pa_s2_m6.value = 2000;
      f.elements.exhaust_k.value = 352;
      f.dispatchEvent(new Event("input"));
    });
    await page.click(form + " [name=combined]");
    await page.click(compare);
    await page.waitForSelector(".fan-comparison iframe");
    const patch = JSON.parse(await downloadText(page, "kitchen_changes.json"));
    assert.equal(patch.objective, undefined);
    assert.equal(patch.options.length, 1);
    assert.deepEqual(patch.options[0].ops, [{ op: "set_operation", patch: { ventilation: { hoods: {
      "hood-type1-1": { exhaust_fan: { filter_pa_s2_m6: 2000, exhaust_k: 352 } },
    } } } }]);
    const result = await page.$eval(".fan-comparison", el => el.innerText);
    assert.match(result, /886\.336 cfm/);
    assert.match(result, /326\.283 W/);
    assert.doesNotMatch(result, /Rank 1|Current shortfall/);
    assert.match(await page.$eval(form, f => f.innerText), /Shortfall unavailable/);
    // Send a fan job and reset in the same turn. Its reply precedes the
    // subsequent bill reply on the real worker's queue.
    await page.$eval(form, f => {
      f.requestSubmit();
      f.reset();
    });
    await edit(page, "fixed_per_month", 123);
    await page.click("#compare");
    await page.waitForSelector("#bill-comparison iframe");
    assert.equal(await page.$(".fan-comparison *"), null);
    assert.equal(await page.$eval(form + " [name=combined]", el => el.checked), false);
    assert.deepEqual(requests, []);
  });
  await test("exhaust fan airflow, partial results and comparison match native reports", async (t) => {
    const { page } = await open(t);
    requests.length = 0;
    const fixture = "mall_fan_400";
    const fanRun = await run(page, `${fixture}.request.json`, null);
    assert.equal(fanRun.kind, "run");
    const fanJson = await page.$eval("#downloads a", async (a) => (await fetch(a.href)).text());
    assert.equal(createHash("sha256").update(fanJson).digest("hex"), parity.cases[fixture].kitchen_run_sha256,
      "fan report differs from native kitchen-run, check the engine build");
    const hood = JSON.parse(fanJson).ventilation.hoods[0];
    const fan = hood.exhaust_fan;
    const visible = await page.$eval("#result", (el) => el.innerText);
    for (const value of [hood.hood_id, fan.basis, fan.method, `${hood.installed_exhaust_cfm} cfm installed`,
      `${fan.rated_exhaust_cfm} cfm rated`, `${fan.electrical_power_w} W at full speed`,
      `Current layout shortfall · ${fan.current_shortfall_cfm} cfm`]) {
      assert.ok(visible.includes(value), `missing exhaust reading ${value}`);
    }
    const incomplete = JSON.parse(readFileSync(path.join(FIXTURES, `${fixture}.request.json`), "utf8"));
    delete incomplete.operation.heat_release;
    const partial = await dropRequest(page, incomplete);
    assert.match(partial, /Shortfall unavailable · .*heat_release/);
    assert.doesNotMatch(partial, /Current layout shortfall/);
    assert.ok(partial.includes(`${fan.electrical_power_w} W at full speed`));
    const comparison = await run(page, `${fixture}.request.json`, `${fixture}.changes.json`);
    assert.equal(comparison.kind, "whatif");
    const html = await page.$eval("#result iframe", (f) => f.srcdoc);
    assert.equal(createHash("sha256").update(html).digest("hex"), parity.cases[fixture].report_html_sha256);
    const changes = await downloadText(page, "kitchen_whatif.json");
    assert.equal(createHash("sha256").update(changes).digest("hex"), parity.cases[fixture].kitchen_whatif_sha256);
    const fanChanges = () => page.$$eval('#result ul[aria-label="Ventilation changes"]', lists => lists.map(el => el.innerText));
    const [loaded, hotter] = await fanChanges();
    assert.match(loaded, /Installed flow[\s\S]*974\.97 cfm/);
    assert.match(loaded, /Current shortfall[\s\S]*948\.619 cfm/);
    assert.match(loaded, /Fan input[\s\S]*358\.912 W/);
    assert.match(loaded, /Fan pressure[\s\S]*456\.32 Pa/);
    assert.match(hotter, /Fan input[\s\S]*531\.987 W/);
    assert.doesNotMatch(hotter, /948\.619/);
    await review(page, changes);
    assert.deepEqual(await fanChanges(), [loaded, hotter]);
    const saved = await page.$eval("#result", el => el.innerText);
    assert.match(saved, /Current shortfall at hood-type1-1 · 0 cfm → 948\.619 cfm/);
    assert.match(saved, /Ventilation changes · Ungraded/);
    assert.match(saved, /Original design flags[\s\S]*IMC_CANOPY_OVERHANG_SHORT/);
    assert.match(saved, /HOOD_FAN_BELOW_REQUIREMENT/);
    assert.equal(await page.$("#result iframe"), null);
    assert.deepEqual(requests, [], "fan inputs stay on the device");
    console.log(`case=try-your-kitchen exemplar=${fixture} run_ms=${fanRun.ms} whatif_ms=${comparison.ms}`);
  });
} finally {
  await browser.close();
  server.close();
}
