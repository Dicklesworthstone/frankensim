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
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import { createKitchenRunServer } from "../tools/serve-native-kitchen.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(HERE, "../../../crates/fs-cli/tests/kitchen_wasm_parity");
const CHROME = [process.env.CHROME_PATH, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"].filter(Boolean);

async function open(context, { mobile = false } = {}) {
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
  const t = Date.now();
  await page.goto(base, { waitUntil: "load" });
  await page.waitForSelector("body[data-load-ms]", { timeout: 60_000 });
  const engineMs = Number(await page.$eval("body", (b) => b.dataset.loadMs));
  return { page, engineMs, readyMs: Date.now() - t };
}

async function run(page, request, changes) {
  await (await page.$("#request")).uploadFile(path.join(FIXTURES, request));
  if (changes) await (await page.$("#changes")).uploadFile(path.join(FIXTURES, changes));
  await page.waitForSelector("#run:not([disabled])");
  await page.click("#run");
  await page.waitForSelector("body[data-kind], #status.bad", { timeout: 120_000 });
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
async function review(page, json) {
  await page.$eval("#saved-report", (input, text) => {
    const selection = new DataTransfer();
    selection.items.add(new File([text], "saved.json", { type: "application/json" }));
    input.files = selection.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, json);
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
const browser = await puppeteer.launch({ executablePath: exe, headless: true, args: ["--no-sandbox"] });
try {
  assert.equal((await fetch(base + "/api/status")).status, 404);
  assert.equal((await fetch(base + "/api/run-fsim", { method: "POST" })).status, 405);
  assert.equal((await fetch(base + "/live/wasm-manifest.json")).status, 404);
  const requests = [];
  server.on("request", (req) => requests.push([req.method, req.url]));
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
