#!/usr/bin/env node
// First Flight end to end: the BUILT page (dist/) in a real headless Chrome, flown through its
// own controls. Every step logs one JSON line; the last line is the verdict.
//
//   npm run test:e2e                     # build, then every row
//   node e2e/page.mjs --row=recorded     # one row
//
// Rows:
//   welcome      the page opens on its invitation, the engine not yet started
//   recorded     the launch as recorded is flown to its result, with a receipt of every snapshot
//   winds        the same launch in calm air and with two sets of gusts, each from loading the page to the flight's end
//   determinism  two fresh boots of one launch give the same receipt, and another wind does not
//   restart      a restart from the pilot's seat rewinds the clock and the page keeps drawing
//   replay       a flown flight plays back, explains itself, and flies again from its link in a fresh browser
//   air          each picture of the air in a pause, in flight and in a replay, and the probe against the engine
//   conditions   the catapult launch is chosen on the panel and flown
//   keyboard     the keys move the controls, Space recentres them, a focused slider keeps its arrows
//   mobile       a phone's bar, menu and panel work by touch, upright and on its side
//   instruments  About names only what the page has, and the bundle fabricates no evidence digests
//
// Exit: 0 pass · 3 a check failed · 4 the falsifier failed · 5 setup refusal.
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { asBuilt, designValues } from "../src/design.ts";
import { pilotThrottle, SCENARIO, SNAPSHOT_F64S, STEP_S, windFromMph } from "../src/kernel/protocol.ts";
import { ORIGIN_ROWS } from "../src/menu.ts";
import { makeArtifactDir, startVitePreview } from "./serve.mjs";

const SUITE = "wf-page-e2e";
const argv = process.argv.slice(2);
const rowArg = argv.find((a) => a.startsWith("--row="))?.slice(6) ?? "all";
const ROWS = ["welcome", "recorded", "winds", "determinism", "restart", "replay", "air", "conditions", "keyboard", "mobile", "instruments"];
if (rowArg !== "all" && !ROWS.includes(rowArg)) {
  console.error(JSON.stringify({ suite: SUITE, verdict: "REFUSED", code: "BAD_ROW", row: rowArg, rows: ROWS }));
  process.exit(5);
}

const artifactDir = makeArtifactDir("wf-page-e2e-");
const startedAt = Date.now();
let failures = 0;
let falsifierFailures = 0;

/** One logged step. `falsifier` marks the checks that must refuse their negative control. */
function check(step, ok, detail = {}, { falsifier = false } = {}) {
  if (!ok) {
    if (falsifier) falsifierFailures += 1;
    else failures += 1;
  }
  console.log(JSON.stringify({ suite: SUITE, step, ok, ms: Date.now() - startedAt, ...detail }));
  return ok;
}

/** What the page shows, read from its own interface. */
function readState() {
  const text = (selector) => document.querySelector(selector)?.textContent ?? null;
  const shown = (element) => element !== null && element !== undefined && element.getClientRects().length > 0;
  const rect = (selector) => {
    const el = document.querySelector(selector);
    return el ? el.getBoundingClientRect().toJSON() : null;
  };
  const readouts = [...document.querySelectorAll(".readout")].map((el) => ({
    label: el.querySelector("dt")?.textContent ?? "",
    value: el.querySelector(".num")?.textContent ?? "",
    unit: el.querySelector("small")?.textContent ?? "",
  }));
  const byLabel = (label) => [...document.querySelectorAll("button")].find((b) => b.getAttribute("aria-label") === label) ?? null;
  return {
    welcome: shown(document.querySelector(".card[aria-label='Welcome']")),
    result: shown(document.querySelector(".card[aria-label='Flight over']")),
    resultTitle: text(".card[aria-label='Flight over'] h2"),
    resultText: text(".card[aria-label='Flight over']"),
    fatal: shown(document.querySelector(".fatal")),
    fatalText: text(".fatal"),
    status: text(".status"),
    brand: text(".brand span"),
    readouts,
    timeS: Number.parseFloat(readouts[3]?.value ?? "NaN"),
    active: document.activeElement?.textContent ?? null,
    canard: Number.parseFloat(document.querySelector(".pad-elevator")?.getAttribute("aria-valuenow") ?? "NaN"),
    pointer: document.getElementById("ui")?.dataset.pointer ?? null,
    panels: [...document.querySelectorAll(".panel")].filter((p) => !p.hidden).map((p) => p.getAttribute("aria-label")),
    menuItems: [...document.querySelectorAll(".more button")].filter(shown).map((b) => b.getAttribute("aria-label")),
    toolbarItems: [...document.querySelectorAll(".actions button")].filter(shown).map((b) => b.getAttribute("aria-label")),
    barHeight: rect(".bar")?.height ?? 0,
    barRight: rect(".bar")?.right ?? 0,
    viewport: [window.innerWidth, window.innerHeight],
    search: window.location.search,
    canvas: document.querySelector("#app canvas") !== null,
    windSlider: document.querySelector(".panel input[type='range']")?.value ?? null,
    applyButton: rect(".panel .primary"),
    panel: rect(".panel:not([hidden])"),
    button: (label) => {
      const el = byLabel(label);
      return el ? el.getBoundingClientRect().toJSON() : null;
    },
  };
}

/** One fresh browser on the built page, with its console kept. */
class Boot {
  /** @param {string} baseUrl @param {string} query @param {{ width: number, height: number, touch?: boolean }} viewport */
  static async open(baseUrl, query, viewport, chromeBin) {
    const browser = await puppeteer.launch({
      executablePath: chromeBin,
      headless: true,
      args: ["--disable-dev-shm-usage", "--mute-audio", "--window-size=1400,1000"],
      defaultViewport: { width: viewport.width, height: viewport.height, deviceScaleFactor: 1, isMobile: viewport.touch === true, hasTouch: viewport.touch === true },
    });
    const boot = new Boot(browser);
    const page = await browser.newPage();
    boot.page = page;
    // A shader first used while a picture is drawn holds the page still until it is linked: half a minute for all of them in Safari.
    await page.evaluateOnNewDocument(() => {
      let drawing = false;
      window.__linkedWhileDrawing = 0;
      const frame = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = (draw) =>
        frame((now) => {
          drawing = true;
          draw(now);
          drawing = false;
        });
      const gl = WebGL2RenderingContext.prototype;
      const read = gl.getProgramInfoLog;
      gl.getProgramInfoLog = function (program) {
        if (drawing) window.__linkedWhileDrawing += 1;
        return read.call(this, program);
      };
    });
    page.on("console", (msg) => {
      const raw = msg.text();
      if (msg.type() === "error" || msg.type() === "warning") boot.problems.push(`${msg.type()}: ${raw}`);
      if (raw.startsWith("{")) {
        try {
          boot.records.push(JSON.parse(raw));
        } catch {
          boot.problems.push(`unparseable console JSON: ${raw}`);
        }
      }
    });
    page.on("pageerror", (err) => boot.problems.push(`page error: ${String(err?.message ?? err)}`));
    await page.goto(`${baseUrl.replace(/\/?$/, "/")}?${query}`, { waitUntil: "load", timeout: 60000 });
    return boot;
  }

  constructor(browser) {
    this.browser = browser;
    this.records = [];
    this.problems = [];
    this.page = null;
  }

  /** The console records of one stage, in order. */
  stage(name) {
    return this.records.filter((r) => r?.suite === "wright-flyer-app" && r.stage === name);
  }

  /** Wait until the page satisfies `predicate` in the browser, or `timeoutMs` passes. */
  async until(predicate, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    let last = null;
    while (Date.now() < deadline) {
      last = await this.page.evaluate(readState);
      if (predicate(last)) return { ok: true, state: last };
      await new Promise((r) => setTimeout(r, 150));
    }
    return { ok: false, state: last };
  }

  /** Wait for the console record of a stage. */
  async untilStage(name, timeoutMs = 30000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const found = this.stage(name);
      if (found.length > 0) return found[0];
      await new Promise((r) => setTimeout(r, 150));
    }
    return null;
  }

  state() {
    return this.page.evaluate(readState);
  }

  async settle(ms) {
    await new Promise((r) => setTimeout(r, ms));
  }

  /** Take the controls: the invitation's own button. */
  async fly() {
    await this.page.click(".card[aria-label='Welcome'] .primary");
  }

  /** Wait for the flight-over card and return the console receipt of the end, or null. */
  async waitResult(timeoutMs = 90000) {
    const card = await this.until((s) => s.result || s.fatal, timeoutMs);
    const ended = card.ok ? await this.untilStage("flight-ended", 5000) : null;
    return { ...card, ended: ended ?? this.stage("engine-refusal")[0] ?? null };
  }

  /** Whether the page is still drawing frames. */
  async drawing() {
    return this.page.evaluate(
      () =>
        new Promise((resolve) => {
          let frames = 0;
          const start = performance.now();
          const tick = () => {
            frames += 1;
            if (frames >= 3) resolve(true);
            else if (performance.now() - start > 1500) resolve(false);
            else requestAnimationFrame(tick);
          };
          requestAnimationFrame(tick);
        }),
    );
  }

  async shot(name) {
    await this.page.screenshot({ path: path.join(artifactDir, `${name}.png`) });
  }

  async close(name) {
    writeFileSync(path.join(artifactDir, `${name}.console.jsonl`), this.records.map((r) => JSON.stringify(r)).join("\n") + "\n");
    await this.browser.close().catch(() => {});
  }
}

const DESKTOP = { width: 1280, height: 800 };
const RECORDED = "assist=0";
const RESULT_TITLES = ["No launch", "Flying", "Back on the sand", "Down on the sand", "Into the sand", "Blown back", "Flew on", "The engine stopped"];
const DIGEST = /^[0-9a-f]{16}$/;

/** Fly the launch as recorded, with the assist off, to its result: what several rows start from. */
async function flyRecorded(boot, row) {
  await boot.fly();
  const ready = await boot.untilStage("engine-ready", 20000);
  check(`${row}: the engine starts`, ready !== null && DIGEST.test(ready.tick0Digest ?? ""), { tick0Digest: ready?.tick0Digest ?? null });
  await boot.settle(1500);
  const rolling = await boot.state();
  check(`${row}: the readouts come alive with their units`, rolling.readouts.map((r) => `${r.value}${r.unit}`).join("|") !== "—mph|—ft|—ft|—s|—rpm" && rolling.readouts.every((r) => r.unit !== ""), { readouts: rolling.readouts });
  const end = await boot.waitResult();
  check(`${row}: the flight ends in a result`, end.ok && end.state.result && !end.state.fatal, { title: end.state.resultTitle, fatal: end.state.fatalText });
  return end;
}

/* --------------------------------- rows --------------------------------- */

async function rowWelcome(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.page.waitForSelector("#app:not([aria-busy]) canvas", { timeout: 60000 });
    await boot.settle(4000);
    // The last pass writes its shader when it first draws; every other one is linked before the first picture.
    const late = await boot.page.evaluate(() => window.__linkedWhileDrawing);
    check("welcome: the first pictures link no shader but the last pass's", late <= 1, { late });
    const s = await boot.state();
    check("welcome: the page opens on its invitation", s.canvas && s.welcome && !s.result && !s.fatal, { fatal: s.fatalText });
    check("welcome: the invitation's button holds the focus", s.active === "Take the controls", { active: s.active });
    check("welcome: the engine waits to be asked", boot.stage("engine-ready").length === 0);
    check(
      "welcome: the readouts wait for the engine, with their units",
      s.readouts.map((r) => r.value + r.unit).join("|") === "—mph|—ft|—ft|—s|—rpm",
      { readouts: s.readouts },
    );
    check("welcome: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
    await boot.shot("welcome-desktop");
  } finally {
    await boot.close("welcome");
  }
}

async function rowRecorded(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.settle(2500);
    await boot.shot("recorded-01-invitation");
    const end = await flyRecorded(boot, "recorded");
    const receipt = end.ended ?? {};
    check("recorded: the result is the one the model's numbers give", end.state.resultTitle === "No launch", {
      title: end.state.resultTitle,
      titles: RESULT_TITLES,
    });
    check(
      "recorded: the result says how far it was short of flying, and what to do about it",
      /ran the full 60 ft of rail and left its end at \d+ mph through the air, \d+ N short of its 3336 N weight/.test(end.state.resultText ?? "") &&
        (end.state.resultText ?? "").includes("pull the canard about a third of the way"),
      { text: end.state.resultText },
    );
    check(
      "recorded: the end carries a receipt of every snapshot",
      DIGEST.test(receipt.digest ?? "") && receipt.outcome === "stopped" && receipt.snapshots > 300 && Math.abs((receipt.timeS ?? 0) - 12.2) < 0.5,
      { receipt },
    );
    check("recorded: the state line says so too, with no rate left over", end.state.status === "At rest on the sand", { status: end.state.status });
    check("recorded: the result's button holds the focus", end.state.active === "Fly again", { active: end.state.active });
    check("recorded: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
    await boot.settle(2000);
    await boot.shot("recorded-02-result");
  } finally {
    await boot.close("recorded");
  }
}

async function flyOnce(baseUrl, chromeBin, query, name) {
  const boot = await Boot.open(baseUrl, query, DESKTOP, chromeBin);
  try {
    await boot.settle(1500);
    const end = await flyRecorded(boot, name);
    return { receipt: end.ended ?? {}, title: end.state.resultTitle, problems: boot.problems };
  } finally {
    await boot.close(name);
  }
}

async function rowWinds(baseUrl, chromeBin) {
  for (const [name, query] of [["calm", "wind=0"], ["gusts-1", "gust=1"], ["gusts-2", "gust=2"]]) {
    const { receipt, title, problems } = await flyOnce(baseUrl, chromeBin, `assist=0&${query}`, `winds-${name}`);
    check(`winds: ${name} is flown to its end, and the engine refuses no step`, ["stopped", "struck"].includes(receipt.outcome) && RESULT_TITLES.slice(0, -1).includes(title) && problems.length === 0, {
      title,
      receipt,
      problems,
    });
  }
}

async function rowDeterminism(baseUrl, chromeBin) {
  const a = await flyOnce(baseUrl, chromeBin, RECORDED, "determinism-a");
  const b = await flyOnce(baseUrl, chromeBin, RECORDED, "determinism-b");
  check("determinism: two fresh boots of one launch give the same receipt", DIGEST.test(a.receipt.digest ?? "") && a.receipt.digest === b.receipt.digest, {
    a: a.receipt.digest,
    b: b.receipt.digest,
  });
  check("determinism: and the same number of snapshots", a.receipt.snapshots === b.receipt.snapshots && a.receipt.snapshots > 300, {
    a: a.receipt.snapshots,
    b: b.receipt.snapshots,
  });
  const c = await flyOnce(baseUrl, chromeBin, "assist=0&wind=20", "determinism-c");
  check("determinism: a launch with another wind gives another receipt", DIGEST.test(c.receipt.digest ?? "") && c.receipt.digest !== a.receipt.digest, {
    a: a.receipt.digest,
    c: c.receipt.digest,
    title: c.title,
  }, { falsifier: true });
  const d = await flyOnce(baseUrl, chromeBin, "assist=0&gust=19031217", "determinism-d");
  check("determinism: a launch with seeded coastal gusts gives another receipt without errors", DIGEST.test(d.receipt.digest ?? "") && d.receipt.digest !== a.receipt.digest && d.problems.length === 0, {
    a: a.receipt.digest,
    d: d.receipt.digest,
    title: d.title,
    problems: d.problems,
  }, { falsifier: true });
}

async function rowRestart(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.settle(1500);
    const first = await flyRecorded(boot, "restart");
    const stoppedAt = first.state.timeS;
    // Into the pilot's seat, where a restart used to compute a negative age and stop the page.
    await boot.page.click('button[aria-label="Pilot"]');
    await boot.settle(800);
    await boot.page.keyboard.press("r");
    await boot.settle(1500);
    const again = await boot.state();
    check("restart: from the pilot's seat the clock starts over", again.timeS < stoppedAt && again.timeS >= 0 && !again.result, {
      stoppedAt,
      now: again.timeS,
      result: again.result,
    });
    check("restart: the page keeps drawing", await boot.drawing());
    await boot.settle(1000);
    const later = await boot.state();
    check("restart: the clock runs on", later.timeS > again.timeS, { before: again.timeS, after: later.timeS });
    await boot.shot("restart-01-pilot");
    const second = await boot.waitResult();
    check("restart: the flight is flown again to its result", second.ok && second.state.result && second.state.resultTitle === first.state.resultTitle, {
      title: second.state.resultTitle,
    });
    check("restart: the second flight repeats the first", (second.ended?.digest ?? "") === (first.ended?.digest ?? ""), {
      first: first.ended?.digest,
      second: second.ended?.digest,
    });
    // Back to the chase view and out of the pointer lock the seat asks for.
    await boot.page.click('button[aria-label="Chase"]').catch(() => {});
    await boot.page.evaluate(() => document.exitPointerLock?.());
    await boot.page.click(".card[aria-label='Flight over'] .primary");
    await boot.settle(1500);
    const third = await boot.state();
    check("restart: Fly again starts the launch a third time", third.timeS < stoppedAt && !third.result && (await boot.drawing()), {
      now: third.timeS,
    });
    check("restart: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("restart");
  }
}

async function rowReplay(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, LONG_FLIGHT.query, DESKTOP, chromeBin);
  const press = (label) =>
    boot.page.evaluate((text) => {
      const button = [...document.querySelectorAll(".card[aria-label='Flight over'] button")].find((b) => b.textContent === text);
      button?.click();
      return button !== undefined;
    }, label);
  const distance = (page) => page.evaluate(() => document.querySelector(".card[aria-label='Flight over'] .stats dd")?.firstChild?.textContent ?? null);
  try {
    await boot.settle(1500);
    const invitation = await boot.page.evaluate(() => document.querySelector(".card[aria-label='Welcome'] .sub")?.textContent ?? "");
    check("replay: the invitation names the launch of the address", invitation.startsWith("Huffman Prairie"), { invitation });
    await boot.fly();
    await boot.untilStage("engine-ready", 20000);
    // The pilot pulls, lets go and pushes: inputs no hands-off launch has.
    await boot.settle(3000);
    for (const [key, ms] of [["s", 500], ["w", 700], ["s", 400]]) {
      await boot.page.keyboard.down(key);
      await boot.settle(ms);
      await boot.page.keyboard.up(key);
      await boot.settle(300);
    }
    const end = await boot.waitResult();
    check("replay: the flight ends in a result", end.ok && end.state.result, { title: end.state.resultTitle, receipt: end.ended });
    const labels = await boot.page.evaluate(() => [...document.querySelectorAll(".card[aria-label='Flight over'] .stats dd")].map((dd) => dd.querySelector("small")?.textContent));
    check("replay: every figure on the card says it is estimated", labels.length >= 4 && labels.every((text) => text === "estimated"), { labels });
    const flown = await distance(boot.page);
    await boot.shot("replay-01-result");

    check("replay: the card offers the replay", await press("Watch it again"));
    const half = await boot.page.evaluate(() => {
      const at = document.querySelector(".replay input[type='range']");
      at.value = String(Number(at.max) / 2);
      at.dispatchEvent(new Event("input"));
      [...document.querySelectorAll(".replay .seg button")].find((b) => b.textContent === "¼×")?.click();
      return Number(at.max) / 2;
    });
    await boot.settle(1000);
    const slow = await boot.state();
    check("replay: it jumps to the middle and runs on at a quarter of the speed", !slow.result && slow.timeS >= half - 0.1 && slow.timeS < half + 0.8, { half, shown: slow.timeS });
    await boot.shot("replay-02-slow");
    await boot.page.keyboard.press("p");
    const held = (await boot.state()).timeS;
    await boot.settle(600);
    check("replay: P holds it", (await boot.state()).timeS === held, { held });
    await boot.page.keyboard.press("Escape");
    check("replay: Escape goes back to the result", (await boot.until((s) => s.result)).ok);

    check("replay: the card explains the pitching", (await press("Why it porpoised")) || (await press("How the nose moved")));
    const why = await boot.page.evaluate(() => {
      const panel = document.querySelector(".panel.why");
      return { open: !panel.hidden, sentence: panel.querySelector(".lead").textContent, lines: panel.querySelectorAll("svg path").length, rows: panel.querySelectorAll("tbody tr").length };
    });
    // This launch has the assist on: the nose, the elevator as the pilot asked and as the engine applied it.
    check("replay: with a sentence, three lines and a table of the same numbers", why.open && why.sentence.length > 20 && why.lines === 3 && why.rows > 5, why);
    await boot.shot("replay-03-why");
    await boot.page.keyboard.press("Escape");
    await boot.until((s) => s.result);

    check("replay: the card gives a link", await press("Copy a link to this flight"));
    await boot.settle(500);
    const link = new URL(await boot.page.evaluate(() => window.location.href));
    check("replay: the address holds the flight", link.hash.startsWith("#flight=1~"), { characters: link.hash.length });
    check("replay: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });

    const fresh = await Boot.open(baseUrl, link.search.slice(1) + link.hash, DESKTOP, chromeBin);
    try {
      await fresh.settle(1500);
      await fresh.shot("replay-04-link");
      await fresh.fly();
      const again = await fresh.waitResult();
      const repeated = await distance(fresh.page);
      check("replay: the link flies the same flight in a fresh browser", DIGEST.test(end.ended?.digest ?? "") && again.ended?.digest === end.ended?.digest && repeated === flown, {
        first: { ...end.ended, distance: flown },
        again: { ...again.ended, distance: repeated },
      });
      check("replay: and the card says so", (again.state.resultText ?? "").includes("every number came out the same"));
      check("replay: nothing went wrong there", fresh.problems.length === 0, { problems: fresh.problems });
      await fresh.shot("replay-05-same");
    } finally {
      await fresh.close("replay-link");
    }
  } finally {
    await boot.close("replay");
  }
}

/** Off the derrick into 16 mph with the assist on: the launch that stays in the air for long with nobody at the lever. */
const LONG_FLIGHT = { query: "launch=huffman1904Catapult&wind=16&assist=1", scenario: SCENARIO.huffman1904Catapult, headwindMps: windFromMph(16) };

/**
 * The air at the page's own moment and place, worked out apart from the page: the long flight flown here by the same
 * engine package to the same step.
 */
async function airApart(timeS, at) {
  const { scenario, headwindMps } = LONG_FLIGHT;
  const pkg = await import("../src/wasm-pkg/fs_flyer_wasm.js");
  await pkg.default({ module_or_path: readFileSync(path.resolve(import.meta.dirname, "../src/wasm-pkg/fs_flyer_wasm_bg.wasm")) });
  const sim = new pkg.FlyerDynamicAircraft(scenario, headwindMps);
  sim.set_assist(true);
  const words = new Float64Array(SNAPSHOT_F64S);
  const throttle = pilotThrottle();
  let power = 1;
  for (let step = 0; step < 3000 && words[0] < timeS; step += 1) {
    sim.set_controls(0, 0, power, -headwindMps, 0, 0);
    sim.advance(STEP_S, 1);
    sim.snapshot_into(words);
    power = throttle(words);
  }
  const record = new Float64Array(sim.air_len);
  sim.air_into(record);
  const air = new pkg.FlyerAirView(scenario, Float64Array.from(designValues(asBuilt(1903))));
  air.show(record);
  const probe = Array.from(air.probe(...at));
  sim.free();
  air.free();
  return { timeS: words[0], wind: probe.slice(0, 3), wings: probe.slice(3, 6), propellers: probe.slice(6, 9) };
}

async function rowAir(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, LONG_FLIGHT.query, DESKTOP, chromeBin);
  const views = ["Forces", "Streamlines past the wings", "Smoke", "Vortex lines", "Wind arrows", "Probe"];
  const flip = (label) =>
    boot.page.evaluate((text) => {
      [...document.querySelectorAll(".air-switch")].find((l) => l.textContent === text)?.querySelector("input").click();
    }, label);
  const status = () => boot.page.evaluate(() => Number(/^At ([\d.]+) s/.exec(document.querySelector(".air-status")?.textContent ?? "")?.[1] ?? "NaN"));
  /** What the page logs about the views after `act` has changed them. */
  const logged = async (act) => {
    const before = boot.stage("air-view").length;
    await act();
    const deadline = Date.now() + 15000;
    while (Date.now() < deadline && boot.stage("air-view").length === before) await boot.settle(50);
    return boot.stage("air-view").length > before ? boot.stage("air-view").at(-1) : null;
  };
  /** The time between frames [ms]: the middle one, and the one that 19 of 20 stay under. */
  const frames = () =>
    boot.page.evaluate(
      () =>
        new Promise((resolve) => {
          const times = [];
          let last = performance.now();
          const tick = () => {
            const now = performance.now();
            times.push(now - last);
            last = now;
            if (times.length < 61) requestAnimationFrame(tick);
            else {
              const sorted = times.slice(1).sort((a, b) => a - b);
              resolve({ medianMs: Number(sorted[30].toFixed(1)), p95Ms: Number(sorted[57].toFixed(1)) });
            }
          };
          requestAnimationFrame(tick);
        }),
    );
  try {
    await boot.settle(1500);
    await boot.fly();
    const flying = await boot.until((s) => s.timeS >= 7, 40000);
    check("air: the Flyer is in the air", flying.ok, { timeS: flying.state.timeS, status: flying.state.status });
    await boot.page.keyboard.press("p");
    await boot.settle(300);
    const gl = await boot.page.evaluate(() => {
      const probe = document.createElement("canvas").getContext("webgl2");
      const info = probe?.getExtension("WEBGL_debug_renderer_info");
      return info ? probe.getParameter(info.UNMASKED_RENDERER_WEBGL) : null;
    });
    check("air: the page draws on without any view", await boot.drawing(), { ...(await frames()), gl });

    // Each picture by itself, in the pause.
    const first = await logged(() => boot.page.click('button[aria-label="Air"]'));
    check("air: opening the panel shows the streamlines", first?.views.join() === "streamlines" && first.points > 400, first ?? {});
    await flip(views[1]);
    let probed = null;
    for (const [i, label] of views.entries()) {
      const log = await logged(() => flip(label));
      check(`air: ${label.toLowerCase()} in a pause`, log !== null && log.views.length === 1 && Math.abs(log.circulationError) < 0.02, { ...log, ...(await frames()) });
      await boot.shot(`air-0${i + 1}-${label.split(" ")[0].toLowerCase()}`);
      if (label === "Probe") probed = log;
      else await flip(label);
    }

    // The number at the probe is the engine's own, to the last bit.
    const apart = await airApart(probed.timeS, probed.probe.at);
    check(
      "air: the probe shows what the engine flown apart from the page has there",
      apart.timeS === probed.timeS && ["wind", "wings", "propellers"].every((part) => apart[part].every((v, k) => v === probed.probe[part][k])),
      { page: probed.probe, apart },
    );
    const together = await boot.page.evaluate(() => [...document.querySelectorAll(".air-reading tbody tr")].find((tr) => tr.firstChild.textContent === "Together")?.textContent ?? "");
    const all = [0, 1, 2].map((k) => probed.probe.wind[k] + probed.probe.wings[k] + probed.probe.propellers[k]);
    check("air: and the panel prints it", together === `Together${[all[0], all[1], -all[2]].map((v) => v.toFixed(2).replace("-", "−")).join("")}`, { together, all });

    // The ball can be dragged: look for where the pointer turns into a hand.
    const hold = await (async () => {
      for (let y = 180; y < 700; y += 22) {
        for (let x = 100; x < 860; x += 22) {
          await boot.page.mouse.move(x, y);
          if ((await boot.page.evaluate(() => document.querySelector("#app canvas").style.cursor)) === "grab") return { x, y };
        }
      }
      return null;
    })();
    check("air: the probe can be taken hold of", hold !== null, { hold });
    if (hold !== null) {
      const moved = await logged(async () => {
        await boot.page.mouse.down();
        await boot.page.mouse.move(hold.x + 70, hold.y - 50, { steps: 4 });
        await boot.page.mouse.up();
      });
      const shift = moved === null ? 0 : Math.hypot(...moved.probe.at.map((v, k) => v - probed.probe.at[k]));
      check("air: and dragged to another place, whose air is then shown", shift > 0.3 && moved.probe.wings.some((v, k) => v !== probed.probe.wings[k]), { shift, moved });
    }

    // All of them, in flight.
    for (const label of views.slice(0, -1)) await flip(label);
    await boot.page.keyboard.press("p");
    const from = await status();
    const inFlight = await frames();
    await boot.settle(1000);
    const to = await status();
    check("air: all six follow the flight", to - from > 0.8 && (await boot.drawing()), { from, to, ...inFlight });
    await boot.shot("air-07-all");
    await boot.page.click('button[aria-label="Air"]');
    check("air: they stay on with the panel closed", (await boot.state()).panels.length === 0);
    await boot.shot("air-08-closed");

    // And in the replay, where one Escape closes the panel and not the replay.
    const end = await boot.waitResult();
    check("air: the flight ends in a result", end.ok && end.state.result, { title: end.state.resultTitle });
    await boot.page.evaluate(() => [...document.querySelectorAll(".card[aria-label='Flight over'] button")].find((b) => b.textContent === "Watch it again")?.click());
    await boot.page.keyboard.press("p");
    await boot.page.click('button[aria-label="Air"]');
    const clock = await boot.page.evaluate(() => {
      const at = document.querySelector(".replay input[type='range']");
      at.value = String(Number(at.max) / 2);
      at.dispatchEvent(new Event("input"));
      return Number(at.max) / 2;
    });
    const deadline = Date.now() + 10000;
    while (Date.now() < deadline && !(Math.abs((await status()) - clock) <= 0.1)) await boot.settle(100);
    check("air: a jump in the replay shows the air of that moment", Math.abs((await status()) - clock) <= 0.1, { clock, shown: await status() });
    await boot.shot("air-09-replay");
    await boot.page.keyboard.press("Escape");
    const under = await boot.page.evaluate(() => ({ panel: !document.querySelector(".panel.air").hidden, replay: !document.querySelector(".replay").hidden }));
    check("air: Escape closes the panel and leaves the replay", !under.panel && under.replay, under);
    check("air: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("air");
  }
}

async function rowConditions(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.settle(2000);
    await boot.page.click(".card[aria-label='Welcome'] .row button:not(.primary)");
    const opened = await boot.until((s) => s.panels.includes("Conditions"));
    check("conditions: the panel opens over the invitation", opened.ok && !opened.state.welcome, { panels: opened.state.panels });
    /** The buttons for the lever and the engine that the Conditions panel shows. */
    const inFlight = () =>
      boot.page.evaluate(() =>
        [...document.querySelectorAll(".panel[aria-label='Conditions'] button")].filter((b) => /canard lever|engine/.test(b.textContent) && b.getClientRects().length > 0).map((b) => b.textContent),
      );
    check("conditions: no button for a lever or an engine that this flight does not have", (await inFlight()).length === 0, { shown: await inFlight() });
    await boot.page.evaluate(() => document.querySelector(".panel input[value='huffman1904Catapult']")?.click());
    await boot.shot("conditions-01-panel");
    await boot.page.click(".panel .primary");
    const ready = await boot.untilStage("engine-ready", 20000);
    check("conditions: the catapult launch is built", ready?.scenario === "huffman1904Catapult", { scenario: ready?.scenario ?? null });
    const s = await boot.state();
    check("conditions: the page names the new launch, and so does the address", s.brand === "Huffman Prairie · 1904" && s.search.includes("launch=huffman1904Catapult") && s.search.includes("assist=0"), {
      brand: s.brand,
      search: s.search,
    });
    const end = await boot.waitResult();
    check("conditions: the catapult flight ends in a result", end.ok && end.state.result && RESULT_TITLES.includes(end.state.resultTitle), {
      title: end.state.resultTitle,
      receipt: end.ended,
    });
    await boot.shot("conditions-02-result");
    // The wind of a recorded flight, beside what happened that day.
    await boot.page.click('button[aria-label="Conditions"]');
    await boot.until((st) => st.panels.includes("Conditions"));
    await boot.page.click(".the-four summary");
    await boot.shot("conditions-03-the-four");
    const offered = await boot.page.evaluate(() => [...document.querySelectorAll(".the-four button")].map((b) => b.previousElementSibling?.textContent ?? ""));
    check("conditions: the four flights of 1903 are offered with both distances", offered.length === 4 && offered.every((t) => /that day\. Simulated: /.test(t)), { offered });
    await boot.page.evaluate(() => document.querySelectorAll(".the-four button")[3]?.click());
    const windy = await boot.until((st) => st.search.includes("launch=kittyHawkDec17"));
    check("conditions: the fourth flight's wind and gusts are in the address", windy.ok && /wind=21&/.test(windy.state.search) && /gust=\d+/.test(windy.state.search), {
      search: windy.state.search,
    });
    // Another aircraft: the weight forward and the wings level. The panel says what that does before it flies.
    await boot.page.click('button[aria-label="Conditions"]');
    await boot.until((st) => st.panels.includes("Conditions"));
    const says = () => boot.page.evaluate(() => document.querySelector(".aircraft .stability").textContent);
    const answered = async (before) => {
      for (let i = 0; i < 240; i += 1) {
        const text = await says();
        if (text !== before && text.includes("Hands off")) return text;
        await boot.settle(250);
      }
      return says();
    };
    const doubling = (text) => Number(/doubles? every ([\d.]+) s/.exec(text)?.[1]);
    const as1903 = await answered("");
    await boot.page.evaluate(() => {
      for (const [name, value] of [["Centre of gravity", "12"], ["Wing tips", "0"]]) {
        const slider = document.querySelector(`.aircraft input[aria-label^="${name}"]`);
        slider.value = value;
        slider.dispatchEvent(new Event("input"));
      }
    });
    const changed = await answered(as1903);
    check("conditions: with the weight forward the nose runs away more slowly, and the panel says so", doubling(changed) > doubling(as1903), { as1903, changed });
    await boot.shot("conditions-04-aircraft");
    await boot.page.click(".panel .primary");
    const other = await boot.until((st) => st.search.includes("cg=12") && st.search.includes("droop=0") && st.timeS > 0.5);
    check("conditions: the changed aircraft flies, and the address holds it", other.ok && (await boot.drawing()), { search: other.state.search, timeS: other.state.timeS });
    await boot.shot("conditions-05-level-wings");
    // The brothers' second machine, with a stabilizer of today.
    await boot.page.click('button[aria-label="Conditions"]');
    await boot.until((st) => st.panels.includes("Conditions"));
    const before1905 = await says();
    await boot.page.evaluate(() => {
      const machine = document.querySelector(".aircraft select");
      machine.value = "1905";
      machine.dispatchEvent(new Event("change"));
      document.querySelector('.aircraft input[type="checkbox"]').click();
    });
    const of1905 = await answered(before1905);
    check("conditions: the engine says how the machine of 1905 holds its nose", Number.isFinite(doubling(of1905)) && doubling(of1905) !== doubling(changed), { of1905 });
    const sliders = await boot.page.evaluate(() => [...document.querySelectorAll('.aircraft input[type="range"]')].map((s) => s.value));
    check("conditions: the sliders rest where the brothers had that machine", sliders.join() === "0,7.5,0,21,8.5", { sliders });
    await boot.shot("conditions-06-1905-panel");
    await boot.page.evaluate(() => [...document.querySelectorAll(".panel label.radio")].find((l) => /canard on its real hinge/.test(l.textContent)).querySelector("input").click());
    await boot.page.click(".panel .primary");
    const second = await boot.until((st) => st.search.includes("aircraft=1905") && st.search.includes("stabilizer=1") && !st.search.includes("cg=") && st.timeS > 0.5);
    check("conditions: the machine of 1905 flies, and the address holds it", second.ok && (await boot.drawing()), { search: second.state.search, timeS: second.state.timeS });
    const help = await boot.page.evaluate(() => [...document.querySelectorAll("button[aria-label]")].map((b) => b.getAttribute("aria-label")).filter((l) => /^(Assist|Stabilizer) /.test(l)));
    check("conditions: the toolbar says that the assist is a stabilizer now", help.join() === "Stabilizer on", { help });
    await boot.page.click('button[aria-label="Conditions"]');
    check("conditions: with the canard on its hinge its lever can be let go", (await inFlight()).join() === "Let go of the canard lever", { shown: await inFlight() });
    await boot.shot("conditions-07-1905");
    check("conditions: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("conditions");
  }
}

async function rowKeyboard(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.settle(1500);
    await boot.fly();
    await boot.untilStage("engine-ready", 20000);
    await boot.settle(1000);
    await boot.page.keyboard.down("s");
    await boot.settle(700);
    await boot.page.keyboard.up("s");
    const pulled = await boot.state();
    check("keyboard: S pulls the lever", pulled.canard > 0.3, { canard: pulled.canard });
    await boot.settle(600);
    const held = await boot.state();
    check("keyboard: the lever stays where it was left", Math.abs(held.canard - pulled.canard) < 1e-9, { canard: held.canard });
    await boot.page.keyboard.down(" ");
    await boot.settle(2200);
    await boot.page.keyboard.up(" ");
    const centred = await boot.state();
    check("keyboard: Space brings the lever back", centred.canard < 0.01, { canard: centred.canard });
    // The wind slider, focused during the flight: its arrows are its own.
    await boot.page.click('button[aria-label="Conditions"]');
    const opened = await boot.until((s) => s.panels.includes("Conditions"));
    check("keyboard: the panel opens during a flight", opened.ok, { panels: opened.state.panels });
    await boot.page.focus(".panel input[type='range']");
    const before = await boot.state();
    await boot.page.keyboard.press("ArrowRight");
    await boot.page.keyboard.press("ArrowRight");
    await boot.settle(600);
    const after = await boot.state();
    check("keyboard: a focused slider takes its own arrows", Number(after.windSlider) === Number(before.windSlider) + 1, {
      before: before.windSlider,
      after: after.windSlider,
    });
    check("keyboard: and the aircraft does not", Math.abs(after.canard - before.canard) < 1e-9, { before: before.canard, after: after.canard });
    await boot.page.keyboard.press("Escape");
    await boot.settle(400);
    const closed = await boot.state();
    check("keyboard: Escape closes the panel", !closed.panels.includes("Conditions"), { panels: closed.panels });
    check("keyboard: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("keyboard");
  }
}

async function rowMobile(baseUrl, chromeBin) {
  // Upright.
  let boot = await Boot.open(baseUrl, RECORDED, { width: 390, height: 844, touch: true }, chromeBin);
  try {
    await boot.settle(3500);
    let s = await boot.state();
    check("mobile: the page knows a finger from a mouse", s.pointer === "coarse", { pointer: s.pointer });
    check("mobile: the bar leaves the view to the scene", s.barHeight <= 0.25 * 844 && s.welcome, { barHeight: s.barHeight });
    check("mobile: the toolbar fits, with its menu", s.toolbarItems.includes("Menu") && !s.toolbarItems.includes("About"), { toolbar: s.toolbarItems });
    await boot.shot("mobile-01-invitation");
    await boot.page.click('button[aria-label="Menu"]');
    const menu = await boot.until((st) => st.menuItems.length > 0);
    check("mobile: the menu holds the five lesser controls, named", menu.state.menuItems.join("|") === "Sound on|Air|Lab|Conditions|About", {
      items: menu.state.menuItems,
    });
    await boot.shot("mobile-02-menu");
    await boot.page.click('.more button[aria-label="Conditions"]');
    const opened = await boot.until((st) => st.panels.includes("Conditions"));
    const apply = opened.state.applyButton;
    const panel = opened.state.panel;
    check(
      "mobile: Conditions opens, and its button is in reach without scrolling",
      opened.ok && apply !== null && panel !== null && apply.top >= panel.top && apply.bottom <= panel.bottom + 0.5,
      { apply, panel },
    );
    await boot.shot("mobile-03-conditions");
    await boot.page.click(".panel .primary");
    const ready = await boot.untilStage("engine-ready", 20000);
    check("mobile: the launch starts from the panel", ready !== null, { scenario: ready?.scenario ?? null });
    await boot.settle(1500);
    s = await boot.state();
    check("mobile: in flight the bar keeps to its three rows", s.barHeight <= 0.28 * 844, { barHeight: s.barHeight });
    await boot.shot("mobile-04-flight");
    check("mobile: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("mobile");
  }
  // On its side.
  boot = await Boot.open(baseUrl, RECORDED, { width: 844, height: 390, touch: true }, chromeBin);
  try {
    await boot.settle(3500);
    const s = await boot.state();
    check("landscape: the bar takes little of a short view", s.barHeight <= 0.36 * 390, { barHeight: s.barHeight });
    const edges = await boot.page.evaluate(() =>
      [...document.querySelectorAll(".bar button")].filter((b) => b.getClientRects().length > 0).map((b) => b.getBoundingClientRect().right),
    );
    check("landscape: every control is inside the view", edges.length > 0 && Math.max(...edges) <= 836, { rightmost: Math.max(...edges) });
    await boot.shot("mobile-05-landscape");
    await boot.page.click(".card[aria-label='Welcome'] .primary");
    await boot.untilStage("engine-ready", 20000);
    await boot.settle(1500);
    const run = await boot.state();
    check("landscape: in flight the bar keeps to two rows", run.barHeight <= 0.36 * 390, { barHeight: run.barHeight });
    await boot.shot("mobile-06-landscape-flight");
    check("landscape: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("landscape");
  }
}

async function rowInstruments(baseUrl, chromeBin) {
  // Static falsifier on the BUILT dist/ bundle: zero synthetic repeated-hex digests or fabricated passes.
  const assetsDir = path.resolve(import.meta.dirname, "../dist/assets");
  const jsFiles = existsSync(assetsDir) ? readdirSync(assetsDir).filter((f) => f.endsWith(".js")) : [];
  let syntheticDigestHits = 0;
  for (const file of jsFiles) {
    const text = readFileSync(path.join(assetsDir, file), "utf8");
    if (text.includes("a".repeat(64)) || text.includes("b".repeat(64))) syntheticDigestHits += 1;
  }
  check("instruments: built bundle has no synthetic repeated-hex digests", jsFiles.length > 0 && syntheticDigestHits === 0, {
    jsFiles: jsFiles.length,
    syntheticDigestHits,
  }, { falsifier: true });

  // Live headless Chrome check on built page with ?inst=badges,scorecard,applicability,tracers,eigenmodes,sweeps:
  const boot = await Boot.open(
    baseUrl,
    "inst=badges,scorecard,applicability,tracers,eigenmodes,sweeps",
    DESKTOP,
    chromeBin,
  );
  try {
    await boot.settle(1500);
    await boot.page.click("button[aria-label='About']");
    const aboutOpen = await boot.until((s) => s.panels.includes("About this model"), 5000);
    check("instruments: About panel opens on the built page", aboutOpen.ok, { panels: aboutOpen.state?.panels ?? [] });

    const domAudit = await boot.page.evaluate((controls) => {
      const panel = document.querySelector("aside.panel[aria-label='About this model']");
      const details = panel?.querySelector("details");
      if (details) details.open = true;
      const panelText = panel?.textContent ?? "";
      const fullText = document.body.textContent ?? "";
      const names = [...document.querySelectorAll("button, [role='slider']")].map((el) => el.getAttribute("aria-label") ?? "");
      return {
        namesWhatIsAbsent: ["tracers", "eigenmodes", "demo=1", "badges", "scorecard"].filter((word) => panelText.includes(word)),
        saysEstimated: panelText.includes("Every number here is Estimated"),
        rowsWithoutControl: controls.filter((control) => !names.some((name) => name.startsWith(control))),
        hasSyntheticA64: fullText.includes("a".repeat(64)),
        hasSyntheticB64: fullText.includes("b".repeat(64)),
      };
    }, ORIGIN_ROWS.flatMap((row) => (row.control === undefined ? [] : [row.control])));
    check("instruments: About names nothing the page lacks", domAudit.namesWhatIsAbsent.length === 0, domAudit, { falsifier: true });
    check("instruments: every control the About table names is on the page", domAudit.rowsWithoutControl.length === 0, domAudit, { falsifier: true });
    check("instruments: About says every number is Estimated", domAudit.saysEstimated, domAudit, { falsifier: true });
    check("instruments: live DOM contains zero fabricated 64-hex digests", !domAudit.hasSyntheticA64 && !domAudit.hasSyntheticB64, domAudit, { falsifier: true });
    await boot.shot("instruments-01-about-disclosures");
    check("instruments: nothing went wrong in Chrome", boot.problems.length === 0, { problems: boot.problems });
  } finally {
    await boot.close("instruments");
  }
}

/* --------------------------------- main --------------------------------- */

/** A Chrome to drive: the one the environment names, else the usual places. Null when there is none. */
function resolveChromeBin() {
  const candidates = [
    process.env.WF_CHROME_BIN,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  return candidates.find((candidate) => candidate !== undefined && existsSync(candidate)) ?? null;
}

const chromeBin = resolveChromeBin();
if (!chromeBin) {
  console.error(JSON.stringify({ suite: SUITE, verdict: "REFUSED", code: "CHROME_NOT_FOUND", hint: "set WF_CHROME_BIN" }));
  process.exit(5);
}

const serve = await startVitePreview();
const rows = rowArg === "all" ? ROWS : [rowArg];
try {
  for (const row of rows) {
    console.log(JSON.stringify({ suite: SUITE, step: `row ${row}: start`, ms: Date.now() - startedAt }));
    await { welcome: rowWelcome, recorded: rowRecorded, winds: rowWinds, determinism: rowDeterminism, restart: rowRestart, replay: rowReplay, air: rowAir, conditions: rowConditions, keyboard: rowKeyboard, mobile: rowMobile, instruments: rowInstruments }[
      row
    ](serve.baseUrl, chromeBin);
  }
} catch (error) {
  failures += 1;
  console.log(JSON.stringify({ suite: SUITE, step: "a row threw", ok: false, message: String(error?.stack ?? error) }));
} finally {
  serve.stop();
}

const verdict = falsifierFailures > 0 ? "FALSIFIER_FAILED" : failures > 0 ? "FAIL" : "PASS";
const summary = { suite: SUITE, verdict, rows, failures, falsifierFailures, ms: Date.now() - startedAt, artifacts: artifactDir };
writeFileSync(path.join(artifactDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`);
console.log(JSON.stringify(summary));
process.exit(verdict === "PASS" ? 0 : verdict === "FALSIFIER_FAILED" ? 4 : 3);
