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
//   determinism  two fresh boots of one launch give the same receipt, and another wind does not
//   restart      a restart from the pilot's seat rewinds the clock and the page keeps drawing
//   conditions   the catapult launch is chosen on the panel and flown
//   keyboard     the keys move the controls, Space recentres them, a focused slider keeps its arrows
//   mobile       a phone's bar, menu and panel work by touch, upright and on its side
//   instruments  About names only what the page has, and the bundle fabricates no evidence digests
//
// Exit: 0 pass · 3 a check failed · 4 the falsifier failed · 5 setup refusal.
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";
import { ORIGIN_ROWS } from "../src/menu.ts";
import { makeArtifactDir, startVitePreview } from "./serve.mjs";

const SUITE = "wf-page-e2e";
const argv = process.argv.slice(2);
const rowArg = argv.find((a) => a.startsWith("--row="))?.slice(6) ?? "all";
const ROWS = ["welcome", "recorded", "determinism", "restart", "conditions", "keyboard", "mobile", "instruments"];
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
const RESULT_TITLES = ["No launch", "Flying", "Back on the sand", "Down on the sand", "Flew on", "The engine stopped"];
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
    await boot.settle(4000);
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
    check("recorded: the result is the one the model's numbers give", end.state.resultTitle === "Down on the sand", {
      title: end.state.resultTitle,
      titles: RESULT_TITLES,
    });
    check(
      "recorded: the result reports the ground-effect liftoff and touchdown after leaving the rail",
      (end.state.resultText ?? "").includes("Off the rail at") &&
        (end.state.resultText ?? "").includes("after leaving the rail") &&
        (end.state.resultText ?? "").includes("hard arrival"),
      { text: end.state.resultText },
    );
    check(
      "recorded: the end carries a receipt of every snapshot",
      DIGEST.test(receipt.digest ?? "") && receipt.outcome === "stopped" && receipt.snapshots > 300 && Math.abs((receipt.timeS ?? 0) - 14.2) < 1.5,
      { receipt },
    );
    check("recorded: the state reads at rest, with no rate left over", end.state.status === "At rest on the sand", { status: end.state.status });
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

async function rowConditions(baseUrl, chromeBin) {
  const boot = await Boot.open(baseUrl, RECORDED, DESKTOP, chromeBin);
  try {
    await boot.settle(2000);
    await boot.page.click(".card[aria-label='Welcome'] .row button:not(.primary)");
    const opened = await boot.until((s) => s.panels.includes("Conditions"));
    check("conditions: the panel opens over the invitation", opened.ok && !opened.state.welcome, { panels: opened.state.panels });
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
    check("conditions: nothing went wrong", boot.problems.length === 0, { problems: boot.problems });
    await boot.shot("conditions-02-result");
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
    check("mobile: the menu holds the four lesser controls, named", menu.state.menuItems.join("|") === "Sound on|Lab|Conditions|About", {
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
    await { welcome: rowWelcome, recorded: rowRecorded, determinism: rowDeterminism, restart: rowRestart, conditions: rowConditions, keyboard: rowKeyboard, mobile: rowMobile, instruments: rowInstruments }[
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
