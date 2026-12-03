/**
 * Headless Chrome run of public/live/try-your-kitchen.html (bead frankensim-hzfis.17).
 *
 * Serves public/ on 127.0.0.1 and checks, with 0 console and page errors:
 *   - phone (375x812, touch, CPU throttled 4x): the engine loads; the load time is logged; no
 *     horizontal overflow;
 *   - desktop: the commissary request and change set run in the page's worker, and the report.html
 *     in the sandboxed frame has the digest the native binary's report.html has (parity.json);
 *   - desktop: the mall kitchen's request alone shows kitchen-run's report sections.
 * One log line per case.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC = path.resolve(HERE, "../public");
const FIXTURES = path.resolve(HERE, "../../../crates/fs-cli/tests/kitchen_wasm_parity");
const PAGE = "/live/try-your-kitchen.html";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const CHROME = [process.env.CHROME_PATH, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium"].filter(Boolean);

function serve() {
  return createServer((req, res) => {
    const rel = decodeURIComponent(new URL(req.url, "http://x").pathname);
    const file = path.join(PUBLIC, rel);
    if (!file.startsWith(PUBLIC) || !existsSync(file)) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream" });
    res.end(readFileSync(file));
  });
}

async function open(browser, base, errors, { mobile }) {
  const page = await browser.newPage();
  page.on("console", (m) => { if (m.type() === "error") errors.push(`console: ${m.text()}`); });
  page.on("pageerror", (e) => errors.push(`page: ${e.message}`));
  if (mobile) {
    await page.setViewport({ width: 375, height: 812, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
    await page.emulateCPUThrottling(4);
  } else {
    await page.setViewport({ width: 1440, height: 900 });
  }
  const t = Date.now();
  await page.goto(base + PAGE, { waitUntil: "load" });
  await page.waitForSelector("body[data-load-ms]", { timeout: 60_000 });
  const engineMs = Number(await page.$eval("body", (b) => b.dataset.loadMs));
  return { page, engineMs, readyMs: Date.now() - t };
}

async function run(page, request, changes) {
  await (await page.$("#request")).uploadFile(path.join(FIXTURES, request));
  if (changes) await (await page.$("#changes")).uploadFile(path.join(FIXTURES, changes));
  await page.waitForSelector("#run:not([disabled])");
  await page.click("#run");
  await page.waitForSelector("body[data-kind]", { timeout: 120_000 });
  return page.$eval("body", (b) => ({ kind: b.dataset.kind, ms: Number(b.dataset.runMs) }));
}

const exe = CHROME.find((p) => existsSync(p));
assert.ok(exe, "Chrome not found (set CHROME_PATH)");
const parity = JSON.parse(readFileSync(path.join(FIXTURES, "parity.json"), "utf8"));
const server = serve();
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;
const browser = await puppeteer.launch({ executablePath: exe, headless: true, args: ["--no-sandbox"] });
const errors = [];
try {
  {
    const { page, engineMs, readyMs } = await open(browser, base, errors, { mobile: true });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    console.log(`case=try-your-kitchen viewport=375x812 cpu=4x engine_load_ms=${engineMs} page_ready_ms=${readyMs} overflow_px=${overflow}`);
    assert.ok(overflow <= 0, `horizontal overflow ${overflow}px`);
    await page.close();
  }
  {
    const { page, engineMs } = await open(browser, base, errors, { mobile: false });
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
    await page.close();
  }
  {
    const { page } = await open(browser, base, errors, { mobile: false });
    const name = "mall_qsr_400";
    const r = await run(page, `${name}.request.json`, null);
    assert.equal(r.kind, "run");
    const sections = await page.$$eval("#result details summary", (s) => s.map((x) => x.textContent));
    console.log(`case=try-your-kitchen viewport=1440x900 exemplar=${name} run_ms=${r.ms} sections=${sections.length}`);
    for (const s of ["circuits", "bill", "service"]) assert.ok(sections.includes(s), `section ${s}`);
    await page.close();
  }
  console.log(`case=try-your-kitchen errors=${errors.length}`);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  server.close();
}
