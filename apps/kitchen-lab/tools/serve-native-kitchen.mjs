/**
 * Local Native Loopback Companion for apps/kitchen-lab (`tools/serve-native-kitchen.mjs`).
 *
 * Mirrors apps/instrument-lab/tools/serve-native-wind.mjs:
 * - Serves the built Lab or (--studio) Studio app and API on the same origin
 * - Exposes `GET /api/status` disclosing whether native `frankensim` binary is available
 * - Exposes `POST /api/run-fsim` validating raw `.fsim` edits against Law V-L16 OEM gate
 *   and invoking native `frankensim` with bounded memory/wall-time timeout to return
 *   structural project validation (or an HTTP 503 JSON explanation when the
 *   native binary is not built yet).
 */

import { execFile, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { access, mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import { constants, existsSync, readFileSync } from "node:fs";
import http from "node:http";
import { createInterface } from "node:readline";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(HERE, "..");
const MAX_FSIM_BYTES = 256 * 1024;
const NATIVE_TIMEOUT_MS = 30_000;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".map": "application/json",
};

// Former Law V-L16 OEM token hashes, now empty: the owner lifted V-L16 on
// 2026-11-28 so equipment can be named by make and model.
const OEM_HASHES = new Set();

function fnv1a32(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i) & 0xff;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function findOemLeak(text) {
  const lower = text.toLowerCase();
  for (const tok of lower.match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) ?? []) {
    if (OEM_HASHES.has(fnv1a32(tok))) return tok;
  }
  const words = lower.match(/[a-z0-9]+/g) ?? [];
  for (let i = 0; i < words.length; i += 1) {
    if (OEM_HASHES.has(fnv1a32(words[i]))) return words[i];
    if (i + 1 < words.length) {
      const bi = `${words[i]} ${words[i + 1]}`;
      if (OEM_HASHES.has(fnv1a32(bi))) return bi;
    }
  }
  return null;
}

export async function resolveNativeBinary() {
  const candidates = [
    process.env.FSIM_NATIVE_BIN,
    path.resolve(APP_ROOT, "..", "..", "target", "release", "frankensim"),
    path.resolve(APP_ROOT, "..", "..", "target", "debug", "frankensim"),
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      await access(c, constants.X_OK);
      const st = await stat(c);
      if (st.isFile()) return c;
    } catch {
      // try next
    }
  }
  return null;
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let settled = false;
    req.on("data", (chunk) => {
      if (settled) return;
      total += chunk.length;
      if (total > MAX_FSIM_BYTES) {
        settled = true;
        reject(new Error(`Request exceeds ${MAX_FSIM_BYTES} byte limit`));
      } else {
        chunks.push(chunk);
      }
    });
    req.on("end", () => {
      if (!settled) {
        settled = true;
        resolve(Buffer.concat(chunks).toString("utf8"));
      }
    });
    req.on("error", (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
  });
}

function runBinaryValidate(binPath, fsimPath) {
  return new Promise((resolve) => {
    const child = spawn(binPath, ["--json", "validate", fsimPath], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill("SIGKILL");
        resolve({ exitCode: 124, stdout, stderr: "Native execution timed out" });
      }
    }, NATIVE_TIMEOUT_MS);
    child.stdout.on("data", (d) => { stdout += d.toString("utf8"); });
    child.stderr.on("data", (d) => { stderr += d.toString("utf8"); });
    child.on("error", (err) => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        resolve({ exitCode: 127, stdout, stderr: String(err?.message ?? err) });
      }
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        resolve({ exitCode: code ?? 1, stdout, stderr });
      }
    });
  });
}

// A clean checkout ships kitchen-run in Kitchen Web. A local Lab build or
// explicit preview must supply its own complete pair, even if one file is missing.
export function kitchenRunPackage(live, engine = process.env.KITCHEN_RUN_WASM_DIR) {
  if (engine) return path.resolve(engine);
  const lab = path.join(live, "wasm-pkg-run");
  const { engines } = JSON.parse(readFileSync(path.join(live, "wasm-manifest.json"), "utf8"));
  if (Object.hasOwn(engines, "kitchen_run") ||
      existsSync(path.join(lab, "fs_kitchen_run.js")) ||
      existsSync(path.join(lab, "fs_kitchen_run_bg.wasm"))) {
    return lab;
  }
  return path.resolve(APP_ROOT, "../kitchen-web/public/wasm/kitchen-run");
}

// Only the explicitly selected native preview writes files or starts a CLI.
// Each invocation has its own directory. No client-supplied paths or flags.
async function runKitchen({ bin, directory }, { request, changes, task, tickets, routes, wiring, readings, climate, pricing, seconds = 180 }, signal, progress) {
  const maxSeconds = task === "crew" || task === "rush" ? 1200 : 600;
  if (!Number.isInteger(seconds) || seconds < 1 || seconds > maxSeconds)
    throw new Error(`Choose a time limit from 1 to ${maxSeconds} seconds.`);
  const compare = changes !== undefined;
  const motion = task === "motion";
  const checkup = task === "checkup", coldwatch = task === "coldwatch";
  const delivery = task === "delivery", tolerances = task === "uq", batch = task === "yield";
  function check(text, schema) {
    const data = typeof text === "string" && JSON.parse(text, (key, value) => {
      if (key === "csv" && typeof value === "string" && !(coldwatch && climate && value === "climate.csv"))
        throw new Error("Run requests that need external CSV files directly with the CLI.");
      return value;
    });
    if (schema === null) {
      // kitchen-motion takes a scene directly, with no request schema field.
      if (typeof data?.archetype_id !== "string" || !Array.isArray(data.staff) || !data.staff.length)
        throw new Error("Select a kitchen-motion scene with an archetype_id and staff actions.");
    } else if (data?.schema !== schema) throw new Error(`Expected ${schema}.`);
    return data;
  }
  const input = check(request, motion ? null : batch ? "frankensim-kitchen-cook-yield-request-v1"
    : delivery ? "frankensim-kitchen-delivery-request-v1"
    : tolerances ? "frankensim-kitchen-uq-spec-v1" : checkup ? "frankensim-kitchen-checkup-spec-v1"
    : coldwatch ? "frankensim-kitchen-coldwatch-request-v1" : "frankensim.kitchen_run_request.v1");
  const { operation } = input;
  const changeSet = compare && check(changes, "frankensim.kitchen_changes.v1");
  if (pricing !== undefined && task !== "purchase") throw new Error("Use Purchase payback to enter prices.");
  const files = [["request.json", coldwatch ? JSON.stringify(input) : request]];
  const cards = [];
  let args, purchase;
  if (checkup || coldwatch) {
    if (compare || wiring !== undefined || tickets !== undefined || routes !== undefined || (checkup && climate !== undefined))
      throw new Error("Only select the files for this study.");
    if (checkup) {
      check(readings, "frankensim-kitchen-checkup-readings-v1");
      files.push(["readings.json", readings]);
      args = ["kitchen-checkup", "request.json", "readings.json", "report"];
    } else {
      if (typeof readings !== "string" || !readings.trim()) throw new Error("Select the temperature log CSV.");
      if (climate !== undefined) {
        if (typeof climate !== "string" || !climate.trim() || operation?.cold_rooms?.climate?.csv !== "climate.csv")
          throw new Error("Select the climate CSV referenced in your request.");
        files.push(["climate.csv", climate]);
      }
      files.push(["log.csv", readings]);
      args = ["kitchen-coldwatch", "request.json", "log.csv", "report"];
    }
  } else if (readings !== undefined || climate !== undefined) {
    throw new Error("Choose an appliance checkup or cold-room log to use readings.");
  } else if (task === "service") {
    if (compare || tickets || routes || !wiring) throw new Error("Select just the kitchen request and panel wiring JSON.");
    check(wiring, "frankensim-kitchen-service-wiring-v1");
    files.push(["wiring.json", wiring]);
    args = ["kitchen-service", "request.json", "wiring.json", "report"];
  } else if (wiring !== undefined) {
    throw new Error("Choose Panel voltages to use a wiring file.");
  } else if (motion) {
    if (compare || tickets || routes) throw new Error("Select just the kitchen-motion scene.");
    // Each tick records a pose for every person and a sample for each moving object.
    // Bound the recording before the CLI allocates it, including very small time steps.
    const { dt_s = 0.05, max_duration_s = 20, racks = [], doors = [] } = input;
    if (![dt_s, max_duration_s].every(n => Number.isFinite(n) && n > 0) || ![racks, doors].every(Array.isArray))
      throw new Error("Motion scenes need positive times and arrays for any racks or doors.");
    const ticks = Math.ceil(max_duration_s / dt_s);
    if (ticks * (input.staff.length + racks.length + doors.length) > 32_768)
      throw new Error("Use a shorter motion scene or a larger dt_s. Lab accepts up to 32,768 person, rack and door samples.");
    args = ["kitchen-motion", "run", "request.json", "report"];
  } else if (batch) {
    if (compare || tickets || routes || input.model !== "porous")
      throw new Error("Select just a kitchen-opt cook-yield request using the porous model.");
    // The CLI looks above the request for data. Select installed entries here
    // so the saved request can use the same references in a private run folder.
    const foods = "data/matdb/kitchen-v1/foods";
    const entries = await readdir(path.resolve(APP_ROOT, "../..", foods), { withFileTypes: true });
    const product = entries.find(d => d.isDirectory() && d.name === input.product?.card);
    if (!product) throw new Error("Choose a product.card installed in the kitchen food catalog.");
    cards.push(path.join(foods, product.name, "constitutive.tsv"));
    if (input.oven != null) {
      const oven = ["astm-f1496/f1496-electric-convection-oven-15kw-5-pan",
        "astm-f2861/f2861-electric-combi-22kw-12-pan"].find(id => id === input.oven.astm_record);
      if (!oven) throw new Error("Choose an installed F1496 or F2861 oven record.");
      cards.push(path.join("data/kitchens/references", oven + ".json"));
    }
    args = ["kitchen-opt", "cook-yield", "request.json", "report"];
  } else if (delivery || tolerances) {
    if (compare || tickets || routes) throw new Error("Select only the study request.");
    args = [delivery ? "kitchen-delivery" : "kitchen-uq", "request.json", "report"];
  } else if (task === "startup" || task === "purchase") {
    if (tickets || routes) throw new Error("These studies use the operating schedule and bill only.");
    if (task === "startup") {
      if (compare || !operation?.startup) throw new Error("Choose a kitchen with operation.startup and its own schedule.");
      args = ["kitchen-capex", "demand-shave", "request.json", "report"];
    } else {
      if (!compare || !pricing?.prices) throw new Error("Enter a price for every option in the change set.");
      if (changeSet.options?.some(o => o.ops?.some(({ patch }) => patch && ("crew" in patch || "rush" in patch))))
        throw new Error("Purchase payback cannot compare staffing or ticket changes.");
      // The purchase command follows filenames in its input. Supply our own
      // references, never a path or a list of files from the client.
      purchase = JSON.stringify({ schema: "frankensim.kitchen_purchase.v1", kitchen: "request.json",
        changes: "changes.json", horizon_months: pricing.horizon_months, prices: pricing.prices });
      files.push(["changes.json", changes], ["purchase.json", purchase]);
      args = ["kitchen-capex", "capex-audit", "purchase.json", "report"];
    }
  } else if (task !== undefined) {
    if (compare || (task !== "crew" && task !== "rush")) throw new Error("Choose a single crew or ticket study.");
    if (!operation?.[task]) throw new Error(`This study needs operation.${task} in the kitchen request.`);
    const crew = task === "crew" && operation.crew;
    if (!crew || crew.tickets !== undefined || crew.routes !== undefined) {
      if (!tickets?.text || !routes?.text) throw new Error("Select the tickets CSV and menu routes JSON for this service.");
      check(routes.text, "frankensim-kitchen-menu-routes-v1");
      // Spatial reads two names from the request. Accept only the leaf names
      // of files selected for this run, never paths to other files on disk.
      if (crew && (crew.tickets !== tickets.name || crew.routes !== routes.name ||
          !/^[\w][\w. -]*\.csv$/i.test(crew.tickets) || !/^[\w][\w. -]*\.json$/i.test(crew.routes)))
        throw new Error("Use plain filenames in crew.tickets and crew.routes matching both selected files.");
      files.push([crew ? crew.tickets : "tickets.csv", tickets.text], [crew ? crew.routes : "routes.json", routes.text]);
    } else if (tickets || routes) {
      throw new Error("This crew uses a work list. Clear the ticket files to run it.");
    }
    args = crew ? ["kitchen-spatial", "run", "request.json", "report"]
                : ["kitchen-rush", "request.json", "tickets.csv", "routes.json", "report"];
  } else {
    if (compare) files.push(["changes.json", changes]);
    args = [compare ? "kitchen-whatif" : "kitchen-run", ...files.map(([name]) => name), "report", "--time-limit", String(seconds)];
  }
  signal.throwIfAborted();
  const cwd = await mkdtemp(path.join(directory, "run-"));
  const create = { flag: "wx", mode: 0o600 };
  if (delivery) {
    // Older CLIs read the packaging cards from disk. Use the same three
    // public cards as the compiled command, independent of uploaded names.
    for (const material of ["fsri-pp-unconditioned-2021", "fsri-pe-foam-pipe-unconditioned-2022", "fsri-xps-board-unconditioned-2022"])
      cards.push(path.join("data/matdb/seed-v1", material, "properties.tsv"));
  }
  for (const card of cards) {
    await mkdir(path.join(cwd, path.dirname(card)), { recursive: true, mode: 0o700 });
    await writeFile(path.join(cwd, card), await readFile(path.resolve(APP_ROOT, "../..", card)), create);
  }
  for (const [name, text] of files) await writeFile(path.join(cwd, name), text, create);
  const file = (name) => readFile(path.join(cwd, "report", name), "utf8");
  const kind = compare ? "kitchen_whatif" : "kitchen_run";
  try {
    const execution = promisify(execFile)(bin, ["--json", ...args], {
      cwd, signal, timeout: (task ? seconds : seconds + 15) * 1000, killSignal: "SIGKILL", maxBuffer: 512 * 1024,
      env: { ...process.env, RAYON_NUM_THREADS: "1" },
    });
    if (progress && !task && execution.child.stderr) {
      // Only forward the progress lines emitted by fs-cli's Live. Diagnostics
      // still follow the regular refusal path after the command exits.
      createInterface({ input: execution.child.stderr }).on("line", line => {
        if (/^(About \d+ .* in all\.|\d+ of \d+ appliance days run, about .+ left: .+)$/.test(line))
          progress(line);
      });
    }
    await execution;
  } catch (err) {
    if (err.killed) throw new Error(`Native study stopped at its time or output limit (${seconds} s requested). No complete result. See ${path.basename(cwd)} for the inputs.`);
    // Exit 6 can also mean refusal before any results were produced.
    if (!task && err.code === 6 && existsSync(path.join(cwd, "report", kind + ".json"))) {
      const json = await file(kind + ".json");
      if (JSON.parse(json).schema === `frankensim.${kind}.partial.v1`)
        return { json, partial: true, folder: path.basename(cwd) };
    }
    for (const line of [err.stderr, err.stdout].join("\n").split("\n")) {
      let item;
      try { item = JSON.parse(line); } catch { continue; }
      if (item.message) throw new Error(item.message);
    }
    throw new Error(`Native screen failed (${err.code ?? err.signal}). Check the installed CLI.`);
  }
  if (motion) {
    const name = "sim_replay.v2.json";
    if ((await stat(path.join(cwd, "report", name))).size > 8 * 1024 * 1024)
      throw new Error(`Recording exceeds 8 MiB. Find it in ${path.basename(cwd)}/report or try a shorter scene.`);
    const json = await file(name);
    if (JSON.parse(json).schema_id !== "fldt.catering.sim_replay.v2")
      throw new Error("Expected a kitchen-motion replay.");
    return { json, folder: path.basename(cwd) };
  }
  if (delivery || tolerances || batch) {
    const json = await file(batch ? "kitchen_cook_yield.json" : delivery ? "kitchen_delivery.json" : "kitchen_uq.json");
    const expected = batch ? "frankensim-kitchen-cook-yield-v1" : delivery ? "frankensim-kitchen-delivery-v1" : "frankensim-kitchen-uq-report-v1";
    if (JSON.parse(json).schema !== expected) throw new Error("Unrecognized kitchen study report.");
    return { json, folder: path.basename(cwd) };
  }
  if (task === "startup" || task === "purchase") {
    const json = await file(purchase ? "capex_audit_report.json" : "demand_shaver_report.json");
    const report = JSON.parse(json);
    if (report.schema !== (purchase ? "frankensim.kitchen_purchase_audit.v1" : "frankensim.kitchen_switch_on.v1") ||
        report.is_commitment !== false || report.disclaimer !== "PreOperationalDesignScreen/NoRegulatoryCertification")
      throw new Error("Unrecognized native cost report.");
    return { json, folder: path.basename(cwd), purchase };
  }
  if (checkup || coldwatch) {
    const json = await file(`kitchen_${task}.json`);
    const report = JSON.parse(json);
    if (report.schema !== `frankensim-kitchen-${task}-v1` ||
        report.authority !== "PreOperationalDesignScreen/NoRegulatoryCertification" ||
        (checkup ? report.evidence_color : report.color) !== "Estimated")
      throw new Error("Unrecognized native study report.");
    return { json, html: await file("report.html"), folder: path.basename(cwd),
      observations: checkup ? await file("observations.json") : undefined };
  }
  if (task === "service") {
    const terminal = await file("request_at_terminal_voltage.json");
    check(terminal, "frankensim.kitchen_run_request.v1");
    return { json: await file("kitchen_service.json"), folder: path.basename(cwd), terminal };
  }
  if (task) {
    const json = await file(task === "crew" ? "crew_report.json" : "kitchen_rush.json");
    const result = { json, folder: path.basename(cwd) };
    if (task === "crew") {
      const dir = path.join(cwd, "report");
      const entries = await readdir(dir);
      const replay = entries.find(name => name.endsWith(".sim_replay.v1.json"));
      if (replay && (await stat(path.join(dir, replay))).size <= 8 * 1024 * 1024) {
        result.replay = await file(replay);
        const grid = replay.slice(0, -".sim_replay.v1.json".length) + ".congestion_contour.v1.json";
        if (entries.includes(grid) && (await stat(path.join(dir, grid))).size <= 8 * 1024 * 1024)
          result.grid = await file(grid);
      }
    }
    return result;
  }
  const json = await file(kind + ".json");
  const report = JSON.parse(json);
  if (report.schema !== `frankensim.${kind}.v1`) throw new Error("Incomplete native report.");
  const result = { json, folder: path.basename(cwd) };
  if (!compare) return result;
  result.html = await file("report.html");
  // Use the CLI's original option order, independent of rank. Keep older
  // comparisons and very large sets usable via the files in the run folder.
  const cases = [];
  let remaining = 8 * 1024 * 1024;
  for (const [i, row] of [report.base, ...report.options].entries()) {
    const stem = i ? `option-${String(i).padStart(2, "0")}` : "base";
    const requestFile = stem + ".request.json", reportFile = stem + ".kitchen_run.json";
    if (row?.request_file !== requestFile || row.report_file !== reportFile) return result;
    for (const name of [requestFile, reportFile]) {
      remaining -= (await stat(path.join(cwd, "report", name))).size;
      if (remaining < 0) return result;
    }
    cases.push({ stem, name: i ? row.name : "Original kitchen", request: await file(requestFile), json: await file(reportFile) });
  }
  return { ...result, cases };
}

// Pin the JS and WASM together at startup for the default browser-only preview.
export function createKitchenRunServer(engine, native) {
  const live = path.join(APP_ROOT, "public/live");
  const fixtures = path.resolve(APP_ROOT, "../../crates/fs-cli/tests/kitchen_wasm_parity");
  const assets = new Map();
  function add(dir, name, prefix = "") {
    assets.set(`/live/${prefix}${name}`, readFileSync(path.join(dir, name)));
  }
  if (!native) {
    try {
      const pkg = kitchenRunPackage(live, engine);
      add(pkg, "fs_kitchen_run.js", "wasm-pkg-run/");
      add(pkg, "fs_kitchen_run_bg.wasm", "wasm-pkg-run/");
    } catch (error) {
      throw new Error(`Set KITCHEN_RUN_WASM_DIR to a built kitchen-run package. ${error.message}`, { cause: error });
    }
  }
  add(live, "try-your-kitchen.html");
  add(live, "run-worker.mjs");
  // The native reference cases are the public examples. Never bundle other
  // files in this directory or private edits made to a sample on disk.
  const { cases } = JSON.parse(readFileSync(path.join(fixtures, "parity.json"), "utf8"));
  for (const [name, reference] of Object.entries(cases)) {
    if (!/^[a-z0-9_]+$/.test(name)) throw new Error("Invalid example name in parity.json");
    for (const kind of ["request", "changes"]) {
      const file = `${name}.${kind}.json`;
      const bytes = readFileSync(path.join(fixtures, file));
      if (createHash("sha256").update(bytes).digest("hex") !== reference[kind + "_sha256"]) {
        console.warn(`Omitting changed example ${file}. Select your copy in the page to use it.`);
        continue;
      }
      assets.set("/live/" + file, bytes);
    }
  }
  let busy = false;
  return http.createServer(async (req, res) => {
    if (native) {
      const host = `127.0.0.1:${req.socket.localPort}`;
      if (req.socket.localAddress !== "127.0.0.1" || req.headers.host !== host) return res.writeHead(403).end();
      res.setHeader("X-Frame-Options", "DENY");
      res.setHeader("Cache-Control", "no-store");
      if (req.method === "POST" && req.url === "/api/kitchen-run") {
        if (req.headers.origin !== "http://" + host || req.headers["content-type"] !== "application/json" ||
            req.headers["x-kitchen-run"] !== "1") return res.writeHead(403).end();
        res.setHeader("Content-Type", MIME[".json"]);
        if (busy) return res.writeHead(409).end(JSON.stringify({ error: "A native run is in progress. Retry when it finishes." }));
        busy = true;
        const stop = new AbortController();
        res.on("close", () => { if (!res.writableEnded) stop.abort(); });
        const progress = req.headers.accept === "application/x-ndjson" ? line => {
          if (res.destroyed || res.writableEnded) return;
          if (!res.headersSent) res.setHeader("Content-Type", "application/x-ndjson");
          res.write(JSON.stringify({ progress: line }) + "\n");
        } : undefined;
        const finish = item => res.end(JSON.stringify(item) + (res.headersSent ? "\n" : ""));
        try {
          const result = await runKitchen(native, JSON.parse(await readBody(req)), stop.signal, progress);
          if (!res.destroyed) finish(result);
        } catch (err) {
          if (!res.destroyed) {
            if (!res.headersSent) res.statusCode = 422;
            finish({ error: err.message });
          }
        } finally {
          busy = false;
        }
        return;
      }
    }
    if (req.method !== "GET") return res.writeHead(405, { Allow: "GET" }).end();
    const route = req.url.split("?")[0];
    if (route === "/") return res.writeHead(302, { Location: "/live/try-your-kitchen.html?preview" }).end();
    if (!native && route === "/live/kitchen-offline.html") {
      // Only the startup allowlist goes into the download, never the live DOM
      // or a user's inputs. Base64 keeps file contents out of the HTML syntax.
      const files = {};
      const page = "/live/try-your-kitchen.html";
      for (const [url, bytes] of assets) {
        if (url !== page) files[url.slice("/live/".length)] =
          `data:${MIME[path.extname(url)]};base64,${bytes.toString("base64")}`;
      }
      const data = `<script id="kitchen-files" type="application/json">${JSON.stringify(files)}</script>`;
      res.writeHead(200, {
        "Content-Type": MIME[".html"], "Cache-Control": "no-store",
        "Content-Disposition": 'attachment; filename="kitchen-offline.html"',
      });
      return res.end(assets.get(page).toString("utf8").replace("</head>", data + "</head>"));
    }
    const body = assets.get(route);
    if (!body) return res.writeHead(404).end();
    res.writeHead(200, { "Content-Type": MIME[path.extname(route)], "Cache-Control": "no-store" });
    if (native && route === "/live/try-your-kitchen.html")
      return res.end(body.toString("utf8").replace("<body>", "<body data-native>"));
    res.end(body);
  });
}

export function createNativeKitchenServer({ studio = false } = {}) {
  const distDir = studio ? path.resolve(APP_ROOT, "../kitchen-studio/dist") : path.join(APP_ROOT, "dist");
  return http.createServer(async (req, res) => {
    const urlPath = (req.url ?? "/").split("?")[0];
    const commonHeaders = {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    };

    if (req.method === "GET" && urlPath === "/api/status") {
      const bin = await resolveNativeBinary();
      res.writeHead(200, { ...commonHeaders, "Content-Type": "application/json; charset=utf-8" });
      res.end(
        JSON.stringify({
          service: "kitchen-lab-native-loopback",
          disclaimer: "PreOperationalDesignScreen/NoRegulatoryCertification",
          native_binary_available: Boolean(bin),
          native_binary_path: bin,
        }),
      );
      return;
    }

    if (req.method === "POST" && urlPath === "/api/run-fsim") {
      try {
        const fsimText = await readBody(req);
        const oem = findOemLeak(fsimText);
        if (oem) {
          res.writeHead(422, { ...commonHeaders, "Content-Type": "application/json; charset=utf-8" });
          res.end(JSON.stringify({ status: "refused", code: "LAW_V_L16_OEM_LEAK", token: oem }));
          return;
        }
        const sourceSha256 = createHash("sha256").update(fsimText).digest("hex");
        const bin = await resolveNativeBinary();
        if (!bin) {
          res.writeHead(503, { ...commonHeaders, "Content-Type": "application/json; charset=utf-8" });
          res.end(
            JSON.stringify({
              status: "unavailable",
              code: "NATIVE_BINARY_NOT_BUILT",
              disclaimer: "PreOperationalDesignScreen/NoRegulatoryCertification",
              source_sha256: sourceSha256,
              hint: "Build native frankensim (`cargo build --release -p fs-cli`) or set FSIM_NATIVE_BIN.",
            }),
          );
          return;
        }
        const scratch = await mkdtemp(path.join(tmpdir(), "fsim-kitchen-loopback-"));
        try {
          const fsimFile = path.join(scratch, "study.fsim");
          await writeFile(fsimFile, fsimText, "utf8");
          const out = await runBinaryValidate(bin, fsimFile);
          res.writeHead(out.exitCode === 0 ? 200 : 400, {
            ...commonHeaders,
            "Content-Type": "application/json; charset=utf-8",
          });
          res.end(
            JSON.stringify({
              status: out.exitCode === 0 ? "ok" : "refused",
              disclaimer: "PreOperationalDesignScreen/NoRegulatoryCertification",
              source_sha256: sourceSha256,
              exit_code: out.exitCode,
              receipt_stdout: out.stdout,
              receipt_stderr: out.stderr,
            }),
          );
        } finally {
          await rm(scratch, { recursive: true, force: true });
        }
      } catch (err) {
        res.writeHead(400, { ...commonHeaders, "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ status: "error", message: String(err?.message ?? err) }));
      }
      return;
    }

    // Serve built dist/ static files
    const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
    const target = path.resolve(distDir, rel);
    if (target !== distDir && !target.startsWith(`${distDir}${path.sep}`)) {
      res.writeHead(403, commonHeaders);
      res.end("Forbidden");
      return;
    }
    try {
      const st = await stat(target);
      if (!st.isFile()) {
        res.writeHead(404, commonHeaders);
        res.end("Not found");
        return;
      }
      const ext = path.extname(target).toLowerCase();
      res.writeHead(200, {
        ...commonHeaders,
        "Content-Type": MIME[ext] ?? "application/octet-stream",
      });
      res.end(readFileSync(target));
    } catch {
      res.writeHead(404, commonHeaders);
      res.end("Not found");
    }
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const studio = process.argv.includes("--studio");
  const preview = process.argv.includes("--try");
  const port = Number(process.env.PORT ?? (preview ? 4179 : studio ? 4178 : 4177));
  const results = process.argv.indexOf("--native-results");
  let native;
  if (results !== -1) {
    const folder = process.argv[results + 1];
    if (!preview || !folder || folder.startsWith("-")) throw new Error("Use --try --native-results <directory>.");
    const bin = await resolveNativeBinary();
    if (!bin || (process.env.FSIM_NATIVE_BIN && bin !== process.env.FSIM_NATIVE_BIN))
      throw new Error("Set FSIM_NATIVE_BIN to an executable frankensim.");
    native = { bin: path.resolve(bin), directory: path.resolve(folder) };
    await mkdir(native.directory, { mode: 0o700, recursive: true });
    console.log(`Using ${native.bin}. Saving each input and report under ${native.directory}.`);
  }
  const packageDir = preview && !native && kitchenRunPackage(path.join(APP_ROOT, "public/live"));
  const server = preview ? createKitchenRunServer(packageDir, native) : createNativeKitchenServer({ studio });
  server.listen(port, "127.0.0.1", () => {
    if (packageDir) console.log(`Using kitchen-run from ${packageDir}`);
    const label = native ? "native preview" : preview ? "browser preview" : `${studio ? "Studio" : "Lab"} native loopback`;
    console.log(`FrankenSim Kitchen ${label} listening on http://127.0.0.1:${server.address().port}`);
  });
}
