/**
 * Local Native Loopback Companion for apps/kitchen-lab (`tools/serve-native-kitchen.mjs`).
 *
 * Mirrors apps/instrument-lab/tools/serve-native-wind.mjs:
 * - Serves the built `dist/` static app with COOP/COEP headers on localhost
 * - Exposes `GET /api/status` disclosing whether native `frankensim` binary is available
 * - Exposes `POST /api/run-fsim` validating raw `.fsim` edits against Law V-L16 OEM gate
 *   and invoking native `frankensim` with bounded memory/wall-time timeout to return
 *   verified conservation receipts (or an honest HTTP 503 JSON explanation when the
 *   native binary is not built yet).
 */

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { access, mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { constants, readFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_ROOT = path.resolve(HERE, "..");
const DIST_DIR = path.join(APP_ROOT, "dist");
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

const OEM_HASHES = new Set([
  0x8330cb3a, 0x6ba768cc, 0xbe324c44, 0x27dbf953, 0x9b3f0f70,
  0xec0c5124, 0xfd99d307, 0x34c3f353, 0xe1b648c2, 0x27fe43b3,
  0xe18f935f, 0x987d6aea, 0x99df17c5, 0x721a7684,
  0x5fe4e214, 0xd9f0e423, 0x02f3057d, 0xaf48029b, 0x3a462dba,
  0x5e56233b, 0x335c1066, 0xd13b2f71, 0x85cc0ab5,
]);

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
        req.destroy();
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

export function createNativeKitchenServer() {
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
    const target = path.resolve(DIST_DIR, rel);
    if (target !== DIST_DIR && !target.startsWith(`${DIST_DIR}${path.sep}`)) {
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
  const port = Number(process.env.PORT ?? 4177);
  const server = createNativeKitchenServer();
  server.listen(port, "127.0.0.1", () => {
    console.log(`FrankenSim Kitchen Lab native loopback listening on http://127.0.0.1:${port}`);
  });
}
