// Verification for bead frankensim-rc-1109-root-3gc12.29.55:
// 1. Runtime WebAssembly SIMD128 probe and non-SIMD plain fallback selection.
// 2. Fallback behavior when the SIMD binary is unavailable or invalid.
// 3. Plain vs SIMD128 compiled WASM flight digest parity and step CPU timing.
// 4. Cloudflare COOP/COEP headers and wasm-manifest registration.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import process from "node:process";
import { test } from "node:test";
import {
  chooseWasmVariant,
  loadFlyerWasmBytes,
  parseWasmPreference,
  SIMD128_PROBE_BYTES,
  supportsWasmSimd,
} from "../src/kernel/wasmVariant.ts";
import { SnapshotDigest } from "../src/kernel/engineClient.ts";
import { SCENARIO, SCENARIO_INFO, SNAPSHOT_F64S, STEP_S } from "../src/kernel/protocol.ts";

const PLAIN_URL = new URL("../src/wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url);
const SIMD_URL = new URL("../src/wasm-pkg/fs_flyer_wasm_simd_bg.wasm", import.meta.url);
const skipDual =
  !(existsSync(PLAIN_URL) && existsSync(SIMD_URL)) &&
  "both plain and simd wasm builds required (run npm run wasm)";

test("SIMD128 probe and variant selection fall back cleanly when SIMD is absent or ?wasm=plain is set", () => {
  assert.equal(WebAssembly.validate(SIMD128_PROBE_BYTES), supportsWasmSimd());
  assert.equal(parseWasmPreference(""), "auto");
  assert.equal(parseWasmPreference("?wasm=plain"), "plain");
  assert.equal(parseWasmPreference("?wasm=SIMD"), "simd");
  assert.equal(parseWasmPreference("?wasm=unknown"), "auto");

  // Browser WITH SIMD:
  assert.equal(chooseWasmVariant("auto", true), "simd");
  assert.equal(chooseWasmVariant("simd", true), "simd");
  assert.equal(chooseWasmVariant("plain", true), "plain");

  // Browser WITHOUT SIMD: never selects SIMD, always falls back to plain.
  assert.equal(chooseWasmVariant("auto", false), "plain");
  assert.equal(chooseWasmVariant("simd", false), "plain");
  assert.equal(chooseWasmVariant("plain", false), "plain");
});

test("loadFlyerWasmBytes falls back to plain when SIMD binary is missing, invalid, or host lacks SIMD", async () => {
  const validMinimalWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]).buffer;
  const badWasm = new Uint8Array([0x00, 0x00, 0x00, 0x00]).buffer;
  const plainUrl = new URL("https://example.test/plain.wasm");
  const simdUrl = new URL("https://example.test/simd.wasm");

  // 1. Non-SIMD host never fetches SIMD.
  const fetchedNoSimd: string[] = [];
  const rNoSimd = await loadFlyerWasmBytes(
    "auto",
    { plain: plainUrl, simd: simdUrl },
    (async (u: URL | RequestInfo) => {
      fetchedNoSimd.push(String(u));
      return new Response(validMinimalWasm, { status: 200 });
    }) as typeof fetch,
    false,
  );
  assert.equal(rNoSimd.variant, "plain");
  assert.deepEqual(fetchedNoSimd, [plainUrl.href]);

  // 2. SIMD host with 404 on SIMD binary falls back to plain cleanly.
  const r404 = await loadFlyerWasmBytes(
    "auto",
    { plain: plainUrl, simd: simdUrl },
    (async (u: URL | RequestInfo) =>
      String(u) === simdUrl.href
        ? new Response(null, { status: 404 })
        : new Response(validMinimalWasm, { status: 200 })) as typeof fetch,
    true,
  );
  assert.equal(r404.variant, "plain");

  // 3. SIMD host with corrupt SIMD bytes falls back to plain cleanly.
  const rInvalid = await loadFlyerWasmBytes(
    "auto",
    { plain: plainUrl, simd: simdUrl },
    (async (u: URL | RequestInfo) =>
      String(u) === simdUrl.href
        ? new Response(badWasm, { status: 200 })
        : new Response(validMinimalWasm, { status: 200 })) as typeof fetch,
    true,
  );
  assert.equal(rInvalid.variant, "plain");
});

test("Cloudflare headers carry COOP/COEP and wasm-manifest registers the SIMD Flyer build", () => {
  const headers = readFileSync(new URL("../cloudflare/_headers", import.meta.url), "utf8");
  assert.match(headers, /Cross-Origin-Opener-Policy:\s*same-origin/);
  assert.match(headers, /Cross-Origin-Embedder-Policy:\s*require-corp/);

  const manifest = JSON.parse(
    readFileSync(new URL("../../wasm-manifest.json", import.meta.url), "utf8"),
  ) as { entries: Array<{ id: string; output_wasm: string; extra_wasms: string }> };
  const flyer = manifest.entries.find((e) => e.id === "fs-flyer-wasm");
  assert.ok(flyer, "fs-flyer-wasm entry missing from apps/wasm-manifest.json");
  assert.equal(flyer.output_wasm, "apps/wright-flyer/src/wasm-pkg/fs_flyer_wasm_bg.wasm");
  assert.equal(flyer.extra_wasms, "apps/wright-flyer/src/wasm-pkg/fs_flyer_wasm_simd_bg.wasm");
});

test("plain and SIMD128 Flyer WASM builds fly the same 1903 launch to the exact same flight digest", { skip: skipDual }, async () => {
  const pkg = await import("../src/wasm-pkg/fs_flyer_wasm.js");
  const plainBytes = readFileSync(PLAIN_URL);
  const simdBytes = readFileSync(SIMD_URL);
  assert.notEqual(
    Buffer.compare(plainBytes, simdBytes),
    0,
    "SIMD128 binary must be a distinct compiled artifact from the scalar plain binary",
  );

  const flyWith = (bytes: Buffer, label: string) => {
    pkg.initSync({ module: bytes });
    const sim = new pkg.FlyerDynamicAircraft(
      SCENARIO.kittyHawkDec17,
      SCENARIO_INFO.kittyHawkDec17.headwindMps,
    );
    try {
      sim.set_assist(false);
      const digest = new SnapshotDigest();
      const words = new Float64Array(SNAPSHOT_F64S);
      sim.snapshot_into(words);
      digest.add(words);
      const nSteps = 90;
      const u0 = process.cpuUsage();
      const t0 = performance.now();
      for (let i = 0; i < nSteps; i += 1) {
        sim.advance(STEP_S, 1);
        sim.snapshot_into(words);
        digest.add(words);
      }
      const wallMs = (performance.now() - t0) / nSteps;
      const u = process.cpuUsage(u0);
      const cpuMs = (u.user + u.system) / 1000 / nSteps;
      console.log(
        `29.55_dual_wasm[${label}]: digest=${digest.hex} x=${words[1]!.toFixed(4)}m cpu=${cpuMs.toFixed(2)} ms/step (wall=${wallMs.toFixed(2)} ms/step) size=${(bytes.byteLength / 1024).toFixed(0)} KiB`,
      );
      return { digest: digest.hex, words: Array.from(words), cpuMs, wallMs };
    } finally {
      sim.free();
    }
  };

  const plain = flyWith(plainBytes, "plain");
  const simd = flyWith(simdBytes, "simd128");
  assert.equal(simd.digest, plain.digest, "SIMD128 and plain WASM builds must produce the identical flight digest");
  assert.deepEqual(simd.words, plain.words, "final snapshot words must match bit-for-bit across plain and SIMD128");
  assert.ok(plain.cpuMs < STEP_S * 1000, `plain WASM cpu=${plain.cpuMs.toFixed(2)} ms/step exceeded 33.3 ms`);
  assert.ok(simd.cpuMs < STEP_S * 1000, `SIMD128 WASM cpu=${simd.cpuMs.toFixed(2)} ms/step exceeded 33.3 ms`);
});
