import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";

const binary = new URL("../src/wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url);
const nodePackage = process.env.WF_PKG;
export const skipBrowser = !existsSync(binary) && "src/wasm-pkg missing, run npm run wasm";
export const skipEngine = nodePackage === undefined && skipBrowser;

export async function browserEngine() {
  const pkg = await import("../src/wasm-pkg/fs_flyer_wasm.js");
  await pkg.default({ module_or_path: readFileSync(binary) });
  return pkg;
}

// An explicitly selected Node package must load successfully. Otherwise use
// the same web build as the worker, even when the test runs in isolation.
export async function liveEngine(): ReturnType<typeof browserEngine> {
  if (nodePackage !== undefined) return createRequire(import.meta.url)(nodePackage);
  return browserEngine();
}
