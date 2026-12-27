// Runtime WebAssembly SIMD128 detection and plain fallback loader for the
// Wright Flyer workers (bead frankensim-rc-1109-root-3gc12.29.55).
//
// Both builds are compiled from the exact same `crates/fs-flyer-wasm` source
// with `wasm-bindgen`:
//   - `fs_flyer_wasm_simd_bg.wasm`: `-C target-feature=+simd128`
//   - `fs_flyer_wasm_bg.wasm`: baseline scalar wasm32 fallback
//
// A browser without SIMD (or an explicit `?wasm=plain` override) loads the
// plain binary transparently and flies the same kernel.

export type WasmVariant = "simd" | "plain";
export type WasmPreference = "auto" | WasmVariant;

/**
 * Minimal valid WebAssembly module containing a single `() -> v128` function
 * executing `v128.const 0`. `WebAssembly.validate` returns `true` iff the host
 * engine supports W3C WebAssembly SIMD128.
 */
export const SIMD128_PROBE_BYTES: Uint8Array<ArrayBuffer> = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, // type section: () -> v128
  0x03, 0x02, 0x01, 0x00, // function section: 1 func of type 0
  0x0a, 0x16, 0x01, 0x14, 0x00, // code section: 1 body, 20 bytes, 0 locals
  0xfd, 0x0c, // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x0b, // end
]);

/** True when this JS engine supports WebAssembly SIMD128 instructions. */
export function supportsWasmSimd(): boolean {
  try {
    return typeof WebAssembly !== "undefined" && typeof WebAssembly.validate === "function"
      ? WebAssembly.validate(SIMD128_PROBE_BYTES)
      : false;
  } catch {
    return false;
  }
}

/** Parse optional `?wasm=plain` or `?wasm=simd` query override; defaults to `"auto"`. */
export function parseWasmPreference(search: string | URLSearchParams): WasmPreference {
  const params = typeof search === "string" ? new URLSearchParams(search) : search;
  const raw = params.get("wasm")?.trim().toLowerCase();
  if (raw === "plain" || raw === "simd") {
    return raw;
  }
  return "auto";
}

/** Choose the safe runtime variant given user preference and host SIMD capability. */
export function chooseWasmVariant(preference: WasmPreference, simdSupported: boolean): WasmVariant {
  if (preference === "plain") {
    return "plain";
  }
  return simdSupported ? "simd" : "plain";
}

export interface WasmLoadResult {
  bytes: ArrayBuffer;
  variant: WasmVariant;
}

/**
 * Fetch the selected WASM binary, falling back cleanly to `urls.plain` if the
 * SIMD binary is unavailable (for example in a local plain-only build) or fails
 * to validate on the host.
 */
export async function loadFlyerWasmBytes(
  preference: WasmPreference,
  urls: { plain: URL; simd: URL },
  fetchFn: typeof fetch = fetch,
  simdSupported: boolean = supportsWasmSimd(),
): Promise<WasmLoadResult> {
  const preferred = chooseWasmVariant(preference, simdSupported);
  if (preferred === "simd") {
    try {
      const simdReply = await fetchFn(urls.simd);
      if (simdReply.ok) {
        const bytes = await simdReply.arrayBuffer();
        if (typeof WebAssembly === "undefined" || WebAssembly.validate(bytes)) {
          return { bytes, variant: "simd" };
        }
      }
    } catch {
      // Fall through to the baseline scalar binary.
    }
  }
  const plainReply = await fetchFn(urls.plain);
  if (!plainReply.ok) {
    throw new Error(`the engine's file did not load (HTTP ${plainReply.status})`);
  }
  return { bytes: await plainReply.arrayBuffer(), variant: "plain" };
}
