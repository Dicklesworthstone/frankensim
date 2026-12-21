import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync } from "node:fs";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import matrix from "../wasm-manifest.json" with { type: "json" };
import { DRUM_STRIKE_ASSETS } from "./src/live/assemblyRuntime.mjs";

// Public URL for the share cards (%VITE_SITE_URL% in index.html); the Cloudflare build sets
// VITE_SITE_URL=https://frankensim.org/music/ and --base /music/.
process.env.VITE_SITE_URL ??= "https://frankensim-struck.vercel.app/";

const here = fileURLToPath(new URL(".", import.meta.url));
const hasHarpsichord = existsSync(resolve(here, "public/data/k208-cantabile/catalog.json"));
// Build the editor against a newly linked pressure/flow module beside the
// reviewed one. Keep Vite's ?url handling, including content hashing and base.
const ductModule = process.env.AEROACOUSTIC_WASM && resolve(process.env.AEROACOUSTIC_WASM);
if (ductModule) {
  if (!statSync(ductModule).isFile()) throw new Error("AEROACOUSTIC_WASM must be a file");
  // Both the preview and the audio thread instantiate this module with {}.
  const module = new WebAssembly.Module(readFileSync(ductModule));
  if (WebAssembly.Module.imports(module).length) {
    throw new Error("AEROACOUSTIC_WASM requires host imports. Link the archive with tools/aeroacoustic/build-wasm.sh");
  }
  const api = new WebAssembly.Instance(module, {}).exports;
  if (!(api.memory instanceof WebAssembly.Memory) ||
      ["alloc", "load_fsim", "header_ptr", "last_error_ptr", "last_error_len", "preset_count",
       "preset_mask", "preset_drive", "csg_slice", "step_block"].some(name => typeof api["device_" + name] !== "function")) {
    throw new Error("AEROACOUSTIC_WASM is missing the raw device interface");
  }
}

// The two assembly workers import the same adapter and wasm-bindgen pair from
// their own directory. Always read the current assembly and material sources.
function assemblyFiles(local: string): Map<string, string> {
  const files = new Map([["assemblyRuntime.mjs", join(here, "src/live/assemblyRuntime.mjs")]]);
  for (const path of [DRUM_STRIKE_ASSETS.assembly, ...DRUM_STRIKE_ASSETS.packs]) {
    files.set(basename(path), resolve(here, "../..", path));
  }
  const shared = matrix.entries.find(e => e.crate_dir === "crates/fs-runtime-wasm" && e.features === "default");
  const candidates = [local];
  if (shared) candidates.push(dirname(resolve(here, "../..", shared.output_wasm)));
  const pair = ["fs_runtime_wasm.js", "fs_runtime_wasm_bg.wasm"];
  for (const dir of candidates) {
    if (!pair.some(name => existsSync(join(dir, name)))) continue;
    for (const name of pair) {
      const path = join(dir, name);
      if (!existsSync(path)) throw new Error(`Incomplete assembly binding: missing ${path}. Run bash tools/build-runtime-wasm.sh web`);
      if (dir !== local) files.set(name, path);
    }
    return files;
  }
  console.warn("Assembly pages require fs-runtime-wasm. Run bash tools/build-runtime-wasm.sh web in apps/instrument-lab.");
  return files;
}

/** SHA-256 over every shipped file (relative path and bytes, in path order), first 12 hex digits. */
function treeHash(dir: string, assembly?: Map<string, string>): string {
  const h = createHash("sha256");
  const walk = (d: string): void => {
    const files = new Map(readdirSync(d).map(name => [name, join(d, name)]));
    if (assembly && d === join(dir, "assembly")) {
      for (const [name, path] of assembly) files.set(name, path);
    }
    for (const name of [...files.keys()].sort()) {
      const p = files.get(name)!;
      if (statSync(p).isDirectory()) walk(p);
      else h.update(relative(dir, join(d, name)).split(sep).join("/")).update("\0").update(readFileSync(p)).update("\0");
    }
  };
  walk(dir);
  return h.digest("hex").slice(0, 12);
}

/**
 * The page's data, audio, images, replays and MIDI rolls (public/{data,audio,img,viz,midi}) keep their
 * paths, served with a one-hour cache. A build gives the page each file's content hash
 * (import.meta.env.VITE_ASSET_HASHES, path -> 10 hex digits), and util.asset() asks for `path?v=<hash>`:
 * a file that changed gets a new URL, so right after a deploy no visitor pairs new code and engines with
 * an hour-old strandbar.json or recording; an unchanged file keeps its URL and its cache. The dev server
 * serves plain paths.
 */
function assetHashes(): Plugin {
  return {
    name: "struck:asset-hashes",
    apply: "build",
    config() {
      const hashes: Record<string, string> = {};
      const walk = (d: string): void => {
        for (const name of readdirSync(d).sort()) {
          const p = join(d, name);
          if (statSync(p).isDirectory()) walk(p);
          else hashes[relative(join(here, "public"), p).split(sep).join("/")] = createHash("sha256").update(readFileSync(p)).digest("hex").slice(0, 10);
        }
      };
      for (const dir of ["data", "audio", "img", "viz", "midi"]) if (existsSync(join(here, "public", dir))) walk(join(here, "public", dir));
      return { define: { "import.meta.env.VITE_ASSET_HASHES": JSON.stringify(hashes) } };
    },
  };
}

/**
 * The live engines (public/live: module Workers, their wasm-bindgen glue and wasm, the level table,
 * the piano boards, the mixer worklet) are static files the bundler never sees, and each Worker finds
 * its glue, wasm and data relative to its own URL. A build serves the whole tree under one versioned
 * directory, live/<hash of its contents>/, and the page's LIVE_BASE_URL names it
 * (import.meta.env.VITE_LIVE_VERSION). So a page always loads a matching set of Workers, glue and
 * wasm, and every one of those URLs can be cached immutably (cloudflare/_headers, vercel.json).
 * Without the version a stale cached wasm could meet a newer engine.js for as long as it was cached.
 * The dev server keeps serving public/live at live/.
 */
function versionedLive(): Plugin {
  const source = join(here, "public", "live");
  const assembly = assemblyFiles(join(source, "assembly"));
  let version = "";
  let outDir = "";
  let log: (msg: string) => void = () => {};
  return {
    name: "struck:versioned-live",
    configureServer(server) {
      const prefix = `${server.config.base}live/assembly/`;
      server.middlewares.use((req, res, next) => {
        if (!req.url?.startsWith(prefix)) return next();
        const name = req.url.slice(prefix.length).split("?")[0]!;
        const path = assembly.get(name);
        if (!path) return next();
        res.setHeader("Content-Type", name.endsWith(".wasm") ? "application/wasm"
          : name.endsWith("js") ? "text/javascript" : "application/octet-stream");
        res.setHeader("Cache-Control", "no-cache");
        res.end(readFileSync(path));
      });
    },
    config(_, env) {
      if (env.command !== "build") return;
      version = treeHash(source, assembly);
      return { define: { "import.meta.env.VITE_LIVE_VERSION": JSON.stringify(version) } };
    },
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
      log = (msg) => config.logger.info(msg);
    },
    closeBundle() {
      if (!version) return;
      const live = join(outDir, "live");
      if (!existsSync(live)) throw new Error(`versioned-live: ${live} was not copied from public/`);
      for (const [name, path] of assembly) copyFileSync(path, join(live, "assembly", name));
      const parked = join(outDir, `.live-${version}`);
      renameSync(live, parked);
      mkdirSync(live);
      renameSync(parked, join(live, version));
      // what ships must be exactly what the version was computed from (a file changed during the build
      // would otherwise ship under a name that promises other bytes)
      const shipped = treeHash(join(live, version));
      if (shipped !== version || treeHash(source, assembly) !== version) {
        throw new Error(`versioned-live: live/${version}/ does not match its inputs (shipped ${shipped}). Check for changed live or assembly files, or a reused output directory and build again.`);
      }
      log(`live engines served from live/${version}/`);
    },
  };
}

// The live engines run in module Workers that feed an AudioWorklet sink; they
// are plain static files under public/live and never pass through the bundler.
export default defineConfig({
  plugins: [versionedLive(), assetHashes()],
  resolve: {
    alias: ductModule ? [{ find: /^\.\/aeroacoustic\.wasm(?=\?url$|$)/, replacement: ductModule }] : [],
  },
  define: { "import.meta.env.VITE_HAS_HARPSICHORD": JSON.stringify(hasHarpsichord) },
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      input: {
        main: resolve(here, "index.html"),
        assemblies: resolve(here, "assemblies.html"),
        clarinet: resolve(here, "clarinet.html"),
        tinWhistle: resolve(here, "tin-whistle.html"),
        cello: resolve(here, "cello.html"),
        ...(hasHarpsichord ? { harpsichord: resolve(here, "harpsichord.html") } : {}),
      },
    },
  },
  // The page imports the drum and cymbal descriptions verbatim from the repo (?raw). The watcher skips the
  // engines' cargo targets (GBs) and the build outputs: watching them kept an idle dev server near a full core.
  server: {
    port: 5199,
    strictPort: false,
    fs: { allow: ["../..", "../../../franken_threed/tools/ingest", ...(ductModule ? [ductModule] : [])] },
    watch: { ignored: ["**/target/**", "**/dist/**", "**/dist-cf/**", "**/.wrangler/**", "**/.vercel/**"] },
  },
});
