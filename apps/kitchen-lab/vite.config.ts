import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const here = fileURLToPath(new URL(".", import.meta.url));

/** Deterministic SHA-256 over every file in `dir` (path + bytes, sorted), 12 hex chars. */
function treeHash(dir: string): string {
  const h = createHash("sha256");
  const walk = (d: string): void => {
    for (const name of readdirSync(d).sort()) {
      const p = join(d, name);
      if (statSync(p).isDirectory()) {
        walk(p);
      } else {
        h.update(relative(dir, p).split(sep).join("/"))
          .update("\0")
          .update(readFileSync(p))
          .update("\0");
      }
    }
  };
  walk(dir);
  return h.digest("hex").slice(0, 12);
}

/**
 * Mirrors apps/instrument-lab's `versionedLive()` plugin:
 * serves public/live/ under content-hashed `dist/live/<hash>/` in production builds
 * and injects `import.meta.env.VITE_LIVE_VERSION` so Workers and WASM bytes always match.
 */
function versionedLive(): Plugin {
  const source = join(here, "public", "live");
  let version = "";
  let outDir = "";
  let log: (msg: string) => void = () => {};

  return {
    name: "kitchen-lab:versioned-live",
    apply: "build",
    config() {
      version = existsSync(source) ? treeHash(source) : "000000000000";
      return {
        define: {
          "import.meta.env.VITE_LIVE_VERSION": JSON.stringify(version),
        },
      };
    },
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
      log = (msg) => config.logger.info(msg);
    },
    closeBundle() {
      const live = join(outDir, "live");
      if (!existsSync(live)) {
        throw new Error(`versioned-live: ${live} was not copied from public/live`);
      }
      const parked = join(outDir, `.live-${version}`);
      renameSync(live, parked);
      mkdirSync(live, { recursive: true });
      renameSync(parked, join(live, version));
      const shipped = treeHash(join(live, version));
      if (shipped !== version || treeHash(source) !== version) {
        throw new Error(
          `versioned-live: live/${version}/ hash mismatch (shipped=${shipped})`,
        );
      }
      log(`kitchen-lab live workers served from live/${version}/`);
    },
  };
}

const crossOriginIsolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  plugins: [versionedLive()],
  server: {
    headers: crossOriginIsolationHeaders,
    watch: { ignored: ["**/target/**", "**/dist/**"] },
  },
  preview: { headers: crossOriginIsolationHeaders },
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: true,
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes("node_modules/three")) {
            return "three";
          }
          return undefined;
        },
      },
    },
  },
});
