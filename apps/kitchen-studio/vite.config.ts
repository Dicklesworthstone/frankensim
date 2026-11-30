import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const REPO_ASSETS_KITCHENS = resolve(HERE, "..", "..", "assets", "kitchens");
const REPO_KITCHEN_WASM_PKG = resolve(HERE, "..", "kitchen-lab", "public", "live", "wasm-pkg");

const EXEMPLAR_DIRS = [
  "mall_qsr_400",
  "freestanding_qsr_1450",
  "fast_casual_1100",
  "fine_dining_950",
  "commissary_catering_3200",
] as const;

const STAFF_FILES = [
  "chef_rig_p05.glb",
  "chef_rig_p50.glb",
  "chef_rig_p95.glb",
  "staff_rig_manifest.json",
] as const;

const WASM_PKG_FILES = [
  "fs_kitchen_engine.js",
  "fs_kitchen_engine_bg.wasm",
  "fs_kitchen_engine.d.ts",
  "fs_kitchen_engine_bg.wasm.d.ts",
] as const;

const ASSET_MIME: Record<string, string> = {
  ".glb": "model/gltf-binary",
  ".json": "application/json; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".ts": "text/plain; charset=utf-8",
};

/**
 * Serves canonical Blender-authored exemplar scenes & anthropometric staff rigs
 * from `assets/kitchens/` during dev/preview and bundles them into `dist/kitchen-assets/`
 * on production build without duplicating binary files in git.
 */
function kitchenAssetsPlugin(): Plugin {
  let outDir = resolve(HERE, "dist");

  return {
    name: "kitchen-studio:canonical-assets",
    configResolved(cfg) {
      outDir = resolve(cfg.root, cfg.build.outDir);
    },
    configureServer(server) {
      server.middlewares.use("/kitchen-assets", (req, res, next) => {
        const cleanUrl = (req.url ?? "/").split("?")[0] ?? "/";
        const rel = cleanUrl.replace(/^\/+/, "");
        const full = resolve(REPO_ASSETS_KITCHENS, rel);
        if (full !== REPO_ASSETS_KITCHENS && !full.startsWith(`${REPO_ASSETS_KITCHENS}/`)) {
          res.statusCode = 403;
          res.end("Forbidden");
          return;
        }
        if (existsSync(full) && statSync(full).isFile()) {
          const ext = extname(full).toLowerCase();
          res.setHeader("Content-Type", ASSET_MIME[ext] ?? "application/octet-stream");
          res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
          res.end(readFileSync(full));
          return;
        }
        next();
      });

      server.middlewares.use("/wasm-pkg", (req, res, next) => {
        const cleanUrl = (req.url ?? "/").split("?")[0] ?? "/";
        const rel = cleanUrl.replace(/^\/+/, "");
        const full = resolve(REPO_KITCHEN_WASM_PKG, rel);
        if (full !== REPO_KITCHEN_WASM_PKG && !full.startsWith(`${REPO_KITCHEN_WASM_PKG}/`)) {
          res.statusCode = 403;
          res.end("Forbidden");
          return;
        }
        if (existsSync(full) && statSync(full).isFile()) {
          const ext = extname(full).toLowerCase();
          res.setHeader("Content-Type", ASSET_MIME[ext] ?? "application/octet-stream");
          res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
          res.end(readFileSync(full));
          return;
        }
        next();
      });
    },
    closeBundle() {
      const destRoot = join(outDir, "kitchen-assets");
      for (const dir of EXEMPLAR_DIRS) {
        const srcDir = join(REPO_ASSETS_KITCHENS, "exemplars", dir);
        const dstDir = join(destRoot, "exemplars", dir);
        mkdirSync(dstDir, { recursive: true });
        for (const suffix of [".glb", ".scene3d.v1.json", ".site_metadata.json"]) {
          const srcFile = join(srcDir, `${dir}${suffix}`);
          if (existsSync(srcFile)) {
            copyFileSync(srcFile, join(dstDir, `${dir}${suffix}`));
          }
        }
      }
      const staffSrc = join(REPO_ASSETS_KITCHENS, "staff");
      const staffDst = join(destRoot, "staff");
      mkdirSync(staffDst, { recursive: true });
      for (const fname of STAFF_FILES) {
        const srcFile = join(staffSrc, fname);
        if (existsSync(srcFile)) {
          copyFileSync(srcFile, join(staffDst, fname));
        }
      }
      const wasmDst = join(outDir, "wasm-pkg");
      mkdirSync(wasmDst, { recursive: true });
      for (const fname of WASM_PKG_FILES) {
        const srcFile = join(REPO_KITCHEN_WASM_PKG, fname);
        if (existsSync(srcFile)) {
          copyFileSync(srcFile, join(wasmDst, fname));
        }
      }
    },
  };
}

const crossOriginIsolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  plugins: [kitchenAssetsPlugin()],
  server: { headers: crossOriginIsolationHeaders },
  preview: { headers: crossOriginIsolationHeaders },
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: true,
    chunkSizeWarningLimit: 650,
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
