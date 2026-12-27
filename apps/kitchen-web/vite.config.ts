import fs from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import { EXEMPLARS } from "./src/sim/exemplars";

const APP_ROOT = path.dirname(fileURLToPath(import.meta.url));
const REPO_KITCHEN_ASSETS = path.resolve(APP_ROOT, "../../assets/kitchens");

const MIME_BY_EXT: Record<string, string> = {
  ".glb": "model/gltf-binary",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".webp": "image/webp",
};

function serveRepoKitchenAssets(): Plugin {
  // Only the five public, byte-checked requests are eligible for download.
  const dir = path.resolve(APP_ROOT, "../../crates/fs-cli/tests/kitchen_wasm_parity");
  const { cases } = JSON.parse(fs.readFileSync(path.join(dir, "parity.json"), "utf8"));
  const requests: Record<string, string> = {};
  for (const { id } of EXEMPLARS) {
    const file = path.join(dir, id + ".request.json");
    if (!fs.existsSync(file)) continue;
    const bytes = fs.readFileSync(file);
    if (createHash("sha256").update(bytes).digest("hex") === cases[id]?.request_sha256)
      requests[id] = bytes.toString("utf8");
    else console.warn(`Omitting modified billing example ${id}`);
  }
  const bills = JSON.stringify(requests);
  return {
    name: "serve-repo-kitchen-assets",
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "kitchen-assets/fleet-bills.json", source: bills });
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = req.url?.split("?")[0] ?? "";
        let rel = "";
        if (rawUrl.startsWith("/kitchen-lab/kitchen-assets/")) {
          rel = rawUrl.slice("/kitchen-lab/kitchen-assets/".length);
        } else if (rawUrl.startsWith("/kitchen-assets/")) {
          rel = rawUrl.slice("/kitchen-assets/".length);
        } else {
          return next();
        }
        if (rel === "fleet-bills.json") {
          res.setHeader("Content-Type", MIME_BY_EXT[".json"]);
          res.end(bills);
          return;
        }
        const safeRel = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, "");
        const abs = path.join(REPO_KITCHEN_ASSETS, safeRel);
        if (!abs.startsWith(REPO_KITCHEN_ASSETS) || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
          res.statusCode = 404;
          res.end("Not found");
          return;
        }
        const ext = path.extname(abs).toLowerCase();
        res.setHeader("Content-Type", MIME_BY_EXT[ext] ?? "application/octet-stream");
        res.setHeader("Cache-Control", "no-cache");
        fs.createReadStream(abs).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [serveRepoKitchenAssets()],
  build: {
    target: "es2022",
    sourcemap: false,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ["three"],
        },
      },
    },
  },
});
