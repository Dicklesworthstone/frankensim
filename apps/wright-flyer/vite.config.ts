import { copyFileSync, createReadStream, existsSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const HERE = dirname(fileURLToPath(import.meta.url));

// COOP/COEP: cross-origin isolation is required for SharedArrayBuffer (the
// seqlock state ring + leased field snapshots, plan §4.3/§7.3). The app must
// ALSO work without isolation (degraded transferable-pool mode) — the runtime
// banner in src/capability.ts reports which mode is actually live, so these
// headers are an enhancement, never a hidden requirement.
const crossOriginIsolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

// The page's people are the kitchen lab's people (apps/kitchen-web/src/three/models/people.ts).
// That module imports `three` as the kitchen has it; the bundle must hold one three, this
// page's, so every import of it, from either app's source, resolves here.
const THREE = resolve(HERE, "node_modules/three");

/**
 * The kitchen people's detailed bodies load from `staff/<cohort>.glb`. The files have one
 * home, beside the kitchen; this serves them to the dev server and ships them under this
 * page's base, so git keeps a single copy.
 */
function kitchenStaff(): Plugin {
  const from = resolve(HERE, "../kitchen-web/public/staff");
  const file = /\/staff\/([a-z0-9]+\.glb)(?:\?.*)?$/;
  return {
    name: "wright-flyer:kitchen-staff",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const name = file.exec(req.url ?? "")?.[1];
        const path = name && join(from, name);
        if (!path || !existsSync(path)) {
          next();
          return;
        }
        res.setHeader("Content-Type", "model/gltf-binary");
        createReadStream(path).pipe(res);
      });
    },
    writeBundle(options) {
      if (!options.dir || !existsSync(from)) {
        return;
      }
      const to = join(options.dir, "staff");
      mkdirSync(to, { recursive: true });
      for (const name of readdirSync(from)) {
        if (name.endsWith(".glb")) {
          copyFileSync(join(from, name), join(to, name));
        }
      }
    },
  };
}

export default defineConfig({
  resolve: {
    alias: [{ find: /^three(\/.*)?$/, replacement: `${THREE}$1` }],
  },
  server: {
    headers: crossOriginIsolationHeaders,
    fs: { allow: [HERE, resolve(HERE, "../kitchen-web/src")] },
  },
  preview: { headers: crossOriginIsolationHeaders },
  plugins: [kitchenStaff()],
  // The sim worker is a module worker whose wasm-pkg import code-splits;
  // ES format is the only one rollup supports for that (E5.2a).
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: true,
  },
});
