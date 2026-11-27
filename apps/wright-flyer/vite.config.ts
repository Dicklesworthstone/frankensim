import { copyFileSync, createReadStream, existsSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const HERE = dirname(fileURLToPath(import.meta.url));

// Nothing on this page needs cross-origin isolation: the engine worker hands every snapshot
// over as a transferable, and every asset the page loads is same-origin. The headers are kept
// because they cost nothing on such a page (`require-corp` gates cross-origin loads only).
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
  // The engine worker is a module worker whose wasm package import code-splits;
  // ES format is the only one the bundler supports for that.
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: true,
  },
});
