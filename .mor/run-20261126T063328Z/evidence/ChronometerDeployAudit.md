# How `/chronometer` is built and served, and what `/wright-flyer` needs

**Method:** I have no shell tool, so `which`, `--version`, `whoami`, `env`, `curl`, `git log` and `git ls-files` were not run. I substituted filesystem probes, wrangler's own logs, `.git/index`, `.git/logs/HEAD`, and URL fetches via `read` (body and content-type only, no status line or response headers).

## 1. pocket-watch build and deploy

- **Scripts** (`apps/pocket-watch/package.json`):
  - `:9` `build`: `tsc --noEmit && vite build`
  - `:10` `build:cf`: `tsc --noEmit && vite build --base /chronometer/ --outDir dist-cf/chronometer --emptyOutDir && cp cloudflare/_headers dist-cf/_headers && cp cloudflare/.assetsignore dist-cf/.assetsignore`
  - `:11` `deploy:cf`: `npm run build:cf && npx wrangler deploy --config cloudflare/wrangler.jsonc`
  - `:14` `test`: `node --test test/watchEngine.test.mjs`
  - `:15` `wasm`: `RUSTFLAGS="--force-warn=dead_code" CARGO_TARGET_DIR=${TMPDIR:-/tmp}/rch_target_frankensim_watch /Users/jemanuel/.cargo/bin/cargo lbuild --offline --manifest-path engine-watch/Cargo.toml --target wasm32-unknown-unknown --release && wasm-bindgen --target web --out-dir src/wasm-pkg ${TMPDIR:-/tmp}/rch_target_frankensim_watch/wasm32-unknown-unknown/release/fs_pocket_watch.wasm`
- **`cloudflare/` has exactly three files:**
  - `wrangler.jsonc` (`:7-16`): name `frankensim-chronometer`, `compatibility_date` `2026-10-01`, `assets.directory` `../dist-cf`, `html_handling` `auto-trailing-slash`, `not_found_handling` `none`, and two routes (`frankensim.org/chronometer`, `frankensim.org/chronometer/*`, zone `frankensim.org`). There is no `main`, `account_id` or `workers_dev`.
  - `_headers` (`:1-2`): `/chronometer/assets/*` gets `Cache-Control: public, max-age=31536000, immutable`.
  - `.assetsignore` (`:1-3`): `.DS_Store`, `**/.DS_Store`, `*.map`.
- **Vite** (`vite.config.ts:9-14`): there is no `base` key. COOP/COEP are set only for the `server` and `preview` headers; `worker.format` is `es` and `sourcemap` is `false`.
- **README:** no deploy section (grep for deploy/cloudflare/wrangler/frankensim.org finds nothing).
- **Absent:** `wrangler.*` at the app root, `_routes.json`, `_redirects`, `_worker.js`, `vercel.json`.

## 2. How `/chronometer` is served

It is a per-app, assets-only Cloudflare Worker with zone routes on `frankensim.org`, plus a Vite base path passed on the CLI (`package.json:10`).

- **Not a proxy:** no config under `apps/` has `main`, `workers_dev`, `pages.dev` or `workers.dev` (grep).
- **Log confirmation:** `~/.wrangler/logs/wrangler-2026-11-09_17-24-04_726.log:759,907,943` shows `Uploaded frankensim-chronometer`, a `PUT …/routes`, and `Deployed frankensim-chronometer triggers`.
- **Absolute URLs:** `index.html:16,19,25,39` hardcodes `https://frankensim.org/chronometer/…`.
- **Trailing slash:** `auto-trailing-slash` maps `/chronometer` to `/chronometer/index.html`.

## 3. Site config

- **This repo:** no site config at the root (none of `wrangler.*`, `_headers`, `_routes.json`, `_worker.js`, `functions/`, `vercel.json` exist). No `.github/workflows/*` file mentions wrangler, vercel or deploy (grep).
- **Sibling site repo:** `/Users/jemanuel/projects/frankensim_website` is a Next.js app on Vercel.
  - It deploys with `vercel build --prod && vercel deploy --prebuilt --prod` (`AGENTS.md:37`, `README.md:131`).
  - `next.config.ts:16-22` rewrites `/beads*` only; there is no `/chronometer` route.
  - `lib/content.ts:34-37` says the demos "are separate deployments, not Next.js routes".
  - `lib/content.ts:62` links `/chronometer/`; `:42` links the flyer at `https://wright-flyer.vercel.app/`.
- **Zone requirement:** `apps/instrument-lab/cloudflare/wrangler.jsonc:4-5` says the route needs `frankensim.org` proxied through Cloudflare.

## 4. Flyer today versus chronometer

The flyer is on Vercel: project `wright-flyer` (`.vercel/project.json:1`), live at `https://wright-flyer.vercel.app/`, last deploy noted in `.beads/issues.jsonl:342` on 2026-11-25.

| Aspect | pocket-watch (Cloudflare) | wright-flyer (Vercel) |
|---|---|---|
| Base path | `/chronometer/` (`package.json:10`) | `/`; `src/heroModel.ts:42,45` hardcode `/draco/` and `/models/flyer-smithsonian.glb`, so they break under a base |
| COOP/COEP | none in production (`_headers:1-2`); dev/preview only (`vite.config.ts:9-10`) | `same-origin` + `require-corp` on `/(.*)` (`vercel.json:3-15`) |
| wasm MIME and cache | no rule | `application/wasm` + immutable (`vercel.json:16-28`) |
| Hashed asset cache | 1-year immutable (`_headers:1-2`) | none configured |
| Worker format | `es` (`vite.config.ts:11`) | `es` (`vite.config.ts:18`); module Worker (`src/sim/simClient.ts:73`) |
| Sourcemaps | off; `*.map` ignored | on (`vite.config.ts:21`); `.map` files in `dist/assets/` |
| Upload set | `dist-cf/` | only `dist/` (`.vercelignore:1-4`, `vercel.json:30-33`) |
| Deploy script | `deploy:cf` | none (`package.json:7-15`) |

- The flyer's SharedArrayBuffer path needs isolation (`simClient.ts:254-255`) and falls back to postMessage otherwise (`vite.config.ts:3-7`, `capability.ts:22-35`).
- Other URL uses are base-safe: relative `?sim=1` links (`journey.ts:30,37,44,51`, `main.ts:155,164,397`) and bundled image imports (`figure3d.ts:11-12`).

## 5. Common pattern

There is one deployment pattern, an assets-only Worker with two zone routes, and three staging variants.

| App | `dist-cf` staging | Files in `cloudflare/` |
|---|---|---|
| pocket-watch, steam-turbine | npm script (`steam-turbine/package.json:10-11`) | `wrangler.jsonc`, `_headers`, `.assetsignore` |
| kitchen-web | `node scripts/stage-cf.mjs` (`package.json:11`, `stage-cf.mjs:40-57,91-96`) | `wrangler.jsonc`, `_headers` (adds a `.glb` MIME rule, `_headers:6-7`) |
| instrument-lab | manual command (`wrangler.jsonc:2`) | `wrangler.jsonc`, `_headers` (adds a wasm MIME rule, `_headers:1-2`) |
| instrument-explorer | `tools/publish.py:219,227` | `wrangler.jsonc` only |
| observatory | no `cloudflare/` and no deploy config (`package.json:7`) | — |

Smallest complete example, steam-turbine (JSONC reflowed; the real file also has a `$schema` line at `:2`):

```jsonc
{ "name": "frankensim-turbine", "compatibility_date": "2026-10-01",
  "assets": { "directory": "../dist-cf", "html_handling": "auto-trailing-slash", "not_found_handling": "none" },
  "routes": [ { "pattern": "frankensim.org/turbine", "zone_name": "frankensim.org" },
              { "pattern": "frankensim.org/turbine/*", "zone_name": "frankensim.org" } ] }
```
- `_headers`: `/turbine/assets/*` then an indented `Cache-Control: public, max-age=31536000, immutable`.
- `.assetsignore`: `.DS_Store`, `**/.DS_Store`, `*.map`.

## 6. Tooling

| Tool | Found at | Version |
|---|---|---|
| wrangler | not in `/opt/homebrew/bin`; `npx` cache at `~/.npm/_npx/32026684e21afda6/…`; also `~/.bun/bin/wrangler` | 4.168.0 (`npx`, the one the deploys used, `…2026-11-24_22-50-46_455.log:16`); 4.120.0 (bun global) |
| node | `/opt/homebrew/bin/node` | 26.8.1 `[INFERENCE]` (Cellar also has 24.20.0 and 20.19.6; the deploy log reports `nodeVersion` 26) |
| npm | `/opt/homebrew/bin/npm` | 11.19.0 |
| bun | `/opt/homebrew/bin/bun`, `~/.bun/bin/bun` | 1.3.8 (Homebrew); the other is unread |
| wasm-pack, wasm-bindgen, cargo | `~/.cargo/bin/` | wasm-pack 0.13.1; wasm-bindgen-cli 0.2.128 (`~/.cargo/.crates2.json`) |

- **Auth:** `[INFERENCE]` authenticated. `~/.wrangler/config/default.toml` exists and was modified minutes before the probe (not read), and uploads succeeded in logs up to 2026-11-25 23:28 UTC.
- **Account name:** `Jeffrey.emanuel@gmail.com's Account` (`~/.wrangler/cache/wrangler-account.json`, name only).
- **`~/.wrangler`:** `logs/`, `metrics.json`, `registry/`, `config/`, `cache/`, plus two json files.
- **Env var names:** not resolved (no shell; no `.env*` in either app).

## 7. Pocket-watch wasm pipeline

- **Layout:** `engine-watch/` holds `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml` and `src/` (9 `.rs` files).
- **Workspace:** standalone, with its own `[workspace]` (`engine-watch/Cargo.toml:8`). It is not a member of the root workspace.
- **Deps:** 21 `fs-*` path crates (`:18-38`) and `wasm-bindgen = "=0.2.128"` (`:41`).
- **Build:** `cargo lbuild`, where `lbuild = "build"` is a local-build alias that bypasses the rch offload hook (`~/.cargo/config.toml:36-43`). It runs with `CARGO_TARGET_DIR` in `$TMPDIR`, then `wasm-bindgen --target web` writes `src/wasm-pkg/`.
- **Imports:** `src/main.ts:7`, `src/audioEngine.ts:5` (type), `test/watchEngine.test.mjs:9,12`.
- **Committed:** yes. `.git/index` lists `src/wasm-pkg/fs_pocket_watch_bg.wasm` (1.2 MB) and its `.js` and `.d.ts` files, and `apps/pocket-watch/.gitignore:1-7` does not exclude them.
- **Flyer contrast:** `npm run wasm` is `wasm-pack build ../../crates/fs-flyer-wasm --target web --release --out-dir ../../apps/wright-flyer/src/wasm-pkg` (`package.json:12`).
  - `crates/fs-flyer-wasm/Cargo.toml:11` is its own workspace, with 13 `fs-*` crates (`:21-33`).
  - `src/wasm-pkg/` is gitignored (`.gitignore:3`) and absent from `.git/index`.
  - The on-disk copy is 3 months old (`[INFERENCE]` stale; the flyer README says to rebuild before reading the page as `main`).

## 8. History

- **Reflog:** `.git/logs/HEAD:819` has `12a35b4 feat(watch): refine web UI controls, Cloudflare deployment config, and validation tests`, at 2026-11-09 17:33 UTC.
- **Wrangler logs:** first chronometer upload was 2026-11-09 17:24 UTC. Further uploads ran 11-09, 11-10 and 11-24 (last 22:50 UTC); the last touch was `deployments list` on 11-25 23:28 UTC.
- **Flyer:** no reflog entry and no Oct–Nov wrangler log mentions a flyer deploy.

## 9. Live

| URL | Result |
|---|---|
| `https://frankensim.org/chronometer` | served as `text/html` at `/chronometer/`, title "Chronomètre Souverain · FrankenSim" |
| `https://frankensim.org/chronometer/mic-worklet.js` | served, `text/javascript` |
| `https://frankensim.org/wright-flyer` and `/wright-flyer/` | HTTP 404 |
| `https://wright-flyer.vercel.app/` | served, `text/html`, title "First Flight — Wright Flyer" |

Status codes for the first, second and fourth rows, sizes, and the server/CF/COOP/COEP headers were not obtainable.

## Deploy recipe

Edits in `apps/wright-flyer`:

1. **Create `cloudflare/wrangler.jsonc`.** Copy `apps/pocket-watch/cloudflare/wrangler.jsonc:7-16`, setting `name` to `frankensim-wright-flyer` and both route patterns to `frankensim.org/wright-flyer` and `frankensim.org/wright-flyer/*`. Keep the directory, `html_handling`, `not_found_handling` and compatibility date the same.
2. **Create `cloudflare/_headers`:**
   ```
   /wright-flyer/assets/*
     Cache-Control: public, max-age=31536000, immutable
   /wright-flyer/*
     Cross-Origin-Opener-Policy: same-origin
     Cross-Origin-Embedder-Policy: require-corp
   /wright-flyer/models/*.glb
     Content-Type: model/gltf-binary
   /wright-flyer/draco/*.wasm
     Content-Type: application/wasm
   ```
3. **Create `cloudflare/.assetsignore`** with the same three lines as pocket-watch.
4. **Edit `package.json`:** add `build:cf` and `deploy:cf` copied from `apps/pocket-watch/package.json:10-11`, replacing `/chronometer/` and `dist-cf/chronometer` with `/wright-flyer/` and `dist-cf/wright-flyer`.
5. **Edit `.gitignore`:** add `dist-cf/` and `.wrangler/`.
6. **Edit `src/heroModel.ts:42,45`:** prefix both paths with `${import.meta.env.BASE_URL}` (precedent: `apps/pocket-watch/src/audioEngine.ts:73`).
7. **Optional, `vite.config.ts:21`:** set `sourcemap: false` to match the chronometer.

Commands, run from `apps/wright-flyer`:

1. `npm run wasm`
2. `npm run deploy:cf`
3. To preview first: `npx vite preview --base /wright-flyer/ --outDir dist-cf/wright-flyer`
4. In `frankensim_website/lib/content.ts:42`, change the href to `/wright-flyer/` and redeploy the site (`AGENTS.md:37`). This is a separate repo and a separate decision.

Checks for the main agent (I could not run them):

- `curl -sSI https://frankensim.org/wright-flyer/` for COOP/COEP.
- The same on `/wright-flyer/models/flyer-smithsonian.glb` and `/wright-flyer/assets/*.wasm` for the MIME types.
- A live check that the capability banner reports the isolated mode.

## Unknowns

- Whether `~/.bun/bin` is on PATH (so whether a bare `wrangler` resolves).
- A live `wrangler whoami`; auth is inferred only.
- Cloudflare env var names.
- The live response headers and status codes.
- Whether a Worker named `frankensim-wright-flyer`, or any route covering `frankensim.org/wright-flyer*`, already exists in the account outside this repo. None of the five in-repo configs overlaps.
- Whether Cloudflare sets `model/gltf-binary` and `application/wasm` without a rule; the precedents differ.
- Per-path `git log` for the two pocket-watch paths; only the reflog commit is known.
- How the Vercel deployment was produced (`buildCommand` is `echo prebuilt-dist`, and there is no deploy script), and whether to retire it.
- The versions of `~/.bun/bin/bun` and `cargo`.