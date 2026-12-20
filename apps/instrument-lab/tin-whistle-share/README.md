# The Tin Whistle

[Open the visualization](https://frankensim.org/tin-whistle/) or [play the D whistle](https://frankensim.org/tin-whistle/?live). Add `?gold` for the heavy instrument, `?breath`, `?breath=26` or `?breath=58` for a two-take experiment, or [open the mouth at bar 12](https://frankensim.org/tin-whistle/?bar=12&player=mouth). The player views are `player`, `grip`, `joints`, `pad`, `balance`, `mouth`, `seal` and `chest`. The Explorer loads its own edition at `/instrument-tests/tin-whistle/`. Both pages use the standalone URL as their canonical link when built.

## Publish the standalone page

From `apps/instrument-lab`, use the [reviewed pressure archive](../../../data/instruments/phrases/maid-on-the-green.md) and a fresh output directory. Give Wrangler the parent of the route directory. A separate Explorer deployment is only needed to update the embedded copy.

The [Worker route](../cloudflare/tin-whistle.jsonc) ends in a wildcard so links like `/tin-whistle?gold` reach the [redirect](../cloudflare/tin-whistle.mjs) with their query intact. Only `/tin-whistle` and its directory belong to this studio. Similar paths such as `/tin-whistles` pass through the `SITE` binding to `frankensim-site`, the Worker serving the rest of the domain. A direct fetch would bypass that Worker.

```sh
OUT=$(mktemp -d "${BIG_SCRATCH:-${TMPDIR:-/tmp}}/whistle-share.XXXXXXXX")
node tools/build-whistle.mjs "$OUT/site/tin-whistle" > "$OUT/files.json"
WHISTLE_SITE="$OUT/site/tin-whistle" node --test tests/whistle-share.test.mjs
wrangler deploy --config cloudflare/tin-whistle.jsonc --assets "$OUT/site" --strict --keep-vars
WHISTLE_SITE=https://frankensim.org/tin-whistle/ node --test tests/whistle-share.test.mjs
```

## Art direction and reproduction

The cover looks down the same engraved E♭ instrument used in the studio. Behind it are 49 consecutive profiles from the opening G, starting at 2.090 s. Each line spans the 111 pressure stations. Their vertical displacement follows signed pressure. Their spacing, lighting and colour are illustrative. Both the mesh and the 48 kHz replay must match the archive digests.

The artwork is rendered once with Three.js in headless Chromium, then typeset with Next.js ImageResponse using Fraunces, Inter and JetBrains Mono. The two reviewed PNGs are committed so serving a card requires neither a browser nor the simulation. The static builder fingerprints each PNG independently and emits absolute metadata in the initial HTML.

To redraw the covers with the lab fonts, set `WHISTLE_LIBRARY` as above. Set `OG_PROJECT` to a project with Next 16 and React 19 (default sibling `frankensim_website`) and `PLAYWRIGHT_PATH` to the Playwright package if it isn't installed locally. The renderer needs Chromium with WebGL 2. Run from `apps/instrument-lab`.

```sh
ART=$(mktemp -d "${BIG_SCRATCH:-${TMPDIR:-/tmp}}/whistle-art.XXXXXXXX")
uv run --no-project --with fonttools --with brotli python tin-whistle-share/fonts.py "$ART"
node tin-whistle-share/render.mjs "$WHISTLE_LIBRARY" "$ART" "$ART"
```

Inspect both crops in `$ART` at full size and thumbnail size before adopting them. The two outputs are 1200 × 630 for Open Graph and 1200 × 600 for X. GPU and font rasterization differences can change the PNG bytes.
