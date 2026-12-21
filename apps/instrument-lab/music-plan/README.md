# Instrument research plan website

Public narrative and interactive technical roadmap for `https://frankensim.org/music-plan/`.
Uses the existing instrument-lab Vite installation. The page adds opt-in Web Audio
archive playback and reference sonification, with locally hosted fonts and no new production dependencies. The hosting zone injects
Cloudflare's site-wide RUM beacon; the browser test names its expected navigation cancellations.

The instrument atlas and explanations are curated in `content.ts`. The complete work
register is parsed from the root `COMPREHENSIVE_PLAN_FOR_INDISTINGUISHABLE_INSTRUMENTS.md`.
One source snapshot supplies the browser, downloadable Markdown and SHA-256 fingerprint
in the footer. Rebuild after changing the plan.

The roadmap also reads the scoped IRP work records from `.beads/issues.jsonl`
at build time (`bead-updates.ts`). The 346 work items retain the plan's core
requirements and gain the current Beads titles, task states, blocking edges,
tightened acceptance, falsifier protocols, implementation notes and tests.
Unrelated programs, comments, assignees and issue notes are excluded. The hashed
JSON is fetched only near the roadmap; long technical details mount when a row
opens. Search includes those refinements and actual Beads IDs. The downloadable
`bead-refinements.md` comes from the same projection. Task states are explicitly
separate from instrument validation. Run `br sync --flush-only`, then rebuild and
deploy to publish later Beads changes; the public site never accesses the live DB.

The opening listening room (`listening-room.ts`, `pressure-physics.ts`) draws and
plays the existing native A2 microphone-pressure archive. Its 31 explicit modal
contributions and one residual group retain all 62 exported loaded-board modes
in the nominal 1.2 kHz board band. Decode is signed little-endian and channel-major;
the plotted sum, RMS and Web Audio mixture use the same decoded 16-bit data. One
fixed playback gain bounds every mixture by the triangle inequality. Synchronized
source starts preserve relative phase; short gain ramps make live mixing smooth.
Playback is finite and opt-in, and stops when hidden or offscreen. This is archived
signal decomposition, not a newly solved instrument or a full-band accuracy claim.

The pressure score separates channels in a diagram coordinate; it never depicts
body displacement. The alternate source view retains the exported soundboard OBJ's
3,536 vertices and 21 material groups, with an illustrative wood finish. Its Model D
reconstruction remains approximate. Numeric tests independently check the archive
layout, signed summation, RMS and fixed playback bound. The 2D trace and 3D score
inspect the same clamped 20 ms window, including the end of the archive.

An optional native motion archive follows (`simulation-cinema.ts`,
`simulation-cinema.css`). It reuses the existing `public/viz/cymbal-slowmo` and
`drum-slowmo` exports, bundling their original mesh, mode shapes and 3,000 stored
coordinate frames under hashed asset URLs. `replayDisplacement` reconstructs
vector shell motion and the signed normal motion of each head. The timeline,
vertex marker, displacement trace and zero-Z contours all use the same stored
state. Full coordinates, bending-only shell contributions and individual
coordinates are explicitly selectable; the bending-only view omits zero-frequency
rigid motion. Contours are zero crossings of the current piecewise-linear Z
field, not automatically eigenmode nodal lines.

The display uses one stated displacement magnification, fixed across frames and
mode selections for each archive. Geometry is not subdivided or decimated. The
two head planes use the same declared 165.1 mm separation as the existing replay.
Faint assembly guides join their exported boundary vertices; they do not supply
a shell mesh. The upper and lower coordinate layouts were checked byte-for-byte.
The browser reconstructs archived native output; it neither runs a new solver nor
draws unexported cavity pressure. This does not qualify the archived models as
converged or physically validated. One finite silent slow-motion pass plays on
first opening unless reduced motion is requested. Playback pauses when hidden
or offscreen; no idle animation loop remains. Pointer and keyboard camera
controls, mesh display, point selection and upper/lower head selection are
available. Numeric tests compare reconstruction against direct little-endian
binary scalar reads. The original exports are required build inputs.

The acquired-geometry portrait follows (`overture.ts`, `overture.css`).
Five chapters connect the actual museum violin surface to shape acquisition,
player contact, the materials database, reciprocal coupling and validation. Camera
transitions are finite presentation motion, not simulated displacement. The material
control reuses `directionalModulus` from the actual seed-driven material lesson.
The section plot reads the same triangle–plane intersections displayed on the mesh;
its dimensions are relative to overall mesh length, without inferred interior
thickness. The source portrait remains available if WebGL or asset loading fails.
Orbit, keyboard camera controls, label hiding and optional full-screen inspection
are available. Reduced motion snaps directly to each chapter's camera pose.

The optional physics bench is a playable resonance experiment (`resonance.ts`). Four analytic
reference fixtures share a modal response kernel (`resonance-physics.ts`): a fixed
circular membrane, pinned string, simply supported rectangular thin plate, and
closed/open uniform air column. These authored primitives explain the building
blocks; they are not acquired specimen geometry or substitutes for the plan's
full instrument solvers. `resonance-model.ts` caches spatial basis values and
renders either magnified response or the first six independently normalized mode
shapes. The live 3D view stays beside the controls on desktop and above them on
portrait phones. All three exhibits share `stage.ts`; each owns a finite render loop.

Point excitation sets initial modal velocity (mechanical fixtures) or pressure
(air volume injection). The closed-form underdamped response uses physical seconds
and authored modal Q. Playback samples that response 125 times slower; no visual
integration step is treated as a physics solver. Energy percentages cover the
retained finite band. Optional audio samples point velocity at the mint pickup
or internal pressure, omits modes above 90% of Nyquist, normalizes and tapers the
result. Sound is silent by default and stops when hidden/offscreen. It is not
calibrated microphone pressure, external radiation or full instrument sound.
NIST DLMF and NASA SP-160 references are linked in the experiment. Focused tests
check boundaries, membrane modal masses by quadrature, canonical frequencies,
size scaling, impulse initial conditions, energy conservation/decay and audio.
`resonance-portrait.png` retains a transparent render of those computed spatial
modes. Rebuild it with `render-share.mjs <dev-url> --resonance`. The current social
cards use the native piano pressure-score portrait (`render-share.mjs <preview-url>
--listening`); run the script without a flag against the dev server to rebuild
the 1200×630 and 1200×600 cards.

The atlas now centres on one lazy-loaded Three.js studio (`studio.ts`) and nine
family studies (`studies.ts`). It connects assembly views, materials and seed-pack
sources, existing module owners, planned additions and the authoritative register.
`study-models.ts` distinguishes repository-derived fixtures from explanatory
reconstructions; none is represented as a newly validated specimen mesh. In
particular, the vocal-tract charts are acoustically inverted, not acquired anatomy.

The full-width instrument theatre adds numbered, projected anatomy labels, mesh picking,
a continuous assembly separation control and a four-movement energy narrative.
`study-anatomy.ts` connects parts to physical interfaces and planned module owners.
The violin now has a hollow rib assembly, perforated arched top, shaped bridge,
tailpiece, pegbox and bow ribbon. Wind reconstructions were checked against Yamaha's
instrument guides: trumpet leadpipe/slides/valves and saxophone neck/cone/bow/bell
are distinct parts. These are visual reconstructions, not measured interiors.
The source disclosure links the reference used for each applicable family.

The object, assembly, experiment and blueprint views expose different questions.
The blueprint is an interactive map of planned physical composition, with actual
module roles, source links and capability boundaries. Its connections are not a
Rust dependency graph or evidence that the generic coupled solver is complete.
Camera presets respect reduced motion and stop when the exhibit leaves view.
Mobile camera and surface controls sit beside the model rather than below its
museum reading desk.

`material-lab.ts` imports the actual Sitka spruce seed TSV and derives directional
uniaxial stiffness from reciprocal L–R plane-stress compliance. The grain control
changes that reference and the frequency ratio of an ideal beam at fixed geometry
and density. The source's unstated uncertainty and 12% moisture domain remain
visible. This is not a co-characterized museum violin tensor or a body prediction.

`study-physics.ts` supplies explicitly ideal reference problems: pinned strings,
open/closed tubes, a circular membrane, a uniform free–free beam and lossless
transfer matrices for the ten-tube tract charts. The separate curve and readouts
share those equations. `study-modes.ts` displays the same ideal modes in 3D, including
the membrane's radial Bessel shape and the tract's ten source-derived sections.
Motion is magnified and colors show normalized signed pressure or displacement.
They are neither full instrument predictions nor WASM/audio engines. Rendering sleeps
when the workbench is offscreen or the page is hidden; animated phase redraws 3D
only while the mode lab is selected. WebGL failure preserves
the text and reference lesson. Run the focused formula/source tests with:

```sh
node --test music-plan/study-physics.test.ts
```

## Real specimen asset

`museum-violin.obj` is the **modified CC0 violin mesh** published by Oded Stein,
originally from Virtual Museums of Małopolska (museum item MT-E/3270). The upstream
README explicitly licenses both the original and modified surface as CC0.

- Museum: https://muzea.malopolska.pl/en/objects-list/1344
- Research mesh and rights: https://github.com/odedstein/meshes/tree/HEAD/objects/violin
- Original museum model: https://sketchfab.com/3d-models/violin-a784af0713a643b19ffcf65194bc0fbf
- Rights: https://creativecommons.org/publicdomain/zero/1.0/
- Retrieved 2026-10-16; 9,047,419 bytes; 127,968 vertices / 255,952 triangles.
- SHA-256: `0e6a01c7cfb52a59d31c01af7e1dfea9d43ecee0684c899716392d7470fa6145`.
- All source positions and face indices are retained, uploaded in normal Three.js
  float32 buffers. Only display orientation/centering/scale, normals and finish
  are supplied locally. No new mesh decimation is performed.
- Modern browsers fetch `museum-violin.obj.gz` (2,384,576 bytes) and use native
  gzip decompression. Its decompressed bytes equal the complete original OBJ;
  browsers without `DecompressionStream` fetch the original. This is transport
  compression, not a geometric simplification.
- The contour survey intersects these retained triangles with transverse planes;
  its width is relative to the mesh's overall length, not an inferred metric
  dimension. It supplies no interior wall thickness or acoustic qualification.
- `violin-portrait.png` is a transparent browser render of that same asset. Rebuild
  it with `node music-plan/render-share.mjs <dev-url> --portrait` and the same
  `PLAYWRIGHT_PROJECT` environment used for social-card rendering.

`parker-saxophone.glb` is the Smithsonian Open Access exterior scan of the **alto
saxophone owned and played by Charlie Parker**, National Museum of African American
History and Culture. It is loaded only after selecting Saxophone; the separate
“Real specimen” view never explodes or removes parts of this single scanned surface.

- Official record: https://3d-api.si.edu/api/v1.0/content/file/search?q=saxophone
- Package: `c7c58ff8-fd1f-4cf6-9813-6bca3cd0b8b3`.
- Original Download3D asset: https://3d-api.si.edu/content/document/3d_package:c7c58ff8-fd1f-4cf6-9813-6bca3cd0b8b3/resources/2019-10-1a-g_001-100k-2048_std.glb
- Rights: CC0, Smithsonian Open Access. https://www.si.edu/openaccess/faq
- Retrieved 2026-10-16. 5,896,248 bytes; original geometry/textures retained.
- SHA-256: `fb29ab7e06422bdd3e4af8b15350c039574c1c59c448517dd5b54ccb8760c934`.
- Display changes: center the asset, rotate for inspection and normalize its largest
  extent to 3.6 scene units. No mesh decimation or texture alteration.
- This exterior scan does not supply the bore interior, wall thickness, playing
  anatomy or specimen-specific material characterization. It is not presented as
  a qualified simulation input or the acquired specimen for the plan's milestones.

The Three.js skill's generic static checker rejects `GLTFLoader` and `.glb` assets.
This is an intentional exception to that procedural-only default: the user explicitly
requested real geometry from online models, and this file comes from the Smithsonian's
official Open Access endpoint. Do not describe that checker as passing. The original
scan is retained; no acoustic-equivalence claim is made for a simplified substitute.

From `apps/instrument-lab`:

```sh
npx vite --config vite.music-plan.config.ts
npx tsc --ignoreConfig --noEmit --strict --noUncheckedIndexedAccess --skipLibCheck --target ES2022 --module ESNext --moduleResolution bundler --lib ES2022,DOM,DOM.Iterable music-plan/main.ts
npx vite build --config vite.music-plan.config.ts
```

The build writes only `dist/music-plan-site/`, without cleaning existing files. The
separate Cloudflare Worker owns exactly `/music-plan` and `/music-plan/*`, leaving
the existing `/music` worker and the rest of the site alone:

```sh
wrangler deploy --config cloudflare/music-plan.jsonc
```

For browser checks, use an existing Playwright install and its matching Chromium and
WebKit binaries. Set `PLAYWRIGHT_SKIP_BROWSER_GC=1` when installing test browsers so
versions used by other work are preserved. For example:

```sh
PLAYWRIGHT_PROJECT=/path/to/package-with-playwright node music-plan/smoke.mjs http://127.0.0.1:5273/music-plan/ /tmp/music-plan-screenshots
```

The smoke test checks the source fingerprint and download, all instruments and controls,
search/empty states, pagination, dependency navigation, errors, and desktop/mobile widths.
Screenshots cover representative states and still require visual review. WebKit automation
is not a physical iPhone/Safari test. The page honours reduced motion and does not autoplay
sound or animate an idle render loop.

## Social cards

`share-card.html` composes the native pressure-score portrait and locally hosted fonts.
Regenerate that portrait with `node music-plan/render-share.mjs <local-url> --listening`.
Regenerate both PNGs with the dev server running:

```sh
PLAYWRIGHT_PROJECT=/path/to/package-with-playwright node music-plan/render-share.mjs
```

`share.png` is 1200×630 and `twitter.png` is 1200×600. The Vite configuration emits
content-hashed image URLs and absolute OG/Twitter metadata. Rebuild after regenerating.
The smoke test verifies the served PNG signatures, dimensions and nonempty bodies.
This static Vite page uses explicit metadata; Next.js file-convention rules do not apply.

## Review outcomes

The fresh-eyes review and MagentaBadger's independent desktop/mobile review led to these
focused fixes:

| Priority | Location | Finding and resulting behavior |
| --- | --- | --- |
| Important | `styles.css`, mobile atlas | A decorative element lost its containing block and widened mobile layouts. The stacked card retains a positioning context; 320/375/390 px and increased letter spacing stay within the viewport. |
| Important | `index.html`, `main.ts` | Mobile navigation hid sections. A native Explore disclosure exposes all five destinations, closes on selection/outside click, and supports Escape with focus return. |
| Important | `styles.css` | Small labels and large numerals had insufficient contrast. Foreground colors now pass the tested contrast checks; meaningful labels are larger. |
| Important | `main.ts`, Vite config | Atlas links were unexplained IDs; source and download could drift during edits. Links show register titles, and one captured source supplies the browser, download and fingerprint. |
| Polish | `main.ts` | Pagination collapsed open items. Expanded rows stay open, and reverse dependencies make the register navigable in both directions. |
| Polish | `index.html`, `styles.css` | The headline pushed the first action out of the initial viewport. Responsive type and spacing keep the primary action visible at tested widths. |

Verification covers the actual atlas, source register, layers, quality gates, filters,
empty/reset states, keyboard menu, pagination and dependency links in Chromium and
WebKit. Automated axe checks on the default desktop/mobile and open mobile menu states
found no violations after fixes. These checks do not certify every assistive technology
or physical mobile device. Source files remain reviewable without a separate campaign
or rollback framework.

Initial publication 2026-10-16 with `wrangler deploy --config cloudflare/music-plan.jsonc`:
Worker version `cee7a85f-bca3-499a-a575-ad2be52d28b6`, plan SHA-256
`74121f9190ead75861556f7d4e1ff371b23863aa0caff5dfc07a5161f7ab87a4` (346 work items).
Live Chromium/WebKit desktop and mobile smoke passed. The served HTML and plan download
equal the build inputs, both hashed PNGs serve correctly, and the `/music/` HTML is unchanged.

The interactive studio expansion was deployed with the same command on 2026-10-16,
Worker version `25302efe-cb9a-4989-a678-01c71b3cad5a`. Strict TypeScript, the Vite
build, five focused numeric/source tests and live Chromium/WebKit checks at 1440/390 px
passed, including 320 px chapter layouts, short-screen navigation, all 22 selections,
study controls, vowel changes and keyboard orbit. The HTML and plan download match
the local build/source. The lazy 3D chunk is approximately 170 kB gzip; Vite reports
its uncompressed-size advisory. This expansion's Opus review has been requested;
the earlier site's review does not constitute a review of these new studies.

The observatory redesign is published as Worker
`06849888-f5ff-42fb-a553-d7edc9944d9a` (2026-10-16). Strict TypeScript,
five numeric/source tests and the production build passed. Chromium/WebKit desktop
checks passed on its initial publication; both mobile lanes passed again after the
final mobile control styling, including all 22 selections, nine mode-lab studies,
anatomy selection, the four energy movements, specimen loading, 320 px layouts and
the short-screen menu. Local full-matrix screenshots are in
`/tmp/frankensim-observatory-final`; production captures are in
`/tmp/frankensim-observatory-live` and `/tmp/frankensim-observatory-live-mobile`.
The live plan and GLB match their local bytes. HTML matches the build after removing
only the hosting zone's injected RUM script. The studio chunk is about 200 kB gzip;
the 5.9 MB specimen is fetched only after selecting Saxophone. The expanded Opus
review remains requested, with no response received at publication.

The instrument theatre is published as Worker
`5dfc5488-145e-4b89-a378-c3da3ff1ae51` (2026-10-16). Strict TypeScript,
six focused numeric/source tests, CSS brace checks and the Vite build pass.
The final live Chromium/WebKit matrix passes at 1440/390 px, including 320 px
layouts, all 22 instruments, the composition maps, real violin/saxophone assets,
contour and camera controls, grain response, mode labs and register navigation.
With `MUSIC_PLAN_AXE` pointing to an existing axe-core script, the same smoke test
also checks WCAG 2 A/AA and 2.1 AA tags on the default page, composition map and
museum specimen states; these checks found no violations in the tested matrix.
They do not constitute a physical-device or complete assistive-technology audit.
Live screenshots are in `/tmp/frankensim-theatre-live-final`. The served plan,
portrait and compressed mesh match local bytes; the gzip expands to the original
OBJ exactly. The plan fingerprint remains `74121f9190ead75861556f7d4e1ff371b23863aa0caff5dfc07a5161f7ab87a4`.
The approximately 201 kB gzip studio chunk retains Vite's uncompressed-size
advisory. This was web-only work; no native solver qualification is claimed.
MagentaBadger has the published page and concrete visual/content review request;
no response has been received for this redesign at publication.

The playable resonance centerpiece is published as Worker
`48ade1cf-6001-47a6-bfb9-f666c7f4e5a0` (2026-10-16). Ten focused physics/source
tests, strict TypeScript and the Vite build pass. Live Chromium and WebKit checks
at 1440/390 px cover the four resonators, frequency/size response, mode isolation,
keyboard focus, time sampling, reduced-motion stepping, optional Web Audio,
the existing atlas and register, and the tested axe states. Final energy-label
wording and image descriptions were rechecked in the WebKit lanes after the
Chromium pass. The test waits for projected labels to be positioned before
checking their touch-target separation.

Live captures are in `/tmp/frankensim-resonance-live`. The served entry/share
references match the build, the plan download matches the authoritative source,
and the pre/post `/music/` HTML responses are identical. The shared Three.js
stage is about 158 kB gzip; the resonance controller/model/kernel chunk is about
8 kB gzip. Vite retains its uncompressed-size advisory. These are web reference
experiments, with no new native instrument qualification. MagentaBadger has the
live content/visual review request; that review remains pending.

The acquired-instrument overture, “The anatomy of a note,” is published as Worker
`6e31028d-3faa-41ba-a793-1276d3e1e93b` (2026-10-16). Its five chapters connect the
unaltered museum violin surface, point excitation, seed-backed directional wood
stiffness, planned coupling ports and recording-based acceptance. The section
profile comes from actual triangle-plane intersections; camera poses and the
bronze display finish are illustrative. The earlier playable resonators remain
available in the optional physics bench.

Ten focused numeric/source tests, strict TypeScript and the Vite build passed.
The final live Chromium/WebKit matrix at 1440/390 px passed, including chapter
navigation, section profiles, material controls, existing exhibits and tested axe
states. Desktop Chromium also checked fullscreen entry/exit. Actual Chrome was
visually reviewed at desktop and phone viewport sizes; this is not physical-device
or native acoustic qualification. Captures are in `/tmp/frankensim-overture-live`.
The served entry/share references match the build, the downloadable plan retains
SHA-256 `74121f9190ead75861556f7d4e1ff371b23863aa0caff5dfc07a5161f7ab87a4`, and
pre/post `/music/` HTML is identical. The shared Three.js stage is approximately
158 kB gzip; Vite retains its uncompressed-size advisory. MagentaBadger has the
published page and content/visual review request; feedback remains pending.

“Sound, made visible” is published as Worker
`3033e068-65d3-4fc1-8657-701578815b16` (2026-10-16), using
`wrangler deploy --config cloudflare/music-plan.jsonc`. Eleven focused tests,
strict TypeScript and the Vite build passed. The initial native-archive publication
passed live Chromium/WebKit at 1440/390 px, including exact-state scrubbing,
contribution selection, upper/lower tracking, pause, the existing exhibits and
tested axe states. Both 390 px lanes passed again after the final rim guides.
Actual Chrome desktop/phone viewport inspection verified the running page.
Live captures are in `/tmp/frankensim-cinema-live` and
`/tmp/frankensim-cinema-live-final`. Served entry JS/CSS and both social PNGs
match local bytes; the plan remains `74121f9190ead75861556f7d4e1ff371b23863aa0caff5dfc07a5161f7ab87a4`,
and pre/post `/music/` HTML is identical. The new controller is about 7.4 kB gzip;
Vite retains the shared Three.js chunk-size advisory. These are archived-state
web exhibits, not new native solver or physical-device qualification. The
published content/visual review is with MagentaBadger; feedback remains pending.

“Hear the physics” is published as Worker
`0880156c-c9bd-43ff-82a4-6e73a7658405` (2026-10-16), using
`wrangler deploy --config cloudflare/music-plan.jsonc`. The new listening room,
light score presentation, source geometry view and data-derived social cards are
live. Twelve numeric/source tests, strict TypeScript and the production build pass.
The final live Chromium/WebKit matrix passes at 1440/390 px, including pressure
mixtures, signed waveform sampling, finite opt-in playback controls, both new
views, existing exhibits/register and the tested axe states. Screenshots are in
`/tmp/frankensim-listening-live`; the final phone camera retains the complete board
in frame. Actual Chrome was visually reviewed on production at desktop size and
locally at phone size. This is not physical-device or native acoustic qualification.
Live entry JS/CSS, both share PNGs, pressure archive, geometry JSON and plan download
match local bytes. The plan fingerprint remains `74121f9190ead75861556f7d4e1ff371b23863aa0caff5dfc07a5161f7ab87a4`;
pre/post `/music/` HTML is identical. The shared Three.js chunk retains Vite's
uncompressed-size advisory. MagentaBadger has the live review request; feedback
remains pending.

The Beads synchronization update is published as Worker
`b83a39aa-01d0-4eb8-afa8-ad5056586809` (2026-10-16). Plan v5.1 fixes the
register count, decision range, five task titles and one external dependency ID.
The roadmap now includes the current refinements for all 346 IRP work records and
102 added blocking edges, with forward/reverse navigation, searchable requirements
and a downloadable task snapshot. At publication, F1 is in progress and the other
345 work records are open; these states do not establish instrument validation.

Fourteen focused tests, strict TypeScript and the Vite build pass. The initial
publication passed the live Chromium/WebKit matrix at 1440/390 px, including
expanded task prose, added dependencies and tested axe states. Both local phone
lanes passed again after fixing fresh task links to wait for the lazy snapshot
before positioning the destination. The final entry matches those build bytes;
the live plan and both task formats match their sources, and `/music/` is unchanged.
Plan SHA-256: `b86d14125cf78e7cb84c380f3b728c9e4f6a5a0ae655ea479c1d3cb5b960bb9f`.
Task snapshot SHA-256: `297afa5b97164c56347abd60456a1333c9aa71bc17f906a3b8a24baa5aa33127`.
Captures are in `/tmp/frankensim-beads-sync-live` and
`/tmp/frankensim-beads-sync-deeplink`. MagentaBadger has the published review request.

The instrument-pages update is published as Worker
`17c1c5cb-af74-4c69-96d7-e5065e7173dc` (2026-12-21; the previous live version was
`69eb1444-c5eb-436e-a2a3-3470ff270830`). The ten atlas entries whose instrument has
its own playable page carry `page` in `content.ts`; their detail shows “Has its own
page” and links to it. The overture footer links to the front page's studios list
instead of “Piano & drums already audible”, and the overture text no longer speaks
in the first person. The sticky stage keeps a 145 px bottom margin: Chrome bounds a
sticky grid item by the whole section, not by its grid rows, so the stage used to
slide over the footer row and cover both footer links at every tested width from 820
to 1700 px. The rebuild also republishes the current plan (SHA-256
`b0e1713d0d81368e33b2b37c5eb796cf7892d03ad232e5f2bebe8d5b6f34ad45`) and task snapshot
(`bead-updates-0729474d4ec4.json`). The fourteen tests in `study-physics.test.ts`,
the strict TypeScript command above and the production build pass. `smoke.mjs` now
mutes Chromium and installs `../tests/silent-speakers.mjs` on every page, because it
presses the listening room's play controls and Playwright's WebKit cannot be muted
(owner rule of 2026-12-20: no test sound through the speakers). It passes in WebKit
at 1440/390 px, locally and live. Chromium at first passed 2 of 5 runs at load average
79-162. The other three failed in the test, not the page (bead `frankensim-tj0ta`):
the second press on the audition button could arrive after the 2.6 s note had ended,
and then rightly started it again. The test now presses inside the page while the
note is seen playing. On macOS it also draws Chromium's WebGL on the GPU
(`--use-angle=metal`): 27 s a width at load average 163, where software drawing had
not finished in 280 s. With both changes Chromium passes 4 of 4 and WebKit 2 of 2
against the live page. All 46 live files match the build bytes.
