<div align="center">
  <img src="frankensim_illustration.webp" alt="FrankenSim illustration" width="720">
</div>

# FrankenSim

<div align="center">

[![Status](https://img.shields.io/badge/status-active%20Rust%20workspace-2ea44f)](#implemented-workspace)
[![Rust](https://img.shields.io/badge/rust-nightly%202024-b7410e)](rust-toolchain.toml)
[![Crates](https://img.shields.io/badge/workspace-167%20native%20fs--%2A%20crates-0969da)](#implemented-workspace)
[![Contracts](https://img.shields.io/badge/contracts-183%20of%20183%20tracked%20crates-8250df)](#contracts-and-verification)
[![Tests](https://img.shields.io/badge/tests-7114%20tracked%20integration%20test%20files-1f883d)](#contracts-and-verification)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20AI%20rider-yellow)](LICENSE)

</div>

FrankenSim is an active Rust source workspace for deterministic geometry, certified numerics, meshing, execution, evidence, and design-ledger infrastructure for simulation and design optimization.

## See and hear it

Live at **[frankensim.org](https://frankensim.org)**. FrankenSim computed each of these performances offline from the instrument's own physics; the guitar page solves its sound again in your browser, from physical states saved once a second. Follow it in 3D, then play the instrument yourself with touch, a computer keyboard or MIDI while the physics runs in your browser.

| | | | |
|:---:|:---:|:---:|:---:|
| [![Violin](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/violin-sm.webp)](https://frankensim.org/violin/)<br>**[Violin](https://frankensim.org/violin/)** · [play](https://frankensim.org/violin/live/)<br>Bach, Chaconne | [![Concert grand](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/piano-sm.webp)](https://frankensim.org/piano/)<br>**[Concert grand](https://frankensim.org/piano/)**<br>Chopin, Sonata No. 3 | [![Cello](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/cello-sm.webp)](https://frankensim.org/cello/)<br>**[Cello](https://frankensim.org/cello/)** · [play](https://frankensim.org/cello/play/)<br>Bach, Suite No. 4 | [![Flute](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/flute-sm.webp)](https://frankensim.org/flute/)<br>**[Flute](https://frankensim.org/flute/)** · [play](https://frankensim.org/flute/play/)<br>Bach, Allemande |
| [![Oboe](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/oboe-sm.webp)](https://frankensim.org/oboe/)<br>**[Oboe](https://frankensim.org/oboe/)** · [play](https://frankensim.org/oboe/oboe-live)<br>Bach, Partita in A minor | [![Clarinet](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/clarinet-sm.webp)](https://frankensim.org/clarinet/)<br>**[Clarinet](https://frankensim.org/clarinet/)** · [play](https://frankensim.org/clarinet/?play)<br>Puccini, Tosca | [![Duduk](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/duduk-sm.webp)](https://frankensim.org/duduk/)<br>**[Duduk](https://frankensim.org/duduk/)**<br>Dune: Part Two | [![Tin whistle](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/tin-whistle-sm.webp)](https://frankensim.org/tin-whistle/)<br>**[Tin whistle](https://frankensim.org/tin-whistle/)**<br>Maid on the Green |
| [![Pipe organ](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/organ-sm.webp)](https://frankensim.org/organ/)<br>**[Pipe organ](https://frankensim.org/organ/)** · [play](https://frankensim.org/organ/play/)<br>Bach, Trio Sonata | [![Harpsichord](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/harpsichord-sm.webp)](https://frankensim.org/harpsichord/)<br>**[Harpsichord](https://frankensim.org/harpsichord/)**<br>Scarlatti, K. 208 | [![Classical guitar](https://raw.githubusercontent.com/Dicklesworthstone/frankensim_website/main/web/media/posters/classical-guitar-sm.webp)](https://frankensim.org/classical-guitar/)<br>**[Classical guitar](https://frankensim.org/classical-guitar/)**<br>Scarlatti, K. 146 | **More to run**<br>[Chronometer](https://frankensim.org/chronometer/)<br>[Steam turbine](https://frankensim.org/turbine/)<br>[Kitchen Lab](https://frankensim.org/kitchen-lab/)<br>[Instrument tests](https://frankensim.org/instrument-tests/) |

These are demonstrations, not validated predictions. The [capability table](#capability-maturity-not-crate-count) gives the evidence level behind each capability, and the [instrument tests](https://frankensim.org/instrument-tests/) set single notes beside real recordings.

## About the source tree

The tree contains 183 `fs-*` crate directories, with 167 in the native Cargo workspace
and 16 standalone workspaces listed below. They include numerical kernels,
geometry representations, meshing, physics, solvers, adjoints, optimization,
imaging, evidence, packaging and ledger implementations, together with their
contracts and tests. The browser bindings that used to have one crate each are
now modules of `fs-wasm`, and the end-to-end campaigns are modules of
`fs-flagship-e2e`.

As of 2026-12-22, 19 of the 165 native crates sit outside the runtime
dependency graphs of the CLI, standalone crates and app engines, even counting
optional dependencies. They include `fs-acoustics`, `fs-asbuilt`, `fs-conform`,
`fs-contract`, `fs-dd`, `fs-diffreal-e2e`, `fs-dimine`, `fs-evidence-runner`,
`fs-gen`, `fs-geocon`, `fs-iga`, `fs-instruments`, `fs-modalid`, `fs-opdsl`,
`fs-probe`, `fs-rep-voxel`, `fs-roofline`, `fs-vmanifest` and `fs-vskeleton`.

The inventory numbers in this README are derived from the root workspace
manifest, each crate's declared layer metadata, and the portable tracked-input
registry in [`doc-facts-inventory.json`](doc-facts-inventory.json) by
`cargo run -p xtask -- check-docs`. The inventory includes committed paths;
the check also checks their presence in the current index. Staged removals can
therefore block this check until their inventory change lands. An RCH or archive source snapshot
without `.git` validates the same checked path set instead of counting arbitrary
filesystem dirt. Untracked files are deliberately excluded. The layer row
inventories declarations and is not, by itself, proof that every dependency
edge is valid.

<!-- BEGIN GENERATED FRANKENSIM DOC FACTS -->
| Derived repository fact | Value |
|-------------------------|-------|
| Native workspace `fs-*` crates | 167 |
| Standalone `fs-*` workspaces | 16 (`fs-biomech`, `fs-diaphragm-live`, `fs-flyer-wasm`, `fs-impact-strings`, `fs-jet-bank-live`, `fs-jet-column-live`, `fs-modal-accelerator`, `fs-pluck-live`, `fs-runtime-wasm`, `fs-sliding-spans`, `fs-surface-accelerator`, `fs-surface-live`, `fs-valve-column-live`, `fs-vkplate`, `fs-wasm`, `fs-wind-live`) |
| Tracked `fs-*` crate directories | 183 |
| Tracked `CONTRACT.md` files | 183 of 183 |
| Tracked crate integration-test files | 7114 |
| `fs-*` layer inventory | `UTIL=15`, `L0=7`, `L1=14`, `L2=22`, `L3=65`, `L4=27`, `L5=3`, `L6=27`, `TOOL=3` |
<!-- END GENERATED FRANKENSIM DOC FACTS -->

The CLI integrates bounded thermal/airflow solves and a normalized thermal
radius study with ledger, report and package outputs. It is still a source
workspace: no general CAD/CAE application or crates.io release is claimed.

### Authoring Guides (Declarative Assemblies & Components)

- **[Assembly Reference](docs/ASSEMBLY_REFERENCE.md)** — every `.fsim` / JSON clause, unit, SI dimension vector, minimal example, and registry-generated `LoweringRegistry` table (checked by `xtask check-docs`).
- **[Writing a Component](docs/WRITING_A_COMPONENT.md)** — `COMPONENT_CONTRACT_VERSION = 1` tiers, purity/zero-alloc rules, receipts, conformance kit, oracle registration, and the five reference slices.
- **[Emergence Checklist](docs/EMERGENCE_CHECKLIST.md)** — cards and geometry over hard-coded parameters, non-input emergence tests, energy ledger & verdict tables, and filing physics gaps.

## What this repository is today

**Thesis:** Describe the artifact, its materials, and its environment as data; conservation laws and sourced interface laws acting on composable `Component`s produce the behavior; every number carries its provenance and evidence receipt. FrankenSim is actively converging onto that architecture under epic `frankensim-rc-1109-root-3gc12` (`reality-check-2026-11-09`): the shared composition kernel (`fs-ports`, `fs-system`, `fs-fsim`, `fs-runtime`, `fs-runtime-wasm`) is frozen at `COMPONENT_CONTRACT_VERSION = 1` / `FSIM_VERSION = 19` / `scenario.assembly = 2`, while full end-to-end replacement of legacy bespoke instrument engines (`.12.5`) and several browser/demo migrations (`.13.*`) remain in flight.

Three programs live in this workspace:

1. **Core simulation & design-ledger CLI (`fs-cli` / `frankensim`)** — runs the seven-stage project pipeline (`solve`/`run`) and the six-stage durable assembly pipeline for `(assembly ...)` files. The [assembly directory](examples/assemblies/) holds 62 `.fsim` examples. The [end-to-end script](scripts/e2e/assemblies.sh) exercises a subset, and [study files](examples/studies/) show how to vary inputs. The CLI also provides `explain`, `study`, `lineage`, `replay-audit`, `package`, `cooling-cht`, and experimental `kitchen-*` commands (`L1`, via `fs-thermal`). It enables `fs-system` features including `aero-slices`, `cht-slices`, `conduction-slices`, `nuclear-slices`, and `plate-slices`. Some `fs-couple`, `fs-material`, and `fs-flux` modules remain library or test code behind `frozen-unreached` and `frozen-process-plants`.
2. **Physical musical instruments (`data/instruments/`, `fs-instruments`, `music_render`, `fs-vkplate`)** — 29 of the 37 folders under `data/instruments/descriptions/` carry a unified `description.tsv` (`0` shell `case "$note"` dispatch scripts; the legacy per-note cards are retained pending owner deletion approval under `AGENTS.md` RULE 1), committed grade history (`data/instruments/grade-ledger.jsonl`), and held-out note splits (`data/instruments/held-out-notes.json`). Legacy per-family engines are being extracted into `crates/fs-instruments` (`kettle` and `bar_strike` relocated with thin CLI wrappers under `crates/fs-couple/examples/`) while multi-mode kernel composition (`ModalBank`, `.12.5`) is migrating.
3. **Browser demos** — `capability-maturity.json` registers the eleven applications in `apps/` with the origin of their models. The [browser model guide](#choosing-a-browser-model) covers the standalone bindings. `fs-runtime-wasm` provides the generic `WasmRuntime` binding exercised by `drum_strike`, `elevator`, and `pocket_watch_escapement` integration tests.

**Verification posture:** Across the `183` crates (`167` workspace + `16` standalone), structural policy checks (`check-layers`, `check-deps`, `check-contracts`, `check-schemas`, `check-apps`, `check-kitchen-claims`, `check-enumeration`, `check-cli-provenance`) are enforced via `xtask`. Run `cargo run -p xtask -- check-maturity` to check whether retained L3/L4 receipts still match the current source tree; an automated daily retained whole-workspace suite receipt (`3gc12.1.2`) is not yet live (`perf-baselines/coupled-workloads/` holds the five retained coupled benchmark receipts).

## TL;DR

**The problem:** simulation systems often split physical units, numerical error, runtime behavior, geometry validity, evidence, and reproducibility across separate tools. That makes it too easy for an optimization run to produce an answer without a durable explanation of which assumptions, approximations, kernels, and machine conditions made the answer valid.

**The solution:** FrankenSim builds those concerns into the workspace architecture. Units are represented explicitly, kernels have deterministic contracts, geometry conversions carry evidence, runtime behavior is structured around cancellable work contexts, and the ledger records artifacts, operations, events, roofline measurements, and time-travelable design state.

### What Exists Now

| Area | Current implementation |
|------|------------------------|
| Workspace | The Rust 2024 nightly workspace includes 167 native `fs-*` crates and `xtask`. The 16 standalone `fs-*` workspaces are listed above. |
| Contracts | The committed inventory contains 183 contracts for 183 crates. A contract alone does not establish implementation completeness or passing conformance. |
| Runtime substrate | Capability probing, SIMD facades, aligned arenas, two-lane execution, cancellation contexts, tile pools, tuner and race scaffolding |
| Numerics | Deterministic elementary math, dense/sparse linear algebra, FFT/DCT, interval/affine/Taylor arithmetic, Chebyshev collocation, random/QMC streams, AD/adjoint infrastructure, e-process inference |
| Geometry | Region/chart abstraction, SDF, mesh and F-rep charts, representation conversion hooks, transformations, tet meshing, remeshing, quality audits |
| Thermal and airflow | `fs-conduction` provides a steady P1 FEM kernel, card-backed thermal contact on exact matching traces, card-backed linearized surface radiation, and deterministic gray-diffuse enclosure exchange over admitted view-factor matrices; `fs-convection` provides 27 validity-gated correlations, including one narrow Shah-London developing-rectangular table slice at `Pr=0.72` and aspect ratio 0.5; and `fs-airflow` provides typed fan curves, series/parallel quadratic loss networks with explicit leakage, nominal-model interval-Newton operating-point brackets, and an evidence-preserving branch-flow handoff to convection. Thermal conduction (`thermal.conduction-solve`, L3), conjugate heat transfer (`cli.cooling-cht`, L4 over laminar flat-strip aluminum fins), and electrothermal coupling (`cli.electrothermal`, L2) are registered in `capability-maturity.json`; `fs-convection` and `fs-airflow` have no standalone maturity entries yet |
| Evidence and ledger | L2 evidence-colour and evidence-packaging capabilities; `fs-vvreg` now has a fail-closed validation-corpus schema with 20 Level-A thermal definitions/targets (including the forced-air heatsink NTU anchor at the retained operating point), four external thermal Level-B cross-code references plus one synthetic Level-B CHT fixture, and six retained Level-C published-experiment records (Martin–Moyce, three published electronics-cooling records, Atkins 1964 contact conductance and Olson–Hazell 1977 panel modes). The FrankenSQLite-backed design ledger is registered at L3. Check the receipt against the current source before relying on that level. |
| Euler-disc flagship contract and bounded campaign | `fs-euler-disc-e2e` freezes an exact Context of Use, nine claim kinds, a 15-role owner/schema-routing matrix, evidence minima, binding no-claims, permutation-invariant prerequisite assessment, and a literal-digest structural self-consistency checker. Its deterministic JSONL campaign now adds twelve profile-native reduced closed trajectories, 2/4/8/16/32 s censor-aware continuation, bounded interior contact-event scanning plus bracketed terminal events, five-rung timestep/ranking diagnostics, and a typed physical-calibration NO-DATA record. The ranking refinement compares matched 1 mm outer fillets and derives the ring's equal-mass density from resolved chart volume. Separately, Estimate-only finite-patch normal, partial-slip, rolling, exterior-air, thin-gap gas-film, and reduced-base adapters compose atomically for restartable smooth-contact prefixes. The campaign is still a reduced numerical model, not experimental or video validation, calibrated physics, or a spin-time prediction |
| Policy tooling | `xtask` checks for layer direction, Franken-only runtime dependencies, contracts, unsafe capsules, and constellation lock verification |
| Tests | 7114 Rust files under crate `tests/` directories in the committed inventory, in addition to inline unit tests. This count does not imply that every test is green |

### Bounded Euler-disc campaign

The committed, deterministic numerical/software campaign is invoked with fresh
output paths:

```bash
scripts/e2e/euler_disc_campaign.sh \
  --output target/euler-disc-campaign/campaign.jsonl \
  --stderr-log target/euler-disc-campaign/campaign.stderr.log
```

The script uses strict remote RCH for the committed campaign executable and
refuses existing output paths or dirty/untracked Cargo inputs. It emits the
original bounded component rungs, then twelve profile-native reduced closed
cases, fixed-policy horizon continuation, five-rung state/ranking diagnostics,
an explicit calibration NO-DATA record, and deterministic manifests. The JSONL
and stderr log are the retained software receipts. If the remote command exits zero but RCH then
returns `RCH-E309` while retrieving the separately built executable, the
wrapper recovers only exact LF-framed campaign records after checking the
ordered job, worker, executable, remote-exit, retrieval, and terminal receipt
chain. Its retained final receipt marks executable retrieval incomplete and
the local transcript non-cryptographic; every other nonzero result, and empty
stdout under an ordinary zero result, refuses. Host-local output paths and
observed values are run evidence rather than frozen documentation.

The closed campaign lane couples only its declared reduced rigid-body,
unilateral-contact, one-mode-base, rolling, and gas-damping laws through one
explicit-midpoint stage. The separate
higher-fidelity transactional stack is not yet the campaign's impact/event-loop
backend. Reduced decay exponents and channel laws remain encoded model inputs,
not experimentally identified laws. Right-censored horizons remain lower
bounds, the four-subinterval event scan does not exclude excursions entirely
between adjacent scan nodes, and the absence of independent
raw/calibration/holdout evidence remains a typed
NO-DATA result. Consequently this makes no experiment- or video-backed Mould
claim, no validated edge optimum or material/configuration ranking, and no
physical spin-time prediction.

For numerical iteration without paying for every 32-second continuation case,
`cargo run -p fs-euler-disc-e2e --bin euler_disc_campaign -- --convergence-only`
emits only the five-rung matched-fillet state/ranking records and a dedicated
digest manifest. It uses the same production binary and model path as the full
campaign; it is a bounded numerical diagnostic, not a reduced substitute for
experimental validation.

### Capability Maturity, Not Crate Count

Crate presence is not evidence that a user-facing capability is integrated or
validated. The authoritative snapshot is
[`capability-maturity.json`](capability-maturity.json), whose level definitions
are enforced from [`docs/MATURITY_LEVELS.md`](docs/MATURITY_LEVELS.md). As of
2026-12-22 it registers 36 product-meaningful capabilities:

| Level | Meaning | Registered capabilities | Current boundary |
|-------|---------|-------------------------|------------------|
| L1 | Experimental component | 16 | Mesh and strict faceted STEP admission, browser flagships (three red campaign tests), legacy coupled multiphysics pairings, instrument families without a committed grade sweep (flute/flue, brass, plucked/piano, percussion, voice), the 14-verb kitchen CLI suite, ten browser apps and the standalone landfill engine. Each demo identifies the origin of its models. |
| L2 | Numerically verified | 16 | Evidence colour/packaging, chart conversion, topology certificates, sparse assembly, certified arithmetic, Krylov solves, adjoint verification, the point-vortex quality-diversity campaign, claim-integrity and capability-maturity governance, `electrothermal` CLI verb, the linear AC phasor network solve (`electrical.acnet-linear-phasor`, `acnet` verb), and three graded instrument families (`instruments.bowed-strings`, `instruments.clarinet-reed`, `instruments.struck-bars` from `data/instruments/grades/`) |
| L3 | Integrated workflow | 3 | `thermal.conduction-solve` (Journey A 7-stage solve via `scripts/ci/solve_stage_producers_e2e.sh`), `ledger.design-ledger` (content-addressed artifacts, replay-audit, format-9 packaging, Hindsight cancellation, and why-provenance via `scripts/e2e/verify_cooling_kitchen_ledger_p0.sh`), and `coupled.declarative-assembly` (35-assembly `.fsim` gallery, certified `fs-ivl` enclosures, LDFI/HDD & Galois/Symmetry via `scripts/e2e/assemblies.sh`), each pinned by an M5 transitive non-test producer-AST BLAKE3 Merkle root |
| L4 | Experimentally validated | 1 | `cli.cooling-cht` holds the first L4 receipt, mechanically gated by `xtask check-maturity` against `data/vv-corpus/level-c/receipts-v1.jsonl` and `data/vv-corpus/level-c/cooling-cht-e2e-receipt.json` (`scripts/e2e/level_c_validation.sh`) plus its M5 transitive non-test producer-AST BLAKE3 Merkle root: 3-rung mesh ladder on Pires-Fonseca & Carrasco-Altemani (2024) Model 2 flat-strip aluminum fins (`Re in [820, 2000]`, zero fitted parameters, observed max error `9.81% <= 10.2%-14.5%` combined envelope, of which 5.7% is the experiment's own uncertainty and the rest the error of reading its plot; grid drift `0.025%`). Two additional executed Level-C receipts (`atkins-1964-al6061t6-vacuum-contact`, which compares a run with the closed form for the same measured contact resistance, and `olson-hazell-1977-stiffened-panel`) and nine tracked known-red / diagnostic entries (`data/vv-corpus/level-c/known-red-comparisons.json`) are retained; micro-pin-fin arrays, two-phase boiling, and turbulent transition remain explicitly out of domain |
| L5 | Supported product | 0 | No written support and migration policy exists |

On 2027-01-01 `check-maturity` refuses the receipts behind the three L3 rows
and the L4 row. Their runs date from 12 to 19 December 2026, and the source they
describe has changed since. The source hash in the L4 receipt was added on
18 December without a new run. Until these lanes run again, L3 and L4 describe
those runs, not the present source.

<!-- BEGIN GENERATED FRANKENSIM CAPABILITY MATRIX -->
| Capability | Registry level | Crate scope | Registry boundary |
|------------|----------------|-------------|-------------------|
| `campaign.quality-diversity` — Certify-or-escalate quality-diversity campaign (point-vortex thruster) | L2 | `fs-flagship-e2e` | Deliberately NOT L3 despite being an e2e crate: impulse conservation is a screen, every drift is Estimated, and no interval certificate exists for the QoI. A validated drift bound needs validated integration in fs-vpm. |
| `cli.cooling-cht` — Conjugate heat transfer CLI verb (frankensim cooling-cht) | L4 | `fs-cli`, `fs-lbm`, `fs-conduction`, `fs-matdb` | Validated via `frankensim --json cooling-cht` on a 3-rung mesh ladder (12x(4+2)x8 to 27x(9+3)x15, grid drift 0.025%, energy residual <= 8.2e-13) against Pires-Fonseca & Carrasco-Altemani (2024) Model 2 flat-strip aluminum fins (Re in [820, 2000], zero fitted parameters): observed max relative error 9.81% sits inside the 10.2%-14.5% combined Table 4 and digitization envelope. Quantified model-form bias is +6.5% to +9.8% from modeling one periodic fin channel with an isothermal base and omitting the two outer adiabatic Plexiglas bypass walls. Does NOT cover turbulent transition (Re > 2000), micro-pin-fin wake arrays (markal-kul-2026), two-phase flow boiling (nunes-2023), or channel pressure-drop friction factor. Open integration-suite items outside this validated laminar CHT path remain tracked in bead frankensim-w6rji (BiCGStab 1e-12 rounding-floor reds and the born-red convection_exponential dual-inlet test). |
| `cli.electrothermal` — Coupled electrothermal CLI verb (frankensim electrothermal) | L2 | `fs-cli`, `fs-lbm`, `fs-em`, `fs-matdb` | L2: frankensim electrothermal verb solving coupled current, Joule heating, and temperature with pinned card-backed resistivity/conductivity support tests. Not L3 or L4: no current retained L3 e2e receipt or external experimental validation corpus. |
| `cli.kitchen-suite` — Commercial kitchen CLI suite (14 frankensim kitchen-* verbs) | L1 | `fs-cli`, `fs-thermal`, `fs-system`, `fs-ports` | L1: exposes 14 commercial kitchen CLI verbs (`kitchen-capex`, `kitchen-checkup`, `kitchen-coldwatch`, `kitchen-delivery`, `kitchen-exemplars`, `kitchen-motion`, `kitchen-opt`, `kitchen-run`, `kitchen-rush`, `kitchen-service`, `kitchen-spatial`, `kitchen-uq`, `kitchen-wave4`, `kitchen-whatif`) backed by `fs_thermal::facility` Components and leaf physics crates. Pre-operational engineering design screens only (no HACCP/NSF/UL regulatory certification); kitchen-claims.json currently tracks 19 appliance families with 0 L4-gated live defaults. |
| `coupled.declarative-assembly` — Declarative .fsim assembly and study workflow (frankensim run / study) | L3 | `fs-fsim`, `fs-system`, `fs-ports`, `fs-cli` | L3 integrated workflow on the shared Component v1 composition kernel (`frankensim run`, `frankensim study`, `frankensim explain --explain-level 0..3`): verified end to end across the 35 `.fsim` gallery assemblies exercised by scripts/e2e/assemblies.sh (62 `.fsim` files now live under examples/assemblies/; receipt at examples/assemblies/summary-receipt.json), certified fs-ivl enclosures (.28.6), LDFI/HDD and Galois/Symmetry study modules (.28.32), and M5 non-test producer-AST Merkle root in data/validation/assembly-e2e-receipt.json. Keeps Estimate-only authority whenever model-form/boundary-condition terms remain unmeasured; legacy fs-couple pairings remain tracked separately at L1 under coupled.multiphysics. |
| `coupled.multiphysics` — Coupled multiphysics composition kernel and legacy pairings | L1 | `fs-couple`, `fs-system`, `fs-ports`, `fs-material`, `fs-thermal` | L1: not yet verified as one whole-repository program across every legacy fs-couple tree. The shared composition kernel (fs-ports/fs-system/fs-fsim/fs-runtime) and no-mock E2E assembly gallery (scripts/e2e/assemblies.sh -> examples/assemblies/summary-receipt.json, 22 assembly suites covering slices A-E, L4 laminar CHT fin, pure-data file additions, replay-audit, resume, and 10 refusal drills) are green at Estimate-only authority; remaining legacy fs-couple family migrations continue under epic frankensim-rc-1109-root-3gc12. |
| `demos.instrument-explorer` — Instrument Explorer browser demo (apps/instrument-explorer) | L1 | `fs-modal`, `fs-render` | L1 (origin class: browser WebAudio and geometry playback of pre-rendered offline music_render instrument outputs, explicitly disclosed in its README and About origin table). Performs no live physics integration in the browser. |
| `demos.instrument-lab` — Instrument Lab browser demo (apps/instrument-lab) | L1 | `fs-modal`, `fs-plate` | L1 (origin class: compiled WASM drum engine alongside fitted kit presets, an in-app reduced piano model, and scripted MIDI/gain controls explicitly disclosed in its README and UI origin table). Not L2/L3 verified. |
| `demos.kitchen-explorer` — Kitchen Explorer static verification dashboard (apps/kitchen-explorer) | L1 | `fs-cli`, `fs-thermal` | L1 (origin class: zero-dependency static HTML/JS dashboard publishing pre-computed verification artifacts for 19 commercial kitchen families and shift benchmarks, explicitly disclosed in apps/kitchen-explorer/README.md). Performs no live physics integration in the browser; pre-operational design screen only, not regulatory HACCP certification. |
| `demos.kitchen-lab` — Kitchen Lab browser workbench (apps/kitchen-lab) | L1 | `fs-thermal`, `fs-system`, `fs-ports` | L1 (origin class: compiled clock-free Rust/WASM 21-crate kernel (package fs-kitchen-engine, `apps/kitchen-lab/engine-kitchen`) plus the fs-kitchen-run-wasm browser bundle (`apps/kitchen-lab/engine-run`) compiling fs-cli kitchen modules, alongside disclosed in-app parity engines tracked in app-lint-allowlist.json under frankensim-2scha). Pre-operational design screen only, not regulatory HACCP/NSF/UL certification. |
| `demos.kitchen-studio` — Kitchen Studio 3D commercial kitchen twin (apps/kitchen-studio) | L1 | `fs-thermal`, `fs-system`, `fs-ports` | L1 (origin class: Three.js 3D digital twin across five canonical kitchen archetypes backed by the shared clock-free 21-crate WASM kernel `StudioKitchenKernel`, explicitly disclosed in apps/kitchen-studio/README.md). Pre-operational design screen only, not regulatory HACCP/NSF/UL certification. |
| `demos.kitchen-web` — Kitchen Web interactive explainer (apps/kitchen-web) | L1 | `fs-thermal` | L1 (origin class: mixed core-solve + in-app model — loads compiled 21-crate Rust/WASM KitchenTwinSim and StudioKitchenKernel from public/wasm/kitchen-engine/ for Stove, Oven, Cold Chain, and the 5-kitchen fleet matrix with deterministic TypeScript fallback in src/sim/physicsKernels.ts, while remaining chapters run deterministic TypeScript models in browser and Web Workers; fitted Gordon-Taylor/fat constants explicitly marked fitted in apps/kitchen-web/README.md). Pre-operational design screen only, not regulatory HACCP certification. |
| `demos.landfill` — Landfill machinery and environment engine (apps/landfill) | L1 | `fs-runtime`, `fs-system`, `fs-mbd`, `fs-modal`, `fs-wing`, `fs-atmo`, `fs-thermochem`, `fs-convection`, `fs-machine` | L1 (origin class: core solve). The FrankenWaste page supplies the job and elapsed time to fs-runtime. The compactor and flare controls run in fs-system. The fresh lift and its initial raise are scripted. Waste compaction estimates lack field validation. |
| `demos.observatory` — Observatory browser demo (apps/observatory) | L1 | `fs-wasm` | L1 (origin class: mixed local-CLI + browser/WASM workspace running fs-cli, fs-couple heated_section_sound, and optional fs-runtime-wasm AssemblyRuntime gallery transients, disclosed in apps/observatory/README.md). Not a certified continuum solve or L2/L3 verified workflow. |
| `demos.pocket-watch` — Chronometer browser demo (apps/pocket-watch) | L1 | `fs-mbd`, `fs-plate`, `fs-system` | L1 (origin class: compiled Rust/WASM engine-watch using 21 `fs-*` crates on the fs-system convergence kernel and fs-plate FEM shell modes, with disclosed analytical escapement and audio synthesis boundaries in its UI origin table). Full assembly-driven lowering remains tracked under bead frankensim-rc-1109-root-3gc12.13.2. |
| `demos.steam-turbine` — Industrial Steam Turbine browser demo (apps/steam-turbine) | L1 | `fs-system`, `fs-ports`, `fs-thermochem`, `fs-mbd` | L1 (origin class: core solve — compiled Rust/WASM 26-crate 50 MW extraction-condensing steam turbine on fs-system/fs-ports/fs-thermochem/fs-mbd/fs-tribo/fs-phs/fs-dfo, with fitted meanline base efficiencies 0.835/0.905/0.920, 15 pu generator amortisseur, and 1.8%/1.4% labyrinth bypass explicitly disclosed in apps/steam-turbine/README.md; assembly-file lowering tracked in app-lint-allowlist.json under frankensim-rc-1109-root-3gc12.13). |
| `demos.wright-flyer` — Wright Flyer browser demo (apps/wright-flyer) | L1 | `fs-mbd`, `fs-system` | L1 (origin class: compiled Rust/WASM `FlyerFlightSystem` in fs-flyer-wasm, three `fs-ports` Components in one `fs-system::System`: the fs-mbd 6-DOF body, the fs-wing Weissinger lattice and fs-airscrew blade-element propellers, and rail and skid contact that exerts force; the pitch assist is scripted, as the app README's origin table says). No attract mode: nothing moves before the first step. Ground effect (exact `fs-wing` vortex images, on by default) and opt-in seeded `fs-atmo` Ornstein-Uhlenbeck gusts (an estimated preset) are modelled in the engine source: in the kernel test `sourced_december_17_launch_with_ground_effect_and_gusts_is_recorded` (1/30 s step, declared pitch damper), the sourced 17 December launch leaves the rail at 3.37 s with ground effect and at 9.65 s in free air. The page live at frankensim.org/wright-flyer is the build of 2026-11-27, which has neither ground effect nor gusts. Full assembly-driven lowering remains tracked under bead frankensim-rc-1109-root-3gc12.13.3. |
| `electrical.acnet-linear-phasor` — Linear AC phasor network solve with exact ideal-connection merging (fs-acnet, FS-K1) | L2 | `fs-acnet`, `fs-qty` | L2: closed-form oracles independent of the nodal solve (divider, radial path sum, mutual coupling, split-phase, Millman lost neutral, unbalanced wye, Thevenin) plus O0 laws (symmetry, passivity, KCL and power closure, permutation invariance). Oracles are author-written and not yet independently reviewed. Not L3: no e2e lane yet; the `frankensim acnet` verb exists but no retained workflow receipt. Linear single-frequency only; fault, transformer, nonlinear and islanded studies are refused. |
| `evidence.colour-algebra` — Evidence colours and conservative composition | L2 | `fs-evidence` | G0 algebraic laws green: composition cannot outrank its weakest operand. Not L3 -- no e2e lane exercises colour composition across a full study. |
| `evidence.packaging` — Content-addressed evidence packages and solver-free re-checking | L2 | `fs-package`, `fs-checker`, `fs-crosswalk` | Merkle roots, deny-all verification and the Phase-0A release gate are tested. Structural integrity is NOT authenticity: authority requires a caller-supplied verifier and an independent trust channel. |
| `geometry.chart-conversion` — Region/chart abstraction and conversion with recorded error authority | L2 | `fs-geom` | Conversion promotes to Enclosure only from an ExactDistance source; everything else stays Estimate. The sheaf seam result means agreement at retained finite interface samples -- not watertightness. |
| `geometry.import-formats` — Quarantined mesh and strict faceted STEP admission | L1 | `fs-io`, `fs-cli`, `fs-project` | CLI import admits caller-bound STL, OBJ, and PLY through the mesh quarantine path and one caller-selected strict triangular FACETED_BREP subset through the STEP path; current executable product evidence proves STL and faceted STEP only. It does not discover AP242 assemblies or occurrence transforms, unit contexts, part names/attributes, trimmed NURBS, PMI/GD&T, or persistent topology. Units and named groups are caller/project declarations. The pending f85xj.6.11 lane is not claimed. |
| `geometry.topology-certificates` — Self-intersection and manifoldness certificates on triangle soups | L2 | `fs-topo` | Exact predicates decide every pair including vertex-sharing ones; non-finite input refuses rather than passing. Exactly-degenerate faces are REFUSED, not analysed -- a soup containing one carries no non-intersection claim. |
| `governance.capability-maturity` — Capability maturity registry and promotion events | L2 | `xtask` | L2 structural maturity evidence is live in xtask. L3+ requires a cited lane plus a retained receipt that records the capability stage as executed at a HEAD no older than that lane and matches the M5 non-test producer-AST Merkle root. Three capabilities are currently registered at L3 (thermal.conduction-solve, ledger.design-ledger, coupled.declarative-assembly) and one at L4 (cli.cooling-cht); run xtask check-maturity to verify whether retained receipts still cover current HEAD. |
| `governance.claim-integrity` — Claim-integrity defect class, inventory, and burn-down | L2 | `xtask` | Definition, taxonomy, doc lint, inventory lane, one full sweep (40 of 47 defects closed) and the promotion gate are all live; the gate demonstrably blocks a real in-scope promotion and admits a clean one. Still L2, not L3: no e2e lane composes it with a downstream consumer. |
| `gradients.adjoint-verification` — IFT adjoints and the gradient verification gate | L2 | `fs-adjoint` | Finite differences are the independent check. The gate now counts informative directions, so a bit-insensitive probe cannot score a pass. |
| `instruments.bowed-strings` — Bowed-string acoustic rendering (violin, viola, cello, double-bass) | L2 | `fs-couple`, `fs-modal`, `fs-plate`, `fs-render` | L2 from committed bowed-string gate tests and sweep tables in data/instruments/grades/{violin,viola,cello,double-bass}/ (Schelleng-window Helmholtz/raucous diagnostics). Not L3 or L4: perceptual grading against reference recordings and full-ensemble E2E replay remain open under epic frankensim-rc-1109-root-3gc12 (.10.1, .12.*). |
| `instruments.clarinet-reed` — Reed-woodwind acoustic rendering (clarinet / single-reed bore) | L2 | `fs-couple`, `fs-duct`, `fs-modal`, `fs-render` | L2 from cane-reed card tests and the committed instrgrade-2 grade ledger (data/instruments/grades/clarinet/reed-21notes-cf77507e0.json: 21/21 clarinet notes graded, 141/315 loose and 120/315 strict measures inside reference rulers). Not L3 or L4: perceptual indistinguishability and L3 ledger-replayed E2E remain open. |
| `instruments.struck-bars` — Struck-bar acoustic rendering (xylophone, marimba, vibraphone) | L2 | `fs-couple`, `fs-solid`, `fs-bem`, `fs-render` | L2 from 3-D undercut bar modal/BEM strike tests and committed instrgrade-2 before/after grades in data/instruments/grades/bars/bar-s1-after.json (Db5 mf tuned -1 cent vs ET; spectral distance from reference recording 43.0 dB after vs 30.6 dB before, ratio_to_neighbour_ruler 3.70x vs 2.63x before — lower distance is closer). Not L3 or L4: wood and mallet material loss remain declared scenarios pending measured coupons. |
| `instruments.ungraded-families` — Instrument families without a committed grade sweep (flute/flue, brass, plucked/piano, percussion, voice) | L1 | `fs-couple`, `fs-duct`, `fs-aeroac`, `fs-modal`, `fs-render` | L1: description packs under data/instruments/descriptions/ and self-consistency tests exist for flute/flue/organ, brass, guitar/piano, drums/timpani, and voice, and data/instruments/grade-ledger.jsonl holds graded notes of most of them, but no committed grade sweep exists under data/instruments/grades/ for these families yet. |
| `ledger.design-ledger` — Design ledger: artifacts, operations, lineage, time travel | L3 | `fs-ledger` | Promoted to L3 on 2026-12-18 (bead frankensim-rc-1109-root-3gc12.28.19): upstream FrankenSQLite ON DELETE CASCADE ordering defect (f2jag) is closed; content-addressed artifacts, replay-audit, lineage, format-9 fs-package tamper rejection, refusal atomicity, Hindsight cancellation replay (.28.31), and ProvenanceSemiring why-provenance (.28.30) are verified end to end via scripts/e2e/verify_cooling_kitchen_ledger_p0.sh and pinned by M5 non-test producer-AST Merkle root in data/validation/ledger-e2e-receipt.json. Not L4: infrastructure substrate has no physical experimental corpus. |
| `numerics.certified-arithmetic` — Outward-rounded intervals and exact geometric predicates | L2 | `fs-ivl` | Containment under randomized expression trees is the independent oracle. Rigor is conditional on fs-math ULP budgets, per the crate's own no-claim section. |
| `numerics.sparse-assembly` — Deterministic sparse assembly and cross-format SpMV | L2 | `fs-sparse` | Cross-format bitwise equality is an independent check, not only a golden: COO/CSR/BSR/SELL are separate implementations agreeing exactly. |
| `solvers.krylov` — Resumable Krylov solves with typed residual provenance | L2 | `fs-solver` | SolveReport now carries a private ResidualClaim plus fail-closed Euclidean accessors (commit 8493ab35), so a driver holding only the report can distinguish recomputed-Euclidean, recursive-estimate and M-norm quantities; bead f85xj.2.24 is closed. Still L2, not L3: no admitted end-to-end lane exercises it, and the untyped rel_residual field remains readable pending a 3-crate slice named in the CONTRACT. |
| `thermal.conduction-solve` — Steady conduction FEM solve on solids | L3 | `fs-conduction`, `fs-feec`, `fs-solid` | Re-promoted to L3 on 2026-12-18 (bead frankensim-rc-1109-root-3gc12.28.19): backed by live Journey A execution (scripts/e2e/cooling_01.sh -> scripts/ci/solve_stage_producers_e2e.sh, 66/66 checks, 7/7 solve stages executed, deterministic run id baae09717c8dfe3f), independent MMS/analytic/IFT-adjoint tests, and M5 transitive non-test producer-AST Merkle root in spine-e2e-summary.json. The default binary also computes an explicitly requested `temperature-volume-mean-bound` Verified interval for the temperature-max region's volume mean under nominal linear conduction (bounding the mean, not the maximum). A vacuum-contact run that agrees with the closed form for the same measured resistance (atkins-1964) is retained in data/vv-corpus/level-c/receipts-v1.jsonl; full L4 promotion across non-vacuum regimes remains future work. |
| `wasm.browser-flagships` — Browser-facing reduced flagship campaigns | L1 | `fs-wasm` | Deployed to frankensim.org on 2026-11-26 from source c45e5a3723, which made the ornithoid and frame flagships run in the browser again (bead frankensim-rc-root-q61wp.33); the build receipt with both artifact sha256s is https://frankensim.org/fs-wasm/BUILD.json. The browser payload carries an interval-derived certified sign margin at schema v3 (bead f85xj.2.39) and the typed surface-localization record (bead frankensim-o33vo). Still L1: on that source the native lib tests give 56 passed, 3 failed (campaigns grammarforge_defaults, sensorforge_defaults and trusspath_defaults; bead frankensim-vxnd3) and 1 ignored, so no test evidence is cited. |
<!-- END GENERATED FRANKENSIM CAPABILITY MATRIX -->

These levels apply to capabilities, not crates. A crate can contain multiple
capabilities, and one capability can span several crates. The broad workspace
and its e2e fixtures therefore must not be read as a product-maturity claim.
The registry currently uses L1 as its lowest recordable tier, including entries
whose notes say a capability is not built or is temporarily build-broken. For
those entries, the note is the operative boundary; the L1 label is not evidence
of a green build.
The live distribution can be reproduced with:

```bash
jq -r '.capabilities | group_by(.level)[] | "\(.[0].level)\t\(length)"' capability-maturity.json
```

### What You Can Use Today

This table maps implemented source surfaces; it does not upgrade them beyond
the capability level recorded above. Read the hosting crate's `CONTRACT.md` and
the registry notes before treating a surface as verified, integrated, or
validated.

| Task | Implemented path |
|------|------------------|
| Build source crates and run conformance tests | `cargo test --workspace` |
| Enforce repo architecture rules | `cargo run -p xtask -- check-all` |
| Assemble deterministic sparse matrices and multiply them | `fs_sparse::{Coo, Csr, Bsr, Sell}` |
| Run Chebyshev collocation and Orr-Sommerfeld stability probes | `fs_cheb::Cheb1` and `fs_cheb::orr_sommerfeld` |
| Attach numerical/model/statistical evidence to values | `fs_evidence::{Evidence, Certified}` |
| Use physical quantities with dimensional checks | `fs_qty` compile-time quantities and runtime `QtyAny` |
| Work with SDF, mesh, and F-rep geometry charts | `fs_geom`, `fs_rep_sdf`, `fs_rep_mesh`, `fs_rep_frep` |
| Work with NURBS, voxel, point-cloud, and lattice representations | `fs_rep_nurbs` and `fs_rep_voxel` |
| Assemble exterior-calculus operators and cohomology probes | `fs_feec` cochains, incidence, Hodge stars, Betti checks, and Hodge decomposition |
| Run matrix-free/resumable linear solves | `fs_solver` CG, MINRES, GMRES, transposed solves, and p-multigrid support |
| Build CutFEM and elasticity fixtures | `fs_cutfem`, `fs_solid`, `fs_material`, and `fs_scenario` |
| Solve steady conduction and derive evidence-bearing airflow/Robin inputs | `fs_conduction`, the validity-gated `fs_convection` catalog, and `fs_airflow` fan/network operating points; only the nominal airflow-model root is interval-certified, while physical tolerance propagation and correlation output remain estimates without a registered maturity level |
| Verify gradients and build adjoint pipelines | `fs_ad`, `fs_adjoint`, and the gradient verification gate |
| Track spectral health signals | `fs_spectral` sheaf-Laplacian gap monitoring and low-confidence propagation |
| Harvest cyclic symmetry in solves | `fs_symmetry` cyclic residuals, DFT block-diagonalized circulant solves, and perturbation bounds |
| Run gradient-based, derivative-free, or density-based optimizers | `fs_ascent`, `fs_dfo`, `fs_constraint`, `fs_topopt`, and `fs_opt` |
| Keep objective uncertainty honest | `fs_robust` CVaR, weakest-input colors, robust optima, and colored fragility curves |
| Apply design parameterizations and detect foldover | `fs_xform` FFD, RBF, velocity band, density, and composition types |
| Encode image artifacts and apply deterministic film/denoising transforms | `fs_img` PNG/OpenEXR subset plumbing, film transforms, and bias-labeled denoising |
| Record artifacts, operations, metrics, events, and tune rows | `fs_ledger` on FrankenSQLite, registered as `ledger.design-ledger` |
| Package solver evidence for independent review | `fs_package`, `fs_checker`, and `fs_crosswalk` |
| Check plugin conformance and restriction-map behavior | `fs_conform` restriction-map compatibility checks and diagnostics |
| Keep the go-to-market wedge explicit | `fs_wedge` vertical ranking, proposal mapping, and cycle-time kill-criterion data |
| Probe machine axes and record roofline measurements | `fs_roofline` plus `fs_substrate` |

### Choosing a browser model

For a file-driven experiment, use [Observatory](apps/observatory/README.md)
to replay the Otis catch with its leaf spring or pawl removed. The
[pocket watch](apps/pocket-watch/README.md) uses the assembly runtime at
`?engine=assembly`. Its balance angle and speed come from the solver. The
display projects the gear and hand positions from measured beats.

The standalone bindings expose several kinds of model. A function named
`step` can return a single prescribed pose. Use the following labels when
presenting these results in a browser.

| Entry point | Model | What the result describes |
|---|---|---|
| [OttoDynamicEngine](crates/fs-wasm/src/mechanism_systems/four_stroke.rs) | Coupled dynamics | Cylinder pressure and shaft motion under load. `otto_topology_step` is a kinematic illustration. |
| [HoweDynamicMachine](crates/fs-wasm/src/mechanism_systems/cam_shuttle.rs) | Coupled dynamics | Needle and shuttle timing under drive. `howe_topology_step` is a kinematic illustration. |
| [RoombaDynamicCleaner](crates/fs-wasm/src/mechanism_systems/planar_rover.rs) | Coupled dynamics | Traction, coasting and bumper impacts. `roomba_step` evaluates a sensor packet. |
| [GoddardDynamicRocket](crates/fs-wasm/src/mechanism_systems/nozzle_rocket.rs) | Coupled dynamics | Variable-mass flight. The apparatus and single-point nozzle calls alone do not predict a trajectory. |
| `daimler_marine_step` | Kinematic illustration | Shaft selection and pump configuration |
| `davinci_topology_step` | Kinematic illustration | Prescribed coordinates and interface checks |
| `versatran_topology_step` | Kinematic illustration | Prescribed joint coordinates |
| `kamen_cluster_step` | Kinematic illustration | Six static poses |
| `tesla_transformer_step` | Closed-form illustration | Steady quarter-wave relation |
| `edison_radiative_step` | Closed-form illustration | Radiative equilibrium |
| `crump_fdm_step` | Closed-form illustration | Capillary flow and first-mode slab cooling |
| `salisbury_hand_step` | Closed-form illustration | Static tendon torque |
| `wing_eval`, `bridge_eval` | Closed-form illustration | Standalone estimates with [model floors](crates/fs-wasm/CONTRACT.md) |
| `topopt_frames`, `wave2d_frames`, `gray_scott_frames`, `fluid_frames` | Teaching toys | Illustrative fields outside the simulation claim. [Per-model limits](crates/fs-wasm/src/pde.rs) are available through `pde_teaching_toy_manifest_json()`. |

## Quick Start

FrankenSim currently builds from source. The workspace expects exact pinned
sibling Franken projects for path dependencies, especially
`~/projects/asupersync` and `~/projects/frankensqlite`. On a fresh checkout,
materialize those siblings first with the standalone, zero-dependency bootstrap
at `tools/bootstrap`; it is deliberately outside the root workspace so Cargo
does not have to resolve the missing path dependencies before building it. The
current FrankenNumpy pin is case-collision-safe on default macOS filesystems.
See [`docs/BOOTSTRAP.md`](docs/BOOTSTRAP.md) for offline and mirror modes, the
fail-closed verification contract, and the remaining blank-machine evidence
boundary.

```bash
git clone https://github.com/Dicklesworthstone/frankensim.git
cd frankensim

# Use the pinned nightly toolchain from rust-toolchain.toml.
rustup toolchain install nightly
rustup component add rustfmt clippy --toolchain nightly

# Materialize every sibling at the exact constellation.lock pin.
cargo run --manifest-path tools/bootstrap/Cargo.toml
```

### Get an answer

```bash
# One program. The first build takes a while: it compiles every solver the program can call.
cargo build --locked --release -p fs-cli --bin frankensim
export PATH="$PWD/target/release:$PATH"

frankensim new heatsink my-heatsink.txt   # writes a commented example of a dozen lines
frankensim run my-heatsink.txt            # solves it, which can take minutes
```

The run ends with the answer in words:

```text
answer
  the hottest point is 32.7 C, and it has to stay below 75.0 C: yes, 42.3 C are left and the known errors add up to 3.0 C
```

Above it stands everything that the file did not say: the value the program
assumed, where it comes from and what it is worth. Change a line and run the
file again. `frankensim new slab`, `new bracket` and `new kitchen` write other
examples. `frankensim run <file>` also opens the files in
[`examples/`](examples) and finds the material cards beside them.
[`docs/START_HERE.md`](docs/START_HERE.md) goes through all of it step by step,
and `frankensim help` lists the commands.

### Build and test everything

```bash
cargo test --workspace
cargo run -p xtask -- check-all   # the repository's policy checks
```

### Native Apple app

The `ios/` product is a real SwiftUI studio for iPhone, iPad, and resizable
Mac Catalyst windows. Its 44-entry catalog calls the same bounded Rust kernels
used by the browser laboratory; it does not replay bundled videos or random
decorative data. Each result is drawn as what it is: a curve with named axes and
units, a field with its colour scale, a plan or a surface, with every number
listed under its name. Completed non-streaming runs can be shared as full JSON
snapshots containing the native payload with the name and unit of each number,
dimensions, seed, budget, timing, evidence label, and no-claim boundary; those
snapshots explicitly are not Design Ledger certificates. Build the Apple-only static slices on a Darwin host
with Xcode, then generate the project:

```bash
./ios/build-rust.sh
(cd ios && xcodegen generate)
open ios/FrankenSim.xcodeproj
```

The product architecture, evidence-language boundary, adaptive layouts, and
acceptance gates are documented in [`docs/APPLE_APP_PLAN.md`](docs/APPLE_APP_PLAN.md).

The tracked [structural source manifest](frankensim-source-manifest.json)
enumerates exact Git-index non-tracker source bytes, all seven sibling pins and
measured usage boundaries, the crate/layer inventory, pinned toolchain
configuration, unsafe capsules, and isolated external-tool surfaces. Its
[SPDX 2.3 JSON projection](frankensim-source-manifest.spdx.json) carries the
same exact file set as BLAKE3-checksummed SPDX files, plus component packages
for every `fs-*` crate, sibling pin, and external tool boundary. Regenerate and
check both artifacts with:

```bash
cargo run -p xtask -- generate-source-manifest
cargo run -p xtask -- check-source-manifest
```

Extracted source snapshots without `.git` use the retained manifest as a
bounded path/mode inventory and still re-read and re-hash every listed file.
Extra-file completeness remains a Git-index property. In a live checkout,
index-blob capture describes the exact commit candidate without absorbing
unrelated unstaged shared-tree edits.

`fs-package` format 9 can carry the canonical manifest identity through
`Provenance::with_source_manifest_identity`. Citation absence is explicit;
when present, the exact 32-byte identity is bound into the package root and
authorization context and survives the strict JSON round trip. That is
tamper-evident provenance, not proof that the manifest is authentic, complete,
release-attached, or actually produced the package.

The SPDX package verification code uses the SPDX-mandated SHA-1 construction
only as a format-compatibility field; BLAKE3 remains the content digest in the
canonical manifest and on every SPDX file row. Neither artifact is yet a
release SBOM or self-contained distribution. The final Git commit, complete
tree snapshot, build host, and retained bootstrap-provenance receipt must be
attached by the still-open E13.3 release-bundle work.

Run the project validation lane through DSR, which is the preferred verification path for this repo:

```bash
DSR_BIN="$(command -v dsr || printf '%s' /Users/jemanuel/projects/doodlestein_self_releaser/dsr)"
"$DSR_BIN" repos info frankensim
"$DSR_BIN" quality --tool frankensim
```

GitHub Actions is not the source of truth for this project. Use DSR for automation and verification.

## Command Reference

FrankenSim ships a strict validation CLI whose solve verb runs seven durable
stages: import-verify, assign, material-resolve, an interval-certified
flow-network operating point, a heterogeneous steady conduction stage (exact
matching-P1 finite contact; convection either declared or derived from the
fan network through an `fs-convection` card with domain gating), a
requirement-checked QoI with an explicit eight-term uncertainty budget, and a
report stage that seals an HTML report, its JSON twin and a format-9 evidence
package in the ledger. `report`, `package` and `run` are projections of those
retained receipts. `run` also executes FrankenScript programs (`*.fs`,
`*.fs.json`): `frankensim --json run examples/heatsink-fan/heatsink-fan.fs
L.db` admits the study through fs-ir, binds its `cooling.import` /
`cooling.solve` / `cooling.run` verbs to these same stage drivers, and
reproduces the `.fsim` command sequence's run id, physical results and package
root exactly. Reports preserve the actual ledger-local import operation, so
their hashes can differ when program stage claims change operation numbering.
`examples/marquee/bracket-2d.fs` drives the 2-D marquee through
`study.run`. `ascent.optimize "study.fsim" [:hash "..."] [:budget N]` also
executes the existing thermal, elasticity, and assembly design producers from
retained inputs. Assembly uncertainty remains a `study.run` operation. General
objective/lever forms and `flux.free-surface-lbm` refuse before any stage opens
a ledger. `plan <program.fs>` uses the same complete binding checks as `run`
and reports the ordered stages and remaining catalog-only physics operators.

Programs capture their projects, geometry, card packs, and study models during
binding. `run <program.fs> <ledger.db> --steps N` pauses after N newly committed
stages; add `--resume program-<hash>` using the returned `run_id` to continue
under the same program, input, and executable identities. Completed outputs
are reused with their original cumulative wall charge. An unfinished claim
refuses automatic replay because its producer may already have published
effects. The program reserves retained-input bytes alongside the largest
stage's declared memory allowance and meters aggregate producer wall time at
stage boundaries; these are not an OS memory limit or mid-stage preemption.

A project that omits `cooling.conduction` refuses at
conduction by name (`cli-solve-conduction-undeclared`); one that omits a
`temperature-max` requirement refuses at `qoi`. Every QoI today is Estimated
except the `temperature-volume-mean-bound` report a project can request: a
Verified numerical interval for the temperature-max region's volume mean under
the nominal linear conduction PDE, never the maximum (`examples/verified-mean`).
A steady run whose heat enters through declared surfaces also gets a guaranteed
range for its hottest point from a mesh it solved ("Hottest point guaranteed
between ..."), which fills the discretization term without a finer mesh. It
covers parts of one material, also where its conductivity varies with
temperature, or of several with constant ones, under fixed films, or where one
surface gives off all the heat to one air path or to still air; heat made inside
the part, radiation and joints get a stated reason instead. An Estimated QoI's verdict stays indeterminate while any budget term is
NO-DATA. A project
that declares `(solver :fidelity "ladder")` gets a measured discretization
term from a three-rung uniform h-ladder (Richardson/GCI, or the Eça–Hoekstra
data-range fallback when no order is observable). `(solver :fidelity
"adaptive")` runs goal-oriented refinement (including the conjugate airflow
case) and, when it meets its tolerance, supplies the term as twice the larger
enrichment change (Richardson at an assumed order of at least one).
When the project declares an operating envelope and one temperature-maximum
requirement, the conduction stage also propagates the declared INTERVAL inputs
by re-solving at their vertices on the base mesh: inlet/reference temperature
across the envelope crossed with the fan-curve pressure tolerance (the
boundary-conditions term), the convection card's discrepancy allowance on the
derived coefficient (model form), and an outward enclosure of the published
coupled solid/air system (solver algebraic), which stays NO-DATA when no
verified solid inverse is available; measurement is negligible because no
observation data enter. The
published solve also bounds its maximum's roundoff: a componentwise
`γ_k (|b| + |A||T|)` row bound on the assembled solid operator, mapped through
the adjoint at the hottest region vertex. On the tracked finned heatsink this
measures all eight terms on the ladder variant: boundary conditions about
20.0 K, model form about 1.34 K, geometry about 0.018 K, discretization about
0.001 K with the ladder (about 0.0016 K adaptively), material parameters
about 0.0012 K, solver algebraic about 7e-4 K, and roundoff about 9e-6 K. The parameters term is a declared
+/-8% AA6061 conductivity tolerance, sourced from the gap between the fixture
card and the in-repo NIST 6061-T6 fit (fsim v6 `:conductivity-tolerance-rel`).
The geometry term is an illustrative +/-0.05 mm surface offset (fsim v7
`:surface-offset-m`), re-solved on the same topology with watts conserved.
The conservative total is about 21.4 K against a 51.2 K nominal margin and a
5 K required margin, so the requirement reads `satisfied`. That is an Estimated
decision from declared engineering intervals and an h-ladder half-width, not
a certificate or validation. The solver term is a verified coupled
enclosure, not a tolerance comparison (a frozen-reference comparison missed a
30 K coupled error). On the 43,840-tet finest rung, bounded interval LDL
elimination proves the solid inverse (9,295 rows, about 1.2M peak entries,
inside the ladder project's declared 256 MiB and its stability-work budget).
The base-mesh `heatsink-fan.fsim` encloses its solver term (about 1e-7 K) but
has no discretization estimate, so it stays indeterminate.

| Command | Purpose |
|---------|---------|
| `frankensim new heatsink\|slab\|bracket\|kitchen <file>` | Write a commented example of a dozen lines, to change and run |
| `frankensim run <file> [<ledger.db>]` | Read what a file is and solve it with the command that owns it: a short file from `new`, a cooling project, an assembly, a study, a scene, a kitchen or a program. Cards and geometry beside the file are found, the ledger defaults to `frankensim.db`, and the answer comes last, in words |
| `frankensim heat-deck examples/heat-deck/fin.inp` | Find the steady temperatures of an Abaqus or CalculiX heat-transfer deck of tetrahedra with 4 or 10 nodes or hexahedra with 8 or 20, such as this [pin fin](examples/heat-deck/README.md), and the heat through each held set, film and flux; `--vtu=<file>` also writes the mesh and its temperatures for a viewer such as ParaView |
| `frankensim static-deck examples/static-deck/cantilever.inp` | Find the displacements, element stresses and support forces of an Abaqus or CalculiX linear static deck, with temperatures it names or finds first in a steady coupled temperature-displacement step, of C3D4 or C3D10 tetrahedra or C3D8, C3D20 or C3D20R hexahedra, or a Nastran SOL 101 deck of CTETRA or CHEXA, such as this [steel cantilever](examples/static-deck/README.md) in either form, with the balance of loads and supports; a deck may be split across files by `*INCLUDE, INPUT=` or Nastran's `INCLUDE`, and `--vtu=<file>` also writes the displacements and stresses for a viewer such as ParaView |
| `frankensim frequency-deck examples/frequency-deck/cantilever.inp` | Find the natural frequencies and mode shapes of an Abaqus or CalculiX frequency deck of C3D4 or C3D10 tetrahedra or C3D8, C3D20 or C3D20R hexahedra, or a Nastran SOL 103 deck of CTETRA or CHEXA, such as this [cantilever](examples/frequency-deck/README.md) in either form, numbered from the part's lowest by an exact count, with each mode's effective mass; `--vtu=<file>` also writes the mode shapes for a viewer such as ParaView |
| `frankensim sound data/listening/reed-sustained.wav --level 70` | Measure the loudness, sharpness, roughness and tonality of a recording by ISO 532-1, DIN 45692 and ECMA-74, at the level or full-scale pressure you state, since a WAVE file holds none |
| `frankensim bore data/instruments/geometry/trumpet-bach-strad37-authored-v1/bore-open.tsv` | List the resonances of a tube from its bore file, with their Q and the notes they fall on, from its input impedance with wall losses and the radiation of its open end |
| `frankensim help [all]` | The commands to start with, or every command with one example |
| `cargo run -p fs-cli --bin frankensim -- validate <project.fsim>` | Parse a canonical `fs-project` file, report all structural findings, and emit its canonical hash |
| `frankensim [--json] moist-air [mix] …` | Compute a moist-air state or [mix two streams](docs/QUICKSTART.md#air-and-equipment-queries) and report liquid and ice flow |
| `frankensim [--json] fan-map <RS0003.json> …` | Look up standard flow, impeller speed and shaft power at a specified static pressure |
| `frankensim [--json] chiller-map <RS0001.json> …` | Query the unscaled cooling table at specified flows, temperatures and compressor sequence |
| `frankensim [--json] extremum <request.json>` | Search a declared domain of an `acnet` network for the least favourable value of a voltage, current or power, and reduce it to a small case that `acnet` replays |
| `frankensim [--json] pv-array <request.json>` | Fit a photovoltaic module to its datasheet and report the voltage and current of each string and parallel group over cell temperature and irradiance |
| `frankensim [--json] machine-bearing <bearing.json> --radial-n N --axial-n N --speed-rpm R --temp-k K` | Solve one rolling-element bearing's Hertz load distribution and stiffness (fs-machine), and report its defect frequencies and its ISO 281 L10 rating, which is empirical |
| `frankensim [--json] import <project> <source>... <ledger.db> --unit <unit> (--max-hole-edges N \| --step-root ID --target-h H)` | Admit STL/OBJ/PLY (one source per geometry row, in declaration order) or a strict faceted STEP subset (one source) through the quarantine path into the ledger |
| `frankensim [--json] solve <project> <ledger.db> [--materials <pack>]... [--interfaces <pack>]...` | Run the seven durable stages (import-verify, assign, material-resolve, flow-network, conduction, qoi, report); `solve --resume <run-id>` continues a retained run |
| `frankensim [--json] run <project> <ledger.db> [--materials <pack>]...` | `solve` followed by report and package export |
| `frankensim [--json] run <file> [<ledger.db>]` | Open an input file by what it holds: its first clause or its `schema` picks the command that owns it, cards and geometry it names are looked for beside it, and results go to `frankensim.db` when no ledger is named |
| `frankensim new heatsink <file>`, then `frankensim run <file>` | A heatsink in a dozen lines: metal, sizes or an STL file, watts, fan and limit. The answer comes in degrees with a yes or no, a picture of the heated and cooled faces, and a list of everything the file left open with what each assumption is worth; `--show-full` prints the complete project. `frankensim new slab <file>` does the same for the heat through a board between two temperatures, and `frankensim new bracket <file>` for a loaded square plate: where its material belongs, how many millimetres the load moves it, and what no other shape of that much material can beat. `frankensim new kitchen <file>` takes appliances by name, opening hours and prices, and gives a plan, the breaker and gas each appliance needs and the month's energy bill |
| `frankensim kitchen-spatial run <kitchen.json> <folder>` | Your crew at work in your kitchen, from the same file as `kitchen-run`: who waits where, a map of the places where people get in each other's way, and what one person more changes. Nobody has compared the waits with a timed kitchen |
| `frankensim [--json] run <project> <ledger.db> --what-would-change [--free <input>[=<low>..<high>]]...` | Cooling projects: after the run, solve again with one input moved at a time and report how far each can go before the answer changes |
| `frankensim [--json] compare <left-run> <right-run> [<ledger.db>]` | Diff two retained runs' receipts without re-running physics |
| `frankensim [--json] discover <request.json> <pack>...` | Report data and model coverage for a law-discovery request; the CLI registers the five native version-1 hyperelastic laws, and a model of any other law stays a gap |
| `frankensim cooling-network <request.json>` (+ `cooling-network resistance-design`, `cooling-network-uq`, `cooling-component-design`) | Experimental JSON workflows: 1-D air network coupled to a hand-authored P1 tet solid with contact, radiation, transients, adjoints, sizing, QMC propagation and power allocation. `resistance-design` sizes branch resistances against a temperature limit and reports a `nominal-estimate`; a `feasible-incumbent` status (both tracked examples) is an independently replayed nominally feasible design, and "feasible-incumbent is not optimizer convergence". Not a `.fsim` project, not ledger-backed; see `examples/cooling-network/` |
| `frankensim [--json] system <scene.json>` | Experimental: run a device described as data (a `frankensim.system.v0` scene) on the fs-system composition kernel. Elements include masses, springs and dampers, shafts, series current loops, node capacitors, resistor branches, current sources, and, through fs-system's port-Hamiltonian components, an equivalent-circuit `battery`, a `kirchhoff_circuit` and a battery-fed `motor_drive`, an `engine_cylinder` of a four-stroke engine whose burn curve the scene supplies, a battery-fed `synchronous_drive` under its own speed control or on a torque command, a `wound_field_machine` (a wound-field synchronous machine on its supply), a `predictive_controller` (a receding-horizon planner with limits, on a linear model the scene gives), a `robust_controller` (an H-infinity design for a linear plant the scene gives, with its bound and margins), and a `gear_pair` whose stiffness can come from a card. Reports final states, optional samples and the per-element energy ledger with its first-law identity. Not a `.fsim` project, not ledger-backed; exit 3 for an unreadable scene, 4 for one the kernel refuses |
| `frankensim [--json] study <study.fsim\|study.json> <ledger.db> [--budget N]` | Run a declared study: the normalized scalar thermal radius study, the 2-D free-boundary elasticity study (`bracket*-2d.fsim`), or the 3-D adaptive elasticity study (`bracket-3d-*.fsim`, authority `Estimated`), which needs a binary built with `--features sdf3-study` (a default binary refuses it with `cli-study-sdf3-feature`, while `report` and `package` of a retained 3-D run work in the default binary); retain accepted iterates, final geometry, SVG report and Estimated package. Unsupported physics, wrong units, invalid geometry and missing budgets refuse before creating a ledger |
| `frankensim [--json] study --resume <study-run-id> <ledger.db> [--budget N]` | Replay the retained prefix using the returned `run_id` (`study-<receipt-hash>`) and continue with its original wall/iteration budget; budget exhaustion and cancellation remain explicit partial outcomes |
| `frankensim [--json] report <study-run-id> <ledger.db>` | Export the retained HTML/SVG and JSON study report, preserving conflicting destination files |
| `frankensim [--json] package <study-run-id> <ledger.db>` | Re-check and export the retained package; structural verification does not upgrade its Estimated numerical claims |
| `frankensim [--json] package <run-id> <ledger.db> --coverage asme-vv-10\|asme-vv-20\|asme-vv-40\|faa-easa-cba` | Report per-concept standards coverage (covered, mapped-but-absent, no-claim) from the verified package; coverage is never minted from static crosswalk tables, and study runs refuse |
| `frankensim [--json] run <assembly.fsim\|assembly.json> <ledger.db> [--materials <pack>]... [--interfaces <pack>]... [--analysis transient\|stationary\|modal\|harmonic]` | Run an `(assembly …)` file through six durable stages (admit, lower, plan, run, probe, report); probe results are Estimated. A `(requirement …)` on a probe gets a pass, fail or indeterminate verdict from an eight-term QoI budget on any analysis mode (`:analysis` scopes it to one; a requirement on a probe with no declared unit is refused); `(envelope …)` clauses declare the geometry and boundary-condition half-widths it sweeps and the measurement and model-form bounds it adds, and a term with nothing declared is NO-DATA, which keeps the verdict indeterminate. `srm1453_slab.fsim` passes: its two faces may each vary, which takes the temperature difference off the 20 K that its source measured, and the model-form term bounds that (0.0018 W) from the card's own values, assuming the board never conducts less as it gets warmer. With the faces fixed and only the ambient varied, declared limits of 3.35, 2.95 and 3.20 W give pass, fail and indeterminate. Parts joined by shear films, viscous or relaxation bushings, heat routes and thermal contacts lower to one rigid-body network and one thermal timeline. A thermal contact between two thermal-owner cells is its card's resistance in series with each cell's bulk conduction (`two_body_conduction.fsim`'s lumped contact is the card's alone, bead `frankensim-qycuq`); `(time-plan … :scheme backward-euler\|sdirk2)` steps the timeline implicitly, retaining each thermal boundary's ambient exchange, reservoir coverage and authored total reservoir conductance; a solid box at `:fidelity (one-d-field 1)` lowers to one 1-D conductance for a stationary run. Probes read bodies and cells (`velocity-x\|y\|z`, `angular-velocity-x\|y\|z`, `temperature`, `heat_rate`), and stationary, modal and harmonic runs also report `stationary.state.*`, `modal.*` and `harmonic.transfer_magnitude`, whose state and transfer units come from the components' declared dimensions. `run --resume <run-id> <ledger.db>` resumes from the last sealed stage checkpoint. Tracked assemblies with measured cards are in [`examples/assemblies/`](examples/assemblies/README.md); `scripts/e2e/assemblies.sh` runs them and checks each against a closed-form oracle |
| `frankensim [--json] explain <run-id> <ledger.db>` | Show an assembly run's retained lowering, execution-plan, causalization and window receipts without re-running physics |
| `frankensim [--json] lineage <artifact-hash> <ledger.db> [--depth N]` | Walk a retained artifact's causal history backward (depth 64 by default, at most 512); read-only, never creates a ledger file |
| `frankensim [--json] replay-audit <a.db> <b.db> [--branch-a B] [--branch-b B]` | Compare two ledgers operation by operation (exec mode, inputs, outputs); exit 0 when the replay is clean, 4 with the structured verdict on a mismatch, 3 when a ledger is missing. Two identical `solve` or assembly `run` ledgers compare clean, because wall and core time live in ledger metrics, outside the content-addressed checkpoints and receipts. Two identical `study` ledgers do not yet (bead frankensim-4fs7g) |
| `frankensim [--json] mesh export <promoted-mesh-hash> <ledger.db> --format glb\|3mf\|vtk --out <path>` | Export a retained promoted mesh; GLB is an f32 preview (the lossless f64 PLY stays in the ledger), 3MF and VTK carry f64; a different existing file at `<path>` is never overwritten |
| `frankensim [--json] table export <solution-hash> <ledger.db> --format csv\|arrow --out <path>` | Export a retained conduction solution (node index, temperature in K); CSV prints `{:.10e}` (about 1e-10 relative), Arrow IPC keeps the f64 bits exactly |
| `cargo run --manifest-path tools/bootstrap/Cargo.toml` | From a fresh checkout, materialize and verify the pinned sibling constellation before the root workspace resolves |
| `cargo test --workspace` | Build the workspace and run crate-level unit, integration, and conformance tests |
| `cargo fmt --check` | Check formatting under the pinned nightly toolchain |
| `cargo clippy --workspace --all-targets -- -D warnings` | Run the strict local lint lane |
| `cargo run -p xtask -- check-layers` | Enforce the layer dependency direction |
| `cargo run -p xtask -- check-deps` | Enforce the Franken-only runtime dependency policy |
| `cargo run -p xtask -- check-contracts` | Verify `fs-*` crate contracts and required sections |
| `cargo run -p xtask -- check-unsafe` | Check unsafe code against registered capsules |
| `cargo run -p xtask -- check-constellation` | Verify sibling Franken repository pins |
| `cargo run -p xtask -- check-source-manifest` | Verify the canonical structural source/SBOM inventory and its SPDX 2.3 JSON projection |
| `cargo run -p xtask -- check-schemas` | Verify the frozen public schema set, its migration obligations, and accretion control |
| `cargo run -p xtask -- check-all` | Run the implemented `xtask` policy checks together |
| `cargo run -p xtask -- check-all --only <checks>` | Restrict the verdict and exit code to the named checks ("is my lane clean?") |
| `dsr quality --tool frankensim` | Run the configured repo-level DSR quality gate when DSR is available |
| `dsr build frankensim --target darwin/arm64` | Run the configured native DSR build lane |

**What stops where.** On `examples/heatsink-fan/heatsink-fan.fsim`, `solve` and
`run` complete all seven stages. A project that leaves out what a stage needs
stops at that stage by name, with exit 4. `validate` refuses a project with no
`requirements` (`project-requirements-missing`). `solve` stops at
material-resolve without the `--materials` pack that holds the declared card
(`project-material-card-unknown`); at conduction when the project declares no
`cooling.conduction` (`cli-solve-conduction-undeclared`) or a channel's
Reynolds number leaves its convection card's validity domain
(`cli-solve-conduction-airflow-card-domain`); and at qoi without a
`temperature-max` output and requirement on a conduction region
(`cli-solve-qoi-undeclared`). `run` stops with its solve and writes no report
or package. `solve --resume` of a completed run refuses with
`cli-solve-resume-complete`, `report` of a run the ledger does not hold with
`cli-solve-unknown-run`, and a default build's `study` of a 3-D study with
`cli-study-sdf3-feature`, before it creates a ledger.

The executable study fixture is
[`examples/marquee/thermal-2d.fsim`](examples/marquee/thermal-2d.fsim).
It minimizes `J = integral(f*u)` for scalar Poisson on the normalized unit plate
with circular cooling holes, a unit source and zero temperature on all boundaries.
Only the hole radii move, at fixed centers and material area. The CLI admits at
most 256 iterations, 32 holes and mesh level 5, with explicit wall time and at
least 128 MiB declared memory. Memory is an admission estimate; cancellation is
checked between bounded iterations.

[`examples/marquee/bracket-2d.fsim`](examples/marquee/bracket-2d.fsim) runs a
free-boundary 2-D plane-strain elasticity study through the same verb: a
bilinear level set on a uniform grid, CutFEM on the evolving level set,
topological-derivative hole nucleation, and a scheduled area projection that
reaches the target by about step 12 and holds it. The boundary moves outward
where it carries more strain energy than the typical boundary and inward where
it carries less, and holes nucleate where the topological derivative beats the
interface exchange rate. A study may declare up to 256 steps and mesh level 6.

A finished single-load study says how good its design is. A
displacement field proves a lower limit on the compliance of every layout of the
same area; it travels in the evidence package, where `fs-checker` recomputes the
limit with outward rounding and refuses a changed one. A coarse grid makes thin
members look too stiff, so the finished shape is solved on two finer grids as
well, and the trend gives its compliance with a margin. The 32-step bracket has
12.10, 12.41 and 12.59 J at 32, 64 and 128 cells per side: about 12.8 J, give or
take 0.23 J. That is 20 to 25 % above 10.48 J, which no layout of that area can
beat. The report says what the margin leaves out: rounding, the material data,
the load and the two-dimensional model.

The report also measures the narrowest member. The bracket above has one of
0.0125 m, less than half a cell, so its grid cannot tell how that member carries
load. `(constraints :volume-fraction 0.45 :min-member-width-m 0.125)` keeps every
member at least 0.125 m wide. The layout is found as before; in the last quarter
of the steps each narrower member is widened or removed, whichever leaves the
stiffer plate. That bracket has 12.26, 12.43 and 12.60 J on the same three grids.
Its steps do not shrink, so the report gives no estimate: members four cells wide
are still too coarse for one. With 64 steps on a grid twice as fine, members of at
least 0.09375 m, six cells, give 12.29, 12.39 and 12.42 J at 64, 128 and 256 cells:
about 12.45 J, give or take 0.03 J, or 18.5 to 19.1 % above the limit. That study is
[bracket-2d-member-width.fsim](examples/marquee/bracket-2d-member-width.fsim); it takes a minute or
a few. A width below two cells is refused, with the mesh level that would resolve it.

The `bracket-*` variants add a projected hard-area mode, sampled
von Mises limits, protected regions and independent load families. Each run
retains iterates, the final level set, an HTML/JSON report and an evidence
package, and resumes from accepted state. The report states whether the area
target was met at termination; "completed" only means every requested update
ran. The compliance estimate carries no guaranteed error bound or claim of
optimality. The [elasticity tests](crates/fs-topols/tests/body_fitted_oracle.rs)
compare CutFEM with an independent body-fitted solve on an optimized fixture
and with recorded CalculiX values for the bracket's starting plate. These
checks run in the test suite, separately from a user's study.

For a planar truss, run
`frankensim study examples/marquee/truss-cantilever-2d.fsim truss.db`.
The report gives the ideal plastic weight, a verified lower bound for the
declared grid and the weight of the sized tubes. The study also produces a
cut list and a frame assembly for checking member stresses with `frankensim run`.

## Schema Promises

FrankenSim promises a **small** set of serialized schemas. Everything else is
internal and breakable. The list is the promise: there is no implicit public
schema, no matter how stable a format looks or how many readers it has
acquired. The authoritative registry is
[`schema-policy.json`](schema-policy.json); the doctrine, including the
per-schema compatibility and deprecation rules, is
[`docs/SCHEMA_POLICY.md`](docs/SCHEMA_POLICY.md).

| Frozen schema | Owner | Version | If an older document appears |
|---------------|-------|---------|------------------------------|
| `.fsim` project schema | `fs-project` | 18 | migrates, with a receipt |
| `.fsim` study schema | `fs-project` | 1 | no predecessor yet |
| Evidence-package format | `fs-package` | 9 | refused by name |
| Checker protocol | `fs-checker` | 7 | refused by name |
| Euler scientific Context and composite contract | `fs-euler-disc-e2e` | 1 | no predecessor yet; every other version refuses |
| Euler artifact owner and schema-routing matrix | `fs-euler-disc-e2e` | 1 | no predecessor yet; every other version refuses |
| Euler claim and minimum-evidence policy | `fs-euler-disc-e2e` | 1 | no predecessor yet; unknown versions refuse |
| Euler structural checker and local evidence-reference assessment protocol | `fs-euler-disc-e2e` | 1 | no predecessor; the receipt decoder and complete canonical assessment-log reader refuse mismatches, while other bytes are identity preimages |
| Scenario IR | `fs-scenario` | 2 | migrates, with a receipt |
| Assembly Description sidecar | `fs-scenario` | 2 | explicit v1 migration with a receipt |
| Typed-path gesture schedules with frozen v1 aliases | `fs-scenario` | 2 | v1 artifacts decode with their original hashes |
| Assembly-bound Performance sidecar | `fs-scenario` | 1 | no predecessor yet |
| Kitchen assembly | `fs-scenario` | 1 | no predecessor yet |
| FSMATPK material pack family | `fs-matdb` | 8 | prior versions decode byte-identically |
| Design-ledger schema | `fs-ledger` | 21 | migrates in place, history intact |
| Source manifest + SPDX projection | `xtask` | `frankensim-source-manifest-v1` | no predecessor yet |
| Capability-maturity registry | `xtask` | `frankensim-capability-maturity-v1` | no predecessor yet |

Five frozen schemas carry explicit lockstep obligations:

| Frozen schema | Lockstep constants and recorded values |
|---------------|----------------------------------------|
| Evidence-package format | `CHECKER_SUPPORTED_PACKAGE_FORMAT=9`, `CHECKER_DECISION_IDENTITY_VERSION=9`, `SUPPORTED_PACKAGE_FORMAT=9` |
| Euler scientific Context and composite contract | `VV_SCHEMA_VERSION=3`, `VV_ARTIFACT_FAMILY="org.frankensim.fs-evidence.vv-artifact.v3"`, `AUTHORITY_ALGEBRA_VERSION=2`, `EXPERIMENT_CAMPAIGN_SCHEMA_VERSION_V1=1` |
| Scenario IR | `LEGACY_SCENARIO_IR_VERSION=1` |
| FSMATPK material pack family | `SPECIES_PACK_SCHEMA_VERSION=1`, `INTERFACE_PACK_SCHEMA_VERSION=1`, `MODEL_PACK_SCHEMA_VERSION=1`, `MATERIAL_CARD_PACK_SCHEMA_VERSION=1` |
| Source manifest + SPDX projection | `SPDX_VERSION="SPDX-2.3"` |

The four Euler schema entries freeze structural compatibility boundaries. The
separate bounded campaign runner supplies deterministic numerical/software
rungs only; neither surface validates Euler-disc physics, experiments, or the
effects reported in the motivating video.

`cargo run -p xtask -- check-schemas` reads each version constant out of its
declared source file, so a promise cannot describe a format that no longer
exists. It also enforces the migration obligation each record declares, and
scans the product-boundary crates for public version constants that are neither
promised nor explicitly disclaimed, so a new serialized format cannot drift into
accidental-public status.

Two boundaries are worth stating plainly. **Refusal is an obligation, not an
absence of one**: the evidence-package format and checker protocol deliberately
have no migration path, because silently reinterpreting a stale package is worse
than refusing it. And a `no-predecessor` schema is *not* a claim that migration
works — it records that the schema has never been bumped, and the gate refuses
the first bump until the record declares how the predecessor is handled. The seven
such promises are `euler.scientific-contract`, `euler.owner-matrix`,
`euler.claim-policy`, `euler.protocol`, `matdb.pack`, `sbom.source_manifest`, and
`maturity.registry`.

Because there is no crates.io release yet, these records currently bind the
tree and the `check-all` gate rather than a published artifact; they become the
compatibility promise of the first tagged release.

## Implemented Workspace

FrankenSim is organized as layered Rust crates. The names below are crates present under `crates/`.

### Units, Observability, and Evidence

| Crate | What is implemented |
|-------|---------------------|
| `fs-qty` | Compile-time dimensional quantities, runtime `QtyAny`, SI parsing, dynamic dimension checks, and serialization support |
| `fs-obs` | Structured event schema, event kinds, emitters, content hashing, and shared observability types for kernels and ledgers |
| `fs-evidence` | `Evidence<T>` and `Certified<T>` wrappers, numerical/statistical/model evidence, model cards, discrepancy records, bracketing, composition, and conservative assessment |

### Substrate and Execution

| Crate | What is implemented |
|-------|---------------------|
| `fs-substrate` | Machine capability probes, fingerprints, topology maps, dispatch tiers, bandwidth measurement, Morton/tile identifiers, tiled field helpers, and CCD topology primitives |
| `fs-simd` | Scalar baseline operations plus registered NEON/x86 unsafe capsules behind safe facades and alignment contracts |
| `fs-alloc` | 128-byte aligned allocation helpers, cache padding, scoped arenas, arena pools, site stats, hugepage policy/outcome types, and sharded pools |
| `fs-exec` | `Cx` execution context, stream keys, cancellation gates, tile kernels, tile pools, reductions, latency lane hooks, work distribution, race/tuner scaffolding, solver state, and kill registry |

### Numerical Kernels

| Crate | What is implemented |
|-------|---------------------|
| `fs-math` | Deterministic `exp`, `expm1`, `ln`, `sin`, `cos`, `tanh`, `sqrt`, complex numbers, error-free transforms, double-double helpers, and conformance boundaries |
| `fs-la` | Dense GEMM, batched small dense operations, factorizations, mixed-precision helpers, real and complex eigensolver scaffolding, randomized NLA range/trace estimators, and conformance tests |
| `fs-sparse` | COO, CSR, BSR, and SELL formats, deterministic assembly, transpose/symmetrize, SpMV/SpMM, Chebyshev, ILU0, PCG, and smoothed-aggregation AMG pieces |
| `fs-fft` | Complex FFT, real FFT, DCT-II/DCT-III, Stockham-style transform structure, and transform conformance tests |
| `fs-ivl` | Outward-rounded intervals, affine arithmetic, bounded fixed-order univariate Taylor models, Newton/Krawczyk root helpers, expansions, and exact predicates (`orient`, `incircle`, `insphere`) |
| `fs-cheb` | Adaptive 1D Chebyshev functions, Lobatto points, differentiation matrices, Dirichlet Laplacian eigen checks, and Orr-Sommerfeld growth-rate utilities |
| `fs-rand` | Philox counter-based streams keyed by logical identity, distributions, Sobol sequences, Owen/QMC-style components, and lattice helpers |
| `fs-ad` | `Real` trait, forward-mode dual numbers, gradient checks, implicit-function adjoint hooks, and checkpointed/full adjoint scaffolding |
| `fs-eproc` | Betting e-processes, pairwise races, Gaussian mixture confidence sequences, and e-Benjamini-Hochberg support |

### Geometry, Representations, and Meshing

| Crate | What is implemented |
|-------|---------------------|
| `fs-geom` | Points, vectors, AABBs, Betti-bound summaries, `Chart` and `Region` traits, conversion records, sampled SDF fixtures, and representation-router scaffolding |
| `fs-rep-sdf` | Dense tiled SDF grids, FrankenVDB-style sparse tree structure, adaptive octree SDF, narrow-band helpers, and SDF chart implementations |
| `fs-rep-mesh` | Half-edge surfaces, oriented tet complexes, soup repair, generalized winding-number support, point-triangle distance, mesh charts, shapes, dual contouring, mesh-to-SDF, and quality assessment |
| `fs-rep-frep` | CSG/F-rep builders, differentiable Boolean operations, chart implementation, finite-difference parameter derivatives, and interval/Lipschitz/gradient-style evaluation hooks |
| `fs-xform` | Free-form deformation lattices, RBF morphs, level-set velocity bands, SIMP-style density fields, composed parameterizations, Jacobian actions, and foldover detection |
| `fs-mesh` | Incremental Delaunay/tetrahedralization scaffolding, exact audits, quality refinement, ghost/refinement helpers, metric fields, remeshing, and execution-aware meshing hooks |

### Ledger, Planning, Roofline, and Vertical Skeleton

| Crate | What is implemented |
|-------|---------------------|
| `fs-ledger` | Versioned Design Ledger schema (currently v21) on FrankenSQLite, immutable persisted ledger identity, dual-index fail-closed discovery and durable session-mutation receipts, content-addressed artifacts, exact five-to-six quantity crosswalks, semantic state-checkpoint bindings, operations, event streams, lineage, metrics, tune cache, extension rows, integrity/lint checks, and time-travel queries |
| `fs-ir` | FrankenScript typed AST with spans, isomorphic s-expression and JSON syntaxes, shape comparison, study recognition, lowering, structured IR errors, durable Machine-IR entity/topology lineage, dependency-neutral machine-graph admission, separately identified behavior and assurance overlays, and cancellation-correct one-way admission of caller-materialized `fs-scenario` plus exact external-domain artifacts through a complete stable-ID crosswalk and replayable manifest |
| `fs-plan` | Cost model types, error and time ledgers, plan-cost oracle, and cost-model construction from tune records |
| `fs-roofline` | Machine-axis probing, protected historical baselines, kernel registry, measurement receipts, baseline-bound ledger recording, and staleness checks |
| `fs-img` | LUMEN image pipeline crate with deterministic PNG/OpenEXR subset plumbing, film/display transforms, bias-labeled denoising, and conformance tests |
| `fs-vskeleton` | Photovoltaic vertical skeleton tying SDF/PDE/objective/adjoint/optimization/ledger concepts into a narrow demonstrator path |
| `fs-opt` | ASCENT optimization problem IR crate with typed objective/constraint graphs, dimensional validation, differentiability-class routing, canonical serialization, manifold metadata, and a conformance contract |

The current positive `fs-geom` seam result can be emitted only by the immutable
chart-sampling builder and means agreement at its retained finite interface
samples. Caller-constructed raw complexes remain diagnostics and always yield
`Unknown`/`NoClaim`. Even builder admission does not independently prove an
arbitrary chart producer truthful. The result is not continuum coverage, manifoldness,
self-intersection freedom, or global watertightness. Likewise, the current
outside-to-outside ray routine is only a bounded input/sample validator: under
its own endpoint precondition its Boolean toggle count is necessarily even, so
it supplies no orientation, sign, topology, or independent falsification
authority. The continuum and oriented-intersection/winding successors remain
explicit planned work.

### Expanded Crate Map

The workspace has grown beyond the first substrate and geometry layer. These crates are also implemented today and fill in the physics, optimization, audit, and orchestration layers.

| Crate family | Implemented role |
|--------------|------------------|
| `fs-query`, `fs-topo`, `fs-geocon` | Geometry query and certificate layer: closest-point, raycast, offset, clearance, thickness, curvature, topology validity, and geometric constraints |
| `fs-rep-nurbs`, `fs-rep-voxel` | Additional MORPH representations: rational B-spline charts with exact rational refinement/elevation while every `i128` intermediate remains representable (the current exact backend fails loudly rather than wrapping on overflow), plus measured f64 closest-point brackets whose outward-rounded certification remains tracked; voxel, point-cloud, and lattice/strut representations |
| `fs-feec` | Exterior-calculus core: cochains, Whitney forms, exact incidence operators, Hodge stars, Betti checks, high-order tensor/simplex spaces, and cohomology/Hodge-decomposition utilities |
| `fs-opdsl`, `fs-tilelang`, `fs-tilelang-macros`, `fs-soa`, `fs-soa-derive` | Operator and layout tooling: DSL scaffolding for operators, deterministic tile-language lowering, and structured data layouts for stable kernel memory behavior |
| `fs-solver` | Resumable Krylov and multigrid stack: CG, MINRES, GMRES, matrix-free operators, transposed solves, mixed-precision refinement, and p-multigrid over the FEEC hierarchy |
| `fs-cutfem`, `fs-solid`, `fs-material`, `fs-scenario`, `fs-time`, `fs-conduction`, `fs-convection`, `fs-airflow` | FLUX physics layer: CutFEM on certified SDF cuts, elasticity/hyperelasticity, constitutive laws, typed boundary/load scenarios, time-support primitives, steady heat conduction with matching-P1 contact and surface-radiation couplings, validity-gated heat-transfer correlations, and fan/loss-network operating points that retain estimate authority through the convection handoff |
| `fs-iga`, `fs-vpm`, `fs-fmm`, `fs-lbm`, `fs-flux`, `fs-bem` | Physics scaffolds at their actual scope: `fs-iga` is a 1-D clamped B-spline Poisson fixture (Kirchhoff–Love shells retired from v1, deferred epic frankensim-rc-root-q61wp.40); `fs-vpm` is a 2-D direct O(N²) point-vortex core and `fs-fmm` a uniform-depth Laplace FMM (FMM-accelerated VPM retired from v1, epic .43); `fs-lbm` is BGK D2Q9/D3Q19 with a thermal port and no turbulence model (turbulence retired from v1, epic .41; the `fs-scenario` RANS rung is a 1-D channel fixture); `fs-flux` is 2-D H(div)-DG incompressible flow on triangle fixtures; compressible flow has no code (epic .42); `fs-bem` is a 2-D panel/wake method plus 3-D non-lifting FMM panels and Helmholtz radiation |
| `fs-adjoint` | Gradient truth layer: IFT adjoints, density/SIMP pullbacks, Sobolev smoothing, Hadamard shape gradients, revolve-style time adjoints, gradient verification, and feature-gated ledger transposition |
| `fs-spectral`, `fs-symmetry` | Spectral and symmetry health tools: sheaf-Laplacian gap tracking, hysteresis, confidence propagation, cyclic residuals, DFT block-diagonalized circulant solves, and perturbation bounds |
| `fs-constraint`, `fs-ascent`, `fs-dfo`, `fs-dimine`, `fs-regime`, `fs-topopt`, `fs-robust` | ASCENT layer: typed constraints with unsat cores and repairs, L-BFGS/TR-Newton/augmented-Lagrangian/Riemannian optimizers, derivative-free CMA-ES/BIPOP/Nelder-Mead, dimensional law mining, regime/validity-domain machinery, density-based topology optimization, and objective epistemics |
| `fs-contract`, `fs-verify`, `fs-bisect`, `fs-conform` | Verification layer: assume-guarantee component contracts, certified speculation verification, bisect-style proof/debug infrastructure, and restriction-map plugin conformance |
| `fs-package`, `fs-checker`, `fs-crosswalk` | Evidence distribution layer: content-addressed evidence packages, a solver-free standalone checker, and a standards-language crosswalk for ASME V&V and FAA/EASA certification-by-analysis concepts |
| `fs-project`, `fs-cli`, `fs-recompute`, `fs-session`, `fs-govern`, `fs-probe`, `fs-iface`, `fs-ladder`, `fs-spececo`, `fs-wedge`, `fs-io` | HELM and utility layer: a versioned project schema, strict validation CLI with fail-closed product-stage seams, incremental recomputation, sessions/resource governance, machine-readable proposal governance, probes, interfaces, degradation ladders, specialization ecology, wedge-selection data, and I/O boundaries |

## Examples

These are library-level examples. The CLI surface is described in the
Command Reference above: the seven-stage `solve`/`run` pipeline with retained
report and package exports, the `study` verb, and the experimental
`cooling-network*` JSON workflows.

### Deterministic Sparse Assembly

```rust
use fs_sparse::{Coo, Csr};

let mut coo = Coo::new(3, 3);
coo.push(0, 0, 2.0);
coo.push(0, 1, -1.0);
coo.push(1, 0, -1.0);
coo.push(1, 1, 2.0);
coo.push(1, 2, -1.0);
coo.push(2, 1, -1.0);
coo.push(2, 2, 2.0);

let csr: Csr = coo.assemble();
let mut y = vec![0.0; 3];
csr.spmv(&[1.0, 2.0, 3.0], &mut y);
assert_eq!(y, vec![0.0, 0.0, 4.0]);
```

### Chebyshev Collocation and Stability Probes

```rust
use fs_cheb::orr_sommerfeld::{critical_reynolds, max_growth};

let growth = max_growth(5772.0, 1.02, 48).expect("eigen solve");
let critical = critical_reynolds(1.02, 48, 4000.0, 8000.0).expect("bracketed solve");

assert!(growth.is_finite());
assert!(critical > 5000.0);
```

### Evidence-Carrying Values

```rust
use fs_evidence::{Evidence, ProvenanceHash};

let provenance = ProvenanceHash::of_bytes(b"example kernel output");
let value = Evidence::exact(42.0, provenance)
    .certified()
    .expect("the wrapper is structurally self-consistent");

assert_eq!(value.value, 42.0);
```

This demonstrates the wrapper mechanics only. Calling a literal `exact` and
checking its internal consistency does not prove that a scientific computation
was exact; that authority must enter through an admitted trusted kernel or an
independently checked proof receipt bound to the actual operation and inputs.

`ProvenanceHash` is currently a deterministic legacy FNV fingerprint. It is
useful for deterministic correlation and accidental-corruption detection, but it is not
collision-resistant, cryptographic, or an authenticity anchor. Authority must
come through an independent trust channel carrying either the expected exact
canonical bytes or an expected collision-resistant canonical digest of those
bytes; recomputing a digest from the received payload alone proves no origin or
scientific correctness. Signing or trusting the
same 64-bit FNV value does not repair its collision weakness; typed
cryptographic identity migration remains tracked work.

### Evidence Packages and Standalone Checking

```rust
use fs_checker::check_against_root;
use fs_package::{Claim, EvidencePackage, Provenance};

let claim = Claim::estimated(
    "lift-preview",
    "surrogate lift estimate before wind-tunnel admission",
    "pod-surrogate-v3",
    0.04,
);

let pkg = EvidencePackage::new(Provenance::new("commit-abc", "lock-def"))
    .with_claim(claim);

let computed_root = pkg.try_merkle_root().expect("bounded example package");
let report = check_against_root(&pkg, computed_root);

assert!(report.passed());
assert_eq!(report.merkle_root(), computed_root);
assert!(report.render_pie().contains("estimated"));
```

This deny-all example demonstrates package self-consistency for an honestly
Estimated claim. It deliberately omits the optional format-v9 source-manifest
citation and therefore claims no exact source closure. Producers with a
retained canonical manifest identity add it through
`Provenance::with_source_manifest_identity`; because the root above is still
computed from the package immediately before checking, this is not an
authenticity demonstration. Authoritative replay
must receive the expected collision-resistant root or signature from an
independent trust channel. Verified certificates, anchoring datasets, waivers,
signatures, and falsifier artifacts never authorize themselves: use the
corresponding typed verifier capabilities and retain the returned verification receipt.
The current Phase-0A scientific release API additionally requires a
purpose-bound approval signature over the exact checker protocol, expected
root, scientific policy fingerprints, waiver clock, and per-claim admission
context, at least one admitted scientific Verified or Validated claim, and an
authenticated, content-addressed declared falsifier artifact for every
certificate-class claim. It does not infer signer identity, role, or authorship
from detached signature bytes. This is exact package/artifact authentication,
not yet the complete Proposal-6 authority: Phase 0B adds risk-matched
threat-graph portfolios, nonzero coverage floors, optional-stopping and
multiplicity semantics, adjudicated outcomes, residual common-mode-risk
accounting, and transitive revocation.

### Repository Policy Checks

`xtask` is part of the workspace and emits JSON-lines verdicts so agents and DSR can parse results without scraping prose.

```bash
cargo run -p xtask -- check-layers
cargo run -p xtask -- check-deps
cargo run -p xtask -- check-contracts
cargo run -p xtask -- check-unsafe
cargo run -p xtask -- check-all
cargo run -p xtask -- check-constellation
cargo run -p xtask -- check-source-manifest
cargo run -p xtask -- check-schemas
```

## Architecture

The implemented crates follow a layered architecture. Lower layers do not depend on higher layers; `xtask check-layers` enforces that direction.

```text
                         fs-vskeleton
                              |
                +-------------+-------------+
                |                           |
             fs-plan                    fs-roofline
                |                           |
                +-------------+-------------+
                              |
                          fs-ledger
                              |
        +---------------------+---------------------+
        |                                           |
      fs-ir                                      fs-mesh
                                                   |
       +----------------------+--------------------+----------------------+
       |                      |                    |                      |
    fs-geom              fs-rep-sdf           fs-rep-mesh           fs-rep-frep
       |                      |                    |                      |
       +----------------------+---------+----------+----------------------+
                                        |
                                   fs-xform
                                        |
       +----------------------+---------+----------+----------------------+
       |                      |                    |                      |
    fs-math                fs-la              fs-sparse              fs-fft
       |                      |                    |                      |
    fs-ivl                fs-cheb              fs-rand                fs-ad
       |                                           |
       +----------------------+--------------------+
                              |
           +------------------+------------------+
           |                  |                  |
        fs-exec            fs-alloc           fs-simd
           |                  |                  |
           +------------------+------------------+
                              |
                         fs-substrate
                              |
                 fs-qty   fs-obs   fs-evidence
```

The diagram is simplified: some crates are siblings rather than strict parents, and `fs-qty`, `fs-obs`, and `fs-evidence` provide cross-cutting utility contracts. The authoritative dependency rule is the layer metadata in each crate manifest plus `xtask check-layers`.

## Design Principles

### Determinism Is a Contract

FrankenSim treats determinism as something each crate must state. Crate contracts identify determinism class, cancellation behavior, unsafe boundaries, and no-claim boundaries. The goal is not to pretend every floating-point path is identical on every machine; it is to say exactly what is stable, what is measured, and what evidence travels with a result.

### Evidence Travels With Results

The workspace uses explicit evidence wrappers instead of leaving proof obligations in comments. `fs-evidence` provides numerical, statistical, and model-form evidence; geometry conversion crates and ledger code can carry these records forward instead of discarding them at API boundaries.

### Geometry Is Representation-Aware

`fs-geom` defines chart and region contracts, while SDF, mesh, and F-rep crates implement specific representation behavior. This lets conversion, meshing, and transformation code reason about representation validity instead of treating geometry as an opaque blob.

### Runtime Behavior Is Inspectable

Execution contexts, cancellation gates, stream keys, tile pools, event schemas, and roofline measurement are regular workspace concepts. Long-running kernels are expected to be cancellable, observable, and attributable to ledgered artifacts and machine fingerprints.

### Repository Policy Is Code

The repo does not rely on prose alone for architecture rules. `xtask` enforces layer direction, dependency policy, contract presence, unsafe-capsule registration, and constellation lock consistency.

## Implemented Algorithms and Mechanics

The important point is not just that the crate names exist. The workspace already contains concrete algorithms and data structures with tests and contracts around them.

| Area | Implemented mechanics |
|------|-----------------------|
| Sparse assembly | `fs_sparse::Coo` stages triplets, canonicalizes them with deterministic duplicate accumulation, and emits CSR. CSR, BSR, and SELL kernels accumulate rows in a fixed column order so cross-format SpMV behavior is testable. |
| Randomized NLA | `fs-la::rand_nla` provides seeded range finding, randomized SVD, Nyström PSD approximation, sketch-and-precondition least squares, Hutchinson trace estimation, and Hutch++ trace estimation. Its golden-hash sentinel is recorded and verified identical across both reference ISAs and both build modes. |
| Certified arithmetic | `fs-ivl` provides outward-rounded intervals, affine arithmetic, Taylor models, Newton/Krawczyk helpers, expansions, and exact predicates for orientation and in-sphere/incircle decisions. |
| Spectral numerics | `fs-cheb` implements adaptive 1D Chebyshev expansions, Lobatto grids, differentiation matrices, Dirichlet Laplacian checks, and an Orr-Sommerfeld stability battery. |
| Randomness and sampling | `fs-rand` uses counter-based Philox streams keyed by logical identity, with Sobol/QMC and lattice helpers so replay does not depend on thread arrival order. |
| AD and adjoints | `fs-ad` includes forward-mode dual numbers, a `Real` scalar contract, gradient checking, implicit-function hooks, and checkpointed/full-adjoint scaffolding. |
| Anytime inference | `fs-eproc` implements betting e-processes, pairwise races, Gaussian mixture confidence sequences, and e-BH support for conservative stopping decisions. |
| Geometry representations | `fs-geom` defines chart/region contracts; SDF, mesh, and F-rep crates implement concrete chart families, conversion records, quality checks, and representation-specific query behavior. |
| Transformations | `fs-xform` implements FFD lattices, RBF morphs, velocity bands, density fields, composed parameterizations, Jacobian actions, and foldover detection. |
| Meshing | `fs-mesh` contains tetrahedralization/refinement scaffolding, exact audits, ghost/refinement helpers, metric fields, remeshing, and execution-aware hooks. |
| Imaging | `fs-img` contains deterministic image artifact plumbing for the LUMEN layer: PNG/OpenEXR subset handling, film/display transforms, and explicitly bias-labeled denoising. |
| Execution | `fs-exec` provides cancellation contexts, stream keys, tile kernels, tile pools, deterministic reductions, racing/tuning scaffolding, solver state, and kill registries over `asupersync`. |
| Ledger | `fs-ledger` records content-addressed artifacts, operations, events, metrics, tune rows, extension rows, integrity checks, lineage, and time-travel queries on FrankenSQLite. |
| Roofline | `fs-roofline` probes machine axes, checks pre/post probes against a protected historical baseline, records citable runs under the machine-plus-baseline identity, and reports either kind of drift. |

## Why This Is Useful

FrankenSim is not trying to be another wrapper around an external solver. The useful part is that the same workspace owns the path from representation to evidence. A result can carry dimensional meaning, numerical method, solver status, derivative provenance, validity regime, machine fingerprint, and package-level audit data without crossing an untyped boundary.

| Common failure mode | FrankenSim's implemented answer |
|---------------------|----------------------------------|
| A quantity loses units once it enters a kernel | `fs-qty`, `fs-scenario`, and `fs-opt` keep dimensional information explicit at API boundaries |
| A geometry conversion silently changes validity | `fs-geom`, representation crates, `fs-query`, and `fs-topo` expose chart contracts, conversion records, and validity/topology checks |
| A solve returns a number but not a reason to trust it | `fs-solver`, `fs-adjoint`, `fs-verify`, and `fs-evidence` return residuals, certificates, brackets, validation domains, and evidence colors |
| An optimizer stalls and nobody knows why | `fs-ascent`, `fs-dfo`, and `fs-constraint` report stop reasons, KKT residuals, unsat cores, repair suggestions, and restart schedules |
| A benchmark only works on one machine | `fs-substrate`, `fs-roofline`, `fs-ledger`, and DSR make machine axes, kernels, measurements, and validation lanes explicit |
| An auditor wants the evidence, not the solver | `fs-package`, `fs-checker`, and `fs-crosswalk` package claims, re-check them without the solver stack, and describe them in existing certification vocabulary |

The design target is a workflow where "what did we compute?" and "why should anyone believe it?" are not separate artifacts.

## End-to-End Flow

The crates are deliberately small, but the intended flow is continuous. A design study can move from typed intent to geometry, physics, derivatives, optimization, and audit without dropping provenance.

```text
typed intent / study IR
        |
        v
fs-ir, fs-opt, fs-scenario
        |
        v
geometry and representation layer
fs-geom -> fs-rep-sdf / fs-rep-mesh / fs-rep-nurbs / fs-rep-voxel / fs-rep-frep
        |
        v
validity, queries, topology, and meshing
fs-query -> fs-topo -> fs-mesh -> fs-feec / fs-cutfem / fs-solid
        |
        v
operators and solves
fs-opdsl / fs-tilelang -> fs-sparse / fs-la -> fs-solver
        |
        v
derivatives and optimization
fs-ad / fs-adjoint -> fs-ascent / fs-dfo / fs-constraint
        |
        v
evidence, replay, and audit
fs-evidence -> fs-ledger -> fs-package -> fs-checker -> fs-crosswalk
```

That flow is still library-level rather than an end-user app, but the important seams already exist in code: geometry knows its chart, physics has typed scenarios and solver reports, adjoints are checked against finite differences, optimizers return certificates, and evidence packages can be verified without running the solver.

## Algorithmic Spine

### Geometry and Topology

FrankenSim uses representation-specific charts instead of flattening all geometry into one mesh too early. SDF grids, triangle/tet meshes, rational NURBS patches, voxel fields, point clouds, lattices, and F-reps each keep their own query and validity contracts. Conversion is treated as an operation with a record, not as a silent cast.

Important mechanics already implemented include bounded, overflow-checked
exact rational spline refinement through the `i128` backend in
`fs-rep-nurbs` (with f64 paths explicitly numerical), sparse VDB-style fields
and exact Euclidean distance transforms in `fs-rep-voxel`, mesh repair and
winding support in `fs-rep-mesh`, CSG/F-rep evaluation in `fs-rep-frep`, and
topology/validity checks in `fs-topo`.

### Discretization and Physics

The FLUX layer is built around discrete exterior calculus and explicit weak forms. `fs-feec` owns cochains, incidence, Hodge stars, high-order FEEC spaces, Betti checks, and Hodge decomposition. `fs-cutfem` works directly on certified SDF cuts with ghost penalty, Nitsche embedded boundary conditions, and cut quadrature. `fs-solid` provides small-strain and finite-strain elasticity, B-bar locking relief, CutFEM/body-fitted frontends, and Newton globalization against constitutive laws from `fs-material`.

The principle is that numerical stabilization should either follow from the complex/operator structure or be recorded as a named method with tests. Spurious modes, checkerboarding, cut-cell conditioning, locking, and buckling-adjacent tangents are treated as design constraints rather than after-the-fact patches.

### Solvers, Adjoints, and Optimization

The solver stack is resumable and transposition-aware. `fs-solver` implements CG, MINRES, GMRES, matrix-free operators, mixed-precision refinement, and p-multigrid with deterministic reductions. `fs-adjoint` builds gradients by transposed solves and IFT machinery rather than differentiating through Krylov iterations. The feature-gated ledger-transposition module records a DAG and pulls cotangents backward through registered VJPs, refusing missing or declared non-differentiable seams loudly instead of returning a silent zero.

On top of that, `fs-ascent` provides L-BFGS with strong-Wolfe search, trust-region Newton-Krylov with Steihaug negative-curvature handling, augmented-Lagrangian constraints with KKT certificates, Riemannian L-BFGS over manifold metadata, and a stop-rule algebra that attributes why a run ended. `fs-dfo` adds deterministic CMA-ES, BIPOP restarts, and Nelder-Mead for cases where gradients are unavailable or untrusted.

### Evidence, Packages, and Standards

`fs-evidence` gives values a claim type. `fs-package` groups color-typed claims
and provenance into a content-addressed Merkle bundle. `fs-checker` re-verifies
package completeness, content address, signature status, and budget breakdown
without depending on solvers, geometry, or license gates. Its distinct
Phase-0A release gate additionally requires injected signature and artifact
verifiers, exact subject binding for declared falsifiers, and matching anchors;
ordinary integrity checking does not authenticate a signature merely because
text is present. Phase 0B is the PLANNED promotion of that spine into
risk-matched exact-instance portfolio authority. Phase 0B-A lands the pure
evidence-contract algebra in `fs-govern` as descriptive candidate data with no
public minting path; authenticated receipts, current-head advancement,
adjudication, and revocation are Phase 0B-B/0B-C scope and are not implemented.
`fs-crosswalk` maps the same package concepts onto ASME V&V 10/20/40 and
FAA/EASA certification-by-analysis vocabulary.

That division matters: the expensive solver can produce evidence once, while a reviewer can later check the package structure and provenance without re-running the solver stack.

## Design Rules Encoded In The Code

The README-level principles are backed by concrete implementation patterns:

| Rule | Where it shows up |
|------|-------------------|
| Make invalid states loud | Typed `Error`/refusal enums in geometry, packages, constraints, solvers, and scenarios; missing VJPs and non-differentiable seams block gradients |
| Keep replay independent of arrival order | Philox stream keys, deterministic reductions, sorted assembly, fixed traversal order, and content-addressed artifacts |
| Put budgets in data | Stop rules, solver iteration reports, cut quadrature depth, roofline runs, package color breakdowns, and session resource estimates |
| Separate production code from oracle code | Franken-only runtime dependency policy plus isolated test/oracle paths checked by `xtask` |
| Prefer certificates to comments | `CONTRACT.md` files, `fs-evidence`, gradient verification gates, package checks, topology checks, and ledger receipts |
| Treat performance as a measured claim | `fs-roofline`, substrate machine fingerprints, tune rows, and DSR validation lanes |
| Avoid hidden global state | Explicit contexts, stream keys, scenarios, manifests, packages, and ledger records |

## Why The Pieces Live Together

Most simulation systems split their real work across several unrelated layers: a
CAD kernel owns geometry, a mesher owns discretization, a solver owns residuals,
an optimizer owns design changes, a notebook owns provenance, and a separate CI
system tries to prove the run still works. FrankenSim keeps those concerns in one
typed Rust workspace because the hard bugs usually happen at the boundaries.

| Boundary that usually leaks | Why it matters | FrankenSim's approach |
|-----------------------------|----------------|-----------------------|
| Geometry to mesh | A conversion can change topology, watertightness, or feature size before physics sees it | Chart and representation crates expose conversion records, validity checks, topology summaries, and no-claim boundaries |
| Mesh/operator to solver | A residual can be small for the wrong norm, wrong operator, or wrong boundary condition | Operator crates, solver reports, and contracts name the algebraic object being solved and the residual semantics |
| Solver to adjoint | A gradient can silently differentiate the wrong fixed point or ignore a transpose seam | `fs-adjoint` uses IFT/transposed-solve machinery and feature-gated ledger transposition that refuses missing VJPs |
| Optimizer to evidence | An optimizer can return a design without explaining feasibility, stopping reason, or uncertainty | `fs-ascent`, `fs-dfo`, `fs-constraint`, and `fs-robust` report KKT residuals, stop reasons, CVaR/DRO quantities, unsat cores, and evidence colors |
| Experiment to artifact | A report can preserve plots but lose code version, machine, budgets, or assumptions | `fs-ledger`, `fs-report`, `fs-package`, and `fs-checker` keep content hashes, provenance, budget pies, package roots, and standalone checks |

The result is not just "many crates." The result is a set of small interfaces
that make the expensive parts of simulation inspectable: what representation was
used, what numerical contract was in force, what was measured, what was
estimated, and which claim boundary still needs proof.

## What "Certified" Means Here

FrankenSim uses certification language carefully. A value is not "certified"
because a test passed somewhere; it is certified only when the code path returns
an explicit claim with the right evidence color, provenance, and budget context.

| Term | Meaning in this repo | Typical source |
|------|----------------------|----------------|
| `Verified` | A property was checked by a deterministic proof, exact computation, residual certificate, invariant, or bounded numerical argument inside the modeled assumptions | Exact predicates, solver residual certificates, KKT residuals, package integrity checks, impulse-conservation bands |
| `Validated` | A model or result is supported against an external or empirical reference over a stated validity domain | Model cards, benchmark fixtures, calibration data, crosswalk records |
| `Estimated` | The claim is useful but relies on statistical, model-form, discretization, or approximation evidence that is not upgraded to a hard bound | DWR estimates, stochastic confidence sequences, surrogate bands, model-form evidence |

The important design rule is **no laundering**: composing a `Verified` value with
an `Estimated` value cannot produce a stronger result. That shows up in the
evidence wrappers, the robust/fragility tooling, and the end-to-end smoke
campaigns. For example, `fs_flagship_e2e::campaigns::thrust` screens full-fidelity point-vortex runs
by impulse conservation and reports every drift as estimated — the conservation
residual discriminates, but it bounds nothing about drift, so it earns no
interval certificate — while surrogate-served
elites remain estimated for a second, independent reason (they are
extrapolations). The campaign-level rank is the weakest elite color, not
the most flattering one.

## Representative Vertical Slices

Several crates are intentionally small capstones. They are not full products,
but they prove that lower-level pieces compose into end-to-end workflows.

| Slice | What it demonstrates | Why it matters |
|-------|----------------------|----------------|
| `fs-marquee` | A raw-SDF/CutFEM/DWR smoke study enabled by the default `marquee` feature | The [study examples](examples/marquee/README.md) combine geometry, embedded-boundary physics, gradient checks and error estimates without a body-fitted mesh |
| `fs_flagship_e2e::frame` | A seismic-minimal frame smoke tier: truss layout, sizing, fiber hysteresis, e-stopped fragility, and CVaR sizing | Structural optimization can carry layout diagnostics, nonlinear response evidence, anytime-valid probability intervals, and robust tail metrics together |
| `fs_flagship_e2e::campaigns::thrust` | CertQD-Thrust: point-vortex thruster simulation, certify-or-escalate surrogate use, MAP-Elites illumination, evidence colors, and a content-addressed notebook | Quality-diversity search can produce an atlas with per-elite trust labels instead of a single unqualified best design |
| `fs-vskeleton` | A photovoltaic vertical skeleton connecting SDF/PDE/objective/adjoint/optimization/ledger ideas | A narrow domain slice is useful for testing orchestration seams before every physics model is mature |

These slices are deliberately honest about scope. They are smoke tiers and
integration fixtures, not claims that every flagship has reached its full
production resolution. Their value is that they exercise the architecture under
real composition pressure: dependencies point downward, evidence has to survive
multiple layers, and tests can catch mismatches between the story and the code.

## Algorithm Families In Practice

FrankenSim combines conservative numerical machinery with explicit
engineering-grade fallbacks. The algorithms are implemented where they give the
workspace a contract it can enforce, not just because they are impressive names.

| Family | Implemented examples | Design principle |
|--------|----------------------|------------------|
| Strict elementary math | `fs-math` deterministic `exp`, `ln`, `sin`, `cos`, `tan`, `atan2`, `erf`, `pow`, double-double helpers, and Payne-Hanek large-argument trig reduction | Low-level math must not delegate determinism to platform libm when higher layers depend on bit-stable replay |
| Exact and bounded predicates | `fs-ivl` intervals, affine/Taylor arithmetic, expansions, `orient`, `incircle`, and `insphere` | Geometry and topology decisions should be made with explicit uncertainty instead of hoping floating-point signs are stable |
| Spectral numerics | `fs-cheb` adaptive Chebyshev functions, collocation, differentiation matrices, and Orr-Sommerfeld probes | Smooth 1D and stability problems get compact, high-order representations with conformance batteries |
| Sparse and structured linear algebra | CSR/BSR/SELL sparse formats, deterministic assembly, randomized NLA, eigensolver scaffolding, Krylov solvers, and p-multigrid | Large solves need reproducible assembly order, inspectable residuals, and operator structure that adjoints can reuse |
| Optimization | L-BFGS, trust-region Newton-Krylov, augmented Lagrangian, Riemannian L-BFGS, CMA-ES, BIPOP, Nelder-Mead, NSGA-II, Pareto tracing, CVaR, and discrete-support Wasserstein DRO | Different design regimes need different optimizers, but all of them should report why they stopped and what assumptions their answer uses |
| Anytime and robust inference | Betting e-processes, pairwise races, e-BH, Gaussian mixture confidence sequences, conformal bands, CVaR, and DRO inner suprema | A study should stop when the decision is good enough, not when a preselected sample count happens to be exhausted |
| Evidence packaging | Claim colors, validity domains, Merkle roots, package checks, crosswalk mappings, and budget pies | Solver output should be reviewable as a standalone artifact after the expensive run is over |

Two recent examples show the pattern. `fs-math::payne` extends trig reduction
beyond the old Cody-Waite domain with self-verifying `2/pi` constants generated
from an all-integer Machin bignum in tests. `fs-dfo::dro` implements the exact
dual for a discrete-support Wasserstein ambiguity set and tests it against
closed-form endpoints, kink cases, and tiny LP oracles. In both cases, the code
does not merely add an algorithm; it adds the tests and contract language that
make the algorithm usable elsewhere in the workspace.

## Core Abstractions That Repeat Across Crates

FrankenSim is easier to understand if you look for the same few shapes
reappearing in different layers. The crate names are numerous, but the design is
not arbitrary: values, fields, operators, budgets, and evidence all have
standard carriers.

| Abstraction | Where it appears | What it buys |
|-------------|------------------|--------------|
| `Qty` and dimensional records | `fs-qty`, `fs-scenario`, `fs-opt`, material and constraint crates | A boundary condition, objective, or material parameter can reject the wrong unit before it contaminates a solve |
| `Cx`, cancellation gates, and stream keys | `fs-exec`, solver drivers, stochastic crates, e2e campaigns | Work can be interrupted, replayed, and attributed without depending on thread arrival order |
| Chart and region traits | `fs-geom`, `fs-rep-*`, `fs-query`, `fs-topo` | Geometry keeps representation-specific meaning instead of becoming an untyped point cloud too early |
| Linear operators and transpose actions | `fs-solver`, `fs-adjoint`, `fs-bem`, `fs-opdsl` | Primal solves, adjoint solves, and gradient checks can share the same operator contract |
| Evidence colors | `fs-evidence`, `fs-package`, campaign crates, robust/validation crates | A result says whether it is verified, validated, or estimated, and composition cannot upgrade the weakest ingredient |
| Contract files | Every `fs-*` crate | Each crate states public semantics, invariants, determinism, feature flags, tests, and no-claim boundaries in one place |
| Content roots and package checks | `fs-ledger`, `fs-report`, `fs-package`, `fs-checker` | A later reader can inspect what was claimed without reconstructing the whole run from a notebook |

This repetition is intentional. A new physics module, optimizer, or campaign
does not need to invent its own story for cancellation, uncertainty, provenance,
or validation. It plugs into the same carriers and either satisfies their
contracts or refuses loudly.

## Evidence-Bearing Campaign Catalog

The e2e crates are small, but they are the best way to see the workspace acting
as one system. Each campaign composes several lower-level crates and forces a
real answer to carry evidence instead of just a number.

| Campaign | Composition | Decision or artifact produced |
|----------------|-------------|-------------------------------|
| `fs_flagship_e2e::campaigns::thrust` | Vortex particle dynamics, conformal surrogate gating, MAP-Elites, evidence colors, report generation | A quality-diversity atlas of self-propelling vortex-thruster designs with per-elite trust labels |
| `fs_flagship_e2e::campaigns::robustopt` | SOS proof machinery, robust objective epistemics, evidence wrappers | A design choice that is both globally certified in the nominal model and robust under perturbation |
| `fs_flagship_e2e::campaigns::schedule` | Tropical critical paths, value-of-information, evidence colors | A campaign schedule with named bottlenecks and an act/stop recommendation |
| `fs_flagship_e2e::campaigns::flutter` | Coupling, spectral health, SOS Lyapunov checks, evidence | A flutter boundary and stability certificate for a partitioned added-mass model |
| `fs_flagship_e2e::campaigns::neuroshape` | Neural implicit charts, Lipschitz bounds, interval topology checks, visualization evidence | A certified neural-SDF shape with no-tunnel tracing and bounded-component evidence |
| `fs_flagship_e2e::campaigns::grammar` | Shape-program synthesis, archive illumination, fabrication checks, evidence | A diverse family of simplified CSG programs that match a target while retaining certificates |
| `fs-oed-e2e` | Kalman assimilation, value-of-information, tolerance allocation, evidence | A sensor placement plan that stops when the design decision is robust |
| `fs_flagship_e2e::campaigns::metamat` | Lattice homogenization, SOS PSD checks, evidence | A stiffness-density frontier whose points are stable and Voigt-admissible |
| `fs_flagship_e2e::campaigns::truss` | Ground-structure truss optimization, endpoint-checked tropical load paths, evidence | A deterministic approximate truss iterate plus an advisory connected load path and conditionally unique bottleneck member |
| `fs_flagship_e2e::campaigns::adaptbo` | Bayesian optimization, e-process stopping, confidence sequences, evidence | An anytime BO run that can stop early under optional-stopping-valid evidence |
| `fs_flagship_e2e::campaigns::flowcert` | LBM, analytic Poiseuille checks, MAP-Elites, evidence | A CFD credibility map over Reynolds number and resolution |
| `fs_flagship_e2e::vessel` | Chebyshev stability objective, free-surface LBM, e-racing, robust CVaR, volume rendering | A laminar-pour vessel study with stability, mass-ledger, robust-family, and render evidence |
| `fs_flagship_e2e::ornith` | BEM/VPM screening, e-racing, LBM refinement, SOS stability certificates, conformal surrogate bands, NSGA-II atlas construction | A smoke-tier ornithoid aircraft study that carries lineage, certificates, model-form honesty, and replay evidence through a full design campaign |
| `fs-topopt` `cutfem-marquee` | Density fields as CutFEM SDFs, DWR-guided octree refinement, zero-remesh logs, topology/thickness witnesses | A feature-gated topology-optimization lane that keeps the background grid stable while recording exactly where the proof work still lives |
| `fs-flagship-e2e` | Smoke/mid/full stage wiring, metric-only golden hashes, cross-flagship audits, failure drills, forensic JSON rows, notebook replay | A replay suite with frozen smoke-stage goldens, shared-core drift checks, and ignored mid/full fidelity lanes for later perf cadence |

The common pattern is: generate candidates, evaluate them with a physics or
numerical kernel, attach evidence to the result, and stop only when the decision
or artifact is good enough under the declared budget. This is why the campaigns
are useful even when they are smoke-tier: they stress the boundaries between
representations, solvers, optimizers, reports, and evidence.

## Recent Working Surfaces Worth Reading

The fastest way to understand the codebase is to read a few recently landed
surfaces that each compress a larger design rule into a small amount of code.
They show how FrankenSim tries to turn "a solver produced a number" into "a
claim survived a particular chain of assumptions."

| Surface | What was built | Why it is useful |
|---------|----------------|------------------|
| `fs-bo::sparse` | Inducing-point sparse Gaussian processes with deterministic farthest-point inducing locations, DTC/SoR prediction, Titsias ELBO accounting, and sparse/exact conformance tests | Bayesian optimization can use large-data approximations without hiding what the approximation discarded |
| `fs-uq::adaptive_mlmc` | Adaptive MLMC admission checks, rate recovery, CVaR and anytime probability tests | Uncertainty estimates reject invalid budgets and tolerances before they produce misleading evidence |
| `fs_flagship_e2e::campaigns::flutter` | A partitioned added-mass flutter campaign whose Lyapunov certificate is checked against the actual eigenvalue boundary and a separate numerical-abscissa implementation | Stability certificates are not accepted merely because two equivalent code paths agree; the README now distinguishes a true independent boundary check from an implementation cross-check |
| `fs_flagship_e2e::campaigns::neuroshape` | A neural-SDF campaign with a closed interval boundary frame, no-tunnel Lipschitz tracing, origin-Hessian curvature evidence, and visualization checks | Neural geometry gets a typed proof that at least one negative component is enclosed, while the exact component count remains unknown instead of being inferred from sampled ring points |
| `fs_flagship_e2e::ornith` | A smoke-tier ornithoid aircraft campaign: parameter decoding, BEM/VPM screening, e-raced candidate elimination, LBM refinement, SOS trim certificates, conformal L/D bands, and Pareto atlas rows | A flagship-style study can carry certificates, surrogate uncertainty, model-form honesty, replay, and graceful degradation through one pipeline |
| `fs-topopt::marquee` | A feature-gated CutFEM-octree topology lane with density-as-SDF geometry, DWR-guided refinement, zero-remesh iteration logs, and thickness/topology witnesses | Topology optimization can be exercised without making remeshing the first operation, while the feature gate keeps the proof state explicit |

The details matter. The sparse GP surface does not just say "approximate GP";
it records the ELBO slack that measures how much covariance mass was thrown
away. The flutter surface does not just say "stable"; it separates the
sufficient Lyapunov condition, the actual eigenvalue criterion, and the
implementation cross-check. The ornith surface does not claim high-fidelity
aerodynamics; it labels panel-vs-LBM agreement as model-form evidence and keeps
surrogate fallbacks inside conformal bands.

## Current Snapshot: What Is Newly Concrete

The current `main` snapshot is no longer just a crate atlas with isolated
building blocks. Several formerly aspirational paths now have concrete, tested
surfaces that show how the layers are meant to compose.

| Surface | What exists now | Why it matters |
|---------|-----------------|----------------|
| `fs-wasm::flagships` | Source for browser-facing `run_ornithoid`, `run_vessel`, and `run_frame` pipelines | The source composes reduced flagship workflows and builds again since the safe-step propagation (f85xj.2.39), but the capability registry holds browser flagships at L1 with three campaign tests (grammarforge, sensorforge and trusspath defaults; bead frankensim-vxnd3) still red; the internal "Tier V" campaign label is not an L5 maturity claim |
| `fs-mesh` v2/v3 | Conforming PLC recovery, non-convex facet triangulation, exact audits, an opt-in perf ladder (`--ignored`) measured at 10^4/10^5/10^6 points with a further opt-in 10^7 rung (`FS_MESH_PERF_FULL=1`, otherwise recorded as skipped), and a measured boundary-layer decision | Meshing claims now include recovery quality, determinism, and honest continuation notes for residual near-coplanar slivers |
| `fs-sparse::CsrCompact` | Compact u32 column-index CSR, sharded deterministic SpMV, tiled deterministic parallel assembly, and NUMA first-touch helpers | Sparse performance work is framed as a bandwidth and page-placement problem without sacrificing bitwise equality |
| `fs-rand` fast paths | Ziggurat normal fast path, bulk Philox fills, and dev-only stream statistics | Random performance can improve while the strict deterministic Box-Muller path remains the certification default |
| `fs-fft` N-D transforms | c2r inverse plus 2D/3D separable pencil transforms | Downstream physics and visualization crates get a broader deterministic transform surface before SIMD/roofline optimization lands |
| IO/risk/probe hardening | PLY face-list integer validation, non-finite CVaR/objective/probe rejection, and package provenance checks | Failure modes that used to look like ordinary inputs now fail closed before they contaminate evidence |

That pattern is important: a new feature is not considered mature simply
because the algorithm appears in code. It becomes useful when the contract names
its determinism class, tests pin representative behavior, the no-claim boundary
is explicit, and any performance claim is tied to a measured lane.

The rows in this snapshot are implementation inventory. They do not supersede
the registry: three capabilities are currently registered at L3
(`thermal.conduction-solve`, `ledger.design-ledger`,
`coupled.declarative-assembly`), one capability (`cli.cooling-cht`) holds an L4
receipt over its stated laminar flat-fin domain, and zero capabilities are
registered at L5. Run `cargo run -p xtask -- check-maturity` to verify whether
retained receipts still cover the current source tree.

## Latest Implementation Deep Dives

Several recent implementation slices are useful to read because they show the
project's design rules becoming ordinary code rather than project vocabulary.

| Slice | What landed | Why it matters |
|-------|-------------|----------------|
| Deterministic integer powers | `fs-math` now owns pinned integer-power semantics and `xtask` checks for drifting `.powi` usage across dependent crates | Golden values no longer depend on libm or build-mode accidents for a common scalar operation |
| Declared run identity | `fs-exec` and `fs-rand` bind random streams to a declared run identity instead of pool history | Stochastic replay follows the logical study, not whichever worker happened to execute first |
| Caller-owned cancellation gates | `fs-race` and session pressure handling now require gates supplied by the caller/session owner | A race, pause, or memory-pressure response cannot manufacture private cancellation state that the owner cannot observe |
| Explicit v1/v2 solver snapshot boundary | `fs-exec` keeps historical u64/FNV snapshots behind `LegacySolverStateV1` and the named `LegacySnapshotV1Adapter`, while independent `SolverStateV2` / `ResumableSolverV2` APIs require full-width identities and the fallible v2 codec | A v2-only state has no implicit legacy codec, content-hash, driver, or round-trip obligation. Legacy compatibility calls are explicitly untrusted; caller-pinned admission is capped and cancellable, and transactional v1-to-v2 migration returns a canonical receipt binding the exact source, unchanged legacy fields, migration code/schema/context, and exact v2 target identities. Producer authentication, migration-code correctness, policy admission/PreparedResume activation, registry integration, and semantic v2 fork lineage remain explicit no-claims |
| GEMM performance evidence | `fs-la` added packed f32 and mixed-precision paths, transposed/strided op-form GEMM, batched perf lanes, and roofline regression hooks | Dense-kernel speedups are tied to workload shape, denominator, and regression checks instead of prose claims |
| Risk and certificate hardening | CVaR uses fractional boundary weighting, adjoint certificates fail closed on vacuous evidence, and explain/DWR regressions stay executable | Evidence objects stop accepting plausible-but-empty proofs or biased tail estimates |
| Import-order correctness | `fs-io` accepts legal face-before-vertex PLY element order while still validating face payloads | The importer distinguishes format legality from malformed data, which is the right failure boundary for quarantined IO |

Together, these slices describe the current engineering center of gravity:
determinism is being pushed down into reusable primitives, cancellation is
treated as an ownership contract, evidence is allowed to weaken or refuse, and
performance work is expected to leave behind a measurable lane.

## Algorithms And Design Patterns Now Visible

The implemented workspace has enough surface area that recurring algorithms and
design patterns are visible across crates.

| Pattern | Where it appears | Design rule |
|---------|------------------|-------------|
| Fixed logical identity | Philox stream keys, tile IDs, solver snapshot envelopes, package roots | The identity of work must come from the problem and run record, not scheduler timing |
| Deterministic accumulation | COO/CSR assembly, sharded SpMV, GEMM tests, FFT goldens, evidence composition | Parallelism may change when work runs, but not the semantic order of the claim being checked |
| Fail-closed certification | Evidence colors, adjoint/DWR certificates, CVaR admission, PLY quarantine, package checking | Missing, non-finite, vacuous, or malformed evidence should refuse or downgrade, not pass as a stronger claim |
| Measurement-backed performance | Roofline axes, tune rows, perf lanes, CUSUM/regression gates, machine fingerprints | A performance statement needs a denominator, workload, hardware context, and acceptance band |
| Representation-preserving conversion | Region/chart records, SDF/mesh/NURBS/voxel/F-rep contracts, sheaf and topology witnesses | Geometry conversion is not just data translation; it must carry validity, topology, error, and no-claim context |
| Agent-readable governance | Beads, `CONTRACT.md`, DSR policy, `xtask` gates, changelog research notes | Automated work needs durable intent, exact acceptance criteria, and replayable evidence rather than conversational memory |

This is the useful part of FrankenSim as a source workspace today. The crates
are not merely a collection of numerical routines; they are converging on a
shared protocol for scientific software: state the claim, encode the assumptions,
run under explicit budgets, produce evidence with a color, and retain enough
lineage for another process to check the result later.

## Internal Data Model

FrankenSim repeatedly moves the same kinds of records across crate boundaries.
The implementation is easier to understand if you track those records rather
than memorizing every crate name.

| Record | Carried by | Used for |
|--------|------------|----------|
| Dimensions and units | `fs-qty`, `fs-scenario`, material cards, objectives, constraints | Rejecting unit drift before geometry or physics consumes an invalid scalar |
| Geometry representation | `fs-geom`, `fs-rep-*`, `fs-query`, `fs-topo`, `fs-mesh` | Preserving chart identity, conversion cost, validity, topology, and no-claim boundaries |
| Execution context | `fs-exec::Cx`, stream keys, cancellation gates, tile identities | Making cancellation, deterministic reduction, RNG replay, and scheduling explicit |
| Operator semantics | `fs-opdsl`, `fs-feec`, `fs-cutfem`, `fs-sparse`, `fs-solver` | Naming the algebraic object, residual norm, transpose action, and matrix-free/materialized boundary |
| Sensitivity path | `fs-ad`, `fs-adjoint`, VJP registries, gradient checks | Preventing a design update from using a gradient whose transpose or differentiability claim is missing |
| Evidence color | `fs-evidence`, `fs-package`, campaign crates | Distinguishing verified, validated, and estimated claims without laundering weaker evidence into stronger language |
| Provenance root | `fs-ledger`, `fs-package`, `fs-checker`, `fs-report` | Letting a later reader inspect the commit, lock state, artifacts, package root, and budget pie |

In practice, a run should not produce just `f64`. It should produce a value plus
the surrounding records that explain its units, representation, operator,
budget, solver status, evidence color, and provenance. The project is useful
because those records are normal Rust types instead of comments in a notebook.

## Execution Model

The runtime model is deliberately plain: work is split into tiles, tiles run
under an explicit context, and every stochastic or parallel decision is keyed by
logical identity rather than by worker timing.

```text
study / scenario / seed
        |
        v
Cx + stream keys + budgets
        |
        v
tile programs
        |
        +--> deterministic assembly / operator application
        +--> cancellable solver or simulator step
        +--> stochastic draw keyed by logical identity
        |
        v
reports, evidence colors, tune rows, ledger artifacts
```

This is why the code spends so much effort on things that look mundane:
canonical sort order, row-range sharding, fixed reduction trees, Philox stream
keys, idempotency keys, and content hashes. They make it possible to run a
parallel or stochastic computation and still answer: which logical tile did
this work, which seed did it use, what budget did it consume, and can the same
claim be replayed?

## Validation Strategy

FrankenSim uses the Gauntlet tiers from the project plan as a shared vocabulary
for proof strength. Not every crate is at every tier, but the README and
contracts should make the intended tier visible.

| Tier | What it proves | Examples in the workspace |
|------|----------------|---------------------------|
| G0 | Algebraic laws and local invariants | FFT round trips, sparse format equality, package root checks, quantity/unit laws |
| G1 | Manufactured solutions or convergence order | PDE and operator fixtures where closed-form or manufactured references exist |
| G2 | Canonical benchmarks | [Five published problems beside their published answers](docs/PUBLISHED_BENCHMARKS.md), Chebyshev/Orr-Sommerfeld probes, Poiseuille-style flow checks, topology/optimization benchmark envelopes |
| G3 | Metamorphic behavior | Translation, scaling, relabeling, refinement, cross-format, and representation round-trip checks |
| G4 | Chaos and cancellation | Cancellation storms, budget exhaustion drills, ledger crash recovery, losing-branch drain tests |
| G5 | Determinism audits | Bitwise replay, fixed golden hashes, cross-thread sparse assembly, Philox stream identity, flagship smoke-stage hashes |

The strongest tests are usually paired. A deterministic golden catches drift,
but a golden alone can freeze a bug. A closed-form oracle catches meaning, but
an oracle alone may not exercise parallel replay. The codebase therefore tends
to pair fixtures: oracle plus determinism, dense reference plus sparse path,
feature gate plus no-claim boundary, or smoke campaign plus failure drill.

## Performance Model

Performance work in FrankenSim is framed as an evidence problem, not as a style
preference. A kernel is not "fast" because it uses the right algorithmic buzzword;
it is fast only when the repo records the machine, denominator, workload, and
acceptance band.

| Concern | Implementation direction |
|---------|--------------------------|
| Memory bandwidth | `fs-roofline` and `fs-substrate` measure machine axes and STREAM-like baselines before interpreting kernel throughput |
| Sparse SpMV | `CsrCompact` reduces index traffic, `spmv_sharded` balances contiguous row ranges by nnz, and NUMA first-touch places pages with the shard that will read them |
| Assembly | `Coo::assemble_parallel` tiles by row range and preserves duplicate accumulation order so thread count cannot change the numerical result |
| SIMD | Unsafe or architecture-specific code is kept behind registered capsules and safe facades; exploratory SME2 stays gated rather than becoming a default path |
| FFTs | The current N-D implementation is correctness-first and separable; higher-radix, SIMD, cache-blocked transposes, and executor-tiled pencils remain explicit follow-up work |
| Random generation | Bulk Philox and ziggurat normals are performance paths, while the strict path stays cross-ISA deterministic until the faster path earns the same proof |
| Accelerators | `fs-govern` now defines the quantitative GPU/accelerator go/no-go doctrine and the required per-run evidence fields; no accelerator backend or runtime dependency exists yet |

The recurring tradeoff is intentional: first make the semantics deterministic
and testable, then optimize the hot path while proving it is still the same
computation. When the optimized path is not yet equally proven, it stays behind
a feature flag, fast-mode API, or no-claim boundary.

### Coupled Workload Baselines

Five fixed coupled workloads have retained `fs-roofline` receipts and an opt-in
regression gate (`scripts/ci/coupled_perf_lane.sh`, `roofline check-coupled`)
under [`perf-baselines/coupled-workloads/`](perf-baselines/coupled-workloads/)
(see [`perf-baselines/README.md`](perf-baselines/README.md) for the lapsed
2026-07-11 host-axis rows and quiet-host `--release` refresh commands).

The 2026-12-05 counting-allocator run recorded **0.000 heap allocations per
warm step across all 27 tracked transient gallery assemblies** with
`conduction-slices,cht-slices`. The test counts accepted steps after
assembly loading and warmup. [Gallery allocation test](crates/fs-runtime/tests/no_alloc.rs#L292),
[commit `f51280bf50`](https://github.com/Dicklesworthstone/frankensim/commit/f51280bf50bad9e87cbd86bf35692bca46624ba9).

The 2026-11-29 UTC pre-optimization diagnostic receipts below were recorded on
**Apple M5 Ultra**
(`fingerprint=3f3123ce97d8ac30`, 36 logical CPUs, `macos`/`aarch64`,
`Darwin-27.0.0`) in a single-threaded debug build under shared-host contention
(`host_load_1m=152.63`, `axes.plausible=false`).
[Baseline commit `c885ee33f5`](https://github.com/Dicklesworthstone/frankensim/commit/c885ee33f572c7d6579cd8c909ffb82d5764aff2).

| Workload | Source / Runner | Denominator | Median Wall | Throughput | Heap Allocs / Unit | Peak RSS | Plan Hash Prefix | Receipt |
|---|---|---|---:|---:|---:|---:|---|---|
| `gas_piston_lumped` | `examples/assemblies/gas_piston.fsim` | 40 steps @ 0.5 ms | 0.731 s | 18.27 ms/step | 14,298.7 | 26.0 MiB | `7fbcb935ee4d` | [`gas_piston_lumped.jsonl`](perf-baselines/coupled-workloads/gas_piston_lumped.jsonl) |
| `fe_thermal_contact_field` | `examples/assemblies/nonmatching_thermal_pair.fsim` | 54 steps @ 50 ms | 3.74 s | 69.3 ms/step | 21,984.7 | 30.3 MiB | `31756a5f86b5` | [`fe_thermal_contact_field.jsonl`](perf-baselines/coupled-workloads/fe_thermal_contact_field.jsonl) |
| `drum_strike_audio` | `examples/assemblies/drum_strike.fsim` | 240 steps (5 ms @ 48 kHz) | 0.826 s | 165.1 wall s/audio s | 2,787.2 | 34.9 MiB | `fd51bbe2aebf` | [`drum_strike_audio.jsonl`](perf-baselines/coupled-workloads/drum_strike_audio.jsonl) |
| `instrument_note_reed` | `music_render reed --seconds 0.25` | 12,000 samples (0.25 s) | 1.769 s | 7.1 wall s/audio s | `null` (subprocess) | 17.2 MiB | `d7e5665e4491` | [`instrument_note_reed.jsonl`](perf-baselines/coupled-workloads/instrument_note_reed.jsonl) |
| `cooling_cht_voxel` | `examples/cooling-cht/heatsink-duct.json` | 16,800 cells (60×20×14) | 21.40 s | 1.27 ms/cell | 3.76 | 141.5 MiB | `34b0fead2611` | [`cooling_cht_voxel.jsonl`](perf-baselines/coupled-workloads/cooling_cht_voxel.jsonl) |

The December 5 debug reruns averaged **1.575** heap allocations per step for
`gas_piston_lumped`, **0.058** for `drum_strike_audio`, and **27.852** for
`fe_thermal_contact_field`, including cold step 0.
[Rerun results in `f51280bf50`](https://github.com/Dicklesworthstone/frankensim/commit/f51280bf50bad9e87cbd86bf35692bca46624ba9).
The [retained regression bands](perf-baselines/coupled-workloads/regression-bands.json)
apply to the historical machine fingerprint and build profile. They check
slowdown, peak RSS, allocations per unit, and repeatability across runs,
including `plan_hash` drift.

Accelerator work is currently policy-first. The end-to-end profiling bead must
show that the top three kernels dominate workflow wall time and, where credible
platform data exists, measured energy, and that one candidate remains suitable
after transfer and synchronization costs. Otherwise the conditional `[M]`
pilot closes as refused-with-evidence.
Even a passing profile still needs a separate production-dependency ruling and
a moonshot displacement; the permanent CPU reference, numerical comparison
envelope, device/toolchain identities, and request-drain-finalize receipt remain
mandatory. See [`docs/ACCELERATOR_DOCTRINE.md`](docs/ACCELERATOR_DOCTRINE.md)
for the code-derived evidence map and explicit no-claim boundary.

## How To Read A Crate Contract

Every `fs-*` crate has a `CONTRACT.md`. These files are not decorative. They are
the quickest way to tell whether a crate's README-level description is backed by
code and what the code refuses to claim.

| Section | Question to ask |
|---------|-----------------|
| Purpose and layer | Which architectural layer owns this behavior, and which layers may depend on it? |
| Public types and semantics | What values does this crate expose, and what does each value mean? |
| Invariants | What should remain true across refactors, thread counts, seeds, or representations? |
| Error model | Which failures are recoverable results, which are programmer errors, and which are explicit refusals? |
| Determinism class | Is replay bitwise, same-ISA, cross-ISA, statistical, or intentionally fast-mode-only? |
| Cancellation behavior | Where can long-running work stop, drain, and report structured cancellation? |
| Unsafe boundary | Is there unsafe code, and if so what invariant makes it valid? |
| Feature flags | Which parts are default, frontier, moonshot, or intentionally off the critical path? |
| Conformance tests | Which tests define the reimplementation contract? |
| No-claim boundaries | What would be dishonest to infer from the current implementation? |

If you only have time to read one file inside a crate, read the contract first.
Then read the tests named by the contract. The implementation usually makes much
more sense after those two files explain the claim surface.

## Concrete First Dives

These are good first code paths for understanding how the architecture works in
practice.

| If you want to understand... | Read these files first | What to look for |
|------------------------------|------------------------|------------------|
| Evidence packages | `crates/fs-package/src/lib.rs`, `crates/fs-checker/src/lib.rs`, their tests | How claims, provenance, Merkle roots, signatures, and budget pies become independently checkable |
| Deterministic sparse work | `crates/fs-sparse/src/lib.rs`, `crates/fs-sparse/src/perf.rs`, `crates/fs-sparse/tests/conformance.rs` | Sorted assembly, duplicate accumulation order, compact CSR, sharded SpMV, and cross-thread equality |
| Mesh honesty | `crates/fs-mesh/CONTRACT.md`, `crates/fs-mesh/src/recovery.rs`, `crates/fs-mesh/tests/conformance.rs` | Exact audits, recovery counters, non-convex facet handling, and measured boundary-layer decisions |
| Browser flagships | `crates/fs-wasm/src/flagships.rs`, `crates/fs-wasm/src/lib.rs` | How reduced aircraft/vessel/frame campaigns compose existing crates into trap-free browser exports |
| Deterministic transforms | `crates/fs-fft/src/lib.rs`, `crates/fs-fft/CONTRACT.md` | Fixed twiddle generation, oracle tests, c2r inverse, N-D pencil decomposition, and no performance overclaiming |
| Random replay | `crates/fs-rand/src/lib.rs`, `crates/fs-rand/CONTRACT.md`, `crates/fs-rand/tests/ziggurat.rs` | Logical stream identity, random access, bulk fills, fast-mode ziggurat, and strict-mode boundaries |

These paths are intentionally small enough to read in one sitting. Together
they show the project style: data structures first, contracts second, tests that
define the claim, and implementation details that avoid hidden global state.

## How The Algorithms Compose

FrankenSim is useful because its algorithms are not isolated demos. A typical
workflow crosses several crates, and each crossing has a contract.

```text
geometry or design variables
        |
        v
representation-specific chart / SDF / mesh / field
        |
        v
operator assembly or matrix-free operator
        |
        v
solver, verifier, or simulator
        |
        v
adjoint / sensitivity / uncertainty wrapper
        |
        v
optimizer, race, or value-of-information planner
        |
        v
evidence color + ledger/package/report artifact
```

| Crossing | Implementation shape | Failure it prevents |
|----------|----------------------|---------------------|
| Design to geometry | `fs-xform`, representation crates, interval enclosures, topology checks | A parameter update silently leaves the geometry validity domain |
| Geometry to physics | CutFEM, FEEC, BEM, LBM, material/scenario records | A solver receives an untyped shape with unknown boundary meaning |
| Physics to solver | Linear-operator traits, Krylov reports, p-multigrid, block preconditioners, deterministic sparse formats | A residual or matrix format looks fine locally but cannot be replayed or checked elsewhere |
| Solver to sensitivity | AD, IFT adjoints, VJP registries, transposed solves, gradient verification | An optimizer follows a gradient that differentiated the wrong computation |
| Sensitivity to decision | L-BFGS/TR-Newton, CMA-ES, NSGA-II, races, MLMC, CVaR, DRO | A campaign optimizes a noisy proxy without recording stop reasons or uncertainty |
| Decision to artifact | Evidence colors, content roots, package checks, crosswalk records, reports | A reviewer sees only a final plot and cannot inspect the chain of assumptions |

This is why the workspace has many small crates instead of one monolith. The
crate boundary is where the system can ask a useful question: did this layer
preserve dimensions, topology, determinism, residual meaning, evidence color,
or provenance?

## Design Principles For Agentic Simulation Work

FrankenSim is written with automated agents as a real workload. Agents are good
at running many narrow checks, but they are also prone to losing context,
over-trusting a local success, or optimizing for the easiest measurable target.
The architecture tries to make the correct behavior the path of least
resistance.

| Principle | What it means in practice |
|-----------|---------------------------|
| Make claims local | A crate should state exactly what it can prove, what it estimates, and what it refuses to claim in `CONTRACT.md` |
| Prefer typed refusal to heroic guessing | Invalid tolerances, missing VJPs, unsupported representation conversions, and incomplete evidence should fail loudly or weaken the evidence color |
| Keep replay independent of scheduling | Stream keys, deterministic reductions, sorted assembly, and cancellation contracts make parallel or stochastic work auditable |
| Separate model-form honesty from numerical accuracy | A low-Re LBM channel, inviscid panel method, surrogate, and SOS proof can coexist only when each says what kind of evidence it provides |
| Use smoke tiers as integration pressure | Small e2e campaigns are valuable because they force geometry, solvers, uncertainty, optimization, and reports to share one evidence language |
| Treat performance as an evidence object | Roofline numbers, tune rows, machine fingerprints, and DSR logs are the claim; architectural intent is not enough |

The result is a codebase where an agent can make progress without inventing a
new project philosophy for every task. The same rules keep appearing: check the
contract, run the conformance test, preserve the proof state, and do not upgrade
a claim just because one path passed.

## How To Evaluate A FrankenSim Result

When a result looks interesting, inspect it in this order:

1. Find the crate contract and read the no-claim boundaries.
2. Identify the evidence color or certificate type attached to the output.
3. Check whether the computation is deterministic, stochastic with a valid
   stopping rule, or model-form estimated.
4. Look for an independent oracle: dense reference, closed-form endpoint,
   symmetry law, LP enumeration, interval enclosure, conservation law, or
   cross-ISA golden.
5. Check the stop reason, residual norm, budget, and validity domain.
6. Confirm that any generated report or package contains enough provenance to
   rerun or independently check the claim.
7. If performance is part of the claim, require a roofline/tune/DSR artifact
   rather than accepting timing prose.

This checklist is intentionally mundane. The project is trying to make advanced
simulation work feel less like a notebook archaeology exercise and more like a
chain of inspectable, typed claims.

## Failure Modes The Architecture Is Built To Catch

Many simulation bugs do not look like panics. They look like plausible numbers
that lost their assumptions. FrankenSim tries to turn those cases into typed
refusals, weaker evidence colors, or failing conformance tests.

| Failure mode | How it can happen | Mechanism in FrankenSim |
|--------------|-------------------|-------------------------|
| Unit drift | A pressure, length, time step, or material constant enters as an unlabelled `f64` | `fs-qty`, scenario contracts, and objective/constraint records keep dimensions explicit |
| Topology drift | A representation conversion closes a hole, flips orientation, or hides a thin feature | Chart contracts, topology checks, conversion records, and no-claim rows make representation changes auditable |
| False solver confidence | A residual is small in the wrong norm or under the wrong boundary rows | Solver reports, operator contracts, conformance batteries, and explicit stall diagnoses name what was solved |
| Silent gradient loss | A non-differentiable operation returns zero cotangent or a missing transpose is ignored | VJP registries, IFT adjoints, gradient certificates, and merge gates refuse missing derivative paths |
| Stochastic overconfidence | A campaign keeps sampling after seeing lucky early results and treats the final mean as fixed-sample evidence | E-processes, confidence sequences, e-racing, and value-of-information logic keep stopping rules visible |
| Platform-dependent replay | Libm, thread order, or unordered assembly changes a golden value | Deterministic math, Philox stream keys, sorted assembly, fixed reductions, and content roots pin the replay path |
| Evidence laundering | A validated model, estimated surrogate, and verified invariant are collapsed into one flattering status | Evidence colors compose conservatively; the weakest required ingredient limits the claim |
| Performance folklore | A kernel is called fast because the algorithm sounds fast | Roofline records, machine fingerprints, tune rows, DSR lanes, and no-claim boundaries separate measured facts from ambitions |

This is the practical design principle behind the project: failures should be
local, named, and inspectable. A user should be able to tell whether a result is
blocked by geometry validity, algebraic convergence, model-form uncertainty,
budget exhaustion, missing derivative support, or simply an unmeasured
performance claim.

## How A Claim Becomes Auditable

The audit path is designed to be mechanical:

1. A crate declares what it can and cannot claim in `CONTRACT.md`.
2. A computation returns values with residuals, stop reasons, evidence colors,
   validity domains, or budget records instead of a naked scalar.
3. The ledger records artifacts, events, metrics, tune rows, machine fingerprints,
   and lineage.
4. A report or package bundles the result with its provenance and budget pie.
5. A checker can later validate package structure, content roots, signature
   status, and claim completeness without needing to rerun the full solver;
   authenticated release admission requires a caller-supplied verifier.

That path is useful for research code, but it is also useful for day-to-day
engineering. If a golden hash changes, if a solver starts returning a weaker
certificate, if a new representation loses topology, or if a stochastic estimate
stops being decision-grade, the failure has a place to surface. The project tries
to make those failures boring and local instead of late and forensic.

## Evidence Package Lifecycle

The evidence-package crates are small, but they define an important workflow:

1. A solver, verifier, optimizer, or study runner creates claims with evidence colors: verified, validated, or estimated.
2. `fs-package` bundles those claims with provenance and a deterministic content address.
3. `fs-checker` re-verifies the bundle's structural completeness, expected
   root, signature status, and budget pie without pulling in the solver stack.
   Its Phase-0A release API additionally requires caller-supplied authenticators
   for the purpose-bound approval and declared, exact-subject falsifier/source/
   derivation artifacts, plus matching validation anchors. That gate does not
   yet claim Phase-0B risk-matched portfolio coverage, optional-stopping and
   multiplicity control, or adjudicated transitive revocation.
4. `fs-crosswalk` gives the package a standards-facing vocabulary so the same artifact can be discussed as validation metrics, domain of validation, provenance, certified bounds, and content integrity.
5. `fs-ledger` can retain artifacts, operations, events, tune rows, roofline measurements, and lineage so a later report can connect package claims back to the actual run history.

This is why the package/checker/crosswalk layer is useful even before FrankenSim has a polished application: it turns internal numerical claims into an inspectable artifact boundary.

## Reading Paths

Different readers should start in different places.

| Goal | Start here |
|------|------------|
| Understand the architecture | `COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md`, then this README's architecture and crate-map sections |
| Check repository policy | `AGENTS.md`, `docs/CI_GATES.md`, `xtask`, and `constellation.lock` |
| Study numerical kernels | `crates/fs-math`, `crates/fs-la`, `crates/fs-sparse`, `crates/fs-fft`, `crates/fs-ivl`, `crates/fs-cheb` |
| Study geometry | `crates/fs-geom`, `crates/fs-rep-*`, `crates/fs-query`, `crates/fs-topo`, `crates/fs-mesh` |
| Study physics and solvers | `crates/fs-feec`, `crates/fs-cutfem`, `crates/fs-solid`, `crates/fs-material`, `crates/fs-conduction`, `crates/fs-convection`, `crates/fs-airflow`, `crates/fs-solver` |
| Study gradients and optimization | `crates/fs-ad`, `crates/fs-adjoint`, `crates/fs-ascent`, `crates/fs-dfo`, `crates/fs-constraint` |
| Study audit and packaging | `crates/fs-evidence`, `crates/fs-ledger`, `crates/fs-package`, `crates/fs-checker`, `crates/fs-crosswalk` |
| Study the Euler-disc scientific boundary | `crates/fs-euler-disc-e2e/CONTRACT.md`, then its `contract` and `protocol` modules |

## Contracts and Verification

The committed inventory contains 183 `CONTRACT.md` files for 183 `fs-*` crate
directories, including the scene query contract.
The contract count is meant to be checkable, not aspirational.

Existing contracts use these required sections:

- purpose and layer
- public types and semantics
- invariants
- error model
- determinism class
- cancellation behavior
- unsafe boundary
- feature flags
- conformance tests
- no-claim boundaries

Use these commands for local checks:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p xtask -- check-all
```

Use DSR for the project validation path:

```bash
DSR_BIN="$(command -v dsr || printf '%s' /Users/jemanuel/projects/doodlestein_self_releaser/dsr)"
"$DSR_BIN" repos info frankensim
"$DSR_BIN" quality --tool frankensim
```

The current DSR setup is preferred over GitHub Actions for this repository. If a future GitHub workflow appears, do not treat it as authoritative unless `AGENTS.md` and DSR policy are changed first.

## Repository Layout

```text
.
|-- Cargo.toml                         # Workspace manifest
|-- Cargo.lock                         # Committed lockfile
|-- rust-toolchain.toml                # Nightly toolchain and components
|-- crates/                            # Selected entries from 183 fs-* crates
|   |-- fs-qty/                        # Dimensional quantities
|   |-- fs-obs/                        # Structured observability
|   |-- fs-evidence/                   # Evidence and certification wrappers
|   |-- fs-substrate/                  # Hardware/substrate probes
|   |-- fs-simd/                       # SIMD facades and capsules
|   |-- fs-alloc/                      # Aligned arenas and pools
|   |-- fs-exec/                       # Execution context, cancellation, tile work
|   |-- fs-math/                       # Deterministic scalar math
|   |-- fs-la/                         # Dense linear algebra
|   |-- fs-sparse/                     # Sparse formats and solvers
|   |-- fs-fft/                        # FFT and DCT transforms
|   |-- fs-ivl/                        # Certified arithmetic and predicates
|   |-- fs-cheb/                       # Chebyshev functions and collocation
|   |-- fs-rand/                       # Counter-based RNG and QMC
|   |-- fs-ad/                         # Automatic differentiation
|   |-- fs-eproc/                      # E-process inference
|   |-- fs-euler-disc-e2e/             # Euler-disc scientific contract and no-claim boundary
|   |-- fs-geom/                       # Chart/region abstractions
|   |-- fs-rep-sdf/                    # Signed-distance-field charts
|   |-- fs-rep-mesh/                   # Mesh charts and repair
|   |-- fs-rep-frep/                   # F-rep/CSG charts
|   |-- fs-xform/                      # Design parameterizations
|   |-- fs-img/                        # LUMEN image artifact plumbing
|   |-- fs-mesh/                       # Tetrahedralization and remeshing
|   |-- fs-conduction/                 # Steady conduction, contact, and surface radiation
|   |-- fs-convection/                 # Validity-gated heat-transfer correlations
|   |-- fs-airflow/                    # Typed fan curves and uncertain loss networks
|   |-- fs-ledger/                     # Design ledger on FrankenSQLite
|   |-- fs-ir/                         # FrankenScript IR
|   |-- fs-plan/                       # Cost and error planning
|   |-- fs-opt/                        # Optimization problem IR scaffold
|   |-- fs-roofline/                   # Roofline measurement harness
|   `-- fs-vskeleton/                  # Narrow PV vertical skeleton
|-- xtask/                             # Repository policy checks
|-- docs/                              # Conventions, CI/DSR gates, templates
|-- COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md
|                                       # Long-form architecture reference
|-- AGENTS.md                          # Agent operating rules
|-- unsafe-capsules.json               # Registered unsafe capsules
|-- constellation.lock                 # Franken sibling repository pin file
|-- frankensim-source-manifest.json    # Exact structural source/SBOM inventory
`-- frankensim-source-manifest.spdx.json
                                        # Deterministic SPDX 2.3 JSON projection
```

The complete crate list is the `members` array in [Cargo.toml](Cargo.toml). Use `find crates -mindepth 2 -maxdepth 2 -name Cargo.toml` for a filesystem inventory.

## How FrankenSim Compares

| Capability | FrankenSim today | Mature solver stacks | General scientific Python |
|------------|------------------|----------------------|---------------------------|
| End-user simulation app | Not yet | Yes, depending on stack | Usually assembled by user |
| Library substrate | Yes, source workspace | Yes | Yes |
| Determinism and cancellation contracts | Explicit crate contracts | Varies by project | Varies by package |
| Evidence-carrying values | Implemented core wrappers | Usually external/ad hoc | Usually external/ad hoc |
| Geometry representation contracts | Implemented SDF/mesh/NURBS/voxel/F-rep chart layer | Often specialized | Usually library-specific |
| Design ledger | Implemented FrankenSQLite-backed crate | Often separate tooling | Usually separate notebooks/files |
| Roofline measurement | Implemented harness crate | Varies | Usually external tooling |
| Packaged distribution | Not yet | Often yes | Yes |

Use FrankenSim today when you want to work inside a deterministic, evidence-oriented Rust substrate for simulation infrastructure. Use a mature solver stack when you need a ready-made production physics solver or GUI today.

## Troubleshooting

### `failed to load source for dependency asupersync`

FrankenSim uses local path dependencies for the Franken constellation. Keep sibling repositories next to this checkout:

```text
~/projects/frankensim
~/projects/asupersync
~/projects/frankensqlite
```

From a fresh checkout, the supported way to create and verify that layout is:

```bash
cargo run --manifest-path tools/bootstrap/Cargo.toml
```

Then rerun:

```bash
cargo test --workspace
```

### `the option Z is only accepted on the nightly compiler`

Use the pinned nightly toolchain:

```bash
rustup toolchain install nightly
rustup component add rustfmt clippy --toolchain nightly
cargo +nightly test --workspace
```

### `xtask check-deps` rejects a dependency

Runtime dependencies are intentionally restricted to the Franken constellation and workspace crates. Dev-only oracle dependencies may be allowed in test scope, but runtime additions need an architecture decision and matching contract update.

```bash
cargo run -p xtask -- check-deps
```

### `xtask check-contracts` fails

Every `fs-*` crate must ship a `CONTRACT.md` with the required sections. If this check fails, either a new crate was added without a contract or an existing contract lost one of the required sections. Use an existing crate contract as the local template and keep the no-claim boundaries honest.

```bash
cargo run -p xtask -- check-contracts
```

### DSR and local commands disagree

Treat DSR as the project automation source of truth. Local commands are useful for fast iteration; DSR is the lane to cite when reporting repository health.

```bash
DSR_BIN="$(command -v dsr || printf '%s' /Users/jemanuel/projects/doodlestein_self_releaser/dsr)"
"$DSR_BIN" quality --tool frankensim
```

## Limitations

FrankenSim has substantial working code, but it is still early infrastructure.

| Capability | Current state |
|------------|---------------|
| Stable public API | Not promised yet; contracts exist, but APIs may still change |
| End-user CLI/application | A source-built CLI, not a packaged application. `solve`/`run` execute seven stages (import-verify through report) on declared `.fsim` projects, and `run` executes FrankenScript `cooling.*` programs through the same stages; the QoI verdict is Estimated and remains indeterminate while any of its eight budget terms is NO-DATA. `run` on an `(assembly …)` file executes the six-stage durable assembly pipeline (admit through report, Estimated probes, and requirement verdicts from the same eight-term budget with declared `(envelope …)` half-widths) and `explain` shows its receipts. `lineage`, `replay-audit`, `package --coverage`, `mesh export` and `table export` read retained ledgers without re-running physics. `study` runs the scalar thermal and 2-D elasticity studies. `cooling-network*` are experimental JSON workflows on hand-authored tet solids without geometry import or a ledger; `cooling-cht` is an experimental JSON workflow for voxel conjugate heat transfer on uniform or graded Cartesian grids (finite-volume SIMPLEC airflow, steady or unsteady (BDF2), forced or Boussinesq natural convection with openings, optional LVEL algebraic turbulence, boundary and internal fans with curves, grilles and porous blocks, JEDEC two-resistor compact components, gray surface-to-surface and surroundings radiation, and one conservative energy equation over fluid and solids, plus parametric plate-fin heatsinks, grid-search design studies over any scene value, and three-grid convergence studies with Richardson extrapolation and GCI bands; see `examples/cooling-cht/`) |
| crates.io distribution | Not published |
| GitHub Actions | Not authoritative for this repo; use DSR |
| Full multiphysics solver suite | Not complete in the current workspace. The only production-grade 3-D solver is steady conduction; the nonlinear solid and fluid solvers are 2-D on fixture meshes. Retired from v1 by owner decision on 2026-09-01 (bead frankensim-rc-root-q61wp.25), each retained as an `[M]` deferred epic: IGA Kirchhoff–Love shells (.40), turbulence on a mesh (.41), compressible flow (.42), FMM-accelerated VPM (.43). Transient coupled assemblies execute on the `fs-system` composition kernel (`40` declarative `.fsim` files in `examples/assemblies/`, including 2-D/reduced fixtures such as `turek_hron_fsi.fsim`, `luikov_conjugate_plate.fsim`, `pires_fonseca_laminar_fin_cht.fsim`, `neumann_stefan_melting_front.fsim`, `fuel_pin_reactivity_step.fsim`, and `fuel_pin_fe_centreline.fsim`), while the steady conduction ↔ 1-D air-path exchange is registered at `L1`/`L2` and general 3-D nonlinear FSI/CFD is absent. Separately, `fs-lbm::conjugate` carries an experimental 3-D voxel conjugate-heat-transfer path (`cooling-cht`, finite-volume SIMPLEC airflow with LVEL algebraic turbulence, Boussinesq buoyancy, fans and resistances, and a conservative energy equation; measured fixture bands in `crates/fs-lbm/CONTRACT.md`) whose CLI verb holds the registry's one `L4` claim (`cli.cooling-cht`), validated only for laminar flat-strip aluminum fins (Re 820–2000) and unvalidated outside that domain |
| Surface radiation | `fs-conduction` now admits card-backed hemispherical-total emissivity, builds a validity-bounded `4 ε σ T_mean³` surface-to-ambient Robin row while reporting its pointwise discrepancy from the full `T⁴` law, validates closed-enclosure view-factor row sums and area-weighted reciprocity, solves deterministic gray-diffuse radiosity, and couples one uniform frozen flux per named P1 trace through a declared outer fixed point. The crate does not generate view factors or QMC rays, validate an external generator, model participating media or spectral/specular/semitransparent surfaces, support spatially varying emissivity/trace flux, add radiation atop an occupied boundary row, propagate a nonlinear uncertainty certificate, expose a radiation adjoint, or carry retained-corpus/L4 authority |
| Convection correlations | `fs-convection` implements 12 sourced analytic or empirical relations with machine-readable domains and structured refusal, plus a tested Robin seam into `fs-conduction`. One card manually encodes a narrow Shah-London developing-rectangular Table 52 slice and labels its lower-`Gz` limit bridge as an engineering interpolation. Its empirical discrepancy bands are declared engineering allowances rather than source-published confidence intervals; a broader source-table corpus, automatic model selection/blending, interrupted-fin and array-interference cards, conjugate CFD, experimental validation, and a registered maturity claim remain absent |
| Enclosure airflow | `fs-airflow` validates monotone typed fan curves, bounds fan-law speed scaling, composes quadratic series/parallel losses with a mandatory explicit leakage branch, certifies the unique nominal-model operating root with `fs-ivl`, and hands evidence-bearing branch velocities/Reynolds inputs to `fs-convection`. Its retained tests use synthetic fixtures: no manufacturer curve/tolerance corpus, unequal parallel-fan model, installation-effects model, CFD comparison, experimental validation, or registered maturity claim exists |
| Neural representations | `fs-rep-neural` exists as a first-class crate, but its current work is experimental/in flight and has no registered capability-maturity claim |
| Design ledger | The L3 registry entry covers artifact storage, lineage and time travel. `xtask check-maturity` checks whether the ledger receipt still covers the current source. |
| Browser flagships | Source surfaces exist and build; the registry holds the capability at L1 because three campaign tests (grammarforge, sensorforge and trusspath defaults; bead frankensim-vxnd3) are red |
| Randomized NLA golden sentinel | Resolved: `rand_nla_golden_hash` is deliberately recorded (`0xeef1_0550_7daf_c0d5`) and verified identical on arm64 and x86-64 in both debug and release, after fixing a build-mode-dependent `powi` fixture; the workspace-wide `powi` sweep is tracked in bead `frankensim-powi-build-mode-determinism-4xnt` |
| Ascent golden sentinels | Updated: the trajectory golden constant in `crates/fs-ascent/tests/ascent_battery.rs` was re-frozen to `0x7298_6dd8_f780_9f57` (bead `frankensim-46p1j`, commit `835fde4967`) after `trust::engine::range::to_boundary` switched to double-double (`Dd`) arithmetic and the rationalized root `gap / (root + bb)` (Stage 1 L-BFGS `0x7b53de8be037b1f6` and Stage 3 Riemannian L-BFGS unchanged; only Stage 2 trust-region boundary step changed); the Pareto golden constant remains `0x301b_04df_db91_3965`. The earlier four cross-ISA receipts archived at `crates/fs-ascent/tests/receipts/ascent_golden_{x86_64,aarch64}_{debug,release}.json` were recorded prior to the `Dd` boundary-step change (bead `frankensim-ascent-golden-requalify-o6bne`) |
| Long-running stability fixtures | Some structural stability and snap-through tests are active proof lanes and may need targeted runtime/threshold work rather than being treated as cheap smoke tests |
| Production validation corpus | Partial, not production-ready. `fs-vvreg` registers 20 Level-A thermal formula/order definitions, four external thermal Level-B cross-code references plus one synthetic Level-B CHT fixture, and six retained Level-C published-experiment records (the Martin-Moyce 1952 digitized curve, three published electronics-cooling records, the Atkins 1964 contact-conductance runs and the Olson-Hazell 1977 panel modes). `fs-conduction` resolves eight analytic rows, including pole-free spherical-shell and matching-P1 two-slab contact cases, plus seven MMS rows (four P1 primal, one P1 adjoint, one P2 primal, and one P2 adjoint) while executing its tests; both P2 ladders use the high-order FEEC tetrahedral kernel. The infinite-parallel-plate view-factor row remains reference-only because the current constructor stores `F12 = F21 = 1` literally rather than computing visibility from geometry. `fs-convection` resolves the two circular-duct Nusselt limits; `fs-time` resolves the normalized small-Biot lumped decay through dense and operator-backed first-order generalized-alpha paths. The complete crosswalks therefore bind 18 of 20 Level-A rows and preserve the view-factor row as an explicit gap. The fourth primal P1 MMS binding combines a rotated orthotropic frame, three distinct linear `k_i(T)` laws, the full chain-rule manufactured source, and nonlinear iteration; it is observed-order evidence on the declared mesh ladder, not a universal convergence proof. The P1 heat-adjoint binding solves a quartic manufactured dual through `fs-adjoint`, checks the discrete primal/dual identity on every rung, and gates its L2 order; it is not a goal-oriented error bound. The P2 primal binding runs the existing `fs_feec` order-2 simplex stiffness/load/L2 path for a constant-isotropic homogeneous-Dirichlet fixture. The P2 heat-adjoint binding solves the manufactured dual through the same high-order operator and `fs-adjoint`, then checks the discrete primal/dual identity on every rung. Neither P2 binding turns the P1 `fs-conduction` material/boundary frontend into a general P2 thermal frontend, supplies a P2 design-gradient pullback, or establishes a DWR estimate. These are test-time crosswalks, not retained corpus receipts: solver/model envelopes remain distinct from the catalog's formula-reproduction tolerances, no ladder or machine fingerprint is persisted into `fs-vvreg`, and registry queries remain `Estimated` with numerical `NoClaim`. The contact binding is limited to exact duplicated matching-P1 traces and retains an ordered material-card/property receipt in the solve report; it has no nonmatching/mortar projection, variable contact law, scenario-object auto-lowering, or retained registry authority. The radiation battery proves gray-diffuse algebra for an admitted matrix, an unequal-area enclosure closure, and a coupled closed-form heat balance; it does not implement a view-factor formula, establish a geometry/QMC generator, carry a radiation-dominated retained corpus case, provide nonlinear uncertainty authority, or confer L4 validation. The lumped binding proves only the normalized scalar ODE under the catalog's applicability context, not a spatial transient-conduction model. The external Level-C row is derived-only and still lacks original raw records, instrument/calibration/placement authority, acquisition conditions/date, replayable digitization lineage, resolved redistribution terms, and a defensible scalar acceptance envelope. No capability may infer L4 from registration or these test bindings alone |
| Performance claims | Must be backed by `fs-roofline`/ledger evidence; do not infer claims from architecture text alone |
| GPU/accelerator execution | Not implemented. A code-derived `[M]` pilot doctrine, quantitative profiling falsifier, candidate list, and existing-versus-new backend evidence map now exist; they do not admit a runtime, run a device kernel, or establish speedup, energy savings, equivalence, or production fitness |

The long-form architecture reference remains in `COMPREHENSIVE_PLAN_FOR_FRANKENSIM.md`, but this README describes the code that is already present in the repository.

## FAQ

### Is FrankenSim usable today?

Yes, as a Rust workspace and simulation library. The registry lists three L3
workflows (thermal conduction, the design ledger and declarative assemblies)
and one L4 capability (`cli.cooling-cht` on laminar flat-strip aluminum fins
over its stated domain). No capability has reached L5. Run
`cargo run -p xtask -- check-maturity` before relying on the recorded levels.
A stale receipt describes an earlier revision.

### What should I run first?

Start with the workspace tests and policy checks:

```bash
cargo test --workspace
cargo run -p xtask -- check-all
```

For the project validation lane, use:

```bash
DSR_BIN="$(command -v dsr || printf '%s' /Users/jemanuel/projects/doodlestein_self_releaser/dsr)"
"$DSR_BIN" quality --tool frankensim
```

### Why nightly Rust?

The repository pins nightly in `rust-toolchain.toml` for Rust 2024 plus narrow nightly features documented in the repo, including const-generic dimension arithmetic and optional portable-SIMD experiments. Most code is written so future de-nightlying should be localized rather than a rewrite.

### Why are local Franken dependencies required?

The workspace intentionally depends on other Franken projects by path for runtime pieces such as `asupersync` and `frankensqlite`. `xtask check-constellation` and `constellation.lock` make that relationship explicit.

### Are the crate contracts normative?

Yes. Existing `CONTRACT.md` files are part of how the workspace communicates implemented behavior. If code and contract disagree, that is a bug to resolve, not a documentation detail to ignore.

### Should I use GitHub Actions?

No. Use DSR for this repository unless the repository policy changes. GitHub Actions may be absent, stale, or non-authoritative.

## About Contributions

Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Codex or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.

## License

FrankenSim is licensed under the MIT License with the repository's Anthropic/OpenAI rider. See [LICENSE](LICENSE) for the exact terms.
