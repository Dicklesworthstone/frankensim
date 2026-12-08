# Integration-Test Binary Consolidation (Bead `frankensim-rc-1109-root-3gc12.10.2`)

This document records the area-level integration-test consolidation across all six target crates (`fs-flux`, `fs-material`, `fs-solid`, `fs-couple`, `fs-render`, and `fs-lbm`), together with measured BEFORE/AFTER build metrics and the old-to-new test name map in [`docs/test_binary_map.json`](./test_binary_map.json).

## Pattern

Each consolidated crate sets `autotests = false` in its `Cargo.toml` and declares one explicit `[[test]]` target per logical area pointing to `tests/<area>/main.rs`, which includes the existing integration-test files in place via `#[path = "../<file>.rs"] mod <file>;`.

- **Zero file deletions** (`AGENTS.md` RULE 1): every original `tests/*.rs` and `tests/legacy/*.rs` file stays at its tracked path, preserving all maturity/schema/claim file-path references.
- **Stable test names**: every consolidated test maps deterministically from `<old_binary>::<test>` to `<area>::<old_binary>::<test>` (standalone `#[global_allocator]` and single-file feature-gated targets keep their original target names). The complete machine-readable mapping is published in [`docs/test_binary_map.json`](./test_binary_map.json).
- **Feature gates preserved**: every feature-gated target retains its exact `required-features` in `Cargo.toml`, and previously un-gated `#![cfg(feature = "...")]` files in `fs-flux` and `fs-material` now declare explicit `required-features` so `scripts/ci/quality_lanes.sh` discovers them automatically without compiling empty 0-test binaries under default features.

## Measured Results (macOS aarch64, pinned `nightly-2026-07-06`, `--locked --offline`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_TEST_DEBUG=0`)

| Crate | Default binaries (BEFORE -> AFTER) | Total binaries incl. optional features | Mapped default tests (1-to-1) | Fresh `--no-run` wall (BEFORE -> AFTER) | Peak RSS (BEFORE -> AFTER) |
| --- | --- | --- | --- | --- | --- |
| `fs-flux` | 22 -> 3 (-86.4%) | 24 -> 6 (-75.0%) | 473 / 473 (472 passed, 0 failed; run wall 101.49 s -> 95.02 s) | 77.47 s -> 21.68 s (3.57x faster, `-j 2`) | 4.19 -> 2.75 GiB |
| `fs-material` | 368 -> 10 (-97.3%) | 368 -> 12 (-96.7%) | 2,994 / 2,994 (`--all-features`: 3,044 across 12 bins) | 255.06 s* -> 71.90 s (3.55x faster, `-j 2`) | 11.53 -> 3.38 GiB |
| `fs-solid` | 291 -> 10 (-96.6%) | 294 -> 13 (-95.6%) | 2,447 / 2,447 (`--all-features` 3 feature targets compiled clean) | 302.82 s -> 80.59 s (3.76x faster, `-j 2`) | 3.10 -> 3.24 GiB |
| `fs-couple` | 553 -> 14 (-97.5%) | **568 -> 19 (-96.7%, `< 20`)** | 6,690 / 6,690 (all 5 optional-feature targets compiled clean) | 1,153.28 s (19.22 min, `-j 2`) -> individual max 260.3 s (`-j 1`); disk 7.86 -> 4.69 GiB (-40.3%) | <= 8.03 GiB single-binary max (`-j 1`) |
| `fs-render` | 14 -> 2 (-85.7%) | 34 -> 11 (-67.6%) | 203 / 203 (`render_core` 23/23 PASS; `--no-default-features` & `--all-features` check clean in 78 s) | AFTER: 68.16 s (`-j 2`, `DEBUG=0`, incl. `fs-lbm` dev-dep) | AFTER: 3.36 GiB |
| `fs-lbm` | 174 -> 8 (-95.4%) | 176 -> 12 (-93.2%) | 1,658 / 1,658 (`lbm_core_boundaries lbm::` 30/30 + `conjugate::natural_convection` PASS; `--all-features` check clean in 207.36 s) | AFTER: 145.50 s (`-j 2`, `DEBUG=0`) | AFTER: 3.91 GiB default / 5.95 GiB `--all-features` |
| **Combined (all 6 crates)** | **1,422 -> 47 (-96.7%)** | **1,464 -> 73 (-95.0%)** | **14,465 / 14,465 exact 1-to-1** | **-1,375 default links (-1,391 total links)** | **<= 8.03 GiB (`DEBUG=0`)** |

\* `fs-material` BEFORE wall of 255.06 s already benefited from partial caching from an earlier `-j 4` attempt aborted by a 12 GiB RSS guard; full cold BEFORE wall was ~380 s+.

## `fs-couple` Area Inventory (19 total binaries: 14 default + 5 feature-gated)

- **Default area binaries (10)**: `acoustics_wind_flue` (62 modules, 793 tests), `adhesive_contact_friction` (66 modules, 719 tests), `conduction_enthalpy_area` (10 modules, 210 tests), `coupled_misc` (87 modules, 733 tests), `electrothermal_circuits` (36 modules, 418 tests), `fluids_radiation_render` (56 modules, 361 tests), `legacy_regression` (91 legacy modules, 1,380 tests), `modal_coupled` (62 modules, 561 tests), `strings_plates_percussion` (37 modules, 746 tests), `structural_frames_solids` (42 modules, 755 tests).
- **Default standalone `#[global_allocator]` binaries (4)**: `drum_strike_graph`, `moving_monopole_no_alloc`, `prepared_nonlinear_plate`, `render_no_alloc`.
- **Optional-feature binaries (5)**: `impact_graph` (`kernel`, standalone `#[global_allocator]`), `legacy_superfluid` (`superfluid`, 8 modules), `legacy_cavitation` (`cavitation`, 3 modules), `legacy_stokes_motion` (`experimental-stokes-motion`, 2 modules), `caloric_bubble` (`caloric-cavitation`, 1 module).

## `fs-render` and `fs-lbm` Area Inventories (Wave 5)

- **`fs-render` (11 total binaries: 2 default + 9 optional-feature)**:
  - Default (2): `render_core` (3 modules, 23 tests, passes under `--no-default-features`), `render_charts` (`chart-backends`, 4 modules, 180 tests).
  - Optional-feature area binaries (4): `render_tracer` (`tracer`, 9 modules), `render_sequential_optics` (`tracer`, 6 modules), `render_photometry` (`photometry`, 5 modules), `render_tracer_volumes` (`tracer` + `volumes`, 2 modules).
  - Standalone distinct-feature targets (5): `volumes_battery`, `diff_battery`, `free_surface`, `material_geometry`, `optical_heating`.
- **`fs-lbm` (12 total binaries: 8 default + 4 optional-feature)**:
  - Default (8): `lbm_core_boundaries` (23 modules, 218 tests), `lbm_d3q_lattice3` (27 modules, 305 tests), `lbm_bodies_kinematics` (28 modules, 212 tests), `lbm_lubrication_films` (16 modules, 102 tests), `lbm_thermal_tensor` (25 modules, 228 tests), `lbm_electric_magnetic` (10 modules, 80 tests), `lbm_material_bulk` (23 modules, 245 tests), `lbm_material_freesurface` (5 modules, 268 tests).
  - Optional-feature binaries (4): `lbm_enthalpy_coupling` (`enthalpy-coupling`, 16 modules) plus standalone `hood_capture_3d` (`hood-lbm`), `joule_enthalpy_implicit` (`implicit-enthalpy-coupling`), and `boundary_mann_inflow` (`turbulent-inflow`).

## CI & Script Callers Updated

All `--test` callers for all six consolidated crates were updated to target the area binary with explicit `<module>::` filters and verified non-zero against the AFTER inventory:
- `.github/workflows/cooling-design.yml`
- `.github/workflows/instrument-materials.yml`
- `.github/workflows/material-inertia.yml`
- `.github/workflows/percussion-physics.yml`
- `.github/workflows/shared-thermal.yml`
- `scripts/e2e/irp_s0_materials.sh`
- `scripts/e2e/music/bar_s1.sh`
- `scripts/e2e/music/lbm_qualification.sh`

## Landing Note (`doc-facts-inventory.json`)

Adding the `tests/<area>/main.rs` entrypoints adds 53 tracked `.rs` files under `crates/fs-*/tests/`. Run `cargo run -p xtask -- generate-doc-facts` when landing this series on `main` so `doc-facts-inventory.json` and `README.md` inventory counts stay in sync with `check-docs`.
