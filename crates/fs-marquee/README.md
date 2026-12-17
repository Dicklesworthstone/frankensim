# fs-marquee

Marquee topology-optimization runner and CLI binaries for FrankenSim (Layer L6).

`fs-marquee` ships with the `marquee` feature enabled by default (`default = ["marquee"]`) and exposes:

- **`fs-marquee`** (`src/main.rs`): deterministic CLI for the normalized raw-SDF thermal-compliance study (`PlateWithHoles` on CutFEM + self-adjoint shape gradient + Armijo backtracking + composed DWR/algebraic error ledger + BLAKE3 trace hash replay).
- **`fs-marquee-elasticity`** (`src/bin/elasticity.rs`), **`fs-marquee-elasticity-robust`**, **`fs-marquee-elasticity-stress`**, and **`fs-marquee-elasticity-robust-stress`**: guarded 2-D CutFEM elasticity level-set / projected topology-optimization binaries (including checkpoint/resume, multi-load, protected design regions, and stress-restoration modes).

The 3-D adaptive CutFEM elasticity marquee pipeline with zero body-fitted remeshing, 3-D topology/thickness witnesses, and Addendum Proposal D's Goodhart endpoint falsification guard lives in `fs-topopt::sdf3::marquee` (under `--features cutfem-marquee`).

## Quickstart (fixture scale, deterministic)

Admit a study without solving a PDE (pre-allocation budget and Five-Explicits admission):

```bash
cargo run --locked --offline -p fs-marquee --bin fs-marquee -- \
  check --units normalized --model-version 1 \
  --hole 0.35,0.5,0.09 --hole 0.65,0.5,0.09 \
  --level 4 --steps 4 --step-size 0.5 \
  --area 0.95 --r-min 0.03 --r-max 0.12 \
  --max-base-cells 256 --max-evaluations 40
```

Run the study and emit deterministic JSONL + BLAKE3 `trace_hash`:

```bash
cargo run --locked --offline -p fs-marquee --bin fs-marquee -- \
  run --units normalized --model-version 1 \
  --hole 0.35,0.5,0.09 --hole 0.65,0.5,0.09 \
  --level 4 --steps 4 --step-size 0.5 \
  --area 0.95 --r-min 0.03 --r-max 0.12 \
  --max-base-cells 256 --max-evaluations 40
```

Replay bit-identically by passing `--expect-trace <64-hex-trace-hash>` (exit code `5` on mismatch).

Run the smoke/falsifier/CLI test suites:

```bash
cargo test --locked --offline -p fs-marquee --test marquee --test cli --test study
```

Disable the smoke runner explicitly with `--no-default-features` for a status-only build (`MarqueeStatus::Disabled`).

## Explicit No-Claim Boundaries

- `fs-marquee` runs a normalized, deterministic, RNG-free Poisson model; outputs carry `evidence: "estimated"` and are not SI-calibrated physical validation.
- The `fs-marquee-elasticity*` binaries run 2-D plane-strain numerical studies (`three_dimensional: false`, `physical_validation: false`, `global_optimum: false`).
- Full-resolution nightly golden ledgers remain tracked separately from the smoke-tier runner.
