# Corpus body: a two-region PCB slab with a declared contact joint

A 40 × 30 mm two-layer PCB stack consisting of a 3.2 mm substrate slab
(`z ∈ [0, 3.2] mm`) and a 1.6 mm thermal spreader (`z ∈ [3.2, 4.8] mm`) meeting
on a matching 12 cm² (`1.2e-3 m²`) contact interface at `z = 3.2 mm` (bead
`q61wp.53`).

```bash
python3 examples/pcb-slab/generate_pcb_slab_stl.py \
  examples/pcb-slab/pcb-substrate.stl examples/pcb-slab/pcb-spreader.stl
cargo run -p fs-cli --bin frankensim -- --json import \
  examples/pcb-slab/pcb-slab.fsim \
  examples/pcb-slab/pcb-substrate.stl examples/pcb-slab/pcb-spreader.stl \
  "${WORK}/pcb.db" --unit m --max-hole-edges 0
cargo run -p fs-cli --bin frankensim -- --json solve \
  examples/pcb-slab/pcb-slab.fsim "${WORK}/pcb.db" \
  --materials data/reference-project/aa6061.fsmcdpk \
  --interfaces examples/contact-pair/cold-hot.fsintpk
```

The generator subdivides both layers on one shared `4 × 3` grid (`10 × 10 mm`
tiles, aspect ratio `<= 6.25:1`) and asserts manifold closure, Euler
characteristic 2, exact analytic volumes (`3.840e-6 m³` substrate,
`1.920e-6 m³` spreader), exact surface areas (`2.848e-3 m²` substrate,
`2.624e-3 m²` spreader), and exact 24-triangle coincidence on `z = 3.2 mm`.

## Exact conservation and contact-jump check

The spreader dissipates `0.12 W` with adiabatic outer faces (`outward-flux = 0`)
and the substrate exterior is held at `293.15 K`. All `0.12 W` must cross the
`1.2e-3 m²` contact plane (`R'' = 0.1 m²·K/W` from `cold-hot.fsintpk`, fixture
card data), fixing independently of the mesh:

- `heat_rate_a_to_b_w = -0.12 W` (spreader → substrate is negative in `a→b`),
- `mean_jump_k = -0.12 * 0.1 / 1.2e-3 = -10.0 K`.

`frankensim explain <run> "${WORK}/pcb.db"` and the report say it in words:
`joint substrate-spreader-joint: 10 K between its two faces, with 0.12 W through
it`.

Swapping the two STL sources at `import` refuses on the pinned `source-hash`
values (`d9cac1b46d41ac6e` / `9a20a8eb8b6885d2`) with
`cli-import-source-hash-mismatch`.
