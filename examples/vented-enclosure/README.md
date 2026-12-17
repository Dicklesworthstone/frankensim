# Corpus body: a vented enclosure with an interior cavity

A 60 × 40 × 30 mm aluminium enclosure with 5 mm walls (`50 × 30 × 20 mm`
interior void) and a `12 × 20 mm` full-height slot vent cut through the
`x = 60 mm` wall, dissipating 5 W and cooled on every face (outer, interior
cavity, and vent tunnel walls) by a declared `h = 10 W/(m²·K)` to `293.15 K`.

This is the tracked product-path counterpart of
`crates/fs-mesh/tests/body_corpus.rs::vented_enclosure()` (bead `q61wp.53`):
the through-vent connects the interior cavity to the outside so nothing is a
sealed void and every wall is a thin 5 mm solid feature between two constraint
surfaces.

```bash
python3 examples/vented-enclosure/generate_vented_enclosure_stl.py examples/vented-enclosure/vented-enclosure.stl
cargo run -p fs-cli --bin frankensim -- --json validate examples/vented-enclosure/vented-enclosure.fsim
```

The generator emits both boxes on one shared breakpoint grid (188 triangles,
zero T-junctions) and asserts manifold closure, consistent outward normals,
analytic solid volume `40.8 cm³` (`4.08e-5 m³`), analytic surface area
`16840 mm²` (`1.684e-2 m²`, cavity and vent walls included), and Euler
characteristic 2.

## Exact energy-balance check

At steady state all 5 W leave by uniform convection `h = 10 W/(m²·K)`, so the
area-weighted mean surface temperature over `skin` is exactly:

`293.15 + 5.0 / (10.0 * 1.684e-2) = 322.84121140 K`.

If the interior cavity were lost (solid 60 × 40 × 30 mm box, `A = 10800 mm²`),
the mean would jump to `339.4463 K` (+16.6 K); if only the vent tunnel walls
were dropped (`A = 16520 mm²`), it would shift by +0.58 K. Changing the
generator without updating the pinned `source-hash` (`36f14041f1f22174`)
refuses at `import` with `cli-import-source-hash-mismatch`.
