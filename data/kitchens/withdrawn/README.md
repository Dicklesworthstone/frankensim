# Withdrawn grade receipts

Every file listed here was committed as a kitchen grade receipt (`frankensim-kitchen-grade-receipt-v1`),
but no grade run produced it. The family receipts name a placeholder host (`wave1-oracle-verification-host`,
`wave2a-oracle-verification-host`, `wave2b-oracle-verification-host`, `PENDING_CENTRAL_RCH_HOST`), and their
errors, rulers and null-baseline errors are round numbers written by hand: no model run computed them against
a measured reference. The KQ3 surge receipt was computed, but from a fixture written in code
(`canonical_tuesday_surge_fixture`) whose "held-out day" and site are invented; it is not an observation of
a kitchen.

The two `frontier_3d_refusal_bands` files (withdrawn 2026-12-21) say `refusal-band-calibrated`, but their numbers
were typed into `kitchen_wave4_portability.rs` and their host is `PENDING_CENTRAL_RCH_MEASUREMENT`. The command
`kitchen-wave4 refusal-bands` now runs the 3-D porous slab sweep and reads the edge from its output. It prints
"not calibrated" for the microwave cavity, because that sweep assumes its edge (`L_edge / D_p` = 4.0) instead of
finding it.

They are kept here, byte for byte, so the history is easy to read. Nothing reads this folder. With them
gone from `data/kitchens/grades/`, `data/kitchens/wave2b/grades/` and `data/kitchens/wave2c/`, a family is
ungraded until `kitchengrade` runs its model against a published measured reference and writes the sealed
line itself. The ledgers written that way hold one line per graded scenario; where one replaces a
withdrawn file it sits at that file's path (the table below). Under `data/kitchens/grades/`:

- `gas-ranges-and-woks/receipt.jsonl` and `electric-and-induction-ranges/receipt.jsonl`: ASTM F1521
  water heat-up on a gas open-top burner and an induction hob (one line each);
- `commercial-deep-fryers/receipt.jsonl`: ASTM F1361 preheat, idle energy rate and heavy load (three
  lines);
- `griddles-charbroilers-and-salamanders/receipt.jsonl`: ASTM F1275 heavy load (one line);
- `commercial-ovens-and-steamers/receipt.jsonl`: ASTM F1496 convection-oven heavy load and ASTM F2861
  combination-oven heavy loads in convection and in steam (three lines);
- `exhaust-hoods-makeup-air-and-hvac/receipt.jsonl`: ASTM F1704 capture-and-containment exhaust rates
  over three idling appliances (three lines);
- `hot-holding-cabinets-and-cambros/receipt.jsonl`: ASTM F2140 preheat and idle energy rate of two
  cabinets (four lines);
- `cold-chain-walkins-blast-chillers-and-ice-machines/receipt.jsonl`: 3 in pans of tomato sauce cooled
  in a walk-in refrigerator, a walk-in freezer and an ice bath (Food Protection Trends 2013; three
  lines).

`tools/kitchengrade/tests/committed_receipts.rs` re-grades every line byte for byte from the request it
names, under `data/kitchens/references/<reference>/requests/`.

The proposed claims patches (`wave1_claims_patch.json`, `wave2a_claims_patch.json`,
`wave2b_claims_patch.json`, `wave2c_claims_patch.json`) were never applied to `kitchen-claims.json`; each
says it must not be applied until a real build-host run. They stay where they are and stay unapplied.

| Was | Family | Lines | Why withdrawn |
|---|---|---|---|
| `grades/boiling-pots-tilt-skillets-and-kettles/receipt.jsonl` | boiling-pots-tilt-skillets-and-kettles | 1 | placeholder host wave2a-oracle-verification-host |
| `grades/cold-chain-walkins-blast-chillers-and-ice-machines/receipt.jsonl` | cold-chain-walkins-blast-chillers-and-ice-machines | 1 | placeholder host wave1-oracle-verification-host |
| `grades/commercial-air-fryers/receipt.jsonl` | commercial-air-fryers | 1 | placeholder host wave1-oracle-verification-host |
| `grades/commercial-deep-fryers/receipt.jsonl` | commercial-deep-fryers | 1 | placeholder host wave2a-oracle-verification-host |
| `grades/conveyor-and-popup-toasters/receipt.jsonl` | conveyor-and-popup-toasters | 1 | placeholder host wave1-oracle-verification-host |
| `grades/dish-pit-booster-heater-and-warewasher-load/receipt.jsonl` | dish-pit-booster-heater-and-warewasher-load | 1 | placeholder host wave1-oracle-verification-host |
| `grades/electric-and-induction-ranges/receipt.jsonl` | electric-and-induction-ranges | 1 | placeholder host wave1-oracle-verification-host |
| `grades/frontier_3d_refusal_bands.json` | frontier-3d-refusal-km1-2-porous, frontier-3d-refusal-km3-2-cavity-maxwell | 157 | typed numbers, no sweep behind them |
| `grades/frontier_3d_refusal_bands.jsonl` | frontier-3d-refusal-km1-2-porous, frontier-3d-refusal-km3-2-cavity-maxwell | 2 | typed numbers, placeholder host PENDING_CENTRAL_RCH_MEASUREMENT |
| `grades/frying-pans-and-searing/receipt.jsonl` | frying-pans-and-searing | 1 | placeholder host wave2a-oracle-verification-host |
| `grades/gas-ranges-and-woks/receipt.jsonl` | gas-ranges-and-woks | 1 | placeholder host wave1-oracle-verification-host |
| `grades/griddles-charbroilers-and-salamanders/receipt.jsonl` | griddles-charbroilers-and-salamanders | 1 | placeholder host wave2a-oracle-verification-host |
| `grades/hot-holding-cabinets-and-cambros/receipt.jsonl` | hot-holding-cabinets-and-cambros | 1 | placeholder host wave1-oracle-verification-host |
| `grades/kq3_tuesday_surge_receipt.jsonl` | kq3-unseen-live-kitchen-parity | 1 | built from a code fixture |
| `grades/overhead-ir-heat-lamps/receipt.jsonl` | overhead-ir-heat-lamps | 1 | placeholder host wave1-oracle-verification-host |
| `grades/sous-vide-immersion-circulators/receipt.jsonl` | sous-vide-immersion-circulators | 1 | placeholder host wave1-oracle-verification-host |
| `grades/wave2a_induct_receipt.jsonl` | electric-and-induction-ranges | 1 | placeholder host wave2a-oracle-verification-host |
| `grades/wine-deglazing-and-pan-sauces/receipt.jsonl` | wine-deglazing-and-pan-sauces | 1 | placeholder host wave2a-oracle-verification-host |
| `wave2b/grades/air-fryer-v2/receipt.jsonl` | air-fryer-v2 | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/baking-and-cold-retarding/receipt.jsonl` | baking-and-cold-retarding | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/combi-ovens/receipt.jsonl` | combi-ovens | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/commercial-microwaves/receipt.jsonl` | commercial-microwaves | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/conveyor-toaster-v2/receipt.jsonl` | conveyor-toaster-v2 | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/insulated-carrier-crispness-v2/receipt.jsonl` | insulated-carrier-crispness-v2 | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/sous-vide-v2-hydrolysis/receipt.jsonl` | sous-vide-v2-hydrolysis | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2b/grades/walkin-v2-preos-ice/receipt.jsonl` | walkin-v2-preos-ice | 1 | placeholder host wave2b-oracle-verification-host |
| `wave2c/receipt.jsonl` | knives-slicers-graters-and-food-processors | 4 | placeholder host PENDING_CENTRAL_RCH_HOST |
