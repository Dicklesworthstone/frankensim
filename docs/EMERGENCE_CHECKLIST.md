# Emergence Checklist for New Devices and Demos

Every application, benchmark, instrument, or demo in FrankenSim is governed by **Operating Rule 2 (Behaviour is computed, never put in)**:

> Behaviour comes from conservation laws and interface laws acting on a described assembly of parts and cards. No rate, amplitude, threshold, event time, or loss is chosen from the expected result.

Use this checklist whenever adding a new `.fsim` assembly, benchmark, or interactive browser demo.

---

## 1. What Must Come From Cards and Geometry (Never Hard-Coded)

Every physical parameter in a device must trace to one of two explicit sources recorded in the lowering provenance receipt:

1. **Geometry (`:geometry`)**: volumes, cross-sectional areas, moments of inertia (`I = m (lx^2 + ly^2)/12`), bore areas (`pi r^2`), spiral hairspring stiffness factor (`E b t^3 / (12 L)`), wetted shear areas, clearances, lever arms, tooth ratios (`z_driven / z_driver`).
2. **Cited Material & Interface Cards (`--materials *.fsmcdpk`, `--interfaces *.fsintpk`)**: densities, elastic moduli, specific heat capacities, thermal conductivities, dynamic/kinematic viscosities `mu(T)`, electrical resistivities `rho(T)`, friction coefficients `mu(T, N, v)`, contact conductances, NASA-9 gas enthalpy curves, and viscoelastic Prony series.

**Rules for cards and parameters:**
- If a parameter is **fitted** rather than directly measured or derived, it must be explicitly labeled as fitted with its source on the card itself—never smuggled into an assembly or demo script as a magic constant.
- If a card does not cover the live operating temperature, pressure, or speed, the owner **must refuse loudly** rather than silently clamping or extrapolating.
- A browser demo or app describes the device, passes inputs to `fs-runtime` / `fs-runtime-wasm`, steps the engine, and reads probes. Do not write a bespoke JS/TS or Rust integration loop inside `apps/`. If a page integrates nothing, label it honestly as a **kinematic illustration** and do not cite physics crates it does not call.

---

## 2. Writing a Test for a Quantity That Was Never Entered

Every new device or demo must have **at least one automated test asserting an emergent physical quantity that was never an input** to the `.fsim` file, card, or code.

Examples of genuine emergent tests in the tracked gallery:

| Assembly | What was entered | Emergent quantity tested (never entered!) |
| --- | --- | --- |
| [`pocket_watch_escapement.fsim`](../examples/assemblies/pocket_watch_escapement.fsim) | Balance box dims + music-wire card + 12-turn hairspring geometry + Shell S2 oil card + Bougoffa 2024 pallet friction card + 25 uN*m mainspring torque | Steady-state amplitude (`1.580 rad` vs `1.574 rad` closed form), **negative Airy rate shift** (`3.363 Hz` vs free `3.378 Hz`), and thermal sensitivity (amplitude drops at `473 K` hot pallet & `293 K` cold oil) |
| [`gas_piston.fsim`](../examples/assemblies/gas_piston.fsim) | Steel box + N2 NASA-9 card + cylinder dims + explicit ambient pressure force | Ruchardt adiabatic oscillation frequency `f = (1/2pi) sqrt(gamma p0 A^2 / (m V0))` and peak adiabatic compression temperature |
| [`joule_heated_wire.fsim`](../examples/assemblies/joule_heated_wire.fsim) | Wire radius/length + temperature-dependent `rho(T)` card + applied voltage + ambient thermal conductance | Nonlinear self-limiting steady-state wire temperature and thermal runaway threshold |
| [`neumann_stefan_melting_front.fsim`](../examples/assemblies/neumann_stefan_melting_front.fsim) | Slab thickness + solid/liquid enthalpy & latent heat card + boundary temperatures | Moving solidification front `s(t) = 2 lambda sqrt(alpha t)` matching the transcendental Neumann root |
| [`pires_fonseca_laminar_fin_cht.fsim`](../examples/assemblies/pires_fonseca_laminar_fin_cht.fsim) | Fin/channel geometry + aluminum & dry-air cards + laminar inlet velocity | Average Nusselt number over the fins at Re 820, 1200, 1600 and 2000: 6.5 to 9.8 % above the values read from Figure 7 of Pires & Fonseca (2024), where their instruments and the reading of the figure allow 10.2 to 14.5 % (`voxel_cht_l4_pires_fonseca_equiv_and_order1`, `data/vv-corpus/level-c/receipts-v1.jsonl`). All four are too high: the model leaves out the outer bypass walls and the resistance of the base. No measurement in the repository covers the fin temperature that this file also reports, other heatsinks or other air cards. `Re > 2000` is refused |

**Good emergence test pattern:**
1. Verify quantitative agreement against an independent analytical, manufactured, or measured oracle (with stated relative tolerance).
2. Perturb **one physical card or operating state** (e.g. swap material card, raise temperature, double clearance) and assert that the emergent observable shifts in the physically predicted direction and magnitude.
3. Verify bit-exact deterministic replay (and checkpoint/resume parity where supported).

---

## 3. Reading the Energy Ledger & Verdict Table

Every `frankensim run` seals a durable run in the SQLite Design Ledger and reports a `WindowLedgerTotals` energy/entropy audit plus a `fs-checker` QoI verdict table (`frankensim --json explain <run-id> <ledger.db>`).

### Energy Ledger Fields

| Field | Physical meaning | What a healthy run shows |
| --- | --- | --- |
| `stored_j` | Net change in total stored energy across all components (`Delta E_kin + Delta E_pot + Delta U_th + Delta E_em`) | Matches physical work/heat accumulation |
| `source_j` | Net external work + heat injected by declared `source` and `controller` boundaries | Accounts for every Watt entering the system |
| `dissipated_j` | Physical irreversible losses (viscous drag, dry friction, Joule heating, plastic work) | Always `>= 0.0` for passive components; matches heat routed to thermal ports |
| `numerical_loss_j` | Honest accounting of time-discretization energy drift | `0.0` for exact discrete-gradient / symplectic schemes; small and convergent (`O(dt^p)`) under refinement for non-conservative schemes |
| `energy_residual_j` | `source_j - stored_j - dissipated_j - numerical_loss_j` | Near machine epsilon (`<= 1e-12 J` typical on lumped systems); large residual indicates a sign bug, missing heat route, or broken `propose` accounting |
| `entropy_gen_j_per_k` | Net entropy generated across thermal/thermodynamic owners | Non-negative (`>= -tol`) per Second Law |

### Verdict Table & Authority Level

- **Authority level:** Tracked gallery runs report `Estimate-only` unless a full validated eight-term QoI uncertainty budget (`(envelope ...)`) and certificate-gated model-form bound cover every term.
- **`pass`**: Every declared `(requirement ...)` holds with its uncertainty margin (for example `srm1453_slab.fsim`).
- **`fail`**: Measured QoI violates a declared `(requirement ...)` limit (even before uncertainty expansion).
- **`indeterminate`**: At least one required uncertainty term is `NO-DATA`, or the uncertainty interval straddles the requirement limit. Never fake data to turn `indeterminate` into `pass`.
- **`refused`**: Input violated admission rules (missing card, out-of-domain query temperature, supercritical `Re > 2000`, wrong SI dimensions, budget overrun).

---

## 4. When the Model Does Not Behave

When a simulated device drifts, rings at the wrong frequency, blows up, or misses an experimental benchmark:

1. **Inspect `frankensim explain` first:** check the lowering receipt (which cards, query points, and derived geometric quantities were actually used), the energy ledger (`energy_residual_j`, `numerical_loss_j`, `dissipated_j`), and the planner report (block class, tear strategy, step shortenings).
2. **Check missing boundary forces or routes:** the kernel never invents ambient pressure forces on pistons or hidden convective cooling on hot solids (`gas_piston.fsim` and `drum_strike.fsim` declare ambient face forces explicitly).
3. **Check card validity and units:** verify the material/interface card's query point and SI exponents.
4. **If a physical mechanism is genuinely absent, file the physics gap — NEVER script around it:**
   - Do **not** inject an artificial damping factor, fudge multiplier, lookup override, or scripted event time to force the desired answer.
   - Open a Bead naming the missing owner `Component`, interface law, or material card claim, attach a minimal failing or refusal test pinning the gap, and implement the physics cleanly behind `fs-ports::Component` v1 (see [`docs/WRITING_A_COMPONENT.md`](WRITING_A_COMPONENT.md)).
