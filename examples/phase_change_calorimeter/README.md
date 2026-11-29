# Synthetic phase-change calorimeter

This runnable example exercises the shared assembly runner and thermal owner.
Its material card is an **authored analytic fixture**, with no experimental
authority. Density and geometry remain fixed; this is equilibrium calorimetry,
with no phase kinetics, free surface or expansion work.

From the repository root, compile its claims and constitutive model into one pack:

```bash
cargo run -p xtask -- matdb-pack \
  --manifest examples/phase_change_calorimeter/claims-manifest.tsv \
  --models examples/phase_change_calorimeter/model-manifest.tsv \
  --material-state synthetic-phase-change-calorimeter solid-liquid analytic-fixture 0 \
  --out examples/phase_change_calorimeter/calorimeter.fsmcdpk
```

Run the assembly:

```bash
cargo run -p fs-cli --bin frankensim -- run \
  examples/phase_change_calorimeter/calorimeter.fsim /tmp/phase-change-calorimeter.db \
  --materials examples/phase_change_calorimeter/calorimeter.fsmcdpk
```

The declared volume and density give 1 kg. Starting at 305 K, its specific
enthalpy is 5000 J/kg; the 1000 W heater adds 1000 J/kg each second. Temperature
reaches 310 K after 5 s, stays there while 20000 J/kg of latent energy is stored
from 5 to 25 s, and reaches **317.5 K at 40 s**. The supplied 40000 J belongs to
the original enthalpy account; latent heat is never added a second time.

The initial temperature must determine a unique enthalpy. An initial 310 K is
refused because temperature alone cannot specify the initial liquid fraction.
