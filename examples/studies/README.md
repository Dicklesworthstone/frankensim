# Assembly Design & Uncertainty Studies (`3gc12.11.12`)

Run any study through `frankensim study <file> <ledger.db>` (with `--resume`,
`frankensim report`, and `frankensim package` on the returned `study-...` id):

| Study | Assembly | Kind / Solver | What emerges |
| --- | --- | --- | --- |
| `forced_oscillator_adjoint.fsim` | `forced_oscillator.fsim` | Design (`adjoint`, `trajectory_adjoint` + `verify_gradient`) | Drives final displacement toward `0.009 m` under active `mass_vel <= 0.32 m/s` cap with verified discrete adjoint, augmented-Lagrangian KKT residual `< 1e-6`, and 8-term optimum verdict table. |
| `srm1453_slab_adjoint.fsim` | `srm1453_slab.fsim` | Design (`adjoint`, stationary `step_sensitivity_adjoint` + `verify_gradient`) | Sizes NIST SRM 1453 board thickness `lx` in `[12.86, 13.88] mm` to hit `3.16 W` with a determinate `pass` 8-term verdict table (`<= 3.35 W`). |
| `hairspring_rate_study.fsim` | `balance_hairspring.fsim` | Design (`auto` -> `fs-dfo` `NelderMeadState` fallback) | Records adjoint refusal (`beat-frequency` non-smooth) and tunes hairspring blade thickness from `50 um` (`3.38 Hz`) to `4.0 Hz` (28,800 vph). |
| `srm1453_slab_uq.fsim` | `srm1453_slab.fsim` | Uncertainty (`fs-uq` `anytime-pass-prob` + card claims) | Propagates NIST SRM 1453 thermal-conductivity card uncertainty plus thickness and face-temperature tolerances under a `GaussianMixtureCs` anytime-valid stopping rule. |
