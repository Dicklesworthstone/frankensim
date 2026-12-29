# FrankenSim public V&V scorecard

schema: 1
corpus_schema: 3
corpus_authority: seeded
corpus_digest: d3b022aeb79bf9cb3f54243a486b90e08082961278632929e0b32991d312dbc3
adversarial_registry: 275940f3404a8d22984bed11df014472b12b112d9d13cd01aa4892145858539d
datasets: 38
datasets_by_level: A=24 B=8 C=6 D=0 E=0
datasets_by_axis: numerical-verification=24 cross-code-agreement=8 controlled-experimental-validation=6 blind-predictive-validation=0 field-monitoring=0 transferability-across-regimes=0 independent-reproduction=0
ledgered_run_records: 19
runs_compared_with_measurements: 4
code_verification_runs: 15 (compared with an exact formula or another code)
executed_adversarial_challenges: 4/8
false_acceptance_total: 0 of 4 executed
interval_coverage: NO-DATA (below Mondrian bucket floor ceil(1/alpha) across strata; window=0a1bc1ff2188da27021f81720e115ed0dff3951f4b4fda0b14ed3364bb63bb42)
external_axes: cross-code-agreement, controlled-experimental-validation, blind-predictive-validation, field-monitoring

This scorecard is a deterministic projection of the registered validation corpus and the supplied ledgered run results. It grants no authority: a cell with data reports outcome arithmetic; a cell without data reports NO-DATA, never zero. Corpus claim caps remain in force regardless of anything shown here.

## Known gaps

- qoi=array-junction-temperature regime=reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1 external_datasets=0
- qoi=capsules-per-blade regime=geometry-uncertainty-m in [0.01, 0.01] m external_datasets=0
- qoi=center-temperature-rise regime=slab-thickness-m in [0.1, 0.1] m external_datasets=0
- qoi=component-peak-temperature regime=(no dataset registered) external_datasets=0
- qoi=fin-efficiency regime=m-times-l in [1, 1] 1 external_datasets=0
- qoi=harness-worst-abs-rel regime=pinned-alpha-rad in [0.03, 0.07] 1 external_datasets=0
- qoi=normalized-temperature-excess regime=biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1 external_datasets=0
- qoi=nusselt-number regime=reynolds-number in [1, 2300] 1 external_datasets=0
- qoi=observed-l2-order regime=element-degree in [1, 1] 1; mesh-size-m in [0.0625, 0.25] m external_datasets=0
- qoi=observed-l2-order regime=element-degree in [2, 2] 1; mesh-size-m in [0.0625, 0.25] m external_datasets=0
- qoi=outward-heat-flux regime=biot-number in [1, 1] 1 external_datasets=0
- qoi=outward-heat-flux regime=slab-thickness-m in [0.2, 0.2] m external_datasets=0
- qoi=posterior-slope-recovery regime=lofo-folds in [4, 4] 1 external_datasets=0
- qoi=probe-temperature regime=rectangle-aspect-ratio in [2, 2] 1 external_datasets=0
- qoi=temperature-nonuniformity regime=(no dataset registered) external_datasets=0
- qoi=thermal-conductance regime=radius-ratio in [2, 2] 1 external_datasets=0
- qoi=thermal-resistance regime=interface-resistance-k-per-w in [0.1, 0.1] kg^-1·m^-2·s^3·K external_datasets=0
- qoi=view-factor-12 regime=gap-to-extent-ratio in [0, 0] 1 external_datasets=0
- qoi=wall-normal-residual-rel regime=ground-clearance-m in [0.5, 3] m external_datasets=0

## Per-QoI/regime cells

Axis order in the `axes` column: numerical-verification / cross-code-agreement / controlled-experimental-validation / blind-predictive-validation / field-monitoring / transferability-across-regimes / independent-reproduction.

| qoi | regime | refs | axes | external | prediction error | envelope | coverage | false acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| array-junction-temperature | reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=0.013720634914932361 max=0.013720634914932361 max_abs=0.013720634914932361 | pass=1 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| average-nusselt-number | graetz-number in [13.8472, 14.1816] 1; prandtl-number in [0.72, 0.72] 1; aspect-ratio in [0.5, 0.5] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| average-nusselt-number | mass-flux in [500, 750] kg·m^-2·s^-1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | 1 | 0/0/1/0/0/0/0 | 1 | n=4 min=0.2846981075681674 max=0.44160070408211105 max_abs=0.44160070408211105 | pass=0 fail=0 unpinned=4 | NO-DATA | 0 of 1 executed |
| capsules-per-blade | geometry-uncertainty-m in [0.01, 0.01] m | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | 1 | 1/0/0/0/0/0/0 | 0 | n=3 min=0 max=0.00000000000028421709430404007 max_abs=0.00000000000028421709430404007 | pass=3 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| convective-thermal-resistance | reynolds-number in [810, 3800] 1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | 0 of 1 executed |
| effective-heat-flux | mass-flux in [1000, 1200] kg·m^-2·s^-1; inlet-subcooling in [10, 20] K; wall-superheat in [-15, 6] K | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| fin-efficiency | m-times-l in [1, 1] 1 | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| friction-factor | mass-flux in [500, 750] kg·m^-2·s^-1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| harness-worst-abs-rel | pinned-alpha-rad in [0.03, 0.07] 1 | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| hotspot_thermal_margin | reference_cost_work_units in [250, 250] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| normalized-temperature-excess | biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=-0.00000000000000027755575615628914 max=-0.00000000000000027755575615628914 max_abs=0.00000000000000027755575615628914 | pass=1 fail=0 unpinned=0 | NO-DATA | 0 of 1 executed |
| nusselt-number | reynolds-number in [1, 2300] 1 | 2 | 2/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| observed-l2-order | element-degree in [1, 1] 1; mesh-size-m in [0.0625, 0.25] m | 5 | 5/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| observed-l2-order | element-degree in [2, 2] 1; mesh-size-m in [0.0625, 0.25] m | 2 | 2/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| outward-heat-flux | biot-number in [1, 1] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=3 min=-0.000000000003637978807091713 max=0.000000000009094947017729282 max_abs=0.000000000009094947017729282 | pass=3 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | 1 | 1/0/0/0/0/0/0 | 0 | n=3 min=-0.000000000003183231456205249 max=-0.0000000000004547473508864641 max_abs=0.000000000003183231456205249 | pass=3 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| panel-mode-frequency | mode-index in [1, 5] 1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| posterior-slope-recovery | lofo-folds in [4, 4] 1 | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| pressure-drop | mass-flux in [1000, 1200] kg·m^-2·s^-1; inlet-subcooling in [10, 20] K; wall-superheat in [-15, 6] K | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| pressure-drop | reynolds-number in [810, 3800] 1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | 0 of 1 executed |
| probe-temperature | rectangle-aspect-ratio in [2, 2] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=2 min=0 max=0 max_abs=0 | pass=2 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| probe-temperature-k | same-discretization-tet-count in [576, 576] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| probe-temperature-k | same-discretization-tet-count in [720, 720] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| probe-temperature-k | same-discretization-tet-count in [768, 768] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| probe-temperature-k | same-discretization-tet-count in [960, 960] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| surge-front-position-z | t_star in [0.5, 2] 1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| thermal-conductance | radius-ratio in [2, 2] 1 | 2 | 2/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| thermal-interface-resistance | normal-pressure in [70000, 7696000] kg·m^-1·s^-2 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| thermal-resistance | interface-resistance-k-per-w in [0.1, 0.1] kg^-1·m^-2·s^3·K | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=-0.0000000000000002220446049250313 max=-0.0000000000000002220446049250313 max_abs=0.0000000000000002220446049250313 | pass=1 fail=0 unpinned=0 | NO-DATA | 0 of 1 executed |
| v10-shape-rms | overlap-ticks in [237, 237] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| view-factor-12 | gap-to-extent-ratio in [0, 0] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=0 max=0 max_abs=0 | pass=1 fail=0 unpinned=0 | NO-DATA | 0 of 1 executed |
| wagner-start-ratio | freestream-mps in [13, 13] m·s^-1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| wall-normal-residual-rel | ground-clearance-m in [0.5, 3] m | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |

### Runs compared with measurements

| qoi | regime | dataset | predicted | reference | reference uncertainty | signed error | envelope | run identity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 6.282864288199014 | 5.9 | +/-0.15 | 0.38286428819901364 | unpinned | 23547d2c2d43cf0845a60c0c9c7da8b844be2e4b3f1b656fb039995858ba0283 |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 4.941600704082111 | 4.5 | +/-0.15 | 0.44160070408211105 | unpinned | 520c108cd40b6084d875539cd7f9c1dd8d936981ae54007afd62a901ad8d6c7e |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 4.034698107568167 | 3.75 | +/-0.15 | 0.2846981075681674 | unpinned | 93c946c4bbc0527eb90142478b32549c15993da65e246e73fada471ba6d92d2f |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 5.674236726066957 | 5.25 | +/-0.15 | 0.4242367260669573 | unpinned | d74e90aaceb3dfdfe4050772001c4b8c661a6115398c595cdeef165cb04f3ae5 |

### Code verification: runs compared with an exact formula or another code

| qoi | regime | dataset | predicted | reference | reference uncertainty | signed error | envelope | run identity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| array-junction-temperature | reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1 | thermal-a-heatsink-fin-array-ntu | 301.99570952538267 | 301.98198889046773 | uncertainty unstated | 0.013720634914932361 | pass | 083a1a5da0224dc8f4811bcdd99db98abd546e4310b59c8867c27f0ebe396f5f |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.5 | 12.5 | uncertainty unstated | 0 | pass | 13bd37417da9e9ee6a9aceb6f412c1e64547ca6322bcca8a9c9fed58b3f6f1f0 |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.5 | 12.5 | uncertainty unstated | 0 | pass | 7a495d5255daada67181643cf7295131c294feb0b5a17aeea848b3fc700f5add |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.500000000000284 | 12.5 | uncertainty unstated | 0.00000000000028421709430404007 | pass | e6014a1287a2db0018f5e66c85d6f9139632088e6d5da5d336b4a8e8c2e22c8a |
| normalized-temperature-excess | biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1 | thermal-a-lumped-transient | 0.36787944117144206 | 0.36787944117144233 | uncertainty unstated | -0.00000000000000027755575615628914 | pass | ff5a9aa450d36819c796488c20cebd92f10185e8416d24415cf7eeba324b3283 |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 5000.000000000009 | 5000 | uncertainty unstated | 0.000000000009094947017729282 | pass | 952ffff069c7c50c5fce86bae051d0c65f42f5e666e1cf8ce985f2819889ecd7 |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 5000.000000000002 | 5000 | uncertainty unstated | 0.0000000000018189894035458565 | pass | 969c5c14f60cd7849c8fbe14fa1d201ab336f50908acec0b2ae82a9509dace2c |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 4999.999999999996 | 5000 | uncertainty unstated | -0.000000000003637978807091713 | pass | f6a62c524810de760dbe747c498eb91660f51328ea540cfd85e8565eb00fcdd3 |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.9999999999986 | 4000 | uncertainty unstated | -0.0000000000013642420526593924 | pass | 2c0ed1dc36afc74e4fcbd434fe24d5b591eab8cf909cfb310cfb5dbb7bfd1251 |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.999999999997 | 4000 | uncertainty unstated | -0.000000000003183231456205249 | pass | d134efbf5a9b9ee198e5cff025c3d306d61355e6a5d05ec719cd6c605cc3c44f |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.9999999999995 | 4000 | uncertainty unstated | -0.0000000000004547473508864641 | pass | fb3638f8dde9a6f5a04f29c65b249bc07538237c870c9314da3a2f2aa6e0d511 |
| probe-temperature | rectangle-aspect-ratio in [2, 2] 1 | thermal-a-rectangle-linear | 320 | 320 | uncertainty unstated | 0 | pass | 7b82f0f9494b7128492d8573fa39a64ea83437ef261b5fd29ede1ecf6c87a9ca |
| probe-temperature | rectangle-aspect-ratio in [2, 2] 1 | thermal-a-rectangle-linear | 320 | 320 | uncertainty unstated | 0 | pass | ce09438c39565525a0de1a749ffb8e84ec4a5048109adb03e834f6f524207730 |
| thermal-resistance | interface-resistance-k-per-w in [0.1, 0.1] kg^-1·m^-2·s^3·K | thermal-a-contact-series | 0.29999999999999977 | 0.3 | uncertainty unstated | -0.0000000000000002220446049250313 | pass | 97f0982023b0d3b9a2c74f7bcd98993a073299298b451a673004dd6871346cdf |
| view-factor-12 | gap-to-extent-ratio in [0, 0] 1 | thermal-a-parallel-plate-view-factor | 1 | 1 | uncertainty unstated | 0 | pass | 5eccfa8fdedf8a8b6ce659b4a00203798f56a67efcdbea47534836c26d4a96f7 |

## Regime limitations

- `array-junction-temperature` references apply only within reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1; outside this declared context the corpus asserts no claim.
- `average-nusselt-number` references apply only within graetz-number in [13.8472, 14.1816] 1; prandtl-number in [0.72, 0.72] 1; aspect-ratio in [0.5, 0.5] 1; outside this declared context the corpus asserts no claim.
- `average-nusselt-number` references apply only within mass-flux in [500, 750] kg·m^-2·s^-1; outside this declared context the corpus asserts no claim.
- `average-nusselt-number` references apply only within reynolds-number in [810, 3800] 1; outside this declared context the corpus asserts no claim.
- `capsules-per-blade` references apply only within geometry-uncertainty-m in [0.01, 0.01] m; outside this declared context the corpus asserts no claim.
- `center-temperature-rise` references apply only within slab-thickness-m in [0.1, 0.1] m; outside this declared context the corpus asserts no claim.
- `convective-thermal-resistance` references apply only within reynolds-number in [810, 3800] 1; outside this declared context the corpus asserts no claim.
- `effective-heat-flux` references apply only within mass-flux in [1000, 1200] kg·m^-2·s^-1; inlet-subcooling in [10, 20] K; wall-superheat in [-15, 6] K; outside this declared context the corpus asserts no claim.
- `fin-efficiency` references apply only within m-times-l in [1, 1] 1; outside this declared context the corpus asserts no claim.
- `friction-factor` references apply only within mass-flux in [500, 750] kg·m^-2·s^-1; outside this declared context the corpus asserts no claim.
- `harness-worst-abs-rel` references apply only within pinned-alpha-rad in [0.03, 0.07] 1; outside this declared context the corpus asserts no claim.
- `hotspot_thermal_margin` references apply only within reference_cost_work_units in [250, 250] 1; outside this declared context the corpus asserts no claim.
- `normalized-temperature-excess` references apply only within biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1; outside this declared context the corpus asserts no claim.
- `nusselt-number` references apply only within reynolds-number in [1, 2300] 1; outside this declared context the corpus asserts no claim.
- `observed-l2-order` references apply only within element-degree in [1, 1] 1; mesh-size-m in [0.0625, 0.25] m; outside this declared context the corpus asserts no claim.
- `observed-l2-order` references apply only within element-degree in [2, 2] 1; mesh-size-m in [0.0625, 0.25] m; outside this declared context the corpus asserts no claim.
- `outward-heat-flux` references apply only within biot-number in [1, 1] 1; outside this declared context the corpus asserts no claim.
- `outward-heat-flux` references apply only within slab-thickness-m in [0.2, 0.2] m; outside this declared context the corpus asserts no claim.
- `panel-mode-frequency` references apply only within mode-index in [1, 5] 1; outside this declared context the corpus asserts no claim.
- `posterior-slope-recovery` references apply only within lofo-folds in [4, 4] 1; outside this declared context the corpus asserts no claim.
- `pressure-drop` references apply only within mass-flux in [1000, 1200] kg·m^-2·s^-1; inlet-subcooling in [10, 20] K; wall-superheat in [-15, 6] K; outside this declared context the corpus asserts no claim.
- `pressure-drop` references apply only within reynolds-number in [810, 3800] 1; outside this declared context the corpus asserts no claim.
- `probe-temperature` references apply only within rectangle-aspect-ratio in [2, 2] 1; outside this declared context the corpus asserts no claim.
- `probe-temperature-k` references apply only within same-discretization-tet-count in [576, 576] 1; outside this declared context the corpus asserts no claim.
- `probe-temperature-k` references apply only within same-discretization-tet-count in [720, 720] 1; outside this declared context the corpus asserts no claim.
- `probe-temperature-k` references apply only within same-discretization-tet-count in [768, 768] 1; outside this declared context the corpus asserts no claim.
- `probe-temperature-k` references apply only within same-discretization-tet-count in [960, 960] 1; outside this declared context the corpus asserts no claim.
- `surge-front-position-z` references apply only within t_star in [0.5, 2] 1; outside this declared context the corpus asserts no claim.
- `thermal-conductance` references apply only within radius-ratio in [2, 2] 1; outside this declared context the corpus asserts no claim.
- `thermal-interface-resistance` references apply only within normal-pressure in [70000, 7696000] kg·m^-1·s^-2; outside this declared context the corpus asserts no claim.
- `thermal-resistance` references apply only within interface-resistance-k-per-w in [0.1, 0.1] kg^-1·m^-2·s^3·K; outside this declared context the corpus asserts no claim.
- `v10-shape-rms` references apply only within overlap-ticks in [237, 237] 1; outside this declared context the corpus asserts no claim.
- `view-factor-12` references apply only within gap-to-extent-ratio in [0, 0] 1; outside this declared context the corpus asserts no claim.
- `wagner-start-ratio` references apply only within freestream-mps in [13, 13] m·s^-1; outside this declared context the corpus asserts no claim.
- `wall-normal-residual-rel` references apply only within ground-clearance-m in [0.5, 3] m; outside this declared context the corpus asserts no claim.

## Mondrian conformal & e-process calibration

conformal_alpha: 0.1
calibration_window: 0a1bc1ff2188da27021f81720e115ed0dff3951f4b4fda0b14ed3364bb63bb42
recalibrating: false
crc_risk: 1 <= 1 (L_false_accept=100, L_indeterminate=1)
e_process: alpha=0.05 max_log_e=0 any_rejected=false changepoint_flagged=false ebh=0/1 alpha_wealth=0.0475

| stratum | n | floor | status | coverage | q_hat | winkler | crps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| laminar-cht | 4 | 10 | below-floor-no-data | NO-DATA | NO-DATA | NO-DATA | NO-DATA |

| stratum | observations | log_e_value | rejected |
| --- | --- | --- | --- |
| laminar-cht | 4 | 0 | false |

## Adversarial regime limitations

schema: 1
registry: 275940f3404a8d22984bed11df014472b12b112d9d13cd01aa4892145858539d
false_acceptance_count: 0

| case | regime | attacked assumption | evidence | assessment | dominant uncertainty | limitation |
| --- | --- | --- | --- | --- | --- | --- |
| biot-extremes-lumped-breakdown | biot-number-validity-boundary | lumped-temperature | retained:thermal-a-lumped-transient | PASS | spatial-temperature | Lumped-capacitance predictions are restricted to their declared small-Biot domain; high-Biot cases require spatial resolution or an explicit demotion. |
| contact-dominated-two-layer-stack | series-contact-resistance-dominant | known-contact-resistance | retained:thermal-a-contact-series | PASS | contact-resistance | Perfect-contact or silently defaulted interface laws are outside scope; the interface card and its uncertainty must dominate the reported budget when appropriate. |
| fan-stall-multiple-operating-points | fan-stall-negative-slope | stable-fan-operating-point | NO-DATA:frankensim-extreal-program-f85xj.4.5 | NO-DATA | NO-DATA | A single steady fan-curve intersection is not admissible through stall or hysteresis; unresolved operating-point multiplicity requires refusal or demotion. |
| material-lot-property-variability | multi-lot-as-manufactured-material-state | fixed-material-properties | NO-DATA:frankensim-extreal-program-f85xj.4.5 | NO-DATA | NO-DATA | Nominal handbook values do not establish an as-manufactured lot; unresolved lot variability must remain in the material-property budget. |
| natural-convection-cavity-reversal | buoyancy-dominated-enclosure-cavity | forced-convection-closure | NO-DATA:frankensim-extreal-program-f85xj.4.3 | NO-DATA | NO-DATA | Forced-convection correlations do not cover buoyancy-driven reversal; use an independently retained cavity reference or refuse the regime. |
| radiation-dominated-low-flow-enclosure | low-flow-high-emissivity-enclosure | convection-dominates | retained:thermal-a-parallel-plate-view-factor | PASS | radiation-model | Convection-only predictions are outside scope when radiative exchange is material; emissivity, view-factor, and nonlinear-radiation discrepancy must remain visible. |
| recirculation-behind-strip-fins | forced-air-strip-fin-re-810-3800 | attached-flow | retained:pires-fonseca-2024-flat-strip-fins | PASS | flow-topology | Attached-flow correlations are not validated inside separated fin wakes; predict within the retained experimental envelope or demote for flow-topology uncertainty. |
| uncertain-blockable-vent-leakage | sealed-to-leaky-enclosure-transition | known-vent-leakage | NO-DATA:frankensim-extreal-program-f85xj.4.5 | NO-DATA | NO-DATA | Nominal vent geometry cannot stand in for as-built leakage; unknown leakage area must remain a boundary-condition uncertainty. |

identity: 45525ee234aedf7da9c8c252e2a7304ba7e7eb03c2ceb7008e6ac1c4901a2528
