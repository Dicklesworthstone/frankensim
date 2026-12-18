# FrankenSim public V&V scorecard

schema: 1
corpus_schema: 3
corpus_authority: seeded
corpus_digest: 61308db663f4ec807cd6ae55599217dddf0e18db80dbc6484fc1790024a4c517
adversarial_registry: 275940f3404a8d22984bed11df014472b12b112d9d13cd01aa4892145858539d
datasets: 37
datasets_by_level: A=24 B=7 C=6 D=0 E=0
datasets_by_axis: numerical-verification=24 cross-code-agreement=7 controlled-experimental-validation=6 blind-predictive-validation=0 field-monitoring=0 transferability-across-regimes=0 independent-reproduction=0
ledgered_run_records: 21
executed_adversarial_challenges: 4/8
false_acceptance_total: 0 of 4 executed
interval_coverage: 1 (Mondrian alpha=0.1, crc_risk=0.42857142857142855<=1, winkler=0.000000000018189894035458565, crps=0.0000000000008818655682239926, window=d8eafb96cbf8c0a667edf0b799e365738fcc6b01e25cde501906b5a9993eb75a)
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
| array-junction-temperature | reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=0 max=0 max_abs=0 | pass=1 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| average-nusselt-number | mass-flux in [500, 750] kg·m^-2·s^-1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | 1 | 0/0/1/0/0/0/0 | 1 | n=4 min=0.2846979999999997 max=0.44160100000000035 max_abs=0.44160100000000035 | pass=0 fail=0 unpinned=4 | NO-DATA | 0 of 1 executed |
| capsules-per-blade | geometry-uncertainty-m in [0.01, 0.01] m | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | 1 | 1/0/0/0/0/0/0 | 0 | n=3 min=0 max=0.00000000000028421709430404007 max_abs=0.00000000000028421709430404007 | pass=3 fail=0 unpinned=0 | NO-DATA | NO-DATA |
| convective-thermal-resistance | reynolds-number in [810, 3800] 1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | 0 of 1 executed |
| effective-heat-flux | mass-flux in [1000, 1200] kg·m^-2·s^-1; inlet-subcooling in [10, 20] K; wall-superheat in [-15, 6] K | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| fin-efficiency | m-times-l in [1, 1] 1 | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| friction-factor | mass-flux in [500, 750] kg·m^-2·s^-1 | 1 | 0/0/1/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| harness-worst-abs-rel | pinned-alpha-rad in [0.03, 0.07] 1 | 1 | 1/0/0/0/0/0/0 | 0 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| hotspot_thermal_margin | reference_cost_work_units in [250, 250] 1 | 1 | 0/1/0/0/0/0/0 | 1 | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| normalized-temperature-excess | biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1 | 1 | 1/0/0/0/0/0/0 | 0 | n=1 min=0 max=0 max_abs=0 | pass=1 fail=0 unpinned=0 | NO-DATA | 0 of 1 executed |
| nusselt-number | reynolds-number in [1, 2300] 1 | 2 | 2/0/0/0/0/0/0 | 0 | n=2 min=0 max=0 max_abs=0 | pass=2 fail=0 unpinned=0 | NO-DATA | NO-DATA |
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

### Run detail

| qoi | regime | dataset | predicted | reference | reference uncertainty | signed error | envelope | run identity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| array-junction-temperature | reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1 | thermal-a-heatsink-fin-array-ntu | 301.98198889046773 | 301.98198889046773 | uncertainty unstated | 0 | pass | 6c6379c0338bf89c614957a586c4f69282ff6a355690cc2f4b8664bab4304c97 |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 4.034698 | 3.75 | +/-0.15 | 0.2846979999999997 | unpinned | 22d44415381486cd1ec8ccbcfd7c4a16ea4a5f48e1fd4cddbc68b0089cc0f03e |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 5.674237 | 5.25 | +/-0.15 | 0.42423699999999975 | unpinned | 90d7c66026df7b7da756a009720fba16d5218d38fe9fd6f1984454c1fcc139f0 |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 6.282864 | 5.9 | +/-0.15 | 0.38286399999999965 | unpinned | 97916b907c64b7202a6e83b00200232a5f86a98c838a2efad6e61c9b9b1466b6 |
| average-nusselt-number | reynolds-number in [810, 3800] 1 | pires-fonseca-2024-flat-strip-fins | 4.941601 | 4.5 | +/-0.15 | 0.44160100000000035 | unpinned | fdcc2f54fc730b2b728ef4ad174e0884d165548b0bcba5948f5786e04cec7eb1 |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.500000000000284 | 12.5 | uncertainty unstated | 0.00000000000028421709430404007 | pass | 04af12a24f37e82877d7fe81e189632bf80110454afee7c5ee4c258203a14b7d |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.5 | 12.5 | uncertainty unstated | 0 | pass | b3135e9a9b3d11ff765fae029194bb5555aa635a0334356476b2b68ff719775a |
| center-temperature-rise | slab-thickness-m in [0.1, 0.1] m | thermal-a-slab-uniform-source | 12.5 | 12.5 | uncertainty unstated | 0 | pass | fcbb84a4e930f6855b16be3ec0193693ddd4d9f154abfd61393aa83250af6a0a |
| normalized-temperature-excess | biot-number in [0, 0.1] 1; normalized-time in [1, 1] 1 | thermal-a-lumped-transient | 0.36787944117144233 | 0.36787944117144233 | uncertainty unstated | 0 | pass | 37d17d178de41474a0722510650f257dcda51306a95cea13422ca7a35d714aca |
| nusselt-number | reynolds-number in [1, 2300] 1 | thermal-a-duct-nu-chf | 4.36 | 4.36 | uncertainty unstated | 0 | pass | f282f92777bd896b9a6df517ba3fd61e9ec44822fa2b1c9d2b9d4c4f5ee38f8a |
| nusselt-number | reynolds-number in [1, 2300] 1 | thermal-a-duct-nu-cwt | 3.66 | 3.66 | uncertainty unstated | 0 | pass | af5e23526545205cde18ef488900a8062513a712603ed0c78c777f6ba2be037c |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 5000.000000000009 | 5000 | uncertainty unstated | 0.000000000009094947017729282 | pass | ba4249fe11ce1b5d3726e8f749990809508959f29b16f8130e27834952389886 |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 5000.000000000002 | 5000 | uncertainty unstated | 0.0000000000018189894035458565 | pass | c8985979bf4fca7a14d24afdc9c2b562239d898b0dbef7db858c2e00e79974ce |
| outward-heat-flux | biot-number in [1, 1] 1 | thermal-a-slab-robin | 4999.999999999996 | 5000 | uncertainty unstated | -0.000000000003637978807091713 | pass | f4adcebd7afedac50116e507a555064ff877f7f9685357437b0bf6628e28243a |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.9999999999995 | 4000 | uncertainty unstated | -0.0000000000004547473508864641 | pass | 448afd3661ddc0e5de628e407957e8be558e67491b649ee9fd9dc5d5be6e30d6 |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.9999999999986 | 4000 | uncertainty unstated | -0.0000000000013642420526593924 | pass | 54123eaa3c5b7844a181f092e23df6d60f3be24c26d0a5969220a6d1af9689d8 |
| outward-heat-flux | slab-thickness-m in [0.2, 0.2] m | thermal-a-slab-dirichlet | 3999.999999999997 | 4000 | uncertainty unstated | -0.000000000003183231456205249 | pass | 93521f802e278b3d963272d0410a459bad6e568997d34b9ab24a9dd2be2b1911 |
| probe-temperature | rectangle-aspect-ratio in [2, 2] 1 | thermal-a-rectangle-linear | 320 | 320 | uncertainty unstated | 0 | pass | 45cc7012bdbaae4f19fd6284b13fb8cd6b966d87322526fb3e586bfd08390664 |
| probe-temperature | rectangle-aspect-ratio in [2, 2] 1 | thermal-a-rectangle-linear | 320 | 320 | uncertainty unstated | 0 | pass | 4f585f97ed7c8a9a94e17a09aa8c20ad5bc57490690a1d883b48dfa32ae31587 |
| thermal-resistance | interface-resistance-k-per-w in [0.1, 0.1] kg^-1·m^-2·s^3·K | thermal-a-contact-series | 0.29999999999999977 | 0.3 | uncertainty unstated | -0.0000000000000002220446049250313 | pass | 4913ed382f7ecd9f494598d16d07b0961a7c3a3ad8006fd05edb4e6e857af549 |
| view-factor-12 | gap-to-extent-ratio in [0, 0] 1 | thermal-a-parallel-plate-view-factor | 1 | 1 | uncertainty unstated | 0 | pass | aaf415fe1c0f5f520fb021f0f105ee87f473147b09b1278d2e4903e6cb9ad5e1 |

## Regime limitations

- `array-junction-temperature` references apply only within reynolds-number in [1506.418951662363, 1506.418951662363] 1; length-over-hydraulic-diameter in [4, 4] 1; outside this declared context the corpus asserts no claim.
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
calibration_window: d8eafb96cbf8c0a667edf0b799e365738fcc6b01e25cde501906b5a9993eb75a
recalibrating: false
crc_risk: 0.42857142857142855 <= 1 (L_false_accept=100, L_indeterminate=1)
e_process: alpha=0.05 max_log_e=0 any_rejected=false changepoint_flagged=false ebh=0/4 alpha_wealth=0.04072531249999999

| stratum | n | floor | status | coverage | q_hat | winkler | crps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high-biot-conduction | 12 | 10 | calibrated | 1 | 0.009094947017729282 | 0.000000000018189894035458565 | 0.0000000000008818655682239926 |
| laminar-cht | 7 | 10 | below-floor-no-data | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| lumped-transient | 1 | 10 | below-floor-no-data | NO-DATA | NO-DATA | NO-DATA | NO-DATA |
| radiation | 1 | 10 | below-floor-no-data | NO-DATA | NO-DATA | NO-DATA | NO-DATA |

| stratum | observations | log_e_value | rejected |
| --- | --- | --- | --- |
| high-biot-conduction | 12 | 0 | false |
| laminar-cht | 7 | 0 | false |
| lumped-transient | 1 | 0 | false |
| radiation | 1 | 0 | false |

## Next recommended experiments (submodular D-optimal)

| rank | candidate | regime | marginal_log_det | cumulative_log_det | opt_ratio | floor | rationale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | rig-fan-stall-pressure-sweep | fan-stall-negative-slope | 3.662722832885701 | 3.662722832885701 | 0.9735357151194387 | 0.6321205588285577 | Resolves hardware-absent fan-stall hysteresis (frankensim-extreal-program-f85xj.4.5) and coupled duct impedance. |
| 2 | rig-blockable-vent-leakage-sweep | sealed-to-leaky-enclosure-transition | 3.417488727765632 | 7.080211560651333 | 0.9735357151194387 | 0.6321205588285577 | Identifies as-built vent leakage area and enclosure bypass flow (frankensim-extreal-program-f85xj.4.5). |
| 3 | crosscode-buoyant-cavity-reversal | buoyancy-dominated-enclosure-cavity | 3.269399098630637 | 10.34961065928197 | 0.9735357151194387 | 0.6321205588285577 | Populates missing cross-code buoyancy-reversal reference (frankensim-extreal-program-f85xj.4.3). |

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

identity: 8fef7c451f0544ace02fd91929ab54406ff0824bc67021e9932fb733e8b0bc4a
