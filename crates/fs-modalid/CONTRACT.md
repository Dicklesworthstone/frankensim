# fs-modalid — Contract

## Purpose and layer

Layer L3. Experimental modal identification (bead
frankensim-fsim-modal-id-1qxdh): measured FRFs -> modal parameters
`(f_k, eta_k, phi_k)` with machine-readable quality gates — the
measurement side of the simulate-vs-measure calibration loop.

## Public types and semantics

- `FrfData` — multi-channel FRF on a shared grid; `new` CONJUGATES
  engineering (`e^{-i*omega*t}`) data onto the Laplace axis (the
  load-bearing convention bridge from the vector-fitting bead);
  `new_laplace` skips it; `parse_csv` for the v1 header-free CSV
  table (freq, re, im[, coherence] per channel; comment lines `#`).
  The grid is finite, positive and strictly increasing; response components
  are finite and coherence is finite in `[0, 1]`. Constructors and identification
  re-admit these invariants, including edits to the public data fields.
  No UFF/proprietary formats in v1 (stated).
- `estimate_snr` — coherence-driven `gamma^2/(1-gamma^2)` when
  present; otherwise a five-point fourth divided-difference roughness
  estimator on the actual angular-frequency grid. Each stencil annihilates
  cubic frequency trends without resampling and divides its squared response
  by its squared weight norm. This is power gain 70 for the usual uniform-grid
  `[1,-4,6,-4,1]` stencil. The median is then divided by ln2, the calibration
  for independent, identically distributed circular complex Gaussian noise.
  Response normalization keeps the dimensionless estimate invariant under
  physical unit changes. The numerator is median total response power.
  Local curvature beyond degree three can still be charged as noise; real-only,
  correlated or heteroscedastic noise is outside that calibration. This is not
  an uncertainty certificate. The naive lowest-decile magnitude floor
  is WRONG for FRFs (antiresonance valleys are signal — executed
  failure). Without coherence, channels under 5 samples or an unrepresentable
  frequency stencil vote ZERO (refusal), never infinity. Malformed public data
  returns zero from this scalar diagnostic and a typed shape error from
  identification.
- `identify` — the pipeline: SNR gate (typed `SnrTooLow` refusal) ->
  vector-fit stabilization ladder (per-order pole tables) ->
  `stabilization` verdicts (frequency/damping match tolerances,
  required consecutive runs; every final-order pole gets an
  accept/reject + reason) -> near-duplicate merge at 1/5 the match
  tolerance (the two tolerance roles differ — executed: merging at
  the match tolerance swallowed a genuine 0.5%-separated pair;
  within a cluster the LONGEST-stable-run pole wins — keeping the
  first kept a spare 0.1 Hz off the true mode, executed) ->
  per-channel residues at the SHARED accepted poles (fs-vfit
  `residue_fit_at_poles`, conjugate-EXPANDED pole list) -> residue
  significance gate (dropped frequencies RECORDED in
  `insignificant_freqs_hz`, never silent) -> split-sample (even/odd
  half-grid) confidence intervals with a capped nearest-match (an
  unmatched half-grid pole yields a NaN interval, never zero) ->
  optional exponential-window damping correction with raw values
  logged. Ladder options are validated (`order_step >= 1` etc.).
- `identify_multichannel` — the common-pole multi-sensor path. All calibrated
  response channels jointly drive the original `fs-vfit` shared-denominator
  vector fit at every stabilization order and in both even/odd half-grid fits.
  A nodal reference sensor or opposite sensor polarity therefore cannot erase
  a mode observed by another channel. The existing significance, residue-shape,
  window correction, sorting and calibration comparison owners are reused.
  Fixed-pole shape refits use the original unconstrained shared-channel residue
  owner, admitting signed feedthrough for opposite-polarity accelerance sensors.
  Shapes stay in input-channel order. `identify` retains its explicit
  reference-channel behavior for compatibility.
- `survey::survey` finds modes shared by all channels. It divides the responses by
  one common power of two before calculating delay or fitting and restores the
  measured scale of each mode shape. It refuses invalid stabilization rules,
  fewer than 12 frequency lines and common denominator fits whose stacked
  matrix would exceed 128 MiB. Orders 2, 4, 6 … up to 64 by default
  (`SurveyOptions::max_order`) each start from the poles of the one before and one new pair at the line that is explained
  worst (`fs_vfit::mimo::common_pole_vector_fit_from`, ten relocations). The climb ends when four further orders lower the
  misfit by less than a tenth and it is below half of the response, or says why it ended otherwise (`ClimbEnd`). Poles are
  followed through all orders, one to one, the nearest frequency first; dampings closer than half the distance of two lines
  count as equal. Each pole that stayed is then worth what the fit loses without it: in its own half-power widths of lines
  and in average lines of the misfit. It is kept from 5 widths on, or from 200 average lines on if it carries a thousandth
  of the response; the least one below that goes to `doubtful`, and the rest is weighed again. No mode is an empty list,
  not an error. `FrfData::mean_delay` is negative for responses in the other sign convention.
- `rfp_fit` — classical rational-fraction-polynomial identifier on a
  Forsythe-recurrence basis. HONEST MECHANISM (review-corrected): on
  a positive-frequencies-only grid the basis is NOT orthonormal in
  the complex inner product; its i^d PARITY structure makes the real
  Re/Im-stacked LS Gram near-identity (condition < 100 asserted,
  measured 32). Denominator roots via the companion matrix; residues
  through the SAME fs-vfit residue pass. The third
  independent identifier (vector fitting and Loewner re-exported from
  fs-vfit are the other two); disagreement is a diagnostic.
- `mac` / `mac_matrix` / `mac_pairing` — modal assurance criterion
  and greedy floor-gated pairing: the calibration diff primitive.
  Independent component scaling precedes every product, preserving identity
  for finite nonzero residues even when their unscaled squared norms would
  overflow or underflow. Zero shapes score zero; nonfinite or differently
  sized shapes return NaN from `mac` and cannot win a greedy pairing.
- `compare_mode_tables` / `ModeCompareOptions` / `ModePair` /
  `ModeTableComparison` — QP mode-table comparison. Common-channel shapes
  pair by highest unused MAC, otherwise by nearest unused frequency inside
  the declared cents band. Reference order and lower candidate index break
  exact ties deterministically. Every unmatched input index is reported.
  High-MAC identity pairs retain out-of-band signed cents errors and set
  `within_tolerance=false`; frequency-only pairs never claim a MAC. Inputs
  require positive finite frequencies, finite nonnegative damping, uniform
  shape widths per table and finite nonzero shapes when present. One cached
  scale per mode removes arbitrary residue amplitude from MAC products without
  allocating normalized copies of every sensor shape.
- `correct_exponential_window_pole` — undo a declared common exponential
  response window by translating the measured Laplace pole by `+1/tau`.
  The damped frequency stays fixed; natural frequency and damping are
  recomputed together. A corrected unstable real part clamps to zero under
  the existing passive convention. Invalid time constants or measured poles
  refuse. `identify` uses this correction for each accepted mode and each
  matched half-grid estimate before reporting split-sample spread. Final
  modes are sorted by corrected frequency with shapes and `damping_raw`
  carried along; the stabilization diagram and verdicts remain measured.
- `correct_exponential_window` retains the scalar subtraction when both
  damping ratios are expressed against one unchanged reference frequency.
  It does not undo the natural-frequency change of a fitted windowed pole.

## Sampled ringdowns

`identify_ringdown` reuses `fs-fft`'s joint, bounded damped-pole refinement
across all supplied time-domain sensor channels, then produces the existing
`Mode` tables for MAC and calibration comparison. A fitted damped frequency
`f_d` and amplitude decay `alpha` define `p = -alpha + i*2*pi*f_d`; the table
reports natural frequency `|p|/(2*pi)` and damping ratio `-Re(p)/|p|`.
The positive-Laplace-pole observation residue is half the conjugate of the
fit's peak engineering phasor. These residues depend on the initial excitation
and are not force-normalized FRF residues or modal masses.

An optional declared exponential response window uses the existing pole
translation and passive clamp. Modes sort by corrected natural frequency,
carrying their source-pole indices and original sensor order. The complete
raw fit retains caller pole order, measured decay, amplitudes, residuals,
conditioning and refinement evidence. Extra table, shape and sorting storage
is reserved from the caller's byte budget before fitting. Refusals preserve
the shared fit's typed errors. Invalid windows refuse before fitting.

This path assumes supplied model order, local seeds and compatible calibrated
sensor units. It does not run FRF stabilization or SNR gates, discover modes,
or estimate uncertainty: both `Mode` interval fields are NaN.
`tests/ringdown.rs` uses independently specified damped-oscillator motion to
check physical parameters, opposite/nodal sensor shapes, existing MAC/table
comparison, window-corrected ordering, source identity and typed refusals.

## Invariants

1. Known-answer: 10 synthetic modes recovered across noise levels
   1e-6..1e-3 within the reported split-sample intervals plus an
   authored noise-scaled floor; shapes MAC > 0.99 against truth.
2. Close-mode resolution: a 0.5%-separated pair resolves into exactly
   two modes where an order-2 single fit cannot hold both; the RFP
   cross-check finds the same pair.
3. Stabilization verdicts are machine-readable (frequency, damping,
   run length, accepted, reason) and the diagram (per-order pole
   tables) ships in the result.
4. Window-correction mutation is visible: disabling the correction on
   exponentially windowed data biases damping by 10x the corrected
   error against the known answer.
5. SNR refusal fires by name below the floor; no fabricated modes.
   Zero surviving poles is the typed `NoStablePoles`, not an empty
   table.
6. RFP conditioning: the monomial-basis Gram at degree 20 is
   numerically singular (> 1e8) while the real-stacked Forsythe Gram
   conditions below 100 — both DEMONSTRATED in the battery, with the
   honest mechanism statement above.
7. Published benchmark: identification recovers Carcagno et al. JASA
   144(6):3533 Table I modal parameters (Brazilian-rosewood guitar,
   F/Q verified verbatim from the saved CC-BY PDF) from an FRF
   SYNTHESIZED from those published values under measurement-grade
   noise — parameters are published, the trace is not (mobility
   magnitudes are figures-only across the CC-BY literature; honest
   label).

8. `survey` on a measured plate (`examples/modes/`, 12 points): checked against thin-plate theory in the band 300 to
   400 Hz by a test of `fs-cli`. The two limits of step 4, 5 and 200, are FITTED: to twelve choices of points (24, 7 or 3)
   and band (four between 50 and 900 Hz) of that plate, where true modes were worth at least 7 widths and false poles at
   most 4. In a line-by-line copy in Python these twelve and four more choices with 12 points gave every mode and no false
   one, and so did made-up responses with ten modes and up to 10 % noise at four points; at one point the weakest of the
   ten was missed at 10 %. No other measured part has been tried.

## Error model

Typed `ModalIdError` (shape, SNR refusal, fit passthrough, CSV line,
no stable poles). No silent degradation.

## Determinism class

Deterministic: fs-vfit/fs-la kernels, no RNG (test noise is
golden-angle-stride pseudo-noise), fixed ladder orders.

## Cancellation behavior

Synchronous; the ladder is the long pole (seconds-class at order 28
on 1600 samples). No `Cx` integration (workspace `frankensim-ccmn`).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None.

## Conformance tests

`tests/multichannel.rs` exercises two physical modes missed by a nodal
reference sensor, signed channels that would cancel under averaging, actual
mode-table calibration, channel permutation and unit rescaling, all-channel
half-grid/window correction, signed accelerance feedthrough, and coincident-pole
combined-residue semantics.
These analytic receptance fixtures verify the joint numerical identification
path; they do not establish measured-specimen agreement, statistical interval
coverage, or a uniquely resolved basis for repeated eigenspaces.

`src/survey/tests.rs`: six modes with 1 % noise, one of them at rest at one point (G1); two modes half a percent apart
(G2); noise alone; the sign of the mean delay; the worth of a pole against a second fit without it (G0); an exponential
window; refusals.

`tests/window_poles.rs` checks exact pole recovery over damping and window
strength, strongly windowed end-to-end identification, corrected split-sample
spread, reordering with shape/raw-damping identity, and invalid-window refusal.
These synthetic FRF checks do not establish statistical interval coverage.

`tests/modalid.rs` (13): known-answer noise sweep inside intervals;
MAC shape recovery; close-mode pair + RFP cross-check + low-order
failure demonstration; MAC identity/orthogonality/scale-phase
invariance; perturbed-plate calibration diff (intact modes pair
> 0.99, perturbed flagged); window-correction mutation visibility +
formula unit test; SNR refusal + coherence-driven estimates; RFP
Gram-conditioning demonstration; CSV ingest round-trip with typed
line refusal; Carcagno published-parameter benchmark.

G0/G3 `compare_mode_tables_pairs_by_mac_and_reports_unmatched` checks
identity, reordered/shifted pairs, dropped and extra modes, orthogonal
shapes, frequency-only ties, unequal-channel fallback, residue rescaling
and empty tables. `compare_mode_tables_refuses_bad_options` covers MAC
floor endpoints/cap+1, nonfinite/negative cents, invalid mode data and
ragged channels.

First downstream consumer: fs-couple (dev-dependency),
`tests/modalid_qp.rs`, with explicit `IdentifyOptions` throughout. Its
authored six-structure/two-cavity model is sampled by the actual
`VibroacousticModel::frf` on 4096 points. G1 requires all eight coupled
frequencies within 0.05%, damping within 5% of independently solved
complex quadratic eigenvalues, and no missing/spurious accepted mode.
G3 keeps a +20-cent structural defect visible while the other pairs stay
within one cent and MAC >=0.95. G2 uses Philox test-name-keyed 1% relative
complex noise, frequency interval-or-three-cent gates, and next-up/next-down
SNR refusal/acceptance boundaries. Native results are batch-pending.

## No-claim boundaries

- Common-pole multi-channel vector fitting is available through
  `identify_multichannel`; simultaneous-input MIMO residue factorization and
  matrix-valued Loewner identification remain follow-ups. Channels must share
  one physical input and compatible calibrated response units. The existing
  median SNR gate remains conservative for collections of weak/noisy sensors.
- Only `survey` has a measured trace as a benchmark (invariant 8), of one plate. `identify`, `identify_multichannel` and
  `rfp_fit` have the published-parameter round-trip of invariant 7. A copy in Python of the rule of `identify_multichannel`,
  given 7 points of that plate between 50 and 500 Hz, found 1 of ten modes with the highest order 14, 6 with 24, 10 with 32
  and two false ones besides with 38: its answer needs more than one order.
- Uncertainty is split-sample spread, not a statistical confidence
  interval with coverage guarantees (recorded; a bootstrap/posterior
  treatment is a follow-up).
- Complex-mode-indicator function (CMIF) for repeated roots at ONE
  frequency is a follow-up; the close-mode battery covers separated
  close pairs.
- UFF/universal-file ingestion is out of scope (stated in the bead's
  polish round).
- The d4 SNR estimator assumes the grid resolves the peaks (several
  samples per half-width); a legitimate coarse survey grid can still
  refuse — conservative, but a stated limitation (coherence data
  sidesteps it).
- Stabilization verdicts of `identify` and `identify_multichannel` cover
  FINAL-order poles only: a mode stable through intermediate orders but
  relocated at the top order gets no verdict. `survey` follows poles over
  all orders.
- Table pairing is greedy, not a globally optimal assignment, and does not
  infer sensor-channel correspondence. Tables with different channel counts
  fall back to frequency and disclose `mac=None`; inconsistent widths within
  one table refuse. Confidence intervals are reported by identification,
  never used to widen the caller's comparison tolerances.
- The coupled-FRF test qualifies the simulation-to-identification seam,
  not measured bar/body specimen agreement. X-Bar1 and X-Bw1 remain pending
  downstream QP consumers; this synthetic fixture does not close those beads.
