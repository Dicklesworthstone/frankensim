# fs-vfit — Contract

## Purpose and layer

Layer L3. Passive rational approximation of tabulated frequency
responses (bead frankensim-fsim-vector-fitting-pvv40): the bridge that
turns offline frequency-domain results — BEM radiation loads, TMM bore
impedances, coupled-body mobilities — into runtime-realizable stable
filters. Identification (two independent front ends), passivity
certification with convex repair, and prewarped bilinear discretization
to parallel biquad sections and discrete state-space.

## Conventions (load-bearing)

- Laplace axis `s = i*omega` (`e^{+i*omega*t}`); real impulse responses
  by conjugate-closed storage (`PoleTerm::Pair` stores only the
  `Im > 0` member — conjugacy cannot drift).
- FrankenSim's acoustics stack (fs-duct, fs-bem) uses `e^{-i*omega*t}`,
  the COMPLEX CONJUGATE convention: conjugate such data before fitting.
  Executed failure pinned in the clarinet casebook: unconjugated
  acoustic data rotates phase the wrong way through every resonance and
  NO stable rational model fits it (~50% error floor for every method).
  `|H|` and `Re H` are conjugation-invariant.
- Passivity is impedance-form positive realness `Re H(i*omega) >= 0`
  with `d >= 0`, `e >= 0`.

## Sampled RL and RC port responses

`RelaxationImpedanceSpec::sampled_impedance(f, dt)` and the bound owner's
`sampled_impedance(f)` describe the same runtime pressure/flow port under
`exp(+i*2*pi*f*n*dt)`. Midpoint branches use their bilinear response; exact
branches use continuous interval-mean pressure under held flow. The base RLC
keeps midpoint in either case. The dual admittance exposes the corresponding
mean-flow/held-pressure response. These queries do not advance histories and
do not replace the continuous material spectrum.

The exact response separates nonnegative squared real contributions. Its weak
RC Nyquist resistance comes from the existing positive Prony heat remainder,
not subtraction of nearly identical high/low-pass transfers. DC and Nyquist
limits are explicit; base compliance at DC, base inertance at Nyquist, invalid
frequency/clock and unrepresentable queries refuse. Harmonic runtime tests
compare both selected rules and dual ports, independently check resistor heat,
and retain arbitrarily weak representable Nyquist resistance. A sampled query
is not an all-frequency error or passivity certificate.


## Exact RL and RC boundary memory

`RelaxationImpedanceSpec::with_sampling(ExactHeldFlow)` selects exact continuous
decay for both the inertive `R*s/(s+w)` and complementary compliance
`R*w/(s+w)` branches. The declaration travels unchanged through terminal,
interior-shunt and series network loads. Existing declarations retain
`BilinearMidpoint`, and the base series RLC retains its original midpoint rule
under either selection. The complete coupled boundary is therefore not claimed
to be an exact held-incident-wave trajectory.

All branches share the current solved flow. Their continuous interval-mean
pressures enter the same implicit port equation and their stored energy and
independent positive resistor heat enter the same work balance. Cached
`fs-material::visco::PronyRamp` coefficients supply endpoint, mean and heat;
warm stepping allocates nothing and evaluates no exponentials. An RC pressure
uses energy coordinate `sqrt(C)*p` with ramp `dt*U/sqrt(C)`, while an RL branch
uses homogeneous decay about the held equilibrium flow. The dual
`RelaxationAdmittanceSpec::with_sampling` holds the common pressure and returns
mean branch flow with the same physical energy identity. Exact memory resolves
neither within-interval input variation nor the base oscillator's time error.

## Exact held-flow acoustic cells

`relaxation::ExactParallelCellLoad` advances the same declared parallel RLC
cells as `ParallelCellLoad`, with the series flow explicitly held constant over
each interval. RL histories decay as `exp(-R*dt/L)`; RLC histories use the shared
`fs-modal` exact oscillator transition across underdamped, critical, overdamped
and lossless regimes. The original midpoint owner and its bilinear sampling
remain unchanged.

The port output is the continuous interval-mean pressure. Supplied work is
`U * p_mean * dt`, storage is `sum (L*i^2 + C*p^2)/2`, and resistor heat is an
independent nonnegative integral of `p^2/R`, not a work/storage subtraction.
`affine_pressure` supplies that same-window relation for implicit flow solves;
`preview_step` changes no state and failed `step` calls retain every history.
Prepared transitions and storage scales are cached; accepted stepping allocates
nothing and evaluates no transcendental functions. Clones share one immutable
prepared kernel and retain independent bounded flow/pressure histories, so
coupled trial copies neither rebuild nor copy the transition arrays.

`sampled_impedance` reports the transfer from the held input sequence to that
mean-pressure output, using `exp(+i*2*pi*f*n*dt)`. It has an exact DC zero and
accepts frequencies through Nyquist; unresolved lossless poles or unrepresentable
queries refuse. It is neither a bilinear warp nor the endpoint-pressure transfer.
Exactness refers to the declared held forcing and continuous linear cell model;
it does not recover variation within a held interval or certify floating-point
enclosures. Seven focused native regressions compare analytic endpoints and
independently integrated heat, stiff relaxation, subdivision, static/lossless
limits, measured sampled impedance, representable weak resistance, lossless
pole refusal and transactional refusal.

## Public types and semantics

- `model::RationalModel` — pole-residue terms + direct `d` + improper
  `s*e`; `eval`/`eval_iw`; real block-diagonal `state_space()` whose
  independent LU-solve `StateSpace::eval` route is the
  realization-parity oracle.
  Scalar and multiport evaluation retain the original finite response when a
  reciprocal pole distance would overflow or lose a subnormal component:
  those terms use the shared scaled complex division with the residue inside
  the quotient. Ordinary multiport evaluations keep one cached reciprocal per
  pole. No physical decay is clipped or added; a true pole remains nonfinite.
  `tests/exact_resonance.rs` checks finite tiny-loss peaks, signed mutual
  participation, extreme time-unit scaling and surviving weak quadratures.
- `vf::vector_fit(omega, h, opts)` — relaxed vector fitting
  (Gustavsen-Semlyen): homogeneous sigma system with the relaxed
  non-triviality row, pole relocation via the sigma-zero eigensolve on
  the real block realization, stable-pole flipping, conjugate closure.
  `d >= 0` / `e >= 0` enforced IN the solve — exact by enumeration of
  all four bound combinations, keeping the feasible minimum. Data normalized to O(1) by geometric-mean magnitude and
  every LS column-equilibrated (physical scales like |Z| ~ 1e7
  otherwise poison the QR). Weight presets: uniform, inverse-magnitude
  (honest at antiresonances), log-band — recorded in `FitReport`.
- `vf::vector_fit_transfer(omega, h, opts)` — the same relaxed relocation,
  normalization, stable conjugate-closed poles and column-equilibrated QR for
  general signed observations. If the relaxed sigma direct term has magnitude
  below 1e-12, signed and multiport fits share a second solve of the sample
  equations with the normalization row removed and that coefficient fixed at
  the signed floor. Nonfinite solutions still fail. This coefficient is
  internal to relocation. The final residue solve allows either sign of
  fitted d/e; disabled direct terms remain exactly zero. Pressure transfer or
  signed modal overlap is not an impedance and receives no positive-realness
  claim. The original `vector_fit`, fixed-pole residue fit and Loewner paths
  retain their existing nonnegative direct-term policy. Acoustic data still
  require the documented convention conjugation; fit and held-out errors keep
  their existing meaning. Three native signed-transfer tests recover proper
  and improper known operators, signed mode reversal and off-grid response,
  preserve disabled terms and the original impedance constraints, and pin
  bitwise identical positive-data results. The existing six-pole recovery and
  passivity-repair regressions also pass; no workspace-wide qualification is
  asserted.
- `vf::fit_auto_order` — ascending-order selection; a plateau
  terminates the ascent only AFTER a >= 10x cliff has been seen
  (executed observation: under-resolved orders sit on a
  pre-convergence plateau before the cliff at the true order); the
  noise floor terminates unconditionally (overfit refusal). Returns
  the full order-vs-error curve.
- `loewner::loewner_fit` — the INDEPENDENT second front end: Loewner /
  shifted-Loewner pencil on a subsampled grid, conjugate-augmented and
  real-transformed, SVD rank reveal, projected-pencil eigenvalues;
  direct terms handled by ITERATED STRIPPING (crude d/e estimate,
  strip, pencil, refit d/e via the shared residue pass, repeat —
  executed: an unstripped d biases poles ~6e-4 relative, Q-amplified
  to percent-level response error). Residues always from the same
  final LS pass as vector fitting; nothing upstream of the pole
  estimates is shared.
- `loewner::cross_check` — pole and response agreement diagnostics
  between the two front ends.
- `loewner::mimo::fit` — independent block Loewner and shifted Loewner
  pencils with every input and output coordinate direction. It conjugate
  augments and projects the samples into a real descriptor, with direct
  and linear terms retained through the descriptor pencil. Evaluation
  solves the projected pencil directly. Vector fitting contributes no
  poles, residues or affine terms. The input bound is 256 conjugate
  directions per partition.
- `passivity::check_passivity` and `repair_passivity` retain the
  existing grid/Hamiltonian numerical diagnostic and residue-repair APIs.
  The historical `HamiltonianExact` class name denotes the floating-point
  crossing test; it is not an outward-rounded proof, and `GridOnly` cannot
  exclude a narrow or out-of-band active interval.
- `passivity::check_global_passivity` admits finite, strictly stable scalar
  rational impedances over the complete frequency axis. Positive denominator
  factors reduce the real part to an interval-enclosed Bernstein polynomial
  on a compactified half-line. Bounded de Casteljau subdivision returns
  `Certified`, `Violated`, or `Unresolved`; a clean sample grid is never
  promoted to a global proof. Nonnegative direct resistance and inertance
  are checked separately. Zero direct resistance, exact zero loss and the
  lossless improper term need no artificial resistance. Order, subdivision,
  depth and representability limits remain explicit; isolated touching zeros
  or unresolved cancellation can legitimately remain `Unresolved`.
- `passivity::repair_passivity_global` holds poles, direct resistance and
  inertance fixed, using globally proved finite violation witnesses in the
  existing residue QP. A certified original is returned unchanged. The
  positive repair margin is scaled in impedance units at the actual
  constraints, and the report retains the residue perturbation and global
  certificate. Unresolved proof, an unusable witness or exhausted repair
  refuses; it never returns the raw active fit as a successful repair.
- `discretize::bilinear` — prewarped bilinear transform to PARALLEL
  first-order/biquad sections (`K = omega_pw / tan(omega_pw T/2)`);
  exact at the prewarp frequency; the improper term maps to the exact
  lossless differentiator section (pole at `z = -1`, admitted by the
  stability check as marginal BY DESIGN). A declared `residue/s` compliance
  maps to the exact Tustin integrator at `z = +1`; neither storage element
  is BIBO-stable in isolation. `eval_f32_quantized` is the
  coefficient-quantization probe. `bilinear_state_space` — the same
  map in Tustin state-space form; the improper coefficient is returned
  as `e_leftover` for the caller's extra section (a named seam, not a
  silent drop). Stable continuous poles above the sampled band remain
  admissible because Tustin maps the complete open left half-plane inside
  the unit circle; only sampled/prewarp frequencies are Nyquist-bounded.
  Exact lossless differentiator sections use their analytic imaginary
  tangent response for frequency observation. Their resistance remains exactly
  zero near Nyquist, where a rounded complex quotient can otherwise create
  spurious negative resistance. The manufactured inertance regressions in
  `tests/lossless_spectrum.rs` compare independent high-precision reactance
  references and prewarp agreement.
  Exact compliance sections use the dual imaginary cotangent response, keeping
  zero resistance near DC. Their nonzero DC storage pole returns a nonfinite
  imaginary response; it is not replaced with leakage. An identically zero
  compliance section evaluates to zero even at DC. This extends the declared
  storage path only: the continuous global checker and tabulated fitting still
  retain their strict continuous-pole admission.
- `discretize::check_digital_passivity` checks the entire frequency circle
  using outward-rounded Bernstein factors of the actual stored coefficients.
  Ordinary sections require established strict Jury stability. Parallel terms
  are admitted by their combined real part; negative individual sections or
  feedthrough can be compensated. Exact Tustin differentiators and integrators
  retain zero real part and separately nonnegative summed boundary-storage
  coefficients at Nyquist and DC. Positive inertance cannot compensate negative
  compliance. Arbitrary marginal-pole numerators remain unadmitted.
  Exact coefficient expansions preserve endpoint zeros and weak negative
  remainders; unresolved conditioning or finite work limits never become a
  pass. This is coefficient-level positive realness, not a roundoff-free
  runtime work guarantee or a physical approximation-error bound.
- `discretize::DigitalFilter::step` — transposed DF-II runtime of the
  parallel bank. `reflectance` is the scattering map
  `(Z−Zc)/(Z+Zc)`. `modulate_delay` peels or applies a known
  bulk delay. `realize_tabulated` is the foundry-to-runtime door:
  vector-fit + bilinear. `realize_tabulated_impedance` is the same
  door after globally certified residue repair and a second interval
  certificate on the actual rounded digital coefficients. Failed repair,
  active output or an unresolved certificate refuses. The report-bearing
  variant retains the final continuous model, original fit diagnostics,
  actual repair perturbation, both global certificates, and final continuous
  and digital maximum absolute errors against the original samples. The
  digital error includes frequency warping; sampled errors are not between-
  sample bounds or evidence of physical validity outside the authored data.
  Preparation has finite work allowances; the audio stepping path gains no
  checks or allocations. `DigitalFilter::enforce_abs_bound` is
  the scattering projection `|H| ≤ bound`. `DelayedFilter` is a
  characteristic port (delay ⊕ residual filter). `scattering_peak`
  measures `max |R|` on a caller grid and changes nothing; render callers
  refuse a peak above 1. DEF-03: the global `1/peak` gain projection
  `enforce_scattering_passivity` is a `#[cfg(test)]` diagnostic only.
  `from_impulse_response` is the exact sampled-`R(ω)` or sampled-`Z(ω)`
  FIR filling of the same port (scattering vs impedance). A TMM bore,
  a muffler, a pulse tube, and a BEM radiation load are fillings of
  that port. Music is not a special case.
- `scattering::ImpedanceScatteringPort` closes the original `DigitalFilter`
  pressure/volume-flow impedance against a positive characteristic impedance:
  `p=d*U+h`, `p=2*a-Zc*U`, hence `U=(2*a-h)/(Zc+d)` at the current sample.
  It requires a full-circle certificate of the actual owned coefficients,
  exposes affine reflected pressure to implicit source/junction solves, and
  advances only the original filter memories. No reflection refit, extra delay,
  gain correction or per-sample allocation is introduced. All boundary outputs
  and candidate filter memories are checked before committing a sample.
  This includes declared exact DC compliance: the original implicit wave solve
  closes its storage pole without a leak or extra sample. G1/G3 tests compare
  pure compliance and series RLC reflection against the independent physical
  midpoint owner, including returned energy and resistor heat; negative
  compliance refuses even in the presence of positive resistance/inertance.
  Reported `p*U*T` is signed supplied work; it does not invent a dissipation or
  storage decomposition, a physical data-error bound, or a runtime energy proof.
  The capacitor/spring mapping follows J. O. Smith, *Physical Audio Signal
  Processing*, "A Physical Derivation of Wave Digital Elements" and
  "Digitizing Elementary Reflectances by Bilinear Transform".

### Analytic multiport impedance derivatives

`mimo::MimoModel::eval_derivative(s)` evaluates the original analytic `dZ/ds`,
including real/conjugate pole groups, every mutual matrix entry, and the
improper term E. Repeated robust complex division avoids forming a squared
pole distance; true poles retain their singular behavior. The acoustic
frequency derivative is `-i*dZ/ds` at `s=-i*omega`, while this crate's positive
axis uses `+i*dZ/ds`. No new fit, state realization, history or passivity
certificate is created. Focused tests compare an independent state resolvent
derivative, conjugacy, direct terms and extreme pole-distance scales. The
assembled-shell MIMO harmonic adapter consumes this original source derivative.

### Dispersive characteristic propagation

`waveguide::dispersion::AllpassSection` admits a fixed first-order coefficient
strictly inside (-1,1). `PassiveWaveguide::with_dispersive_transit` installs
an authored cascade in both propagation directions, beside the original
integer delay and optional fractional transit. Normalized scattering retains
one quadratic energy coordinate per stage/direction; `stored_energy_j` includes
these states. The original preview/commit path refuses nonfinite waves or
energy without publishing any state. Empty cascades preserve original frames;
zero coefficient is an additional exact sample, not bypass.

`WaveguideNetwork::with_dispersive_transits` uses those same line states,
junctions, loads and paired transactions. Allocation counts every stage before
construction, and stepping allocates nothing. Work adds O(total stages) to the
original network bound. Complete one-way phase and group delay include integer,
fractional and dispersive transit once. Half-angle evaluation resolves near-
unit-circle coefficients without DC/Nyquist cancellation.

Coefficients and valid physical bands remain caller-owned. Negative coefficients
provide decreasing phase delay as in stiff strings; they are not an automatic
material fit. No continuum accuracy, attenuation, live retuning, hard-real-time
or cross-ISA claim is supplied. G0/G1/G3 `tests/dispersive_waveguide.rs` compares
independent direct-form and complex-frequency responses, both-direction energy,
exact zero-coefficient delay, budget edges, network parity and refused paired
updates. Allpass storage is never relabeled dissipation or accumulated work.

### Exact resonance states on FIR ports

`DelayedFilter::with_exact_poles` retains conjugate Laplace pairs
`p=-sigma+i*omega`, `r/(s-p)+conj(r)/(s-conj(p))`. A held input advances the
physical state by `z1=exp(p*h)*z0+r*h*phi1(p*h)*u`. Its port output is the
exact interval mean `2 Re(phi1(p*h)*z0+r*h*phi2(p*h)*u)`, sharing the entire
phi-function owner with `MimoZoh`. These coefficients are prepared once;
stepping and the affine boundary preview allocate nothing. The previous
impulse injection and half-strength response are not retained.

`resonance_response_e_minus_iwt` evaluates precisely that discrete pair map,
including complex conjugate residues, for the acoustic owner's pole peeling.
Its cancellation-free denominator retains tiny physical decay and refuses a
true lossless pole without gain clipping or added loss. FIR, compliance,
dispersion and bulk delay are excluded from this pair-only observation.
Exact pairs on an IIR delay line refuse because that line has a different
input clock. Nonfinite candidate states refuse before histories advance.

For positive real residues above the diagnostic denominator floor, stored
energy `|z|^2/r` satisfies `dE/dt=u*y-2*sigma*E`; interval-mean output makes
held-input work `h*u*mean(y)`. Arbitrary complex residues retain their original
transfer semantics but receive no independent passivity/storage claim.
G0/G1 tests in `tests/exact_resonance.rs` compare continuous trajectories and
independent quadrature, input work, driven phase/amplitude, and extremely
narrow resonances. Source-model truncation and overall FIR passivity remain
separate obligations.

### Discrete storage for a plain FIR scattering port

`DelayedFilter::last_fir_energy_window` inspects the last accepted incident
and reflected pressure samples at a positive characteristic impedance (Z_c).
It uses the accepted delay history, including any initial seed. For taps
`h`, let `a[k] = sum_j h[j] h[j+k]` and
`m = 1 - a[0] - 2 sum_(k>0) |a[k]|`. When `m` is positive after a
coefficient-rounding allowance, it lower-bounds `1 - |H|²` at every
frequency on the unit circle.

There is a direct realization of the missing power. Its loss channels are
`sqrt(m) x[n]` and `sqrt(|a[k]|) (x[n] - sign(a[k]) x[n-k])` for each
nonzero lag. Their squared magnitudes plus the reflected channel's squared
magnitude sum to one for every frequency. The combined map therefore
preserves total squared signal norm. Storage at either clock endpoint is
the sum of future squared outputs of these channels and the reflected
channel with zero future input. Multiplying by `dt/Z_c` gives joules.
Advancing one sample gives
`storage_after - storage_before + loss = dt/Z_c (p_plus² - p_minus²)`.
Both storage and loss come from squares of the represented wave state.
The first-law tolerance comes from coefficient rounding and the history norm.

The certificate is lazy and reused until taps change. Direct certification
and window inspection are quadratic in the tap count, with a 16,384-tap
limit. The advance path retains its original waveform arithmetic. This
certificate covers plain FIRs with the stated sufficient margin. IIR,
dispersion, and explicit compliance or resonance stages require their own
storage accounts.

## Invariants

1. Realization parity: partial-fraction evaluation and the state-space
   LU route agree to 1e-12 relative (independent arithmetic).
2. Known-answer identification: a 6-pole system is recovered from
   clean samples to 1e-9 relative response and 1e-6 relative poles.
3. Fitted models are stable and conjugate-closed by construction.
4. The two front ends agree on clean data and disagree DIAGNOSTICALLY
   on aliased data (the cross-check is the artifact detector).
5. A repaired model's poles are bitwise the input model's poles; only
   residues move.
6. Determinism: identical inputs refit bitwise (no RNG anywhere;
   deterministic starting poles, fixed iteration caps).
7. Scaling covariance: fitting `a*H` scales the linear parameters by
   `a` and moves no pole.

## Error model

Typed enums per module (`VfError`, `LoewnerError`, `PassivityError`,
`DiscretizeError`); degenerate input, order, eigensolve failure, sigma
collapse, repair exhaustion, and beyond-Nyquist are all named
refusals. No silent degradation.

## Determinism class

Deterministic: fixed grids, fixed iteration caps, canonical eigenvalue
ordering from fs-la, no time or RNG dependence. Bitwise repeatability
asserted in the battery.

## Cancellation behavior

Pure synchronous computation; longest call (24-pole auto-order fit on
2400 samples) is seconds-class. No `Cx` integration (workspace
`frankensim-ccmn` effort).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None.

- Dispersion stage (music bead 3ez8g.7.2): `DelayedFilter::with_dispersion`
  adds a cascade of identical first-order allpasses
  `H(z) = (a + z^-1)/(1 + a z^-1)` to the line output — stiffness
  realized as frequency-dependent loop delay instead of modal
  frequencies. `|H| = 1` EXACTLY at every frequency, so the stage is
  passive BY STRUCTURE (it reshapes phase, never energy); `|a| >= 1`
  and zero sections refuse; the stage is inert unless requested, so
  every existing consumer is bit-unchanged.
  `first_order_allpass_group_delay` publishes the closed form the
  design math solves against.

## Conformance tests

`tests/vfit.rs` (12): realization parity (two routes, on and off
axis); known-answer 6-pole recovery; noisy fit at the noise floor;
fit-of-a-fit idempotence; scaling covariance; bitwise determinism;
Loewner cross-check clean vs aliased; passivity detect + repair on an
executed near-miss ACTIVE fixture (Hamiltonian crossings present
before, empty after; poles unmoved; KKT residual near zero);
discretization (exact prewarp point; authored 8% in-band envelope
derived from Q-amplified bilinear warp; dropped-prewarp mutation 10x
visible; state-space vs sections parity; non-vacuous f32 probe);
auto-order plateau + overfit refusal; weight-preset visibility (the
inverse-magnitude fit must win at the antiresonance); typed refusals.

Inline discretize runtime tests: DF-II first-order recurrence,
reflectance scattering map, delay peel of a pure `e^{-iωτ}`, identity
`DelayedFilter` delay, tabulated-constant realization.

`tests/characteristic_line.rs` (1): an open viscothermal cylinder's
`Z_in` becomes a characteristic `DelayedFilter`; an impulse returns
inverted near `2L/c` with `|R| < 1`. The same port as a muffler.

`tests/clarinet_casebook.rs` (1): fs-duct TMM clarinet-class bore
(USSA-1976 air, Zwikker-Kosten losses, unflanged radiation) -> 24-pole
fit (order curve logged; peaks within 2 cents authored, measured
0.17) -> passivity certification -> 192 kHz prewarped bilinear biquad
bank re-measured from the digital filter (all 10 peaks within 2 cents
authored, measured 1.22 worst) -> f32 sensitivity logged. JSON-lines
at every stage.

`DelayedFilter::history` / `from_impulse_response_with_history` (bead
3ez8g.4.2): the FIR-mode outgoing-wave ring buffer is readable (oldest
first) and a new exact-FIR line can be built PRE-LOADED with a prior
line's history — the D17 state-lift seam for characteristic-line
reflectance swaps (in-flight waves persist; the new taps govern future
reflections). History longer than the new buffer is truncated at the
OLD end; shorter history zero-pads the old end. IIR-mode lines return
an empty history (no lift claim).

## One-way sampled transfer functions

`observation::fit_interleaved` accepts signed scalar measurements in the
exp(−iωt) convention. It conjugates and Tustin-warps only the even-indexed
training samples, fits the declared order with uniform weighting and signed
feedthrough, then restores the original polarity and gain. The relaxed
least-squares matrix must fit the observation entry budget. A zero training
peak requires all samples to be zero.

Odd indices measure maximum and RMS complex errors on the frozen discrete
filter, both relative to the training peak. The caller owns acceptance
and any further independent audit after order selection. These errors
cover the sampled frequencies only. G1 checks a differential thermometer
against its two exact thermal lags. Reversing the wires reverses the reading.
Changing a withheld sample leaves the entire realization unchanged.

## One-way observation FIRs (IRP M2.5-W6)

`observation::{FirKernel,ObservationFir}` carries the complete source-to-receiver
component FIR data from a declared frequency-domain observation bake. Kernels
have explicit input/output indices and exact integer delay prefixes; fractional
propagation and reconstruction latency are in the producer's taps/metadata.
No vector fitting, positive-real test, clipping or passivity enforcement is
applied. This MIMO convolution is an observation outside the reaction loop;
the SISO-only limitation below concerns rational identification, not FIR replay.

The cold caps are 4096 inputs, 256 output components, 4194304 coefficients and
4194304 shared input-history entries, independently admitted before allocation.
Source/receiver units, provenance, pass band, latency and producer uncertainty
travel in the upstream artifact; replay supplies no defaults for them. Histories
start at zero. Traversal and sums are fixed; identical same-ISA replay is bitwise
deterministic. Product and sum roundoff are retained with a compensated Dot2
accumulator across all taps and source kernels of each output; `transfer_at`
uses the same compensation for its real and imaginary transfer components.
This avoids losing a quiet interference residual when large opposing sources
cancel, without claiming relative accuracy at arbitrary nulls or avoiding
overflow of an intermediate product/sum. `step_into` reuses two cold-allocated
scratch scalars per admitted output and allocates nothing per sample. Invalid input, output shape or arithmetic
overflow leaves all history and the caller's output unchanged. `step` delegates
to this same owner and allocates only its returned output vector.
`observation::tests` covers delayed coherent cancellation, the analytically
known residual of two opposing products, DC transfer/replay parity,
independent DD convolution, error/retry identity, empty/index errors and each
allocation-free cap/cap+1 admission.

## Multiport impedances (IRP M2.5-W3b)

`mimo::common_pole_vector_fit(omega, responses, opts)` fits multiple FRF
channels jointly through this same shared-denominator relocation and
unconstrained residue kernel. It returns one real-rational model per original
channel, with exactly the same pole set and channel-specific residues.
Weight presets apply to the channel-vector norm at each frequency; jointly
zero samples use unit weight. All channels require compatible calibrated units;
this is not sensor-noise whitening. The fit does not average channels or merge
independent fitted pole lists, so opposite sensor polarity cannot erase a mode.
The report gives weighted normalized vector error and physical vector-norm
error. No impedance passivity or repeated-eigenspace resolution is inferred.
`common_pole_residue_fit` reuses the same weighting and unconstrained residue
pass at admitted fixed poles. The first direct consumer is
`fs-modalid::identify_multichannel`; opposite-polarity accelerance/transfer
channels retain their signed feedthrough instead of absorbing it into shapes.

`mimo::mimo_vector_fit(omega, data, ports, opts, reciprocal)` fits a row-major
`ports x ports` impedance with one shared pole set.
- It uses relaxed vector fitting with a single sigma shared across all fitted
  entries.
- With `reciprocal`, it fits the upper triangle of the data's symmetric part.
- Each frequency is weighted by the inverse Frobenius norm of its data matrix,
  so the fit controls matrix-relative error.
- The report gives the max and RMS matrix-relative misfit against the
  original data (asymmetry included) and the data's reciprocity defect.

`MimoModel::state_space` is the scalar block realization times the port
identity. `MimoStateSpace::eval` is the independent parity route.

Shared-pole relocation eliminates each response's unconstrained numerator by
column-equilibrated Householder QR before stacking the common denominator.
For F frequencies, R responses and pole order p, the stacked matrix has at most
`2 F R + 1` rows and `p + 1` columns; four feedthrough-selection QR factors use
at most `8 F (p + 2)` additional doubles. All original mutual responses, frequency
weights, the relaxed normalization row and fixed-direct sigma re-solve remain
in the same least-squares objective. No normal equations or response truncation
are used. A numerically rank-deficient normalized local basis returns
`VfError::SigmaCollapse`; projection never discards an unresolved local direction.
G0 tests compare the projected and original dense solves, including mixed direct
and improper terms and both signs of the fixed-direct fallback. The G1 synthetic
33-port test checks every mutual response and exact replay; it is not a physical
radiation fit or a runtime/accuracy claim for a particular instrument.

`check_mimo_passivity` tests `Z + Z^H >= 0`.
- It uses the dense log grid plus the impedance Hamiltonian
  `[[A - B R0^-1 C, -B R0^-1 B^T], [C^T R0^-1 C, -(A - B R0^-1 C)^T]]` with
  `R0 = D + D^T`.
- A singular `R0` downgrades the certificate to `GridOnly`.
- It refuses unstable models, and models whose `E` is not symmetric PSD or
  whose `R0` is indefinite.

`repair_mimo_passivity_with_budget` runs the same residue repair with an explicit
working-payload byte allowance. It reserves original model/certification scratch
before preparation, checks retained gradients before each added constraint, and
checks the active Gram, LU and blocked-update workspace before each solve. Byte
arithmetic saturates before comparison; exhaustion returns `MemoryBudget` without
publishing a partial model or dropping constraints. Caller-owned source samples,
models and allocator bookkeeping remain separate. The existing unbounded entry
points retain their behavior. G0 tests cover initial/constraint/active-workspace
budget refusals, cap/cap-1, oversized arithmetic and exact agreement with the
original repaired model and perturbation report when the allowance suffices.

`repair_mimo_passivity` moves residues only.
- Each `(frequency, eigenvector)` pair is an exact linear constraint on the
  Rayleigh quotient, anchored on the original model.
- The constraints accumulate over at most 12 rounds, with re-certification
  after each round.
- It reports the coordinate perturbation and the in-band matrix-relative
  change.

`MimoModel::zoh(T)` steps the model by exact zero-order hold.
- Each pole term advances as `exp(p T) x + (exp(p T) - 1)/p u`, per input
  port. This is the state matrix's exponential, with no bilinear map.
- The improper `E` term uses the SISO first-order differentiator.
- With a held input it reproduces the continuous step response at the
  samples (`mimo_zoh_step_response_is_exact_at_the_samples_g1`).

The shared `mimo::load::{MimoLoadLimits,PreparedMimoLoad}` admits proper causal
loads for both waveguide and field propagators. It retains the source model,
declared band/limits, original MimoZoh, continuous report and separate actual
sampled interval-mean report. Both passivity checks must pass; the sampled
report remains GridOnly. It admits 1..=128 ports, at most 256 pole terms and
at most 256 real states, exact finite matrix shapes, stable finite poles,
real residues for real poles, positively oriented conjugate pairs, zero
improper E, a finite positive clock and a source band reaching Nyquist.
The original network's conservative retained-payload budget is checked before
realization. Caller buffers, allocator overhead and cold eigensolver scratch
are outside that budget.

The mean-history/direct methods expose the same accepted interval-mean map
for a simultaneous port solve. Checked step_mean_into advances original ZOH
coordinates without allocation, refusing wrong shapes, nonfinite input,
output or candidate state before accepted history or caller output changes.
Cloning the prepared owner supports a larger transaction; the caller still
owns coupled work validation and whole-step acceptance. The existing
waveguide terminal uses this admission without changing its port solve or
rational integrator. Tests cover original-runtime parity, resource/shape/
passivity refusals, finite-effort state overflow, refusal/retry and abandoned
candidate history preservation.

## Continuous access to an admitted MIMO load

`PreparedMimoLoad::continuous_operator()` borrows the original admitted source.
Its dimension and port count preserve the complete real pole realization;
`state_space(maximum_dense_bytes, cancelled)` calls the existing
`MimoModel::state_space` without balancing, reduction, refitting or timestep
conversion. The explicit matrix payload cap is
`8*(n*n + 2*n*ports + 2*ports*ports)` bytes, checked before allocation under
the original 256-state/128-port bounds. Cancellation brackets this bounded
cold construction, and nonfinite realized coefficients refuse. The instantaneous
`D` is distinct from the original runtime's interval-mean direct matrix. Static
and singular-`D` sources remain representable; each downstream interconnection
owns its algebraic-solvability requirements.

A real pole contributes one coordinate per input port. A conjugate pair
contributes all `Re(z)` followed by all `-Im(z)` in original input-port order,
matching the original real block `[[Re(p),Im(p)],[-Im(p),Re(p)]]`.
`real_coordinates` reads this chart; `candidate_from_coordinates` returns a
candidate of the same original owner with finite, complete endpoint coordinates
and endpoint input. Publication belongs to the enclosing work-checked
transaction. The source, physical clock, limits and both reports are retained.
The next original ZOH step continues the adopted history without resetting poles.

Continuous frequency queries must remain inside the source's declared band.
The view does not change the original source, accepted pole history or reports.
In particular, GridOnly admission is not promoted to a physical storage or
dissipation certificate; terminal work remains an explicit boundary exchange
unless a separate physical storage owner is supplied.

`delayed_mimo_vector_fit` fits the entries after removing caller-declared
delays (`Z_ab = exp(-s tau_ab) Zhat_ab`).
- A delayed entry never carries the improper `s E` term: under a delay that
  term puts `2 w E sin(w tau)` into the Hermitian part.
- `check_delayed_mimo_passivity` and `repair_delayed_mimo_passivity` work on
  the restored model, grid only.

`mimo::delayed::PreparedDelayedMimoLoad` executes that same proper delayed
operator with zero prehistory and the caller's physical clock. Writing
`tau_ab/dt = d_ab + f_ab`, the retarded held input has two constant pieces in
each interval: the older input for `f_ab*dt`, then the newer input for
`(1-f_ab)*dt`. Each original real or conjugate-pair pole is propagated and
integrated analytically over both pieces. Integer delays are exact ring
indices; fractional delays retain their actual duration without interpolation
or rounding. Every mutual entry remains present. The accepted delayed pole
coordinates are term then matrix-entry order; input rings are shared across
all output rows.

The runtime exposes the exact interval-mean history and current-flow matrix
for a simultaneous boundary solve. Current-flow terms occur only for arrivals
inside the current interval. Its discrete frequency query is the transfer of
this held-input/mean-output map, including the two input pieces, rather than a
continuous phase multiplier applied to an ordinary sampled filter. Checked
stepping allocates nothing. Preview may replace candidate pole scratch only;
accept publishes poles and input rings together. Wrong shapes, nonfinite flow,
effort or candidate coordinates refuse without changing accepted history or
caller output. Cloning supports larger coupled transactions.

`DelayedMimoLoadLimits` retains the original proper-source limits and adds a
separate real delayed-state cap (at most 65536) and total input-ring cap
(at most 2^24 values). Source `max_memory_bytes` covers the combined retained
source/report, coefficient, coordinate and ring payload, excluding allocator
bookkeeping and cold eigensolver scratch. Admission checks the restored
continuous operator and the actual sampled mean-output operator separately;
the delay-free residual need not be passive. Both reports remain GridOnly:
neither a Hamiltonian certificate for the transcendental operator nor a joint
discrete storage/closed-loop certificate is asserted. The caller owns the
coupled work audit and complete declared-domain qualification.

G1 tests integrate independent continuous unit-step responses at the exact
arrival times, compare warm harmonic steps with the actual discrete query,
and check integer/fractional first-arrival areas. G3 covers zero-delay parity
with original MimoZoh. G0/G4 cover restored-versus-residual passivity,
resource/refusal boundaries, hidden-coordinate overflow, abandoned previews,
and exact retry of accepted poles and delay rings.

`waveguide::network::multiport::DelayedMimoTerminalSpec` attaches this original
delayed runtime to an unadvanced network's distinct degree-one memoryless
terminals. The same prepared dense solve enforces
`2*a - Zc*u = mean_history + mean_direct*u` at all selected ports together.
Only arrivals inside the current interval enter the direct matrix; later
arrivals remain in the original input rings. No extra feedback sample,
delay rounding or gain correction is added. Existing undelayed attachments
retain their original runtime and results.

All network waves, delayed poles, rings and port observations accept together.
A failed second participant in a paired step leaves the first participant's
complete accepted history unchanged. Frames retain exact held-flow signed
exterior work separately from wave storage and local dissipation; this is not
a synthesized exterior storage law. Both delayed passivity reports remain
GridOnly. The terminal's memory budget additionally reserves the original
installed specification and dense interconnection payload before admitting
the runtime. G1/G3 tests compare fractional mutual arrivals with independent
2x2 held-flow network equations, audit wave/exterior work, preserve original
zero-delay resistor results and compare accepted poles/rings with the original
runtime under abandoned and failed coupled transactions.

The tests check the following:
- known-model recovery (`< 1e-8`) and pole recovery;
- realization parity;
- an exact Hamiltonian certificate on a passive model;
- a planted violation located by the Hamiltonian and repaired;
- delayed known-answer recovery;
- refusals.

fs-bem `mimo_rational_order_ladder` realizes a real aperture matrix.

`certify_delayed_mimo_band_passivity` bounds the continuous restored
impedance over the declared finite frequency band. It intersects direct
outward-rounded entry bounds with centered derivative bounds, then encloses
the Hermitian Schur pivots. Strictly positive pivots certify an interval.
A proved negative pivot at a frequency reports a violation witness.
Subdivision or floating-point frequency-resolution exhaustion reports
`Unresolved`. The caller declares the interval budget. Delay phases use the
`fs-ivl` trigonometric enclosures. The proof applies to the stored
continuous coefficients. Sampled holds, coupled energy and frequencies
outside the band require their own checks.

`fit_delayed_mimo_with_limit` treats `FitOptions::order` as a ceiling.
It tries ascending exact orders and returns the first stable fit within the
inclusive matrix-relative sample tolerance. Exhaustion returns a typed
order-cap refusal with the best finite tested error when one exists.
`repair_delayed_mimo_with_limits` bounds working-payload bytes, residue
updates and sampled operator change. The last permitted update is checked
before the round cap refuses. The perturbation limit is inclusive, and
every refusal returns without a model.

## Causality of sampled data (IRP M2.5-W3b)

`causality::check_causality(omega, data, opts)` tests one response sampled on
a uniform grid that starts at 0 (with a real DC sample) or at half a step.
- It reconstructs every sample below `0.9 W` from the generalized dispersion
  relation with `opts.subtractions` subtraction points (Triverio &
  Grivet-Talocia). The band is extended by Hermitian symmetry, and the
  integrand's poles are integrated analytically.
- A miss larger than the sum of three declared terms refuses with
  `NonCausal`, naming the worst frequency. The terms are: the out-of-band
  tail under `|H| <= tail_bound_ratio max |H|`; twice the trapezoid
  second-difference estimate; and `relative_data_tolerance` propagated by the
  triangle inequality.
- `check_mimo_causality` tests each entry after its declared delay is
  removed. A delay beyond the first arrival leaves an advanced remainder and
  refuses with that entry.

Tests (`causality::tests`): causal rational and delayed responses pass on both
grids; 0.5 ms and 0.2 ms advances and conjugated (`exp(-i w t)`) data refuse; a
pulsating sphere's radiation impedance passes while its conjugate refuses; an
over-extracted matrix delay names its entry; and out-of-range grids, data and
options refuse. A pass is consistency with causality under the declared
assumptions, not a proof.

Resolution: an anti-causal part enters the error as twice its miss from the
subtraction interpolant. Non-causality is resolved only on the band's own
time scale, about `1/f_max`. On the 5 kHz test band a 50 us advance passes
(yto c1, worst ratio 0.17). A delay over-extracted by less than that, such as
the centre distance instead of the gap for finite pistons, is not caught.

The multiport threshold regression calibrates an over-extracted delay using
the scalar rational fixture and the same grid. The threshold is about
94.18 us. Half that advance passes in one mutual entry with ratio 0.170.
Twice that advance refuses the same entry with ratio 15.68. These values
apply to that grid, data and declared tail bound.

## Mechanical wave boundaries and flexure

`impedance::TranslatingMount` uses the series load in mechanical units.
Any number of characteristic lines can act on a common mass, spring and
viscous restraint. Pass their summed impedance in N s/m and blocked force
in N. The returned midpoint velocity in m/s is power conjugate to force.
The elastic state advances in displacement coordinates. G0 checks net
incident work against stored energy for three unequal cables carrying
a payload. The boundary also describes a sliding fixture or a pivoted
bar reflected through its lever arm. It has one translational coordinate.
For a freely moving attachment the caller can supply its clock in Hz.
The inertia term then uses mass times rate directly. `scatter_pair`
returns both reflected velocity waves when the lines have equal
impedance. G1 checks a carriage pulled by unequal lines against its
continuous approach to terminal velocity.

`waveguide::flexural` approximates the travelling root of a tensioned
Euler–Bernoulli member. Suspension cables, conveyor belts and tensioned
filaments use the same inputs. G1 checks belt phase, G0 checks wave
storage and refusal of unresolved transit. Low-frequency phase agrees
through the cubic term. The caller owns the residual propagation delay,
losses, moving-boundary work and high-frequency convergence.

`waveguide::causal_transit` also represents the dispersive root directly
on a sampled grid. Its finite impulse includes distributed drag and added
mass. The short-path projection enforces a causal support and DC value.
The sampled passivity check provides no continuous-band certificate.
Its material law gives the tension and the bending term of the wave
equation a loss factor each. A wave dies at the rate ω/2Q for as long as
its energy is under way, so the time is that of the group and not of the
tension-only wave. G1 solves the complex quadratic of a steel-cored
conveyor belt independently and agrees to 0.1%.
`waveguide::hysteretic` applies the same attenuation in real time with a
short symmetric kernel, one table for all lengths between two ends. A
moving end changes the length of waves already under way. G1 compares it
with the law on a hoist rope of changing length. G0 checks that a static
load passes unchanged and that no frequency gains. A loss linear in frequency below
about 1/N rad per step is not resolved by N pairs.
`waveguide::loaded_span` keeps the directional wave history and caches
these transfers for changing distances. G1 checks the steady transmitted
velocity between two guide rollers with distributed drag. G3 checks
propagation delay under added fluid mass on a towed line. This is an
offline path with lazy setup, up to 900 steps of one-way travel and a
moving station grid of one eighth of a step. Splitting a round trip
requires a resting line. The caller accounts for work at moving supports.
The nondispersive limit uses the stated loss per reference cycle.
`waveguide::guide_span` resolves two force taps by even and odd modes
when near-field bending is important. G1 uses the pinned beam Green
function. `waveguide::short_span` is the lossless, long-wave reduction
between two force ports. It stores the two directions and a first-order
allpass per direction. G0 balances incident energy, work and storage
even for travel shorter than a step. The allpass realizes the requested
group delay at zero frequency only.

## No-claim boundaries

- MIMO covers vector fitting, realization, passivity and the causality test
  of its data. The block Loewner descriptor checks frequency response.
  The closed-loop audit of an in-loop MIMO load is fs-couple
  `closed_loop_audit_reed_bore_radiation`.
- Scattering-form fitting (`|S| <= 1` enforcement for waveguide
  reflection filters) is a recorded follow-up; the impedance form is
  the v1 passivity law.
- The scalar Loewner front end assumes proper-dominant data; the iterated
  stripping handles polynomial parts d and s*e, but heavier improper
  behavior is out of scope.
- Passivity certification is exact only through the Hamiltonian arm
  (`d > 1e-12`); the `GridOnly` class is honest about its weaker
  guarantee (a dip narrower than the grid can hide). Consumers reading
  only the `passive` bool inherit that weaker guarantee — check
  `class` when the certificate strength matters.
- The QP repair minimizes residue movement, not a band-weighted
  perceptual metric; a perceptually weighted repair is a follow-up.
- Discrete-time (z-domain) DIRECT vector fitting is a follow-up; v1
  discretizes the continuous fit.

## Explicit lossless parallel LC storage

`relaxation::ParallelCellSpec::lossless_lc` admits one to sixteen positive finite
inertance/compliance pairs without a resistor. The existing `ParallelCellLoad`
owns their states and midpoint update. Absent resistance is represented by
exactly zero conductance (the inspectable resistance is positive infinity),
not a large finite resistor; no pole damping is introduced. The existing
finite-R constructor retains its original refusals. Every cell still satisfies
the same discrete pressure-flow work identity, with exactly zero resistor loss.
This supplies physical storage for the source-derived, band-qualified
evanescent reflection realization in `fs-couple`; midpoint frequency warping
is an explicit approximation, not an exact-ZOH claim.

## Initialized and flow-driven native series storage

`SeriesImpedance::new_with_state` admits original inertive-flow and
compliance-pressure coordinates and their finite quadratic energy. Omitted
coordinates must be zero. The existing constructor remains zero-initialized.
`affine_pressure`, `preview_at_flow` and `step_at_flow` expose the same
midpoint law to an external simultaneous flow solve; wave-driven and
flow-driven paths share the original state, heat and work update. Neither
route fits, resets or adds dissipation to physical storage.

`WaveguideNetwork::step_with_driven_checked` runs one original native preview,
then an immutable external admission callback, before accepting any wave,
load, observation or clock. A callback refusal retains accepted history;
candidate scratch can change. The callback must defer external publication
until success. Existing `step_with_driven` delegates with no added gate.
This seam supports atomic initialized source/network coupling without a
second network solve or history clone. The source regressions in fs-couple
and the five existing reactive-impedance regressions pass in focused native
builds; this is not a full workspace verification.

### Original MIMO impedance curvature and coefficient jets

`MimoModel::eval_jet` and `eval_parameter_jet` retain Z, Z_s, Z_ss,
Z_theta and Z_s_theta in the original port chart. Authored fixed-group
pole/residue/direct/improper directions include every mutual entry and both
conjugate members; either nonzero stored-pair orientation is accepted.
On exp(-i*omega*t), the derivatives are -i*Z_s, -Z_ss and -i*Z_s_theta.
Signed local tangents confer no passivity, causality, finite parameter-domain
or fit-identification derivative claim.

Binary-separated real/imaginary double-double quotient chains preserve weak
components until final output rounding without an explicit pole reciprocal
or squared/cubed denominator. Work is O(p*p*order), with 48*p*p bytes for
frequency outputs or 80*p*p for parameter outputs and constant scratch.
Source band, enclosing work/memory budgets and cancellation remain caller
owned. Shape/nonfinite/grouping, true-pole and unrepresentable-total refusals
publish no partial jet; source data and runtime history remain unchanged.
Native regressions in `mimo_derivatives.rs` independently differentiate the
original real-state resolvent and Maxwell strength/time-constant laws, and
check conjugate charts, time dilation, extreme unit scales and weak mixed
quadrature recovery.
