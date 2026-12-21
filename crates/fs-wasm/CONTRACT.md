# CONTRACT: fs-wasm

> Status: PARTIAL. This crate is a standalone nested workspace that exposes
> browser/WASM demos over existing FrankenSim kernels; it is not part of the
> native Cargo workspace build graph.

## Purpose and layer

Browser surface over FrankenSim numerical leaves and end-to-end campaign
crates. Layer: **L6 HELM / interface surface**. The crate compiles as an
`rlib` for native smoke checks and as a `cdylib` for
`wasm32-unknown-unknown`.

## Public types and semantics

The raw aeroacoustic packet accepts either actuator targets or an external
pressure and opening boundary. `PressureSource` supplies the pressure in Pa
at every solver substep and receives the supply flow in m³/s once per
48 kHz frame. Its retarded receiver contribution is observation only.
A row observer can read all 128 frames while the regular packet retains
the first frame of every eight. Observer callbacks borrow reusable storage
for one call and must not re-enter the device. A mid-packet boundary
refusal invalidates the run. G3 and G5 compare the same external supply
against the direct duct step, with and without full-rate observations.
This interface does not certify any particular source or radiation model.

- Root functions in `src/lib.rs` expose deterministic numerical demos:
  sparse Poisson/heat kernels, Chebyshev/Orr-Sommerfeld probes, QMC,
  interval/Taylor arithmetic, forward-mode AD, FFT, eigensolves, and
  randomized NLA summaries.
- `deep`, `geom`, `pde`, `dynamics`, `certified`, and `campaigns`
  modules re-export broader browser demos over upper-stack crates.
- `geom::marching_cubes` retains its historical Three.js triangle/normal wire
  layout but samples the selected analytic demo field into `fs-viz::Grid3` and
  delegates all polygonization, indexing, budget, and winding semantics to the
  shared native marching-tetrahedra implementation.
- The `#[wasm_bindgen]` JavaScript boundary is compiled only for
  `wasm32`; native builds exercise the same pure Rust functions.
- `brownian` (`src/brownian.rs`) is the BM-01 / BM-05 1-D walk export.
  Step kernels 0–3 follow `docs/FRANKENSIM_BINDING.md` `kernel-resolution`
  (`distinct-meaning`: id 2 is unit-Gaussian teaching, id 3 is Gaussian
  with exact D). Fallible entry points return a typed `Refusal`; they do
  not clamp, do not return `NaN`, and do not treat an empty buffer as a
  refusal. Streams use `StreamKey.kernel = 0x19050001` and `tile = particle`.
- `diffusion1d` (`src/diffusion1d.rs`) is the BM-06 explicit FTCS 1-D
  diffusion export. Operator `L` is the mirrored-ghost zero-flux
  discretisation of `+Δ` without `1/dx²` (entries `-1,+1` on the first
  row; `+1,-2,+1` interior; `+1,-1` on the last row), assembled with
  `fs_sparse::Coo` in ascending column order. This is the opposite sign
  of `laplacian_5pt` (`-Δ`). Each step is `y = L u` via `Csr::spmv`, then
  `u_i <- u_i + r * y_i` with unfused multiply and add. The ratio is
  `r = (diffusion * dt) / (dx * dx)` in that order; `r = 0.5` is
  admissible and `r > 0.5` refuses as `ftcs-unstable` (never a blown-up
  field, never an empty buffer as the refusal). Profiles: 0 spike (unit
  mass at `floor(n/2)`), 1 unnormalised step, 2 two unit-mass-together
  spikes. `diffusion = 0` returns constant frames. No variable
  coefficients, no drift, no implicit schemes, no accuracy claim beyond
  the scheme's order. Determinism class: addition, subtraction,
  multiplication by exact stencil coefficients, one multiply by `r`, and
  one division — plausible `Deterministic` pending FrankenSim G5 evidence.

## Invariants

1. Browser demos call the real crate kernels, not mocks or rewritten JS
   numerics.
2. Public demo inputs are clamped or bounded before allocating or
   iterating so browser calls cannot request unbounded work.
3. Fallible demo paths return `NaN`, empty vectors, or bounded fallback
   values rather than trapping across the WASM boundary. The
   `philox_normals` export is an exception: it returns a typed JSON
   envelope (`ok` / `refusal` / `execution`) and never treats an
   unexplained empty buffer as a scientific refusal. The vessel CVaR
   surface maps canonical `fs-robust` validation errors to `NaN` here instead
   of reintroducing a panic-only risk implementation. A fallback must not be a
   value the payload's own documented meaning would read as a successful
   result: `dynamics::ga_motor_orbit` therefore folds a refused PGA sandwich
   product to `(NaN, NaN, NaN)` rather than republishing the untransformed seed
   point, which would be bit-indistinguishable from a genuine identity image.
4. The nested workspace isolates browser-only dependencies from the
   native workspace dependency policy.
5. TrussPath optimality uses the same `fs-truss-e2e` promotion gate as the
   native campaign. The transcribed sparse arrays and PDHG iterates are bound
   into the private `fs-truss` receipt; only a matching outward certificate
   serializes rank `2`, a verified flag, and finite optimum endpoints. A hard
   error or numerical unavailability serializes Estimated/no-bound fields.
   TrussPath load-path promotion likewise calls the exact shared
   `fs-truss-e2e::certify_load_path` implementation: its six wire fields carry
   rank/flag/outward path endpoints and two exact u32 words for the 64-bit
   replay golden. The golden is a drift sentinel only; promotion authority
   remains the private exact receipt and lower-layer BLAKE3 identities.
6. FRAME wire version 2 applies that same gate to its normalized layout LP,
   then outward-divides verified endpoints by the physical yield stress. The
   four claim fields are appended to the layout block immediately before the
   existing sizing offset, so all earlier layout fields retain their positions.
   FRAME time histories and confidence-curve replays also use the native
   checked `StoryFrame::run_from_time_zero` owner. Source row zero establishes
   force equilibrium, and N rows advance N-1 intervals. The history wire block
   explicitly prepends the initial displacement/restoring shear so all three
   channels retain their original N-row alignment. No local Newmark/fiber
   transcription remains. The original-spectrum fragility diagnostic has one
   level; a failed history or fallible fragility study returns the existing
   refusal body without publishing a partial campaign. Both Stage 4 seismic
   fragility (`drift_limit`) and Stage 5 CVaR mass-minimization (`limit`) use
   the declared standard interstory drift-ratio threshold `0.005` `[m/m]`
   (Hazus-MH 2.1 AEBM Table 6.3, low-rise RC moment frame `C1L`, High/Moderate/
   Low Code, Slight structural damage state), never a sample statistic fitted to
   the ensemble output; if no catalog scale satisfies `limit`, Stage 5 reports
   honest `NaN` design scalars while retaining `limit`, `beta`, and the CVaR
   curve.
7. The browser isosurface is a serialization adapter, not a second polygonizer:
   each indexed `fs-viz` triangle is expanded to three positions plus three
   analytic gradient normals in the documented 18-value block.
8. GrammarForge uses the exact shared `fs-grammar-e2e` simplification assessment
   and summary, not a browser-local interpretation of ShapeProg certificates.
   Its soundness bit additionally requires one assessment per serialized elite;
   a sound strict subset cannot promote the browser headline.
   Its 32-value header preserves the historical fields at `[0..=20]` and adds:
   local radius threshold `[21]`, maximum admitted outward finite-sample check `[22]`,
   typed aggregate status code `[23]`, observed assessment count `[24]`, and
   refusal/non-finite/finite-negative/evidence-refusal/structural-empty/
   conservative-check-exceedance/threshold-mismatch counts `[25..=31]`. The
   `0.02` offset admitted at local threshold `0.03` serializes the sound global
   certificate `0.04`; status remains independently explicit.
9. NeuroShape preserves the field offsets `[0..=21]` of its historical 24-value
   header while separating enclosed-component existence from exact component
   counting. Its closed interval boundary frame can certify only a
   component-count lower bound of one. Header slot `[17]` is therefore always
   the JSON-safe `-1` exact-count unknown sentinel in this tranche; `[20]` is
   `0` for unknown evidence or `1` for a certified enclosed-component lower
   bound, and `[21]` carries that lower bound. The positive-definite
   finite-difference Hessian at the origin is curvature corroboration only;
   without a zero-gradient certificate it is not a critical-point or minimum
   theorem. It and the sampled contour crossings cannot promote these fields to
   an exact count.
10. NeuroShape wire version `NEUROSHAPE_SCHEMA_VERSION = 4` (header slot `[22]`,
   header length 52) publishes a no-tunnel step whose authority is an INTERVAL
   sign margin. Slot `[5]` is `fs_rep_neural::derive_safe_step`'s
   downward-rounded `magnitude_lower_bound / L`, where the margin at `[23]` is
   the inward endpoint of the degenerate IBP enclosure at the origin — a
   certified lower bound on `|f(0)|` — and `[24]` is the derivation's typed
   status (`1` sign-separated, `0` no finite sign margin, `2` malformed
   enclosure, `3` invalid Lipschitz bound). `[5]` is `0` whenever `[24] != 1`.
   The nominal forward pass stays at `[4]` as display data only: version `1`
   published `|f(0)_nominal|/L` at `[5]` as a proven step, which overstated the
   true `|f(0)|/L` because the forward pass's own evaluation error was
   unaccounted for. Version `1` also carried
   `NEUROSHAPE_COMPONENT_EVIDENCE_SCHEMA_VERSION` in `[22]`; that value moved to
   `[25]`. Version `3` keeps every version-2 slot at its position and extends
   the header from 27 to 30 so the report's typed zero-set localization outcome
   (`fs_neuroshape_e2e::SurfaceLocalization`, bead frankensim-o33vo) crosses
   the ABI: `[26]` is its stable status code (`1` localized, `2` valid-empty,
   `3` invalid input, `4` unrepresentable, `5` resource refused,
   `6` cancelled, `7` allocation refused, `8` internal fault; `0` stays the
   reserved no-claim code), `[27]` is the producing stage (`0` success/no
   single stage, `1` grid construction, `2` isocontour extraction). Legacy
   slots `[6]`, `[7]`, and `[15]` are derived, non-authoritative views of the
   typed outcome: every non-finite legacy slot is folded to `NaN` by the
   JSON-safe `fon` encoder, so a valid-empty payload carries `[6] = NaN`
   (the folded `+inf`) and `[7] = +0`, while the native report fields keep
   `+inf`; the typed `[26]` status, never a NaN sentinel, distinguishes
   valid-empty from every refusal. Version `4` keeps `[0..=28]` fixed and
   expands `[29..=51]` into the lossless detailed record. `[29]` is the exact
   diagnostic or cancellation-kind code, `[30]` the axis or stable cancellation
   phase, `[31..=38]` two `u128` contexts as exact high-to-low `u32` lanes,
   `[39..=42]` two `u64` contexts as exact `u32` lanes, `[43..=50]` two `u128`
   contexts, and `[51]` the auxiliary resource code. For ordinary refusals these
   are the native `StageDetail` indices/scalar bits/required/limit; for
   cancellation they carry deadline, observed clock, and quota contexts,
   zero-extending each `u64` placed in a four-lane `u128` field. Other unused
   lanes are `u32::MAX`, never NaN;
   no integer is directly cast to f64. `[28]` carries
   `NEUROSHAPE_LOCALIZATION_SCHEMA_VERSION = 3`, which freezes all status,
   stage, diagnostic, cancellation-kind, and cancellation-phase tables and gates
   interpretation of `[26..=51]`. A consumer that gated on `[22] == 2` or `3`
   refuses this payload rather than silently
   ignoring the typed localization record; version-aware consumers must refuse
   an unrecognized `[22]` before interpreting any slot, an unrecognized `[25]`
   before interpreting `[16]`, `[17]`, `[20]`, or `[21]`, and an unrecognized
   `[28]`, `[26]`, or `[27]` code before trusting any crossing view. The export
   also runs the campaign through `try_run_campaign`, so an inadmissible net or
   geometry serializes an empty vector instead of trapping or publishing a
   partial header.
11. FlutterCert slot `[8]` is the flag of `witness_decay_rate_color`, which names
   exactly one quantity: the LARGEST eigenvalue real part of `A(witness_mu)`.
   Its endpoints are `fs_flutter_e2e::spectral_abscissa_interval`'s
   outward-rounded ones, not a round-to-nearest `−1 + √(μ−1)`, and they are not
   an enclosure of the operator's spectrum — for `μ > 1` the second eigenvalue's
   real part lies strictly below them. The endpoints are not serialized in this
   layout, so the wire format is unchanged.
12. FlowCert is the `fs-flowcert-e2e` campaign, not a browser-local
    transcription of it. `campaigns::flowcert` calls `run_campaign`, so every
    published headline — the MAP-Elites atlas statistics, `all_accurate`, and
    the `map_color_rank` in slot `[7]` — is the report's own, and each point's
    `accurate` bit is the campaign's `converged && profile_error <= tol`. A
    point whose chunked steady-state march exhausts the step cap is published
    as unresolved (`converged = 0`, `accurate = 0`), never as an accurate or
    cleanly-inaccurate point, and it drops the map's color out of `Verified`.
    The payload is `FLOWCERT_SCHEMA_VERSION = 2` in header slot `[8]`; version
    1 was the fixed-step-budget layout with 8-value header and point blocks and
    no way to express an unresolved point. Version 2 keeps every version-1
    field at its old position within the header and within each point block,
    appends `converged`/`steps_run` to each block, and adds `all_converged` at
    `[9]`. Consumers must refuse an unrecognized `[8]` before reading any other
    slot. Only the two spotlight velocity profiles are recomputed in this
    crate, because the native `OperatingPoint` does not carry a profile; that
    re-march is the same chunked loop and mints no claim.

## Error model

The reduced Ornithoid LBM driver initializes its declared physical inlet speed
in the held-force frame. Displayed lattice lift/drag come from the original
solver's last-step impulse on the rasterized airfoil walls, measured from the
populations that actually bounce back; domain-wall reactions are excluded.
This instantaneous resolved-lattice force is not a convergence or dimensional
aerodynamic certificate.

The browser vessel uses `fs-vessel::PourRig::prepare_step` for the same prescribed
rest-to-rest rotation and centrifugal, Euler and midpoint Coriolis forces as
the native pour. It retains its reduced geometry, initial fill and zero
capillarity. A refused force preparation returns an empty campaign payload.
Frames and the final render follow that same native liquid trajectory; fragment
counts refer to connected 2-D liquid components. No 3-D breakup, finite-inertia
vessel dynamics or browser-native parity certificate is implied.
The final mass-map image uses the original exact Beer--Lambert slab integrator,
with bounded work and no 16-sample collision noise. The browser retains its
declared four-lattice-length display slab; this is absorption visualization,
not a calibrated liquid optical material or a refracting 3-D free surface.

No structured error type in v0. Browser-facing functions use bounded
fallback outputs for invalid or failed kernel calls. Native helper
functions may still use ordinary Rust assertions from their upstream
crates when called outside the clamped public surface.
`marching_cubes` maps non-finite input, sampling/allocation refusal, or a
surface exceeding 60,000 triangles to the one-value `[0]` sentinel; it never
serializes a silently truncated/open prefix.
GrammarForge clamps infinite local radius thresholds to the documented public
range. A NaN threshold remains a `NaN` numeric sentinel while separately
serializing `SimplifierRefused` and its count. Non-finite and finite-negative
nominal certificates have distinct typed counts. A transactional core rollback
therefore cannot be laundered as a zero-error successful simplification.

## Determinism class

Deterministic for fixed inputs on one target/ISA, subject to the
determinism contracts of the underlying crates. Cross-browser and
cross-ISA bit identity is not claimed for floating-point visual demos.

## Cancellation behavior

Most browser work is bounded by input clamps and fixed iteration caps.
TrussPath optimum and load-path certificate construction additionally run under
a deterministic `fs-exec::Cx` and poll cancellation through their cold proof
stages. That scoped context uses `CancelGate::new_clock_free`, so constructing
it never reads the unsupported `wasm32-unknown-unknown` platform time source;
its private sentinel request marker is omitted from timestamp accessors and
latency reports. The ORNITHOID e-race registers its candidates with
`KillRegistry::register_clock_free` for the same reason; `register` reads
`Instant::now()` per candidate, which traps in the browser. The browser surface
does not yet expose an external cancellation handle.

## Unsafe boundary

None in this crate. `unsafe_code = "forbid"` is set locally.

## Feature flags

None. WASM-only dependencies are target-gated under `cfg(target_arch =
"wasm32")`.

## Conformance tests

Native unit tests in the nested workspace exercise root demos, campaign
defaults, geometry/PDE/deep modules, flagship headline/determinism cases, and
the exact clock-free TrussPath certificate context. The FRAME helper test compares every advancing displacement/restoring-shear
sample with the native initial-time owner and pins the explicit initial row;
the headline gate requires its replayed final confidence-sequence values to
match the fragility report and its default-spectrum diagnostic to have one
level. The native-host TrussPath
transcription test compares both serialized claim ranks/flags/outward endpoints
and reconstructs the load-path replay golden from its two wire words for exact
comparison against the native campaign; it is not browser execution or
cross-target bit-identity evidence.
The geometry module additionally checks the shared isosurface's triangle-count
wire length, finite unit normals, exact replay, and non-finite sentinel.
GrammarForge tests compare every native/WASM simplification-summary value and
status bit, assert the exact `0.02/0.03 -> 0.04` envelope, and verify that a NaN
threshold serializes typed refusals and cannot promote the headline.
NeuroShape tests assert that the default closed-frame certificate serializes a
lower bound of one but an unknown exact count, while an unenclosed case retains
the same wire shape and claims neither an exact zero nor a positive lower
bound. Both cases pin payload schema version 4 in slot `[22]`, the
component-evidence version in `[25]`, the localization schema version in
`[28]`, and zero detail code in `[29]`. The default case pins `Localized`
with no refusing stage in `[26]`/`[27]`; the unenclosed all-positive case pins
`ValidEmpty`, and a synthesized-outcome battery covers every typed refusal and
its producing stage plus every exact wide integer/scalar/budget/cancellation
context lane. A decoder-shaped conformance fixture accepts only the exact
version-4 bit pattern and refuses legacy versions 1, 2, and 3, zero, future,
fractional, non-finite, and truncated headers before reading any evidence. It
also refuses unrecognized component-evidence or localization schema versions
and unknown localization status/stage/detail codes or malformed integer lanes. A safe-step test
pins slots `[5]`/`[23]`/`[24]` bit-for-bit against the native campaign's
`SafeStepDerivation` and requires the published step to be STRICTLY below the
nominal `|origin_value|/L` that version 1 published, while still
under-estimating the sampled nearest-surface radius; a companion case pins the
`NoFiniteSignMargin` status of a zero-straddling field to the zero radius and
the `0` wire code. A FlutterCert test drives the reaching input
`fluttercert(1.2, 1.9, 8)` (whose witness has `μ > 1`, unlike the graceful
default sweep) and pins slot `[8]` to a `witness_decay_rate_color` whose
endpoints are `spectral_abscissa_interval`'s, strictly outward of the
round-to-nearest abscissa, with the operator's second eigenvalue outside the
claim.
FlowCert tests pin the whole payload field-for-field against
`fs_flowcert_e2e::run_campaign` (including that slot `[7]` is the rank of the
report's own `credibility_color` and slot `[8]` the schema version), assert that
no point claims `accurate` while `converged` is 0, name the default-budget
point whose profile error is inside tolerance but whose march never reaches
steady state and require it to serialize as unresolved, check that the minimum
step budget publishes nine unresolved points and a non-`Verified` map, and pin
the spotlight re-march's `converged`/`steps_run` to the campaign's.
A dynamics test builds a degenerate (non-versor) motor whose sandwich product is
refused and requires the `(NaN, NaN, NaN)` fold rather than the seed point.
Current verification is native cargo test/clippy of the nested workspace plus
any wasm32 build lane provided by DSR or site automation. The wasm32 browser
surface itself remains a build/smoke lane rather than a browser-E2E test suite.

## No-claim boundaries

- Not a packaged public simulator API.
- Not a general certification API; campaign functions surface summaries and
  visualizable traces from lower crates. TrussPath's serialized optimum and
  material-volume path intervals are narrow exceptions and carry only their
  lower-layer receipts' declared graph/LP claims.
- GrammarForge's radius threshold controls local rewrite admission only. It is
  not a global error budget, and no browser consumer may infer
  `max_certified_error <= radius_threshold`. The sampled discrepancy field is a
  conservative outward finite-grid admission check, not a continuum proof or a
  downward-rounded lower bound; the compositional ShapeProg certificate carries
  the declared global algebraic authority.
- NeuroShape's certified-inside witness plus closed positive boundary frame
  proves that at least one enclosed component exists. It does not prove there
  are no additional components inside or outside the frame. The finite-
  difference origin-Hessian check and sampled contour crossings are
  corroborating evidence only. No zero-gradient certificate is present, so the
  Hessian check does not establish a critical point or minimum, and the browser
  surface makes no exact component-count or full homeomorphism claim.
- NeuroShape's safe step is a no-tunnel bound at the ORIGIN derived from that
  point's enclosure and the global Lipschitz upper bound. It is not a Euclidean
  distance to the zero set, not a bound at any other point, and slot `[6]`'s
  sampled `nearest_surface_radius` is localization evidence, never the
  certificate. The derivation is arithmetic conditional on its inputs: it
  carries no field identity, issuer, or portable receipt on the wire.
- The shared promotion gate gives native and browser code the same claim-strength
  rules, but cross-target endpoint bit identity remains unclaimed until a retained
  browser runner or WASM golden exists.
- No browser performance claim without wasm32 benchmark artifacts.
- No guarantee that every native crate feature is available in WASM.
- Tier-2 PDE steppers in `pde.rs` (`topopt_frames`, `wave2d_frames`,
  `gray_scott_frames`, and `fluid_frames`) are explicitly classified as
  `teaching toy outside the FrankenSim claim` (`PDE_TEACHING_TOY_CLASSIFICATION`
  / `PDE_TEACHING_TOY_DISCLOSURES` / `pde_teaching_toy_manifest_json`). While
  they invoke real pure-Rust linear-algebra and FFT leaves (`fs-sparse`,
  `fs-fft`), they advance local dimensionless/display constants (such as
  `E = 1, nu = 0.3`, `buoyancy = 0.12`, `vx * 0.999`, `dens * 0.994`) with no
  material cards, conservation ledger, or physical accuracy certificate.
  Verified in `crates/fs-wasm/tests/pde_teaching_toys.rs`.

## Physical SI laminar vessel studies

`laminar_vessel::run_laminar_vessel`, also exported at the crate root and through
wasm-bindgen, accepts explicit section width/acceleration triples, width
candidates, physical flow/density/viscosity/tension quartets and a wavenumber
interval with kh/Re*kh budgets and CVaR level. The first fluid is nominal;
subsequent rows are the equally weighted band. No dimensionless smoke control
is silently converted to SI, and no synthetic source identity is generated.

The native continuous-band evaluator and canonical CVaR produce all candidate
rows in one sweep. The version-1 packet carries both selected candidates and
actual section thickness, velocity, Reynolds, shear and worst-wavenumber
profiles at the robust width and nominal fluid. The exact packed input/output
layout is documented on the public function. This is a numerical binding, not
a calibrated transient-pour animation or global stability certificate.

Admission checks row shapes and explicit caps (64 sections, 128 candidates,
64 band points and 65,536 section evaluations) before copying inputs or
performing the study. Unsupported physics returns `LaminarVesselError` natively
and a JavaScript error at the wasm boundary; inputs are never clamped and no
NaN/empty/partial result impersonates success. The calculation is deterministic
and contains no jitter or dense eigensolve. Native boundary regressions cover
SI output and selection, repeatability, unsupported bands, invalid fluids/risk,
row shapes and work admission. The historical `run_vessel` smoke export keeps
its separately documented proxy and animation semantics.
