# `fs-vkplate` Contract

## Purpose and layer

`fs-vkplate` is a standalone L4 physics and acoustics crate (`[package.metadata.frankensim] layer = "L4"`, own Cargo workspace) providing a time-domain finite-difference solver for struck thin plates, clamped membranes and shallow shells.

It owns:

- Square-grid finite-difference discrete energy operators for clamped membranes (pretension + bending + Berger tension modulation) and free-edged or annular variable-thickness plates and shallow shells (quarter-cell bending energy + von Karman Airy stress function coupling).
- Leapfrog time stepping with either phenomenological two-point `(frequency, T60)` surface loss (`s0 + s1 beta^2`) or source-bound plane-stress Kelvin-Voigt bending viscosity (`fs-material::plane_stress_viscosity::PlaneStressViscosity`), plus optional film generalized-Maxwell, porous pillow, thermoelastic/anelastic shell loss, and spatially graded reference density (`PlateReferenceDensity`).
- Implicit per-sample contact solvers: one-sided power-law normal contacts with Hunt-Crossley loss, coupled multi-contact islands (`contact_island`), joint normal + Coulomb rim friction (`friction_island`, via `fs-contact` and `fs-solver`), and opt-in fixed-preload Hertz-Mindlin tangential shear memory (`mindlin_contact`).
- A slow joint solve can factor up to 128 coupled directions even when many
  open gaps share the island. Only the right preconditioner omits satisfied
  identity rows. Rebuild the selection at each linearization. All gaps still
  respond to the full compliance action and original physical audit. The
  Newton and linear budgets include refinement and matrix probes. G3 checks
  a sliding and sticking carriage with and without 72 extra open gaps.
- Acoustic coupling: lumped adiabatic enclosed air cavities, optional modal cavity couplings, vented ports (`Port`) with nonlinear flow loss and causal baffled-piston radiation, opt-in narrowband reciprocal mutual radiation resistance (`mutual_radiation`), baked modal head/shell radiation (`radiation`, `shell_radiation`), and baffled Rayleigh / closed-body microphone observation (`closed_body`, `port_receiver`).

Dependencies stay strictly Franken-only (`fs-contact`, `fs-la`, `fs-material`, `fs-matdb`, `fs-math`, `fs-qty`, `fs-solver`, `fs-sparse`, `fs-tribo`).

The gas-record adapters in `air_loss` compile the same self-contained
`fs-aeroac/src/cylinder_flow.rs` used for cylinders in other fluids.
The exact axial and transverse laws retain the original public units,
added-mass convention and gas validation. The plate boundary layer
remains a separate surface law.

## Public types and semantics

- `AnnularSupport` integrates a uniform foundation over its nominal area
  and a line bearing's tilt stiffness at its mean radius. Its equal-weight
  footprint selects each sheet's own nodes in local coordinates. To resolve
  four nodes it may widen the outer edge by up to one grid pitch. The
  physical area and tilt stiffness stay fixed. `Link::affine_mount` still
  checks the span of the selected points. G3 compares the elastic work of
  the same off-centre support on two differently sized diaphragms.
- `Instrument::attach_face_contacts` connects matching nodes of two
  unstepped sheets with the same grid pitch, in-plane origin and +z
  displacement convention. Each selected point specifies two thicknesses,
  signed relief, a normal force law per node pair and dry friction. The
  separation of the mid-surfaces minus both half-thicknesses plus relief
  sets the unloaded gap. The same thicknesses set the lever arms for slip.
  The G3 diaphragm-stop test checks equal and opposite impulses and loss of
  contact after increasing clearance. The method makes no interpolation
  claim for offset grids or finite sliding.
- `Instrument::attach_projected_face_contacts` accepts parallel sheets of
  different pitches or xy origins. The upper nodes sample the interface.
  Each selected node needs a lower trace supported by all corners with
  nonzero weight. The same weights read the lower height, displacement
  and nodal rotations and return forces and moments. G3 checks an offset
  valve seat for the load location, rotation work and opposite impulses.
  The caller supplies each sample's area-integrated force law. This
  small-motion description uses fixed projections throughout the step.
- `Instrument::set_hertz_retardation` assigns a common retardation time
  in seconds to selected elastic Hertz contacts before stepping. It
  replaces their Hunt-Crossley loss and retains each site's own stiffness,
  gap and force projection. Zero seconds selects elastic response. G0
  checks that a missing or incompatible stop leaves the entire selection
  unchanged. The wire assembly obtains its half-cycle loss reference from
  the shared `hertz::sphere` law.
- `live::ForceActuator` drives distinct nodes on one or more bodies.
  The same signed ratios distribute force and read displacement. Scheduling
  uses the assembly clock and validates every ramp before changing any of
  the nodal programs. G1 checks the work and impulse of a reversing actuator
  on two free masses. The commanded force is an external input. There is no
  actuator dynamics or efficiency model. Keep the handle with its assembly.
- `live::Live::from_assembly` binds an unstepped structure with one receiver to a surface index, a free point probe, an inactive or newly declared power contact and an optional signed force at an independent node. The solver clock must be an integer multiple of 48 kHz up to 32×. It admits up to 8.5 s of preload and a stability ratio below 0.95. `schedule_force` starts from the current signed force. Nonpositive or nonfinite strike speeds leave the state unchanged. The G3 inspection-cover case checks reversed actuation pressure, arbitrary body ordering, quiescence and an independently launched probe.
- The Bessel basis in `fs-math/src/special/disk_modes.rs` is shared by the plate loading and both BEM table producers. Its finite-order Miller recurrence is scoped to the tabulated disk modes. The circular waveguide test checks two cutoff roots and angular parity.
- `live::Live::launch_probe` accepts a normal traction patch by node and weight. The weights are nonnegative and sum to one. They serve as both a displacement trace and its work-conjugate force map. The interactive `strike` wrapper applies its own pointer bounds before using this same connection.
- `read_pressure` continues native assemblies through silent free flight. Browser presets opt into suspension after sustained quiet to conserve their worklet budget.
- `pressure_basis::PressureBasis` accepts nonuniform pressure modes in
  rad/s, their volume mean squares and boundary integrals in m². One
  projection maps outward displacements to volume and pressure back to
  nodal force. Modes can share a boundary shape with different signed
  multipliers per surface. A vent needs a signed aperture mean for each
  mode. Optional wall integrals use the same energy normalization. The
  projection and the stability calculation's Gram matrices each have a
  16,777,216 coefficient budget. G1/G3 check the two piston reactions
  and air motion of a rectangular chamber under a change of mode scale.
  G0 checks that failed preparation preserves vent inertia. The caller
  supplies orthogonal eigenfunctions, wall geometry and truncation and
  checks coupled stability before stepping.
- `cylinder::Cylinder` computes the rigid-wall pressure basis, the Pierce viscous and thermal wall integrals and the area-mean pressure on a circular vent. `attach` takes the index of a lumped cavity, derives axial phase from each moving end surface and replaces the vent's inner end correction exactly once. Dimensions are metres. The frequency cutoff is in Hz and below the time step's Nyquist limit. Preparation admits at most 65,536 modes, radial argument 128 and 16,777,216 projection coefficients. The G1 calibration-tube case checks the first two axial frequencies, pressure parity and reaction on one moving end. These are reduced linear acoustics with rigid isothermal wall layers and staircase area quadrature.
- Core solver (`src/lib.rs`): `Body`, `Instrument`, `PlateSpec`, `Mic`, `standard_gas()`, stability admission (`stability()`), stepping (`step`, `try_step`), and discrete energy / dissipation accounts (`discrete_energy`, `dissipated_j`, etc.).
- Kit presets and sourced assemblies (`src/kit.rs`, `src/kit_card.rs`): drum and cymbal builders, printed-weight shell scaling, cavity-mode and causal-vent attachments (`attach_cavity_modes`, `attach_baffled_vent_radiation`, `attach_shell_radiation`). All hardcoded drum, cymbal, snare-wire, alloy, striker/rim interface, and Skrodzka (2006) Table 1 preset tables are loaded bit-for-bit via `OnceLock` / `LazyLock` from `data/instruments/descriptions/kit/salamander-kit.preset.tsv` (`frankensim.instrument-preset.v1`) with per-row canonical provenance classes (`tests/preset_cards.rs`).
- Source-bound material and striker definitions (`src/materials.rs`, `src/reference_inertia.rs`): `PlateReferenceDensity` (`Volumetric` and `Areal`), re-exported `GasState` and `PlaneStressViscosity`.
- Contact and friction API (`src/contact_island.rs`, `src/friction_island.rs`, `src/mindlin_contact.rs`, `src/hertz.rs`, `src/coil.rs`, `src/shaft.rs`): `ContactSolveControls`, `ContactRefusalSite`, `ContactSolveError`, `ContactSolveReport`, `FrictionSolveControls`, `FrictionSolveError`, `FrictionSolveReport`, `MindlinContact`, `MindlinContactReport`.
- Acoustic, loss and observation modules (`src/port.rs`, `src/radiation.rs`, `src/mutual_radiation.rs`, `src/closed_body.rs`, `src/air_loss.rs`, `src/film.rs`, `src/pillow.rs`, `src/shell_loss.rs`, `src/annular_membrane.rs`): `Port`, `MembraneTerm`, `mutual_radiation::ResistanceSample`.

## Invariants

- `Body::perforated_plate` removes nodal mass, membrane links and bending stencils at each free circular opening. The outer edge keeps its prescribed condition. The exact remaining area enters the mean-stretch law, while sampled rim geometry has O(grid) error. G0 checks local force and mass, and G1 compares a clamped membrane with a free central aperture against the radial static solution. Extra openings refuse von Karman stress. A vented drum uses the same opening for the air plug and resonant film. Exterior loading retains a full-disc approximation. No claim covers rim reinforcement or resolved through-flow.
- Discrete spatial operators derive from discrete quadratic and quartic energies so linear stiffness operators are symmetric and nonlinear von Karman forces equal the exact gradient of the discrete potential.
- Physical inventory admission (`Body::plate`, `Body::plate_with_reference_density`) requires positive finite thickness, density, and representable positive nodal mass; no silent mass floor is applied.
- Rest-state explicit stability admission (`stability()`) applies the actual assembled stiffness and damping operators in the retained mass metric; unrepresentable operator images return an infinite refusal-sized rate after restoring state.
- `Instrument::select_substeps` queries an ordered set of clock subdivisions
  without changing state. It computes structural stiffness once, evaluates
  gas, viscosity and links at each candidate rate, and checks source bandwidth
  through the selected Nyquist frequency. G0 and G3 cover material refusal and
  equivalent output rates. The estimate excludes contact and large deflections.
- Contact and friction publication is gated by residual, Coulomb capacity, slip/traction alignment, and signed work checks before publishing forces, crush memory, or displacement corrections; `try_step` exposes bounded refusal.
- Causal vent radiation, narrowband mutual radiation, and Mindlin shear histories allocate no heap memory during steady stepping after preparation and account nonnegative physical dissipation separately from backward-velocity numerical storage corrections (`-dt/4 * v_half^T C v_half`).
- External/GPU image exports explicitly refuse features not yet supported by external steppers (nonzero friction, Mindlin attachments, mutual radiation, causal/nonlinear vent radiation, shell radiation).

## Error model

- Offline kit scores require a finite positive duration, strictly increasing stroke times in [0, duration) and finite positive speeds. The G0 `score_tests` cover rejection of the entire malformed score and checks for nonempty, equal-length, float32-representable pressure channels before WAV output.
- Construction, attachment, and parameter admission return typed `Result<_, ...>` errors refusing non-finite, non-positive, non-reciprocal, or out-of-budget inputs (e.g. non-PSD mutual resistance, ports > 128, aperture paths > 4096 coefficients or > 1,048,576 delay samples, overlapping radiation loads).
- Per-sample contact and joint friction solves return typed `ContactSolveError` / `FrictionSolveError` via `try_step`, naming the refusal site (`ContactRefusalSite`). Because earlier prediction stages inside a sample can advance other histories, a failed `try_step` requires restoring from a pre-step clone or rebuilding.

## Determinism class

- Deterministic sequential floating-point execution on a single host ISA using `BTreeMap` and fixed index ordering (no hash-order dependence, no internal PRNG state in core stepping).
- Cross-ISA bit identity is not claimed; floating-point rounding order follows the native CPU implementation.

## Cancellation behavior

- Core per-sample `step` / `try_step` loops run synchronously inside the caller's audio-rate loop without an internal `Cx` parameter; callers bound runtime via sample budgets and poll cancellation between sample blocks.
- Preparation and iterative inner solves enforce explicit iteration and coefficient budgets (`ContactSolveControls`, `FrictionSolveControls`, aperture quadrature caps).

## Unsafe boundary

- `#![forbid(unsafe_code)]` is enforced at the crate manifest level (`[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`). Zero `unsafe` blocks exist in `fs-vkplate`.

## Feature flags

- No optional Cargo feature flags are defined in `crates/fs-vkplate/Cargo.toml`; all modules compile in the default configuration.

## Conformance tests

Unit and verification test modules under `crates/fs-vkplate/src/`:

- `tests.rs` and `bending_quadrature_tests.rs`: discrete operator symmetry, energy conservation, free-edge natural boundaries, and von Karman energy gradient checks.
- `reference_inertia/tests.rs`: scalar vs field equivalence, single callback sampling, subfloor masses, clock scaling across density contrasts, and invalid inventory refusals.
- `contact_island_tests.rs`, `friction_contact_tests.rs`, `friction_joint_tests.rs`, `mindlin_contact_tests.rs`: coupled contact islands, normal/Coulomb joint solves, rounded-pose retry and refusal sites, and Hertz-Mindlin unloading/dissipation balances.
- `radiation_tests.rs`, `shell_radiation_tests.rs`, `closed_body_tests.rs`, `closed_body_alignment_tests.rs`, `microphone_delay_tests.rs`, `microphone_directional_tests.rs`: baffled Rayleigh integrals, cross-mode radiation clusters, closed-body alignment, and fractional-delay/aperture impulse responses.
- `air_loss_tests.rs`, `film_tests.rs`, `flux_tests.rs`, `material_tests.rs`, `material_gas_tests.rs`, `membrane_compliance_tests.rs`, `shape_damping_tests.rs`: material-bound viscosity, film Maxwell loss, gas-state laws, and energy/dissipation accounting.

`fs-vkplate` does not yet implement the `fs-ports::component::Component` trait; it is consumed as a standalone solver rather than through `fs-system`.

## No-claim boundaries

- **Discretization:** Square-grid staircase boundaries and nodal `h^2` quadrature; no cut-cell boundary accuracy claim or automatic spatial/temporal convergence guarantee. Node count alone does not establish audio-band fidelity.
- **Kinematics:** Moderate-rotation von Karman shallow-shell theory without laminate first-moment or rotary inertia (those belong to the native MITC shell formulation).
- **Loss models:** Preset two-point `(f, T60)` damping parameters are phenomenological fits, not measured material viscosity; CuSn8 anelastic loss (`cusn8-eta`) borrows B20 cast-bell data; Mindlin shear holds normal preload and temperature fixed along one proportional tangent axis without wear or thermal state.
- **Acoustics:** Lumped cavity / truncated rigid-cylinder cavity modes omit membrane cutout flow and vortex/jet noise; baffled Rayleigh and narrowband mutual radiation omit shell edge diffraction, broadband causal exterior scattering, and `Im(Z)` reactive loading beyond the explicit added-mass terms.
- **Composition kernel:** `fs-vkplate` is outside the workspace root member list and does not yet expose an `fs-ports::Component` adapter or ledgered `fs-cli` workflow.

## Opt-in H-matrix Airy stress solver adapter (`airy_hmatrix`, `frankensim-alien-w2-root-wbmsu.11`)

- **Claim**: `AiryHMatrixSolver::compile(&Body, HMatrixBuildBudget)` builds a strictly opt-in `fs_solver::hmatrix::HMatrixInverse` over a von Karman `Body`'s exact Airy stress operator (both simply-connected `Band` discs and multiply-connected `AnnularMembrane` plates with affine hole-trace unknowns), exposing zero-allocation `solve`, `Csr`-verified `solve_refined`, and paired both-ordering same-host A/B benchmarking (`run_paired_ab_benchmark`) against `Body::airy_solve`. Default budget caps retained storage at `<= 16 MiB` per plate and targets `eps = 1e-10`.
- **Lane & non-interference boundary**: Default `Body::airy_solve`, `Band`, `AnnularMembrane`, `Body::step`, and all instrument audio renders remain 100% unchanged; no instrument golden is touched or weakened.
- **Refusals**: Typed `AiryHMatrixError` for bodies lacking von Karman coupling (`NoVonKarman`), missing core coordinates, dimension mismatches, and underlying `HMatrixError` budget/rank refusals.
- **No-claim**: Single-core CPU adoption into `Body::step` is gated on measured paired A/B evidence (`>= 2.0x` speedup at `<= 1e-10` relative error) plus separate audio byte-control verification; GPU execution is outside this CPU adapter.
