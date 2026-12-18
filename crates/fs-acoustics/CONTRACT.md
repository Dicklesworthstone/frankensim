# fs-acoustics CONTRACT

## Purpose and layer

Layer: **L3 (FLUX)** — NVH and acoustic formulation ladder
(`frankensim-ext-acoustics-core-0ja4`).

`fs-acoustics` supplies the production acoustic propagation and NVH ladder for
FrankenSim: semantic logarithmic acoustic QoIs (`qoi`), lumped impedances and
1-D transfer-matrix duct/muffler networks (`duct`), interior frequency-domain
Helmholtz P1 FEM and time-domain symplectic wave solvers (`interior`),
power-reciprocal structural–acoustic coupling (`coupling`), exterior
Burton–Miller radiation BEM wrapping `fs-bem::helmholtz` alongside analytical
sphere/piston impedance oracles (`exterior`), and uniform-flow convected
Helmholtz propagation plus identity-preserving NVH source records (`sources`).

## Public types and semantics

- **`qoi`**: `AcousticMedium`, `FrequencyWeighting` (`Z`, `A`, `C` per
  IEC 61672-1), `BandwidthKind`, `ObservationGeometry`, `PhasorConvention`
  (`Peak` vs. `Rms`, `e^{-i omega t}` vs. `e^{+i omega t}`),
  `SoundPressureLevel`, `SoundPowerLevel`, `ComplexPower`, and
  `ReciprocityPairing` separating transpose reciprocity from Hermitian active
  power.
- **`duct`**: `AcousticImpedance`, `DuctElement` (straight duct with optional
  attenuation, expansion chamber, side-branch Helmholtz resonator,
  orifice/perforate, rigid/anechoic/complex-impedance termination),
  `DuctNetwork`, `DuctNetworkSolution`, and `DuctPowerBalance`.
- **`interior`**: `Helmholtz1dConfig`, `Helmholtz1dSolution`,
  `SymplecticWave1dConfig`, and `SymplecticWave1dTrace` (frequency-domain P1
  Helmholtz FEM with boundary admittance `beta = rho c / Z`, and staggered
  symplectic time-domain acoustics with strict CFL admission).
- **`coupling`**: `CoupledModalCavityConfig`, `CoupledHarmonicResult`, and
  `CoupledTimeDomainTrace` sharing one discrete interface operator `C_sa`
  between modal structure and acoustic cavity.
- **`exterior`**: `ExteriorRadiationSolver` (delegating to
  `fs-bem::helmholtz` Burton–Miller combined-field integral equation),
  `PulsatingSphereOracle`, `BaffledPistonOracle` (Bessel–Struve radiation
  impedance), and `IrregularFrequencyReport` contrasting Burton–Miller against
  plain CBIE.
- **`sources`**: `ConvectedDuctConfig`, `ConvectedDuctSolution`,
  `NvhSourceKind` (`RotatingEmOrder`, `GearMeshOrder`, `RotorImbalance`,
  `CombustionHarmonic`, `ValveFlowSource`, `LighthillFwhSurface`),
  `NvhSourceRecord`, and `AcousticReceipt`.

## Invariants

1. Every `SoundPressureLevel` / `SoundPowerLevel` binds an explicit reference
   level (`20 µPa` air, `1 µPa` underwater, `1 pW` power, or positive custom),
   weighting, bandwidth, geometry, and phasor convention; adding or comparing
   mismatched conventions refuses rather than silently converting.
2. Active/reactive complex power uses the declared sesquilinear Hermitian
   pairing; transpose reciprocity is never conflated with Hermitian energy.
3. Passivity-requiring boundaries enforce `Re(Z) >= 0`; network and interior
   solves emit explicit active power conservation balances (`P_in = P_absorbed`).
4. Time-domain symplectic integration enforces `c * dt / dx <= 1.0`, conserves
   discrete cavity energy to floating-point round-off on rigid walls, and is
   strictly passive under resistive terminations.
5. Coupled structural–acoustic solves share one discrete operator `C_sa`,
   satisfying `P_{struct->fluid} + P_{fluid->struct} == 0` to round-off in both
   frequency and time domains.
6. Convected duct propagation enforces `|M| < 1` and explicitly flags
   reciprocity breakdown whenever `M != 0`.
7. NVH source records always carry `source_validated_by_propagator_agreement == false`.

## Error model

All fallible constructors and solvers return typed `AcousticError` (in `lib.rs`)
with deterministic refusal precedence: non-finite or out-of-domain physical
parameters (`InvalidInput`), mismatched logarithmic/phasor conventions
(`ConventionMismatch`), non-passive impedance (`NonPassiveImpedance`), CFL
violation (`CflViolation`), transonic/supersonic Mach (`SupersonicMach`),
nonuniform vortical flow (`EscalationRequired`), explicit node/DOF/step cap
breach (`BudgetExceeded`), underlying BEM/linear-algebra refusal (`Solver`), and
cancellation (`Cancelled`). No refusal mutates caller state.

## Determinism class

D0 / same-ISA bitwise deterministic. Pure safe Rust with fixed canonical
traversal order, `fs_math::det` transcendentals, no `HashMap` iteration, no
platform `libm` calls, and content-addressed BLAKE3 receipts (`Color::Estimated`).

## Cancellation behavior

Every iterative or stepped solver (`duct`, `interior`, `coupling`, `exterior`,
`sources`) polls cooperative `fs_exec::CancelGate` / `Cx` at bounded tile/step
boundaries and returns `Err(AcousticError::Cancelled)` without publishing
partial results.

## Unsafe boundary

No unsafe code (`#![deny(unsafe_code)]` at crate root).

## Feature flags

No optional Cargo features. Default build enables the full L3 acoustic ladder.

## Conformance tests

- `crates/fs-acoustics/tests/acoustics_ladder.rs` (6/6 passing on `ts1`,
  `j-30158497307952776`):
  - IEC 61672-1 `Z`/`A`/`C` weighting, SPL/SWL references, phasor convention
    enforcement, and Hermitian vs. transpose pairing separation (`qoi`).
  - Duct expansion-chamber transmission loss, Helmholtz side-branch notch, and
    active power conservation (`duct`).
  - 1-D Helmholtz FEM convergence + power balance and symplectic time-domain
    CFL refusal + rigid-cavity energy conservation (`interior`).
  - Frequency- and time-domain structural–acoustic power reciprocity (`coupling`).
  - Exterior Burton–Miller BEM pulsating sphere, baffled piston impedance, and
    fictitious interior resonance suppression vs. plain CBIE (`exterior`).
  - Subsonic convected Doppler shift, `|M| >= 1` / vortical-flow escalation
    refusals, NVH source identity preservation, and deterministic BLAKE3 replay
    (`sources`).

## No-claim boundaries

- Nonuniform vortical mean flow is not modeled; callers receive
  `AcousticError::EscalationRequired` directing escalation to LEE/APE or direct
  CAA.
- Transonic and supersonic mean flows (`|M| >= 1`) are refused.
- Thermoviscous narrow-gap boundary-layer losses and thermoacoustic
  instabilities are deferred successors, never silently approximated.
- Agreement between two acoustic propagators never validates a turbulence,
  aeroacoustic, or structural source model
  (`source_validated_by_propagator_agreement` is always `false`).
- Receipts carry `Color::Estimated` authority; experimental or certification
  validation remains an external admission act.
