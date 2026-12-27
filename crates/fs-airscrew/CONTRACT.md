# fs-airscrew — CONTRACT

Bead: frankensim-wf-root-guzez.5.12.1 (E4.5-i, Wright Flyer program).
Spec: COMPREHENSIVE_PLAN §5.3 (ROUND 6 steady state). Evidence:
prop-geometry-v1 (E1.6) under the frozen registry.

## Spatial disk wash for shared component connections

`slipstream::{AxialSlipstream, incident_matrix}` prepares a fixed-geometry
map from any number of disk-induced velocities to three-dimensional
material-relative incident velocities at receiver points. Every disk declares
its center, unit positive-thrust axis, radius and axial half-extent in radii.
The radial gate uses both transverse coordinates in the actual disk plane.
The coefficient is `1-x/hypot(x,1)` for normalized axial distance `x`, inside
`radial < 1` and `abs(x) < axial_extent_radii`, and zero at/outside the boundary.
Positive `x` is upstream. An extent of two selects the current Flyer's
finite-window law; that cutoff is a model truncation, not wake transport.
The upstream expression is rationalized to preserve weak induction.

The matrix has `3*n_samples` rows and `n_disks` columns, in sample/x-y-z order.
Each column multiplies its rotor's **disk** induction `v_i`; no extra factor
of two is applied. Different radii and canted disks are supported. Invalid
geometry, nonunit axes, empty maps and unrepresentable coordinates refuse
with `slipstream-invalid`. Preparation is synchronous, O(samples times disks),
and allocates the immutable matrix; a changed relative geometry needs a new map.

The shared composition uses existing `AffineSignal` and `signal_map`: select
lane two of each `RotorComponent::loads` into one scalar affine input, then
route the affine vector output to `LiftingSurfaceComponent::incident`. Sample
the first bound-vortex midpoint of each strip, using the same geometry origin
and frame as the disks. Fixed-geometry signal derivatives and identity come
from the existing affine owner. `tests/slipstream.rs` checks the retained axial
law, support boundaries, rotated/translated/scaled geometry, unequal-source
superposition, vector layout, invalid input and weak upstream induction.

This connection is one-way and carries no power: it supplies neither wake
depletion nor a coupled rotor/wake/wing energy theorem. Dynamic rotor `loads[2]`
publishes endpoint induction, so same-window midpoint wing sampling is first
order in that signal; the full rotor owner still uses kernel-probed tangents.
Support boundaries are discontinuous in geometry. Swirl, contraction, skewed
wake transport, shape derivatives and full Flyer migration are not claimed.

## Purpose and layer

L3 (sibling of fs-wing; NEITHER depends on the other — fs-flyer owns the
coupling). E4.5-i ships the BEMT rotor kernel in the w-formulation (valid
through J = 0), Prandtl tip/root loss, the warm-started bounded station
solve with per-station convergence receipts, the declared engine torque
curve, and the rotor spin-up step. E4.5-ii adds fs-flyer's
CoupledPropAirframeStep (Aitken candidate A).

## Public types and semantics

- `BladeStation { r_over_r, chord_m, beta_rad }`, `Rotor { radius,
  n_blades, camber, stations }` — provenance lives with the caller
  (prop-geometry-v1 rules).
- `bemt_solve(rotor, rho, V_axial, omega) -> BemtSolution { thrust,
  torque, ct, cq, j, station receipts }` — CT/CQ/J in the
  prop-geometry-v1 conventions.
- `engine_torque_at_prop_nm(omega)` — 12 hp @ 1025 engine rpm through the
  23:8 chain, flat-torque-then-power-limited (DISCLOSED approximation).
- `rotor_spinup_step(I, omega, Q_eng, Q_prop, dt)`.
- `BemtSolution::power` retains signed shaft and thrust powers, the actual
  annular induced power, and profile-drag power from its accepted states.
- `rotor_spinup_step_with_work` returns signed held-torque shaft motion,
  midpoint mean powers, mechanical work, and actual kinetic-energy change.
- `drive::ShaftDrive` prepares a declared engine rating, rated engine speed,
  engine/propeller speed ratio, constant transmission efficiency and viscous
  bearing loss. `evaluate` takes the actual common propeller speed and output
  command; its torque is the total drive for that coordinate, not per propeller.
- `ShaftDrive::work_over_angle` integrates an evaluated stage torque over the
  caller's accepted relative output travel. Engine work, net output work,
  transmission heat, bearing heat and numerical closure remain separate.
  Finite starting torque can do work despite zero initial instantaneous power.
  This is held-torque work, not a nonlinear source integrator or fuel model.

## Invariants

- The w-formulation momentum balance (V+w)·w = dT/(4πrρF) stays valid at
  V = 0 (static bench states are first-class, not a special case).
- Station marching warm-starts from the inboard neighbor; nonconvergence
  is a TYPED refusal, never a clamped answer.
- The normal quadratic root is rationalized as `2t/(V + sqrt(V² + 4t))`,
  with signed annular loading `t = dT/(4πrρF)`, to retain weak induction
  continuously through zero. Negative inner-annulus loading is compatible
  with positive total rotor thrust; no accepted thrust is clipped to zero.
  Accepted thrust, torque, angle, Prandtl factor and induction are evaluated
  at one identical station state. Both the original velocity tolerance and
  the dimensional annular momentum equation must close at that state.
- Algebraic normal throughflow requires `V >= 0` and `w >= -V/2`, giving
  disk speed `V+w >= V/2` and nonnegative far-wake speed `V+2w`. Empirical
  admission is stricter: accepted braking requires `a=-w/V <= 0.4` for
  `V>0`, exposed as `MAX_BRAKING_INDUCTION`; static states retain `w>=0`.
  The ordinary BEM/high-induction transition at about `a=0.4` is described
  in Moriarty and Hansen, [AeroDyn Theory Manual, NREL/TP-500-36881](https://www.nlr.gov/docs/fy05osti/36881.pdf),
  printed pp. 6–7. A real quadratic root alone does not qualify stronger
  braking. This entry does not import an empirical high-induction correction.
- The ordinary relaxed Picard path retains its warm-start branch. At
  evaluation 96, three nearby, monotonically contracting samples may justify
  a small local secant probe when their measured contraction predicts a
  budget overrun. A sign bracket, compatible local slopes and monotone
  bisection then finish within the SAME 120 force evaluations. The reported
  iteration count includes probes and bisections. No global root search,
  tolerance increase or arbitrary selection among stalled-section roots is
  introduced; ambiguous or unresolved continuation refuses.
- The evaluation-96 finish retains its original bisection arithmetic. If a
  slow passage through the section blend first satisfies the same local
  criteria later, eligibility is rechecked against the actual remaining
  evaluation budget. That late finish interpolates the physical sign bracket
  with normalized residual weights; only finite, strictly interior proposals
  are admitted, otherwise it bisects. The original slope, monotonicity, force
  balance, velocity tolerance and wake-domain gates remain authoritative.
  Probes and interpolation each consume one of the same 120 evaluations;
  eligibility at evaluation 120 cannot trigger another probe. This improves
  local continuation without promising to resolve every valid root within the
  fixed budget.
- A non-real trial quadratic target is not proof that the nonlinear station
  equation has no physical root: section loading changes with induction.
  Such a trial only proposes a bounded half-retreat toward `w=-V/2`, sharing
  the original evaluation budget. It cannot pass convergence or supply the
  real-target contraction evidence required by the local finish. Unresolved
  continuation refuses numerically; a converged root beyond the empirical
  braking limit receives a distinct wake-domain refusal. No reversed-flow,
  turbulent-wake, vortex-ring or universal turbine model is inferred.
- Prandtl F ∈ (0, 1], falling toward the tip.
- Every blade-load path uses the actual incidence `alpha = beta - phi`,
  without angle clipping. Beyond the blend (`|alpha| >= 0.45`), the existing
  `fs-airfoil::flat_plate_separated` baseline gives `Cn = 1.98 sin(alpha)`
  and zero chordwise force. Hence `dT = q c B Cn cos(beta) dr` and
  `dQ = q c B r Cn sin(beta) dr`, including deep-stall braking. Section
  queries share fs-airfoil's inclusive `[-pi, pi]` domain; unsupported
  incidence refuses. This is the declared analytic pressure model, not new
  measured rotor calibration or admission of reversed-throughflow wakes.
- The steady blade law closes `Omega Q = V T + sum(w dT) + sum(D |U|)`.
  Induced power uses each accepted annulus's own induction, including braking
  annuli; it is not `T` times a mean induction. Profile power comes from actual
  section drag, not a residual assigned to heat. Axial wake energy transfer
  remains distinct from local dissipative drag. Negative shaft power means
  air-to-shaft transfer; signed thrust power is zero on a static bench. The
  reported residual is floating-point closure of the declared axial model,
  not physical loss or a whole-fluid energy/passivity theorem. No resolved
  swirl-energy or universal turbine model is inferred.
- Held-torque spin-up integrates both torques over the actual rotation.
  Midpoint mean power includes acceleration from rest and regenerative signs.
  Torques remain held data: freezing a speed-dependent aerodynamic or engine
  torque does not become an exact nonlinear trajectory. Load work is a
  mechanical transfer, not rotor heating. The original speed-only entry point
  shares the same admission and rejects nonfinite torques/inertia and
  unrepresentable power/work. Reversal is signed rather than clamped.
- The selectable shaft drive has finite starting torque and a continuous
  torque-to-power transition. Command scales both source limits; it does not
  switch off bearing resistance. With engine/propeller speed ratio `g`, the
  source torque transforms by `g`, while source power is unchanged. Delivered
  torque is `eta Q_source,prop - b Omega_prop`; transmission heat is
  `(1-eta) P_engine`, and bearing heat is `b Omega_prop^2`. Negative net output
  remains braking, with a separate floating-point power residual. The law is
  unidirectional and refuses reverse speeds and nonfinite results. It supplies
  mechanical power only: fuel use, measured torque maps, redline, electrical
  generation, thermal derating and whole-aircraft passivity are not inferred.
  A frozen sampled torque does not enforce the instantaneous nonlinear source
  power limit throughout an arbitrary finite acceleration step.

## Error model

`rotor-invalid` (stations cap AND cap+1, ordering, ranges),
`operating-point-invalid` (nonfinite/unrepresentable state, V < 0, ω ≤ 0),
`station-did-not-converge` (names the station and unresolved numerical branch),
`station-wake-domain` (high induction or non-normal throughflow),
`station-section-domain` (incidence outside the native fs-airfoil domain),
`station-numerical-invalid` (unrepresentable station arithmetic),
`rotor-dynamics-invalid`.
The configured source/transmission uses `shaft-drive-invalid` for inadmissible
rating, gearing, losses, command, speed or unrepresentable arithmetic.

## Determinism class

Deterministic (det:: transcendentals, fixed iteration order); golden
pinned under `org.frankensim.fs-airscrew.v03-golden.v1`.

## Cancellation behavior

Synchronous pure functions.

## Unsafe boundary

Workspace `deny(unsafe_code)`; none.

## Feature flags

None.

## Conformance tests

`tests/bemt_battery.rs` — V-03 core: the E1.6 HOLDOUT static anchor
(1903 reconstruction at 350 rpm vs the 285 N bench, factor-2 trend band);
CT strictly falling over J 0.1–0.9; η rising to a 0.5–0.95 peak in the
Wright J-class then falling; Prandtl limits + tip bite; spin-up from rest
to the 250–500 rpm equilibrium class against the declared engine curve;
caps at cap AND cap+1; golden at the rail state (J ≈ 0.71).

`tests/station_momentum.rs` independently reconstructs the blade-element
loads and annular momentum from public accepted station states. It covers
the actual flight query that formerly exhausted Picard at positive induction,
retention of the lower branch where three positive roots exist, bounded force
evaluations, and static/advancing states with positive, negative and mixed
annular loading. A constructed `a=0.35` root is recovered despite a non-real
first target; a real `a=0.41` root refuses the high-induction domain. Nonfinite
and unresolved non-real static states refuse explicitly. This is numerical
closure of the declared model, not new validation of the reconstructed rotor
or a universal branch selector.
The same independent strip integration reconstructs induced and profile-drag
powers for static, advancing, mixed-loading and braking states. The original
BEMT force/torque golden is unchanged. `tests/bemt_battery.rs` additionally
checks analytic held-torque spin-up from rest, regeneration, reverse rotation,
load-driven acceleration and exact work/kinetic closure, with nonfinite and
overflow refusals. No additional station solves or allocations are introduced
by the power split; only one relative-speed evaluation per accepted station.
The same battery independently checks commanded torque and power limits,
gear-coordinate power invariance, engine-off bearing heat, negative delivered
power, overflow refusal and exact original reference-torque arithmetic. Source
and passive-loss evaluation is constant work and allocation-free on success.

## No-claim boundaries

- The 1903 radial table is an ESTIMATED reconstruction (prop-geometry-v1
  1903-absence rule); quantitative CT/CQ validation awaits real tables.
- Swirl enters via the section angle only (small-swirl DISCLOSED);
  nonuniform/skew dynamic inflow, blade unsteadiness, and inflow harmonics remain E4.5-ii+.
- The engine curve is a declared flat-torque approximation; the real
  torque-vs-rpm curve is load-bearing and remains an E1 follow-on.
- No airframe coupling here (fs-flyer owns CoupledPropAirframeStep).


## Uniform axial dynamic inflow

`dynamic_inflow::UniformAxialInflow` adds physical axial induction memory
using the Carpenter--Fridovich apparent-air-mass model:
`m_a dv_i/dt = T_blade - 2 rho A v_i (V_axial + v_i)`, with the ideal
normal-disk apparent mass `m_a = (8/3) rho R^3`. The model follows the
normal-flow approximation described in Chen and Hindson, NASA TM-88327,
equation (1), https://ntrs.nasa.gov/citations/19870015049. It is an approximate
uniform-disk closure, not a resolved wake or a fitted arbitrary time constant.

Blade thrust and torque are evaluated at the stored induced velocity using
the same native section force law and radial widths as steady BEMT. No steady
annular momentum solve is substituted for this evaluation. Uniform momentum
transport replaces the steady annular Prandtl closure, so identical steady
radial distributions between the two models are not claimed. Existing BEMT
and station goldens remain unchanged.

A held-input implicit-midpoint step solves the scalar wake quadratic through
its rationalized normal root. It reports induced-coordinate thrust impulse,
transported momentum, apparent-fluid kinetic storage, induced work, transport
work, and numerical residuals. Signed loads and moderate braking remain
explicit; leaving normal throughflow refuses rather than clipping. The model
requires constant positive density and matching rotor radius. Apparent wake
mass is never added to rigid aircraft mass or inertia.

Six native cases establish analytic hover thrust-step and unpowered-decay
refinement, equilibrium/weak-load behavior, signed normal-branch admission,
physical blade-force dependence on stored induction, and impulse/storage/work
balances. The method is second order for held smooth admitted inputs. These
axial reduced-state balances do not establish whole-fluid/body passivity,
skew/crossflow forces, azimuthal harmonics, swirl, wake geometry transport,
blade unsteadiness, or historical calibration.


## Oblique rigid-blade force and hub moment

`oblique::{DiskFrame, AzimuthQuadrature}` supplies a separately selected,
revolution-averaged blade-element law for uniform incident crossflow and
carrier tilt. Each section uses the existing radial widths and native
attached/separated section closure. Its material velocity relative to incident
air is `V_hub + omega_tilt cross r + Omega_absolute r t`. The axial carrier
rate is already included in the absolute shaft speed and is not added again.
The force is `dT n - (dQ/r) t`; its actual arm gives the transverse hub
moment. Positive thrust, physical spin direction and material radial reference
are distinct inputs. Frame admission checks orthonormality without silently
changing geometry. The construction follows the inclined-propeller section
kinematics discussed with figures 93–95 of NASA CR-182121
(<https://ntrs.nasa.gov/citations/19880016976>).

`ObliqueLoads` returns full force, transverse hub moment EXCLUDING axial shaft
torque, required drive torque, profile-drag dissipation, actual section
kinematic power, induced work and a floating-point power residual. The admitted
section law satisfies `F dot V_hub + M_perp dot omega_tilt - Q Omega_absolute
+ T v_i + D_profile = 0` in real arithmetic. Required torque retains its sign;
the aerodynamic axial moment is opposite physical spin. These are local
section-power identities, not a complete fluid/wake passivity result.

Quadrature has 8–512 points in multiples of four, with deterministic antipodal
pairs and trigonometry prepared once. Evaluation allocates no storage and costs
O(radial stations times azimuth points). Nonpositive local tangential speed,
reversed section throughflow, and incidence outside fs-airfoil's `[-pi, pi]`
domain refuse. High-incidence sections within that domain use the actual
angle in the existing separated pressure law. Normal-branch induction
admission remains explicit.
The maximum ignored spanwise speed is reported: a two-dimensional strip law
does not model spanwise force. There is no blade phase, flapping, skew-induced
wake distribution, compressibility, swirl, cyclic pitch or section memory.

Six focused native tests in `tests/oblique.rs` cover the original axial limit,
an independent attached-section midpoint quadrature and azimuth refinement,
physical handedness parity, full frame rotation and shaft/carrier power, and
bounded work/reversed-flow/overflow refusals. The separated-section regression
checks both signs beyond 1.3 radians against pressure projected directly along
the blade normal, independently of the production lift/drag transform. Both
uniform dynamic-inflow and oblique force evaluations must recover that thrust,
shaft torque and profile dissipation. This establishes numerical conformance
of the declared Estimated section model, not propeller calibration.

## Normal-flow first harmonic wake memory and distributed blade induction

`dynamic_inflow::first_harmonic::{FirstHarmonicInflow, HarmonicInduction}`
adds a physical mean plus two first spatial modes:
`v_i(x,y) = u0 + hx x/R + hy y/R`, in metres per second. The radial
reference and `axis cross reference` define the cosine/sine directions;
they are independent of blade handedness and do not follow blade phase.
Dimensional states avoid artificial wake-memory rescaling when shaft RPM changes.

The selected transport closure is the **normal-flow, nonrigid-wake** limit
of Chen, NASA TM-102219, equations (13b), (14), (17), (18) and (21):
<https://ntrs.nasa.gov/api/citations/19900006622/downloads/19900006622.pdf>.
The apparent modal masses are `m0=(8/3) rho R^3` and
`m1=(16/45) rho R^3`. Mean transport remains the native
`2 rho A u0 (V+u0)`; first-mode transport is
`rho A (V+2u0) h/2`. This explicitly selects the nonrigid-wake harmonic
gain; the alternative rigid-wake assumption has different gains/time scales.
It does not implement the source's general skewed-flow matrix.

Actual transverse hub moments supply the power-conjugate loads
`Q=[T, -M dot e2/R, M dot e1/R]`, all in newtons. This follows directly
from `M=sum(r cross n dT)` and `Q dot u=sum(dT v_i)`. The mean and two
moment channels retain separate generalized impulse residuals. They are
reduced modal balances, not a full world-fluid linear/angular momentum account.
No apparent air mass is added to the solid rotor or aircraft inertia.

The moving disk reference contributes `m1 omega_n J h`, where
`J[hx,hy]=[-hy,hx]` and `omega_n` is the **carrier** axial rate, not rotor
shaft speed. This is tangent-frame coordinate transport with zero power in
real arithmetic. Its impulse and measured work are exposed separately; it
is not a physical source. This tangent-plane transport does not represent
far-wake geometry, tilt-induced wake distortion or a resolved air domain.

`step_held` solves the original mean quadratic followed by the coupled
two-mode implicit midpoint equations in closed form, with constant storage
and work. It exposes actual modal kinetic storage, driving/transport/frame
impulses, induced work, transport work, frame work and numerical residuals.
Transport work is nonnegative on the admitted normal branch. Midpoint is
second order for smooth held data and is not L-stable; a coarse transient
still requires refinement. Initial, midpoint and final whole-disk normal
throughflow must be nonnegative; overflow or inadmissible harmonic amplitude
refuses rather than clipping or reverting to uniform flow.

`oblique::AzimuthQuadrature::evaluate_first_harmonic` evaluates the SAME
native section law at each actual radial/azimuth induction value. Induced
work is summed as `sum(dT v_i)`, including both moment ports, instead of
using thrust times mean induction. The zero-harmonic path preserves the
original oblique arithmetic. Prepared 8–512 point quadrature remains
allocation-free during evaluation, with O(radial stations times azimuth)
work. `DiskFrame::rebase_induction` changes the reference of the same
oriented disk; `wake_force_n` provides the conjugate load normalization.
All original positive tangential-flow, normal-flow and angle-domain guards
remain. Higher harmonics, general skew transport, swirl, flapping, cyclic
pitch, wake contraction, ground effects, radial flow force and source
calibration remain outside this model.

Six native G0/G1/G3 cases in `tests/first_harmonic.rs` establish the analytic
exponential modal response, second-order refinement, zero-work rotating-frame
transport, original zero-mode arithmetic, independent attached-section force
and work integration, full-scene rotation, disk-reference re-expression and
domain/late-endpoint refusals. Harmonic response errors at 16/32/64 steps are
`2.4097506965e-4`, `6.0192955857e-5`, `1.5045067779e-5`. These focused native
results do not establish a full Cargo/DSR, cross-platform or physical
calibration gate.

## First harmonic skew-flow transport in fixed disk coordinates

`dynamic_inflow::first_harmonic::skew` extends the existing physical modal
owner with `skew_transport`, `rate_skewed` and `step_skewed_held`. This
explicit selection implements the full first harmonic nonrigid-wake gain
in Chen, NASA TM-102219, equations (13b), (14), (17), (18) and the wind-axis
qualification after (16):
<https://ntrs.nasa.gov/api/citations/19900006622/downloads/19900006622.pdf>.
The original normal-flow API and its exact zero-crossflow arithmetic remain.
This extension supersedes only the earlier absence of general skew transport;
it does not change the original apparent masses, blade law or modal ports.

Incident velocity is material velocity relative to air, without self
induction, expressed in the original disk basis. Let `Vt` be its transverse
magnitude, `Va` its normal component, `u0` the current mean induction,
`U=hypot(Vt,Va+u0)`, `c=(Va+u0)/U`, `Vm=U+c*u0`,
`X=tan(chi/2)=Vt/(U+Va+u0)` and `a=15 pi/64`. With the original positive
power-conjugate forces `Q=[T,-M dot e2/R,M dot e1/R]`, the source gain in
mean/downstream/crosswind order is
`H=[[1/(2U),-aX/Vm,0],[aX/U,4c/(Vm(1+c)),0],[0,0,4/(Vm(1+c))]]`.
The dimensional transport is `rho A H^-1`, in `N s/m`, and acts on total
modal induction. The uncorrected mean apparent mass and total forcing are
used; perturbation-only corrections are not applied. In particular, pure
thrust produces `h_down/u0=(15 pi/32) X` from the actual gain matrix.

Downstream is opposite the incident transverse material-relative velocity:
positive downstream mode means greater induction on the trailing side.
The generally nonsymmetric operator is rotated into the fixed disk basis;
it is neither transposed nor symmetrized. The stored harmonic vector does
not rotate with advance direction, including reversal through zero
crossflow. The original carrier-axis tangent-frame term remains separate
and has zero power in real arithmetic. Apparent air mass is never added to
solid inertia. Modal balances remain distinct from a world-fluid momentum
account.

The physical midpoint equation uses the transport evaluated at its solved
midpoint mean. Each coefficient iteration solves an analytic two-mode block
and mean Schur equation with constant storage. Controls admit 1--64
iterations, finite positive absolute tolerance and relative tolerance at
most `1e-3`; defaults are 32, `1e-12 m/s`, and `1e-11`. Acceptance checks the
original three residual equations against the declared tolerance, not
successive iterate changes. Initial, midpoint and final domain checks
remain: `Va>=0`, the native moderate-braking bound `u0>=-0.4 Va`, and
whole-disk nonnegative normal throughflow. Singular/overflowing algebra,
inadmissible states and unresolved iteration caps refuse without a partial
state. This local bounded iteration is not a global root-uniqueness claim.

`SkewInflowStep` exposes the actual source operator, iteration count,
midpoint residual, original modal impulse/work ledger, and separate diagonal
and signed cross transport work in physical wind coordinates. Their sum is
the actual `u dot (rho A H^-1 u) dt`. The off-diagonal contribution can be
negative and is not friction or heat; no skew passivity or total fluid/body
energy theorem is asserted. Frame work and numerical residuals remain
explicit. The original normal origin uses its analytic path without a
singular wind-direction choice.

Six native cases in `tests/skew_inflow.rs` verify the independent primary
gain against the production inverse, both coupling signs, pure-thrust
downstream equilibrium, exact normal-path parity, vanishing crossflow,
turning/reversing wind and disk-reference covariance, bounded and late
refusals, and nonlinear refinement against an independent 8192-step RK4
oracle that solves the source gain by pivoted elimination. Errors at
16/32/64 steps are `3.27458e-4`, `8.18122e-5`, `2.04498e-5`; the respective
largest coefficient iteration counts are 6, 5, 5. Work/impulse checks use
actual accepted states and the complete nonsymmetric operator.

The normal-throughflow restriction remains even in skew flow; no reverse
throughflow, vortex-ring or windmill-brake branch is introduced. Higher
spatial modes, swirl, flapping/cyclic pitch, radial-flow section forces,
wake contraction, ground effect, transported skewed far-wake geometry and
physical calibration remain outside the model. Native verification is not
a full Cargo/DSR, cross-platform, browser or real-time gate.

## Coupled steady axial and angular annular momentum

`swirl::bemt_solve` explicitly selects two-component steady induction on
the original `Rotor` geometry and section law. It solves
`dT/dr = 4 pi rho F r (V+w) w` and
`dQ/dr = 4 pi rho F r^2 (V+w) u`, with actual blade-relative velocity
`(V+w, Omega r-u)`. The same Prandtl factor enters both equations. These
are the propeller-sign forms of Moriarty and Hansen,
[NREL/TP-500-36881](https://www.nlr.gov/docs/fy05osti/36881.pdf),
equations (9) and (10); the kinematics also appear in NASA's
[high-lift propeller design presentation](https://ntrs.nasa.gov/citations/20160007767),
slides 11 and 13. Tangential induction changes the solved blade loads;
it is not calculated afterward from unchanged axial-model forces.

The `Solution` uses the existing thrust/required-torque and CT/CQ/J
conventions. Every accepted station exposes both actual induced velocities,
blade loads, original dimensional momentum fluxes and their unrepaired
residuals. Power separates `V T`, `sum(w dT)`, `sum((u/r) dQ)`, and
section profile drag from the signed shaft input `Omega Q`. Swirl power
is angular wake transfer, not rotor heating. Its floating-point power
closure remains a section-model identity, not whole-fluid passivity.

Bounded local Newton iteration admits at most 256 original force evaluations
per station, counting Jacobian probes and rejected line-search trials.
Separate relative force and torque gates use only a 16-epsilon original
section-force floor at physical zero crossings. No momentum residual is
replaced, normalized to zero, or assigned to dissipation. Explicit station
seeds support branch continuation; cold starts scale with local rotational
speed and neighboring stations inherit angular velocity. There is no
global stalled-root uniqueness claim or tolerance escalation.

Positive density and shaft speed, nonnegative incident axial speed, positive
disk throughflow, forward blade-relative rotation, the native section-angle
domain and ordinary braking `a <= 0.4` remain admission requirements.
Signed windmilling and torque-free rotation are supported. Invalid geometry,
controls, seeds, arithmetic, physical branches and exhausted iteration refuse
without returning a partial rotor. Existing `bemt_solve` and its goldens retain
their original no-swirl behavior; this separate API supersedes only the
absence of a steady angular-momentum option.

Seven tests in `tests/swirl_momentum.rs` independently reconstruct blade forces,
Prandtl losses and both SI momentum balances, including manufactured hover
and braking equilibria, torque-free windmilling, the weak-loading no-swirl
limit, density/speed scaling, actual swirl-induced force changes, and bounded
and inadmissible solves. Deeply separated manufactured rotors additionally
check both incidence signs beyond 1.3 radians: chord-normal pressure requires
`Q/(r T) = tan(beta)`, so the original momentum laws require `u/w = tan(beta)`.
Their actual loads and signed shaft/wake/profile powers are checked without
the production coefficient transform. They do not establish transient swirl, resolved
helical wake, radial pressure, contraction, skew-flow swirl, compressibility,
historical rotor calibration, full-workspace or cross-platform validation.

## Spatially varying incident flow at propeller blade sections

`AzimuthQuadrature::evaluate_with_incident_variation` samples an explicit
addition to hub-relative incident velocity at each original station/azimuth
point, using the unchanged blade force, self-induction, tilt and section-domain
owners. `section_offsets` exposes the identical ordered geometry for one-time
preparation. The callback can use cached coefficients; no allocation is added
to the force quadrature itself.

`incident_variation_work_w = sum(dF dot delta_V)` is a separate signed air-work
channel in the section power identity. It is neither carrier shaft work nor
profile heat. Spatial variation can create transverse hub moments absent from
a hub-mean flow. Zero variation retains the original loads exactly; a late
callback or section-domain refusal returns no partial load. Callback side
effects remain caller-owned.

The native `oblique` tests independently reconstruct attached loads and work
with 8192 midpoint azimuth samples, check frame covariance and exact zero-field
parity, and exercise late refusals. This interface does not itself provide wake
transport, conservation of the external flow field, spanwise section force,
reversed-flow physics, or a whole-wake energy balance.

## Propeller section tables at local Reynolds number

`RotorInput` supplies the original radial geometry and the section lift/drag
law to the existing blade force owner. Passing an ordinary `Rotor` keeps the
original Estimated analytic model and its arithmetic. `PreparedRotorSections`
binds that same geometry to immutable `fs-airfoil::table::CoefficientTable`
lift and drag residuals and a positive dynamic viscosity in Pa s. The binding
admits only `SurfaceKind::Prop`, the `cl-residual` and `cd-residual` channels,
native convention/provenance records, valid spline storage and native shape
constraints. Native shared-face continuity uses absolute tolerance `1e-10`.
Preparation neither fits nor changes the supplied coefficients.

At every nonlinear station trial, each table is evaluated at
`[alpha, log10(rho |U_relative| chord / mu), 0]`, using the same density,
blade-relative velocity and chord as the original blade dynamic pressure.
Self-induction therefore affects both the incidence and the section Reynolds
number. The two residuals are added to the existing attached/separated analytic
blend. These are residual tables relative to that declared baseline, not
absolute coefficient tables. Native global airfoil and strict fitted-domain
admission remain active; a singleton secondary spline axis retains its native
meaning of no dependence. There is no extrapolation, clipping, fallback to a
different section law or returned partial rotor when a query fails. Lift must
be finite and profile drag finite and nonnegative before force projection.

The source tables remain available with their original dossier and convention
metadata. One binding uses one viscosity and one section dataset over the
rotor's radial geometry. Roughness or specimen condition can be identified by
the supplied source record; no roughness correction, data calibration or
historical propeller validation is inferred. The original station momentum
closure, iteration budget, quadrature and shaft/wake/profile power accounting
remain unchanged. Manufactured table tests exercise actual Reynolds-dependent
forces and strict admission; existing rotor goldens cover the analytic path.

The same binding is consumed by steady BEMT, `UniformAxialInflow::evaluate`,
all oblique force evaluations (uniform, first harmonic and spatial incident
variation), and `swirl::bemt_solve`. The uniform wake evaluates the current
stored induction, without substituting a steady root. Oblique sections use
their local incident flow, carrier tilt and harmonic self-induction in the
same two-dimensional velocity used by dynamic pressure; the declared ignored
spanwise component does not enter section Reynolds number. Swirling sections
use `hypot(V+w, Omega*r-u)` at every axial/angular momentum trial. Geometry
preparation through `section_offsets` accepts the same input binding.

Four additional native G0/G1 tests in `tests/section_tables/flow_paths.rs`
independently reconstruct uniform-wake loads and acceleration, oblique force,
hub moment and separate incident/induced/profile work, and swirling axial and
angular momentum with every original power channel. The oblique oracle uses
2048 midpoint azimuths and the declared manufactured residual directly. A
fitted-domain violation at an outer section refuses across the force APIs.
These checks establish propagation of the selected section law through the
existing flow models, without adding a new wake closure or calibration claim.

## Component v1 wrapper (`component` feature, `3gc12.11.20.4`)

Under the opt-in `component` feature (`dep:fs-exec`, `dep:fs-ports`),
`fs_airscrew::component::RotorComponent<R: RotorInput = Rotor>` exposes the
native rotor laws behind frozen `fs_ports::Component` v1 (`Class::Smooth`,
explicit `StateIdentityCharterV2`, deterministic 2-word state codec, zero
warm-step heap allocations on the success path):

- **Ports (5):** `shaft` (`RotationalTorqueAngularVelocity`, `FlowIn`, width 1:
  receives `-Omega`, returns `-Q` so power entering the rotor is `+Q*Omega`),
  `mount` (`MechanicalForceVelocity`, `FlowIn`, width 1: receives `-v_axial`,
  returns `+T`), `wind` (`MechanicalForceVelocity`, `FlowIn`, width 1: receives
  `+v_wind`, returns `-T`, with `V_rel = v_axial + v_wind >= 0` unless `AxialFlow::Any`, below), `heat`
  (`Heat`, `EffortIn`, width 1: receives `T_amb > 0`, returns `-P_diss`), and
  `loads` (`SignalOut`, width 3: `[T, Q, v_i]`). `output_input_mask` returns
  `0b0111` for every output port (`heat` temperature enters entropy accounting
  only).
- **Inertia ownership:** Blade and hub rotational inertia are intentionally
  absent; attach a kernel rotational `Mass` to `shaft`.
- **Modes & closure:** `RotorInflowMode::DynamicInflow` stores Carpenter–Fridovich
  uniform induction `v_i` with apparent-air-mass kinetic energy
  `0.5 * m_a * v_i^2` (`m_a = (8/3) * rho * R^3`) and advances the coupled
  blade-wake implicit midpoint balance to machine tolerance by bracketed
  Illinois regula falsi (order 2). `RotorInflowMode::QuasiSteady` stores zero
  energy and calls `StationProblem::solve` directly with the same warm-start as
  `bemt_solve` (0-ULP load identity, zero heap allocation). Both modes satisfy
  `P_diss = Q*Omega - T*V_rel - dE/dt >= 0` (refusing negative dissipation
  beyond roundoff) and emit `S_gen = dt * P_diss / T_amb`.
- **`PortTangent` omission:** Intentionally omitted in v1 because generic
  `RotorInput` providers (including residual spline tables and stalled local
  brackets) do not expose analytic section partials `(dcl/dalpha, dcd/dalpha,
  dcl/dRe, dcd/dRe)`. Stopped rotor in nonzero forward axial flow
  (`Omega == 0, V_rel > 0`) evaluates the exact axial-only blade-element
  momentum limit (`phi = pi/2`, `alpha = beta - pi/2`, `dT = -B q c cd <= 0`,
  start-up torque `dQ = B q c cl r`, continuous as `Omega -> 0+`), delegating
  incidence and Reynolds admission to the section law (narrow attached-only
  polars refuse with `station-section-domain`; excessive solidity refuses at
  `a > 0.4`). Exact zero local flow gives zero loads without querying an
  undefined incidence or Reynolds number; nonzero stored wake still loads
  stationary blades in still ambient air. Reversed blade spin (`Omega < 0`),
  reversed incident relative flow (`V_rel < 0`), excessive braking induction
  (`a > 0.4`), and non-positive ambient temperature return typed refusals.
- **Wind from behind (`AxialFlow::Any`, `3gc12.29.49`).** The refusals of `V_rel < 0`, `Omega < 0` and
  `a > 0.4` belong to the default `AxialFlow::Normal`. `UniformAxialInflow::over(AxialFlow::Any)`, and
  `RotorComponent::over` in dynamic-inflow mode, admit every finite axial flow and either spin. With
  `a = -v_i / V`, momentum theory `T = 2 rho A v_i |V + v_i|` holds below `a = 0.348` and above `a = 1.333`;
  between them `v_i` is the mean curve through measured rotors in axial descent, Johnson's baseline cubic
  between `V/v_h = -1.5` and `-2.1` (NASA/TP-2005-213477, tables 3 and 4). The flux is continuous and rises
  with `v_i`, so a thrust has one steady induction, and in the normal range it is the default law bit for bit.
  `step_held`, the quasi-steady mode and the first-harmonic models keep the normal slipstream.
  No claim: the flow in that range is unsteady and only its mean is given; the report's vortex-ring increment
  (its falling branch), edgewise flow and the disk's effect on air it blows forward are left out.
- **Blades that end (`finite_blades`, `3gc12.29.54`).** `UniformAxialInflow::finite_blades` and
  `RotorComponent::finite_blades` give each station the Prandtl factor `F` of the annular solver, for tip and root:
  the blade meets `v_i / F`, the disk's momentum keeps the mean `v_i`. Without it (the default, unchanged bit for
  bit) the blade counts as one of infinitely many. Checked on the 1911 Wright propeller of NTRS 20020080869 by
  `fs-flyer-wasm`'s `comparison`: efficiency within 2.5 % from advance ratio 0.6 to 1.1.
  No claim: the power that propeller takes is 3 to 20 % above the measured one, most at the lowest advance ratio.
- **Public stationary-flow evaluation:** `UniformAxialInflow::evaluate` admits
  `Omega == 0` through the identical section-force owner and retains the
  signed wake momentum, storage, shaft-work, and heat balance. No spin floor
  or fitted drag blend is introduced. The nondimensional `bemt_solve` API
  still requires positive spin because its advance ratio and coefficients
  divide by shaft frequency. Shaft friction, clutch behavior, and reversed
  spin remain separate owners or unsupported regimes.
- **Native coupled blade/wake step:** `UniformAxialInflow::step_rotor` advances
  actual section loads and uniform induction together, using the same bounded
  implicit-midpoint solve as `RotorComponent`. Axial incident velocity, shaft
  speed, geometry, and air density are held over the step; blade thrust and
  torque are evaluated at the solved midpoint induction. The returned
  `CoupledRotorStep` includes those loads and an `InflowStep` with endpoint and
  midpoint induction, momentum impulses, stored wake energy, induced work,
  transport work, and residuals. This is a second-order step for those held
  inputs; shaft inertia and complete system coupling remain separate owners.
  `step_rotor_checkpointed` preserves the caller's typed cancellation error
  and checkpoints the bounded nonlinear search. A narrow bracket alone is
  not acceptance: its best force residual must also satisfy the solve
  tolerance. Both native evaluation and stepping honor the `RotorInput` hub
  radius in radial integration instead of silently substituting the default
  hub. The component delegates to this owner and retains its mechanical-port,
  heat, entropy, and state-codec contracts.
- **Validated oracle:** Registered in `data/validation/component_oracles.json`
  (`closed_form`, hover thrust step vs analytic `tanh` coupled to a rotational
  `Mass` on `fs_system::System`, expected order 2).


## Reciprocal uniform-wake power connection

The existing five-port rotor component remains the default.
`RotorComponent::dynamic_inflow_with_wake` appends a sixth power port,
`wake` (`MechanicalForceVelocity`, `EffortIn`, width1). It receives a finite
signed generalized force `e` [N] into the uniform wake coordinate and returns
the **midpoint** induced velocity `v_i_mid` [m/s]. The diagnostic `loads[2]`
continues to return the **endpoint** induced velocity, preserving its original
meaning and the existing five-port layout.

The native methods `UniformAxialInflow::step_rotor_with_load` and
`step_rotor_with_load_checkpointed` solve the blade/wake balance with that force
held over the step:

    m_a * (v_i_new - v_i_old) / dt
        = T_blade(v_i_mid) + e - 2*rho*A*v_i_mid*(V_rel + v_i_mid)

Actual section evaluation still supplies blade thrust and shaft torque.
The receiver force is not folded into either reported blade load.
`InflowStep::external_impulse_ns = e*dt` and
`InflowStep::external_work_j = e*v_i_mid*dt` are separate from the blade thrust
impulse and induced work. Momentum and energy residuals include both sources.
The original zero-load stepping APIs preserve their arithmetic and cancellation
checkpoints. Existing normal-flow and section admission rules remain in force.

The component's work balance is

    P_diss = Q*Omega - T_blade*V_rel + e*v_i_mid - dE_wake/dt >= 0.

Its wake-port dependency is declared alongside the three mechanical flow inputs
(`output_input_mask = 0b100111`). The heat temperature still affects only entropy.

For a geometry matrix `A` mapping one or more disk inductions to receiver strip
velocities, use the kernel's ordinary `power_map_members` with each rotor column
of `-A`, from each rotor's `wake` port to a receiving wing's power `incident`
port. A receiver returning `-F_strip` then supplies `e = A^T F_strip` back to
the wake, while receiving `incident = A v_i_mid`. The mapped powers cancel:
`sum(e*v_i_mid) - sum(F_strip·incident) = 0`. This is a reciprocal reduced
uniform-wake model with shared time sampling; it does not introduce another
wake or flight integrator. The existing signal-only wash remains available for
prescribed one-way forcing.

This port is available only for dynamic uniform inflow. No reactive annular
quasi-steady wake, swirl, moving wake geometry, or extension of the admitted
flow domain is claimed. Tests in `wake_load.rs` exercise the native force/work
balance and analytic loaded-disk solutions; component cases exercise signed
receiver loads, midpoint power, unchanged zero-load outputs, conformance,
cancellation through the native owner, and warm zero allocations.


## Universal Open-Loop Force Build-Up & Coupled Geared/Passive Propulsion (`section_blend`, `open_loop`, `propulsion`)

- `section_blend` hosts the generic attached thin-airfoil to separated
  flat-plate section closure (`section_lift`, `section_profile_drag`,
  `section_quarter_chord_moment`) shared across lifting-surface and
  propeller-airframe coupling.
- `open_loop` hosts the generic multi-surface twin-propeller `OpenLoopDesign`
  force build-up (`ForceBuildup`, `PlaneCirculatoryLoads`) and damped-Newton
  fixed-control trim continuation (`TrimResult`), consuming caller-supplied
  geometry, `ShaftDrive`, `DragLedger`, and `GasState` with zero aircraft-preset
  constants. `distributed_lateral_loads` assembles roll and yaw moments from an
  already accepted build-up, without a second aerodynamic solve.
- `propulsion` (with submodules `drive`, `dynamic`, `dynamic::{blade_wash,
  first_harmonic, unsteady}`, `passive`, `passive::{dynamic, wake}`,
  `surfaces`, `swirl`, `swirl::wake`, `unsteady`, `unsteady::gust`) couples
  two-way wing/BEMT aerodynamic loads onto `fs-mbd::rigid_spine::rotors` geared
  and passive six-DOF assemblies without silent clamping on stopped/reversed
  rotors or reversed axial inflow.
