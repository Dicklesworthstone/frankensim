# fs-phs — Contract

## Mechanical reactions and moving pressure faces

`mechanical::MutualLoad` checks the full inertance and resistance matrices
with the diagonal self loads supplied by each side. It applies the two
cross reactions using a single matrix and its transpose for each law.
The owners retain the self terms. G1 checks the relative forces, stored
energy rate and dissipation of two carriages. G3 checks a collective
instability that pairwise checks miss. This is an instantaneous law.
It gives no stability bound for a chosen time step.

`mechanical::PressureQuad` projects the mean motion of four ordered
vertices onto their signed area vector, scaled by a covered fraction.
The transpose distributes pressure equally to the four vertices.
G1 compares mechanical and hydraulic power on an inclined tank wall.
The fraction weights the whole-face mean and does not resolve gradients
inside a partly covered face.

`mechanical::TriangleTrace` takes the exact face mean for linearly
interpolated motion. A solid supplies three Cartesian velocities and a unit
normal. A sheet supplies three transverse indices, with zero motion at a
fixed vertex. `harmonic::impedance::surface_effort` applies the corresponding
area-weighted transpose to constant panel pressures. Positive work enters
the fluid. G1 recovers the moment and power of a hinged gate from both
motion fields. G4 checks cancellation before reading the next 256-panel
tile. Higher-order variation within a triangle is outside the law.

## Sampled multiport impedances

`harmonic::impedance::LoadedMode` interprets a series sample at the bare
frequency ω₀ as R − iω₀M under exp(−iωt). It keeps stiffness fixed, adds
the signed corrections to inertia and resistance, and requires positive
total inertia and nonnegative total resistance. Flow and conjugate effort
use reciprocal coordinate scales. Transfer reactance is evaluated at ω₀
even if the resonance shifts. G1 compares current energy and mutual power
in a two-winding circuit. One sample cannot establish a broadband model
or passivity of the coupled system.

`harmonic::impedance` accepts a finite square Z relating peak effort and
flow phasors by e = Z v. The real embedding of (Z + Zᴴ)/2 uses all real
parts followed by all imaginary parts. Its quadratic form, divided by two,
gives cycle-mean power. `require_passive` uses the resistance matrix PSD
tolerance for this sample. G1 excites a two-port with quadrature currents
and checks signed power against the original voltage and current at each port.

`reciprocal_part` separately returns (Z + Zᵀ)/2 and reports transpose defect
and least projected resistance relative to the original Frobenius norm.
The zero matrix reports two zeros. G3 checks uniform rescaling. The caller
owns comparable port units and admission of the projection. A reciprocal
part can still be active. Neither check certifies a fitted model or a band.

## Sparse quadratic port-Hamiltonian blocks (`sparse::SparsePortHamiltonian`)

`sparse::SparsePortHamiltonian` represents `dx/dt = (J - R) Q x + G u`, `y = G^T Q x`,
`H(x) = 1/2 x^T Q x` using canonical `fs_sparse::Csr` operators `(J, R, Q, G)` and their
precomputed exact transposes, never allocating a dense `n x n` matrix. Admission checks
shape, finiteness, `O(nnz)` exact-transpose skew-symmetry of `J` and symmetry of `R`/`Q`,
and positive semidefiniteness of `R`/`Q` via an `O(nnz)` Gershgorin fast-path with sparse
multifrontal `fs_sparse::SymbolicLdlt` Sylvester-inertia fallback on `symmetrize(A) + 2 * PSD_TOL * scale * I`.
Matrix-free helpers supply `hamiltonian`, cancellation-stable `delta_hamiltonian_polarized`,
`dissipation_rate` (refusing negative rates beyond floating-point rounding), `midpoint_rhs`,
`midpoint_residual`, and checkpointed `apply_midpoint_operator` / `apply_midpoint_operator_transpose`
for `M(dt) = I - (dt/2)(J - R)Q` and its exact transpose `M(dt)^T`. Tested in
`crates/fs-phs/tests/sparse.rs`.
## Physical source resistance witnesses

`ResistanceWitness::try_from_source_rows` checks the original source factors
component by component, including both matrix triangles. This remains true
when another block of the resistance is not diagonally dominant. The normwise
backward-error allowance for a numerically recovered eigenfactor does not
authorize a missing or changed weak physical source. The existing matrix-only
factorization retains its separate numerical allowance. The source-resistance
regressions cover independent weak loss and weak cross-coordinate products
alongside a strong general block, at strengths near `1e-30` and `1e-200`.

## Squirrel-cage induction motor and generator

`circuit::induction::InductionMotor` retains seven original states: two
stator-fixed flux linkages, two referred rotor-fixed flux linkages, relative
mechanical angle, and finite rotor/stator momenta. All electrical axes use the
power-invariant Clarke convention; physical phase power needs no extra 3/2
factor. With `R=rotation(pole_pairs*theta)`, the winding law is
`lambda_s=(Lls+Lm)*i_s+Lm*R*i_r`,
`lambda_r=(Llr+Lm)*i_r+Lm*R^T*i_s`. Positive stator and rotor leakage are required;
perfect coupling is not silently regularized. Zero magnetizing inductance
admits the independent-winding limit.

The determinant is formed as `D=Lls*Llr+Lm*(Lls+Llr)` with scale normalization.
Original magnetic storage uses the nonnegative decomposition
`Hmag=(Llr*|lambda_s|²+Lls*|lambda_r|²+Lm*|lambda_s-R*lambda_r|²)/(2D)`.
The same energy supplies winding currents and
`tau=pole_pairs*Lm*cross(R*i_r,i_s)`. Its constant skew map gives equal/opposite
rotor/stator torque. The shorted rotor obeys `lambda_r_dot=-Rr*i_r`, retaining
induced cage currents, slip, and rotor loss at standstill, motoring, and
generating speeds. No prescribed slip/torque curve replaces those states.

A symmetric flux/angle discrete gradient uses trigonometric divided differences
and an analytic endpoint action, including the continuous zero-angle limit.
The original polarized energy independently supplies the accounting remainder.
Native `StepWorkspace` advances all seven states together; its prepared warm
path allocates nothing. The four ports are stator alpha/beta voltage and the
two shaft torques. `into_system` retains the original storage and tangent for
finite-bus/converter interconnection through `interconnect_mapped`.

Step reporting separates stator copper heat, referred rotor copper heat,
internal bearing heat, electrical work, shaft work, and signed angular impulses.
The heat is the dissipation of the accepted discrete step, not an exact-flow
quadrature claim. Refusal or cancellation preserves caller state and outputs.
`tests/circuit_induction.rs` checks independent steady-state cage phasors and
slip-power relations, second-order rotating-state convergence, original energy
and torque, analytic tangents, lossless energy/momentum, decoupled RL dynamics,
finite DC bus reciprocity, and atomic cancellation/retry.


`PreparedInductionMotor::set_winding_resistances` rebinds only stator and
referred rotor dissipation and the matching checked source-square witness.
It preserves the original magnetic/kinetic storage, mechanical coupling and
allocated Newton scratch, including transitions to and from exact zero loss.
The native workspace refreshes operator dependencies before every step.
Invalid replacements preserve both old coefficients. Source-bound thermal
coupling can therefore reuse one native workspace throughout its endpoint
trials; it remains responsible for the material law and joint heat admission.
This is a numerical reduced induction-machine lane with sinusoidal balanced
windings and constant referred leakages/resistances. The linear constructor
retains its optimized constant-magnetization path. Neither lane resolves
slot/bar harmonics, cage-bar skin effect, hysteresis, temperature-dependent
magnetization, neutral current or 3D field geometry, or claims experimental
validation. The deferred whole-machine induction flagship remains open.

### Reversible radial magnetizing saturation

`InductionMotor::with_magnetizing_curve` accepts an odd-symmetric original
`InductorFluxCurve` for magnetizing current versus magnetizing linkage in the
same power-invariant basis. Both axes share its radial law, so current, torque
and cross-axis incremental response derive from one isotropic energy. With
`a=Llr/(Lls+Llr)`, `b=Lls/(Lls+Llr)`, `ell=Lls*Llr/(Lls+Llr)` and
`y=a*lambda_s+b*R*lambda_r`, the exact elimination is `y=psi_m+ell*i_m`.
Transforming the original knots once admits the energy
`|lambda_s-R*lambda_r|²/(2*(Lls+Llr)) + integral_0^|y| I_m(u) du`, without an
inner constitutive solve or a secant-inductance approximation.

The seven original states, both shaft reactions and separate physical heat
owners remain unchanged. Symmetric radial integral chords, trigonometric
angle work and analytic endpoint actions retain exact discrete constitutive
work; independent polarized endpoint energy retains small changes beside a
finite bias. Source queries, all four split corners and Newton trials must
stay within the original bounded support. A continuous tangent refuses actual
source kinks and support endpoints. There is no extrapolation or inferred
hysteretic heat. `magnetizing_curve()` retains the immutable original source
through preparation and resistance rebinding; returned magnetizing-inductance
metadata is only the zero-flux differential reference. The prepared warm path
allocates nothing. `tests/circuit_induction_saturation.rs` checks independent
original-source energy/current/torque, rotation equivariance, radial and angular
limits, knot-crossing work and tangents, linear-source equivalence, source
refusal/retry, resistance feedback and continuous trajectory/work/heat
refinement. These are numerical G0/G1 checks, not machine validation data.

## Original-flux synchronous saturation

`SynchronousMotor::with_flux_curves` admits two existing immutable
`InductorFluxCurve` sources: d-axis current against `lambda_d-psi_pm` and q-axis
current against `lambda_q`. Their original integrated energies replace the two
quadratic magnetic terms. The same energy gives power-invariant phase currents,
`tau=p*(lambda_d*i_q-lambda_q*i_d)`, reciprocal speed voltage and equal/opposite
rotor/stator torque. Finite inertias, signed external shaft work and the original
native five-state solve remain intact. The existing linear constructor retains
its optimized analytic storage path.

The source curves are authoritative. Returned parameter Ld/Lq entries become
their zero-curve-flux differential inductances; they are reference metadata,
not a saturated constitutive law. Operating points return the actual local
differential inductances using the original scalar one-sided knot convention.
The finite-bus averaged inverter retains the same source handles for current,
torque and differential-inductance queries instead of reconstructing from Ld/Lq.

The motor and prepared inverter can allocate a torque current reference at an
authored fixed d current. They search every original piecewise-affine inverse
q-law branch inside the actual source support and current-magnitude circle,
selecting the feasible root with least absolute q current. If the request is
unattainable, the returned achievable torque explicitly reports the limit.
This bounded allocation preserves the original torque law; it does not infer
MTPA, a voltage-feasible operating point or transient current protection.

A symmetric coordinate split averages original scalar flux divided differences
at both endpoint angles and original angle work at both flux endpoints. A
trigonometric `sinc` expression evaluates angle work without subtracting nearly
equal energies or dividing by a vanishing mechanical angle. The analytic
endpoint action differentiates these same original scalar chords; quadratic
shaft efforts remain midpoint velocities. Independent energy accounting uses
the original scalar energy changes and polarized kinetic differences, never
accepted port work or torque. A true continuous tangent refuses an actual
source kink or support endpoint; bounded Newton chords retain the original
scalar endpoint convention.

Initial currents, operating states, all four split corners and every queried
Newton trial must remain in the original closed source support. There is no
extrapolation, support clipping or inference of a continuous-path support
theorem from accepted endpoints. Refused/cancelled steps leave caller outputs
unchanged and can be retried through the existing workspace. Warm evaluation,
analytic actions and stepping allocate nothing. Independent d/q laws describe
reversible axis saturation only; cross-saturation, hysteresis, temperature,
demagnetization and empirical machine validity require their own source laws.
`tests/circuit_synchronous_saturation.rs` checks original-energy torque,
cross-segment and zero-angle component work, analytic tangents and kink refusal,
linear-source equivalence, domain/refusal retry, and independent nonlinear
finite-bus trajectory refinement with regeneration, shaft reaction and heat.


## Finite-bus averaged synchronous inverter

`circuit::synchronous::inverter::AveragedSynchronousInverter` composes one finite
DC capacitor with the original synchronous machine. Its six states retain DC
charge, two stator fluxes, relative angle and absolute rotor/stator momenta. The
source current and two external shaft torques remain physical power ports. One
capacitor has separate source/bridge current ports; its storage is counted once.

Each prepared step accepts three actual high-side fractions in [0,1], with
complementary low-side fractions. The native power-invariant Clarke vector
supplies winding voltage and draws its reciprocal signed DC current. Current
is evaluated directly, including at zero bus voltage; regeneration charges the
finite bus. Frozen high/low on-resistances contribute their actual duty-weighted
phase conduction to the original winding-side resistance. Six channel heats,
winding copper and bearing heat describe the same native dissipation. Reported
phase voltages include each voltage drop and the resulting floating-neutral
shift; machine terminal work is distinct from bridge input work.

Modulation refreshes the original J/R and matching resistance witness in fixed
storage. A positive source-derived 2x2 electrical factor, checked against the
unchanged R by the existing componentwise native gate, retains zero/rank-one
losses and weak signed off-diagonal coupling without subtracting large phase
factor products. Native Newton traversal and Jacobian factors refresh every
step; the original component discrete gradient and Hamiltonian remain unchanged.
Warm calls allocate nothing and rebuild no interconnection. Any solve/report
refusal or final cancellation restores previous J/R/witness and duty metadata,
and leaves both caller output buffers unchanged.

This is forced-synchronous averaged conduction with nonnegative initial and
accepted DC charge, without clipping or a between-endpoint positivity theorem.
Unequal high/low resistances can change actual loss under a common duty shift;
the ideal voltage/current map remains common-mode invariant. No dead time,
diode/recovery/switching/gate heat, ripple RMS correction or device safe-area
claim is inferred. Focused `tests/circuit_synchronous_inverter.rs` checks physical
bridge states, power/neutral/current signs, successive modulation and witness
refresh, refusals, and an independent changing-duty d/q/finite-bus ODE refinement.

## Finite battery synchronous inverter

`circuit::synchronous::inverter::battery` composes the original finite SOC/OCV
battery, polarization and bus capacitor, a positive physical lead resistance,
the separate inverter capacitor, and the complete saturated-or-linear
synchronous machine into one nine-state native solve. The original chemical
charge, capacitor charges, winding fluxes, relative angle and absolute shaft
momenta all evolve together. Finite lead resistance produces inrush and voltage
drop; signed current supports motoring, cell depletion and regenerative charging.

Held physical high-side fractions may change each interval. Updates preserve
every stored coordinate and the Hamiltonian while refreshing reciprocal bridge
coupling and the matching checked source-loss witness in fixed scratch.
Preparation owns the reusable workspace; successful warm steps allocate nothing
and rebuild no interconnection. Original OCV-knot integration and saturated
magnetic storage remain the constitutive owners.

`BatteryInverterStep` owns one nine-state native record, the original
`BatteryInterval`, a shared physical `InverterInterval`, independent inverter
storage change and lead current/heat. The standalone `InverterStep` retains its
six-state native record and public physical fields. Signed battery terminal,
lead, bridge, winding and shaft work remain independently visible, with eleven
physical heat owners. Battery, lead, inverter, native-storage/dissipation and
total-work gates use interval changes/work rather than absolute background
stored energy. Only the two shaft torques supply external work to this complete
drive; finite-bus transfer is internal.

SOC exhaustion/overcharge, negative inverter bus, invalid duty, energy refusal
or cancellation publish no state and restore the previous complete modulation
stamp. This remains an averaged bridge and reversible equivalent-circuit
battery lane: PWM ripple, switching heat, protection and thermal drift require
their own laws. Endpoint support does not certify bounds between endpoints.

Focused tests specify an independent plateau-OCV polarization/two-bus circuit
oracle, changing-duty motoring and regenerative braking, original saturation
plus an OCV-knot crossing, and late-cancellation rollback/retry. These added
native tests have not been executed in the current resource-limited environment.

### Finite elastic load on the battery-driven synchronous machine

`circuit::synchronous::inverter::battery::shaft` appends shaft twist and finite
load angular momentum to the original battery/inverter/synchronous-machine
state. All eleven coordinates evolve in one native solve, so load acceleration
and shaft strain feed back through rotor motion, back EMF, winding current,
finite bus voltage and chemical charge within the same interval.

The fixed coaxial law `T=k*z+c*(omega_rotor-omega_load)` applies equal/opposite
rotor/load reactions. Native skew coupling owns spring exchange and a positive
source row owns shaft damping. Original absolute rotor/stator momenta remain;
stator recoil is not silently grounded. Changing duty and external
rotor/stator/load torques preserves stored state and Hamiltonian parameters.

Original battery and inverter interval accounts are reused. Inverter rotor
work includes external torque minus shaft reaction; the complete solve supplies
only the three external absolute-speed torque works. Battery, lead, inverter,
elastic shaft, load kinetic, total storage and all twelve physical loss
channels have separate balance gates. Spring and load kinetic changes use
compensated differential quadratic energy. Successful warm steps reuse fixed
scratch. Refusal restores the complete electrical/mechanical stamp and
publishes no caller state.

This is a finite coaxial lumped shaft with fixed passive coefficients. Zero
stiffness/damping are admitted limits; rigid constraints, gear ratios,
distributed shaft modes, backlash and fracture require their own laws. The
original averaged inverter and battery support boundaries remain.

Focused tests specify exact two-inertia midpoint motion, convergence to the
continuous damped oscillator, full dq/circuit/elastic-load transient refinement
across command steps, and final-cancellation rollback with deterministic retry.
The independent reference helpers were compiled/executed separately to check
the physical oracle. The native implementation tests have not been executed
in the current resource-limited environment.

## Synchronous PM and reluctance electromechanics

`circuit::synchronous::SynchronousMotor` retains two stator-frame flux linkages,
relative mechanical angle and absolute rotor/stator angular momenta. Electrical
angle is pole-pair count times relative angle. POWER-INVARIANT alpha/beta and d/q
coordinates have electrical power `v_d*i_d+v_q*i_q`, with no 3/2 multiplier.
Phase order a,b,c, positive rotation and the phase-peak to power-invariant PM
linkage conversion are explicit; the phase voltage transform removes only the
unsupported three-wire common mode. Returned phase currents have zero sum.

One angle-dependent magnetic energy owns both PM and saliency torque,
`tau=p*(psi_pm*i_q+(Ld-Lq)*i_d*i_q)`, and their reciprocal speed voltages.
Zero PM linkage gives synchronous reluctance. The original constant skew map
applies equal/opposite torque to finite rotor/stator inertias; internal bearing
drag heats relative motion, while external torque work uses absolute speeds.
Native interconnection with finite converter buses and a held physical inverter
vector retains all charge/flux/angle/momentum states in one simultaneous solve.

The original prepared nonlinear solver consumes a symmetric source-owned
discrete gradient and its analytic endpoint Jacobian. Stable trigonometric
divided differences retain the zero-angle limit; each quadratic kinetic effort
remains its own midpoint velocity. Independent constitutive energy differences
use original d/q flux deviations and momenta. Copper/bearing heat, signed port
work and internal angular impulses use the accepted discrete effort. These are
second-order discrete quantities, not exact transient integrals. Successful warm
steps allocate nothing; explicit native Newton/backtracking limits, cancellation
and finite physical reporting precede caller output publication.

The linear constructor is a numerical balanced sinusoidal coaxial reduction
with frozen Ld/Lq, PM linkage, resistance and inertia; explicit original-flux
saturation is described above. Neither lane infers cross-saturation,
cogging, iron/brush/switching losses, demagnetization, thermal evolution, a neutral
current path or a fixed stator. Field/dynamometer validity stays with the caller.
`tests/circuit_synchronous.rs` checks phase power, PM/saliency signs, analytic
storage/tangents, RL limits, independent d/q ODE refinement, reaction/energy/heat,
finite-bus motoring/regeneration, and transactional refusal/retry.

## Reciprocal commutated motor and generator

`circuit::motor::DcMotor` retains armature flux and both absolute rotor/stator
angular momenta. Its one signed SI coefficient owns `emf = k*(omega_r-omega_s)`
and `tau_em = k*i` through the same native skew exchange. Electrical input is
voltage; rotor/stator inputs are external torques, with current and absolute
speeds as outputs. Both electromagnetic and viscous bearing torques act equally
and oppositely, so only the external torque sum changes total angular momentum.
No stator reaction, rotor inertia, winding inductance or regenerative sign is
discarded. Finite converter buses compose through `interconnect_mapped` into
one original flux/charge/momentum solve, without lagged electrical torque.

`PreparedDcMotor` reuses the exact quadratic held-input propagator. Independent
positive source observations integrate winding `R*i^2` and bearing
`b*(omega_r-omega_s)^2` on that same trajectory; these describe the native heat,
not extra losses or fixed fractions of an energy deficit. Actual interval means
provide electrical/shaft work, internal torques, back EMF and angular increments.
Cold preparation is explicitly bounded. Successful warm steps allocate nothing;
native admission, complete reporting and final cancellation precede publication.

This is a numerical frozen-parameter coaxial DC machine, with linear inductance
and viscous internal bearings. It does not model commutation ripple, saturation,
brush/iron losses, thermal evolution, 3D moving axes or a silently fixed stator.
Physical data and applicability remain caller-owned. SI reciprocity reference:
MIT MAS.865, https://fab.cba.mit.edu/classes/MAS.865/topics/motors_and_actuators/index.html.
Focused `tests/circuit_motor.rs` checks analytical startup/stator recoil,
four-quadrant equilibria, shorted generation with independent copper/bearing
integrals, external torque work, finite-bus motoring/regeneration and transactional
refusals. These are numerical checks, not dynamometer or full-drive qualification.


## Signed physical port observation

`PortHamiltonian::output_from_effort_into` is the allocation-free owner of
`G^T effort` for original real port outputs. It reuses the existing physical-map
two-word accumulator, retaining product/FMA remainders and signed cancellation.
Direct ODE/descriptor observation, ordinary/prepared discrete-gradient outputs,
and complex harmonic response use the same contraction arithmetic. Complete
effort dimensions and finite representable arithmetic are required; no small
coefficient is discarded. The periodic pHS adapter consumes this owner for
feedback, work audit and nonlinear output spectra, so a weak overtone survives
cancellation of stronger modal contributions. This adds no physical mode,
changes no constitutive law, and is not an arbitrary-precision guarantee.

Focused regressions in `prepared_step` and `harmonic_response` use exact signed
mode cancellation, a known product remainder, direct/prepared parity, and an
independent complex relaxation response. Workspace outputs remain unpublished
on refusal; the low-level effort contraction documents its scratch semantics.

The reciprocal held-input map `G u` and signed port-work contraction now use
that same two-word arithmetic in ordinary, prepared and descriptor discrete
gradient stepping. Opposing large actuator loads retain their smaller net force;
positive and negative port work, including declared nonlinear source power, are
combined before multiplying by the physical duration. No state, port, physical
coefficient or solver tolerance is changed. The contractions allocate nothing,
refuse nonfinite or unrepresentable products, and retain prepared publication
and retry semantics. This is finite-precision arithmetic, not arbitrary-precision
or overflow-cancellation support. Work remains independent of stored-energy
change and loss. Prepared exact ZOH shares the signed-work owner and uses the
original physical output at zero duration; its existing cached exponential and
integral contractions are otherwise unchanged. Focused `prepared_step` tests
cover analytic unit-mass driving/braking, product remainders, an algebraic
resistive port, zero-time observation and transactional forcing refusals.

`PortHamiltonian::resistance_power_from_effort` similarly contracts the original
`effort^T R effort` through both factors before final rounding. Ordinary,
prepared and descriptor discrete-gradient ledgers share this arithmetic and
retain the physical duration and any independently authored nonlinear loss
before rounding the heat. The nonlinear periodic-orbit audit uses the same
owner. This prevents a quiet collective dissipative direction from disappearing
between opposing modal efforts. R, source witnesses, state evolution, solver
tolerances and constitutive laws are unchanged; heat is not reconstructed from
the energy balance. Raw active mutations retain their signed power.

Nonlinear passive and supplied callbacks also retain both words and product
remainders through the original effort/flow contraction and supplied-power
balance. Small physical losses survive large cancelling internal exchanges,
without allocating, changing the constitutive callback, or tightening the
existing admission tolerance. G0/G1 regressions retain a unit resistor's heat
beside a large skew exchange through the actual prepared step, every coordinate
ordering, and an independently known binary product remainder. Unrepresentable
nonzero power products refuse instead of silently becoming zero heat.

The contraction allocates nothing, performs O(n^2) work, and refuses invalid or
unrepresentable inputs. It does not certify positivity near arbitrary numerical
nulls or support arbitrary-precision/overflow cancellation. Focused G1/G3 cases
in `tests/prepared_step.rs` check independent rank-one loss, coordinate
permutations, product remainders, exact lossless directions, descriptor parity
and signed active mutations. Normal and subnormal physical results remain
admitted when only a compensation tail rounds below range; validated zero-time
steps return zero heat without forming an unrepresentable instantaneous loss.
The pHS orbit regression repeats the independent
cycle balance on three sampling grids.

## Explicit synchronous converter gate cycles

`circuit::converter::switching::PreparedSwitchCycle` advances the original
converter flux and both bus charges through every supplied complementary gate
interval. Binary connections use the SAME original J/R/G and constant L/C
storage as `AveragedBuckBoost`. State is continuous at commanded edges; no
projection, fictitious gate work or storage reset occurs. The independently
integrated winding/four-channel conduction heat includes resolved current
ripple and its correlation with each channel's actual conducting interval.
It is not a square of cycle-mean current or an additional averaged-loss debit.

The caller can hold currents over a complete cycle or supply one current pair
per original interval. Each pair multiplies its own voltage-time integral.
Complete-cycle state-energy change, accumulated native work/heat, channel heat
and terminal work are independently reconciled under explicit absolute/relative
energy allowances before either output buffer publishes. Cancellation at any
interval or the final checkpoint leaves accepted state unchanged. Per-interval
native energy gates remain authoritative, with no weakened solve admission.

`centered_pwm` compiles the two positive-bus connection windows on a common
carrier. Simultaneous edges are grouped; exact zero/one duty produces a static
connection. Nonzero pulses with indistinguishable floating-point edges refuse.
The actual compensated interval duration is the owner clock. Explicit work
limits admit at most 64 intervals before cache allocation. Identical connection
and duration pairs share a native exact propagator; successful repeated cycles
add no allocation or exponentials. The electrical inputs and all authored
interval slots remain distinct even when propagators share a cache.

This resolves prescribed ideal complementary switching and its conduction
loss, including negative current, with frozen source-admitted on-resistance.
It adds no semiconductor transition law, dead time, diode/recovery loss, gate
or output capacitance, transition heat, discontinuous-current clamp, controller,
state-triggered commutation or safe-operating-area claim. Temperature/source
validity stays with the owning material/coupling layer. Full switching-device
and closed-loop drive qualification remain beyond this numerical gate owner.

Focused G1/G2/G3 regressions use independent physical-current/voltage ODEs and
five original heat channels. They cover arbitrary gate/source sequences,
static native parity, cache reuse, exact gate limits, a nonzero ripple-heating
case with zero averaged current, centered-PWM refinement over a fixed physical
horizon, and transactional limits/refusals. They do not assert native execution
or measured semiconductor validity merely from their presence.

### Switched voltage sources and resistive loads

`switching::voltage_driven::PreparedVoltageDrivenSwitchCycle` composes those
same gate intervals with the existing finite-resistance voltage terminals.
Both source/load currents evolve with the capacitor voltages throughout each
interval, rather than being frozen at a sampled edge. Sources may be held for
the whole cycle or changed at each authored interval. The original inductor
flux and bus charges remain continuous, including during regeneration.

The returned `VoltageDrivenStep` retains each source's signed work, both
terminal-resistor heats, and all five internal conduction heats. Positive
heat integrals include resolved ripple; squared mean current is not used.
The complete-cycle gate reconciles storage and all physical transfers using
the actual transfer scale, excluding unchanged stored energy. Every native
interval gate remains authoritative. Cancellation or late refusal publishes
neither output. Shared caches bound preparation by distinct connection/duration
pairs and warm stepping adds no allocations or matrix exponentials.

Focused `circuit_converter::voltage_switching` tests compare independently
integrated Kirchhoff/current/voltage/heat equations, static native parity,
regeneration, load-ripple heating, cache reuse, and cancellation/refusal/retry.
This joins existing linear physical owners; semiconductor transition physics,
dead time, diode recovery, device cards and thermal feedback remain unclaimed.

### Regulated demand during prescribed PWM

`switching::power_load::PreparedPowerLoadedSwitchCycle` composes the original
three-state nonlinear converter owner on each binary `SwitchInterval`. Both
finite-resistance ideal voltage supplies and the existing regulated-load
current-limit/foldback laws are solved simultaneously at every numerical substep.
Flux and both bus charges continue across all gate edges. Identical gate/duration
pairs reuse a native workspace; `PowerSwitchCommand` still belongs to each
original physical interval, preserving source/current and gate/load correlation.

The existing physical-interval cap and an explicit 1–256 subdivisions per
interval bound warm work. A compensated final remainder must reproduce each
authored gate duration exactly in the represented clock, with every substep
positive, or preparation refuses. `integration_steps()` exposes the number of
native solves to charge to a coupled thermal trial. Newton counts sum and the
reported residual is the maximum accepted substep residual; no single algebraic
certificate is fabricated for the composed cycle. Preparation allocates, while
warm cycles reuse fixed-size native scratch.

`PowerLoadedSwitchCycleStep` separates original endpoint storage change, net
converter bus work, five internal conduction heats, two source-resistor heats,
signed ideal-source work, actual load delivery and curtailment. It reports
numerical mean source currents and only the final discrete load points, without
assigning a fictitious cycle-average branch mode. Independent endpoint/accumulated
storage, converter, each source/resistor/load, and whole-cycle power balances
gate publication. Their scales use actual cycle transfers, excluding untouched
stored-energy data. Any substep, applicability, arithmetic, budget or cancellation
refusal preserves both output buffers.

These are explicitly refined native discrete-effort quadratures, not exact
continuous-time integrals. Subdivision convergence measures temporal error;
neither energy closure nor nonlinear convergence establishes stability or root
uniqueness. The prescribed complementary gates add no dead time,
diode/recovery/gate/transition losses, automatic control or finite source energy.
Focused regressions check original native parity, independent switched SI ODE
state and seven-heat refinement, resolved winding ripple heat, changing commands
over shared caches, actual branch curtailment, numerical work limits, and
transactional retry.

## Centered complementary PWM gate programs

`circuit::converter::commutation::pwm::CenterAlignedPwm` prepares a bounded
periodic gate program for the existing independent-device terminal contract.
Each leg supplies its own high fraction and dead time. Symmetric blanking
places half of each dead interval on each side of the ideal centered edge,
so actual interior high/low ON times are `d*T-t_dead` and
`(1-d)*T-t_dead`. This convention is not turn-ON-only delay.
Exact zero/one fractions hold the low/high gate continuously.

The fixed eight-edge/nine-interval representation allocates no heap storage.
Coincident transitions apply atomically, including zero-dead-time OFF/ON pairs.
Compensated duration accumulation preserves every represented edge and the
period; actual channel-ON and both-OFF durations are exposed separately.
An erased interior pulse or unrepresentable positive blanking interval refuses
instead of clipping duty or silently suppressing switching.

Programs repeat with the same boundary gates. `PwmProgram::admit_after`
checks direct concatenation; a different boundary gate command requires an
explicit transition interval. The native commutation owner still resolves all
currents, diode distortion, heat, storage and source/load work. The scheduler
claims neither feedback stability nor device transition/recovery/gate dynamics.
Focused regressions cover the maximal two-leg deck, coincident edges, held
endpoints and boundary refusal, invalid/erased pulses, an independent triangular
carrier and time-rescaling oracle, and native diode-cycle parity with a
hand-authored physical gate deck.

## Explicit dead-time and body-diode conduction

`circuit::converter::commutation::PreparedCommutatedSwitchCycle`
retains the original inductor flux and two finite bus charges while closing
both physical half-bridge midpoint KCLs. Each of four MOS channels has an
independent gate command, authored positive finite ON and OFF resistances, and
a separately authored unilateral body-diode law
`I_d = max(0, (V_source-drain - V_f) / R_d)`. No device defaults,
diode clipping by inductor-current sign, or inferred switching efficiency is
introduced. The positive OFF conductance is declared physical leakage; it gives
a unique algebraic node at zero current and during both-off dead time. Both-on
commands retain finite shoot-through current and heat.

`HalfBridgeConduction` is a reusable static owner. It enumerates four
affine diode active sets, admits only an original-law/KCL solution within
arithmetic roundoff, and returns its exact differential response. Four bounded
candidates also cover a supported negative bus with both diodes conducting.
The left node draws the original inductor current and the right node draws its
negative. Those algebraic responses, the existing finite-resistance voltage
source currents and regulated-load laws enter the SAME native three-state
discrete-gradient/Newton workspace with analytic storage and port tangents.
There is no second dynamic solver or additional node-storage approximation.

`DeviceOperatingBounds` requires explicit maximum reverse voltage,
absolute channel current and body-diode current. The actual device points are
checked at each substep's initial, discrete and final efforts, including every
authored gate edge. Unsupported operations refuse; limits are never clipping
laws. These samples do not certify unresolved continuous-time peaks. Device
coefficients and bounds remain frozen over the cycle; source/temperature
qualification belongs to the material coupling owner.

`CommutatedStep` separates winding heat, four channel heats (including
OFF leakage), four body-diode heats, two source-resistor heats, signed ideal
source work, net converter-boundary work, actual regulated-load work and
curtailment. Each diode's heat is its accepted forward voltage times its
accepted forward current; each channel's heat is its own voltage/current
product. Device heat is independently contracted from those constitutive
currents and never manufactured from a global energy residual. Native
dissipation includes the same nine internal heat owners exactly once.
Endpoint/accumulated storage, native dissipation, bus work, each external
source/resistor/load partition and full-cycle energy must all reconcile before
either output publishes. Mean source current is integrated over the cycle;
`last_devices` and `last_loads` are only the final accepted discrete
points, not averaged modes or endpoint witnesses.

The existing physical gate-interval cap, explicit 1–256 subdivisions per
interval, checked Newton/backtracking work count and reused gate/duration
workspaces bound preparation and stepping. A positive compensated remainder
must retain each original gate edge in the represented clock. One
`PowerSwitchCommand` per original interval preserves source/load/gate
correlation even when workspaces share a cache. Cancellation, late command
failure, unsupported device state or energy refusal leaves both output buffers
unchanged and permits an identical retry.

This is a quasi-static conduction model. It has no node/output capacitance,
gate charge, reverse-recovery state, avalanche, finite gate-transition dynamics
or associated transition-loss claim. Explicit temporal refinement is required
for stiff near-zero-current motion and diode branch crossings; energy closure
does not establish temporal accuracy, nonlinear root uniqueness or control
stability. The external ideal supplies have finite impedance, not finite energy.

Focused synthetic-data regressions independently exercise all diode active
sets, KCL closed forms and tangents, unique zero-current dead time, signed
commutation, reverse channel/diode sharing, finite shoot-through capacitor
discharge, a manufactured steady transfer, original-KCL bisection/RK4 state
and heat refinement, endpoint/intermediate-gate support, and transactional
cancellation/failure/retry. They do not constitute measured device qualification.

### Finite battery and motor shafts with device commutation

`commutation::battery_motor::PreparedCommutatedBatteryMotorCycle`
joins the existing device laws to the ORIGINAL finite battery/lead/converter/DC
motor interconnection. All nine coordinates continue across every gate:
chemical, polarization and battery-bus charge; converter flux/input/output
charge; motor flux; rotor and stator absolute momenta. SOC/OCV support,
polarization, physical lead sag, auxiliary demand and regeneration remain in
one native discrete-gradient/Newton solve. No sampled ideal voltage source or
sequential subsystem advance substitutes for that solve.

Preparation replaces the supplied `BatteryMotorDrive`'s averaged bridge
modulation and four channel resistances with four explicit `SwitchDevice`
laws. Original battery/lead parameters, converter L/C/winding, reciprocal motor
and both inertias remain unchanged. The fixed native J/R/storage interconnection
is gate-independent, so ONE nine-state workspace serves every substep; bounded
gate/duration caches retain only static half-bridge algebra. The original
battery/lead/chemical-storage account is reused on the accepted nine-state
trajectory. No separate subsystem solver certificate is manufactured.

`CommutatedBatteryMotorCycleStep::heat_joules` retains the existing first
ten heat positions: converter winding/four channels, battery series and
polarization, physical lead, motor copper and bearing friction. Four body-diode
heats follow in input-high/input-low/output-high/output-low order. All fourteen
are independently contracted from their original constitutive currents/speeds;
auxiliary export and shaft work are separate. The receipt also retains seven
endpoint storage changes, both converter-terminal works, battery-terminal and
motor-electrical work, electromagnetic conversion, each shaft's work, actual
load delivery/curtailment, numerical mean efforts and only the last discrete
device/load points.

Each native substep checks device and load support at its initial, discrete and
final efforts, together with original battery support. Separate battery, lead,
converter, output exchange, magnetic, mechanical, native and complete-drive
balances precede publication. The cycle additionally reconciles every endpoint
storage contribution with its accumulated intervals using actual absolute
transfers, excluding unchanged stored energy. External torque impulse retains
both absolute momenta. One existing `BatteryMotorSwitchCommand` belongs
to each ORIGINAL gate interval; explicit positive subdivision remainders retain
every represented edge, and Newton/backtracking counts are bounded. Late
command failure, unsupported state, arithmetic/energy refusal or cancellation
publishes none of the nine coordinates and permits retry.

All constitutive data are frozen over the electrical cycle. The model retains
the original reversible battery and linear commutated DC motor laws. It adds
no inferred switching-transition loss, gate/output capacitance, recovery,
avalanche, battery protection, magnetic saturation or controller. Numerical
refinement remains necessary for diode branch changes and near-zero-current
stiffness; neither energy closure nor nonlinear convergence certifies temporal
accuracy, control stability or unresolved continuous-time peaks.

## Averaged bidirectional power conversion

`circuit::converter::AveragedBuckBoost` assembles the original flux and both bus
charges of a non-inverting four-switch synchronous converter. For high-side
connection fractions `a,b`, its equations are `L di/dt = a Vin - b Vout - R i`,
`Cin dVin/dt = Iin - a i`, and `Cout dVout/dt = Iout + b i`. Both external currents
enter the stage. Buck uses `(a,b)=(d,1)` and boost `(1,1-d)`; reverse current is
retained. The same fractions enter both sides of each power exchange through
the native skew structure. All three original storage coordinates survive duty
changes without projection or fictitious stored-energy adjustment.

The winding and four conducting channels contribute their actual nonnegative
duty-weighted resistances to the original resistance operator. The prepared
held-duty/held-current path reuses `PreparedExactZoh`: complete trajectory,
actual interval-mean terminal voltages, independent positive conduction-heat
integral, and the original energy gate. Its five heat entries partition that
same native heat; they never add a second loss debit. Each terminal's work is
its held current times the integrated voltage, including reverse power.
Native preparation is cold; successful warm calls add no allocation or matrix
exponential. Final cancellation or arithmetic refusal publishes neither output
buffer. The unconsumed pHS is available for existing physical interconnection,
source impedance, load, or multirate owners, whose additional losses must retain
their own identity.

This is a numerical forced-synchronous averaged lane with frozen linear L/C
and on-resistances. Source provenance, material/temperature support, electrical
limits and small-switching-ripple validity remain caller responsibilities.
It supplies no PWM events, dead time, switching/gate/recovery/diode loss, DCM,
semiconductor card, saturation or thermal evolution. Squared averaged current
does not include unresolved ripple RMS loss. No fitted efficiency compensates
for those missing effects. Topology/averaging reference: TI SLVA535B (2018),
https://www.ti.com/lit/an/slva535b/slva535b.pdf; loss distinction: Analog Devices
AN-140, https://www.analog.com/en/resources/app-notes/an-140.html.

Focused G1/G2/G3 coverage compares buck/boost/reverse equilibria, lossless
three-coordinate transients and voltage-time integrals, freewheel exponential
heat, duty changes against an independent current/voltage ODE, and the actual
source-impedance/load interconnection. Admission, zero-duration and cancellation
checks retain original flux/charge and retry semantics. These are authored
checks, not a full switching-device or drive-stack qualification.

### Finite voltage-source resistance and physical load power

`AveragedBuckBoost::prepare_voltage_driven_controlled` closes both original
bus terminals through finite positive resistances to held ideal voltages.
The terminal current is `(Vsource - Vbus(t))/R`; zero source voltage is a
passive resistor load, and reverse current can return work to an ideal source.
`PreparedMultiportScatteringZoh` supplies the same simultaneous loaded flow,
with incident voltage `Vsource/2`. All original flux/charge storage and the
five converter conduction paths remain in their original owner.

`VoltageDrivenStep` distinguishes converter-boundary work, ideal-source work,
the five internal heat entries, and both terminal-resistor heats. The latter
independently integrate the positive source squares
`(Vsource - Vbus(t))^2/R` through `PreparedSourceLoss` with source feedthrough.
Neither Norton-equivalent `Vbus^2/R`, squared mean current, nor subtraction of
large source/storage energies supplies physical series-resistor heat. Signed
current is a separate first-moment observation of the same source coordinates,
so source work does not subtract a rounded mean bus voltage from the source.
The constitutive identity `Vbus*I = Vsource*I - R*I^2` then supplies bus work;
this identity is not presented as an independent energy-closure check.

The independent full storage/heat/work check uses this interval's actual
transfers, excluding its unchanged stored-energy datum. Native endpoint/storage
roundoff that cannot resolve a small transfer therefore refuses transactionally.
An exact constant trajectory is preserved only when every product and sum in
the original held `A*x+B*u` has an exact-zero arithmetic witness; uncertain or
underflowing products do not trigger the stationary path. No numerical power
floor or residual-based energy repair is applied.

Warm calls reuse native factors and fixed-size scratch without allocation or
matrix exponentiation. Cancellation or arithmetic refusal preserves both caller
outputs. The original fixed averaged duty, linear L/C and channel-resistance
limits remain: this path adds no ideal zero-resistance clamp, controller,
temperature feedback, switching transitions, or new device validity claim.
Focused analytical coverage includes buck/boost/reverse equilibria, independent
RC/source work and near-matched positive resistor heat, coupled startup and
changed-source power ODEs, tiny regenerative currents about 24 V, refusal of
unresolved storage changes including a `1e16 V` datum, exact unloaded
equilibrium, and cancellation/retry at every exposed checkpoint.

### Regulated loads behind finite voltage-source impedance

`PreparedPowerLoadedBuckBoost::step_voltage_driven_controlled` joins two held
ideal voltage sources through authored positive terminal resistances to the same
regulated-load equation. The signed source law is
`I_source=(V_source-V_bus)/R`; its exact incremental conductance and the existing
constant-power/current-limit/foldback tangent enter the original three-state
Newton solve together. Neither source sag nor delivered load current is
evaluated at a lagged voltage. Existing held-current steps share this owner.

`VoltagePowerLoadedStep` separates accepted source currents, signed ideal-source
work, the two physical `dt*R*I_source²` heats, actual exported load work, and
curtailment. The converter record retains net bus-source work minus load work
and its five original conduction owners only. Converter, each source/resistor,
and full storage/heat/work balances gate publication. Zero source voltage is a
passive resistor termination; either source may receive regenerated energy.
Both power direction and actual load curtailment remain explicit.

The source has finite impedance, not finite energy capacity. This remains a
frozen averaged stage with numerical discrete-effort/midpoint quadrature, not the
separate exact linear voltage-driven propagator or a switching-device model.
Zero/nonfinite/unrepresentable resistance, unsupported initial/final or discrete
load voltage, exhausted native work budget, nonfinite account, or cancellation
publishes neither output buffer. Convergence and closure do not establish root
uniqueness, stability, or time-step accuracy. Warm calls reuse the same fixed-size
workspace without allocation. Focused regressions include independent forward/
reverse operating points, a transient constant-power capacitor quadratic, bipolar
startup foldback/current limiting, finite-bus regeneration with physical series
heat, nearly cancelling source/load currents, and refusal/cancellation/retry.

## Physical acoustic terminal flow

`acoustic_outlet::acoustic_chain_with_outlet_flow` returns the original loaded
frustum chain and its physical outward-volume-flow functional. The explicit
`acoustic_frustum_chain_outlet_wall` constructor shares the existing frustum
assembly unchanged, including its conical cell volumes, inertances, radiation,
viscothermal, tap and wall owners. A single widening cone now uses these same
compression-volume/volume-flow coordinates. Authored geometry is not split or
disguised to select the model. The legacy `acoustic_chain_outlet_wall` entry point
retains its automatic spherical psi-line choice and original source behavior.

The flow row uses the actual complete quadratic storage, retaining terminal
radiation and viscothermal inertia and the alternating native orientation.
It does not reinterpret the legacy psi-line's approximate radiation-port current,
whose loaded boundary omits an Euler near-field contribution, as physical flow.
The caller must advance this returned frustum model and admit its own spatial
error; a different source model's pitch qualification cannot qualify this image.
A rigid closure exports exactly zero flow even from a nonzero disconnected
retained flux. Evaluation is read-only and allocation-free; invalid state
extent, nonfinite coordinates or arithmetic refuse. Observation adds no power
port, radiation solver or side-opening receiver.

`acoustic_outlet::acoustic_chain_with_opening_flows` returns that same uniform
frustum system, its bell-flow row and one `AcousticTapFlow` for each active
side opening. The original assembler records the actual terminal coordinate
when it builds each branch: a compact neck uses its single flux; a long
chimney uses its outlet flux after both compression cells. Consumers do not
reconstruct offsets or substitute neck inflow for mouth outflow.

Each descriptor retains the original tap index, normalized authored station
and effective aperture radius. The native effective area already includes
open fraction; the exported outward flow removes only coordinate orientation,
with no second area or square-root multiplier. Closed pads emit no row.
Rows are derived once from complete declared quadratic storage, including
the original loss/radiation/wall memories. Evaluation adds no state, load or
power debit. This entry retains one common interior/exterior gas; regional
tap materials and independent exterior loading require their own complete
ownership. Focused per-mouth flow and partial-opening regressions are authored,
with no native-execution claim.

`acoustic_outlet::acoustic_chain_with_outlet_flow_in_exterior` supplies
independent exterior density and sound speed to the same original terminal
radiation owner. Cell compression/inertia, viscothermal and wall response,
and the acoustic pin frequency retain the interior medium; only terminal
radiation resistance, memory and added mass use the exterior. Pressure and
volume flow remain continuous without a density-ratio multiplier. Coherent
media at a common static pressure are the caller's responsibility because
this layer has no gas EOS. Distinct media with side taps refuse. The original
compact/Foster approximation and bandwidth remain; this adds no full-wave
interface solver. Equal media preserve original assembly arithmetic bit for bit.

`acoustic_outlet::acoustic_chain_with_regional_outlet_flow` binds one
`AcousticSectionMedium` to each authored section of that same frustum owner.
Each series cell keeps its exact integral of local rho/area, and each
compression cell its local volume/(rho*c^2). Region interfaces coincide with
cell boundaries and use the original shared pressure/volume-flow incidence;
no averaged density, density-ratio transformer or extra interface mass is
introduced. Bessel/Foster loss uses each cell's own viscosity, gamma, Prandtl
number and memory budget. Nonuniform profiles use the section travel-time sum
for their common acoustic pin; terminal radiation retains the exterior and the
terminal region's memory budget. Numerical wall geometry/law is unchanged.
Identical media use the original uniform arithmetic. This numeric layer requires
the caller to admit coherent frozen media at common static pressure and the
spatial approximation; the regional entry has no side openings.

`acoustic_cell_geometry` exposes the original frustum cell partition, authored
section index and midpoint radius. Axial length remains separate from wetted
strip length and area. The regional cell-wall constructor accepts one
`AcousticCellWall` per returned cell. New cell walls use actual slanted strip
area, matching the original material-wall TMM geometry; existing uniform
numerical-wall arithmetic remains unchanged. Surface slant never multiplies
gas volume or axial inertia.

`acoustic_chain_with_regional_outlet_flow_and_cell_walls` stamps the original
local mass/equilibrium/Kelvin wall law through the existing cell junction, then
appends each positive original Maxwell arm through
`PortHamiltonian::with_relaxation_branches`. Its outlet row is derived from the
complete gas/wall/memory state, using the original declared exact quadratic
storage representation. Wall motion and gas continuity exchange the same
pressure/volume-flow work; observation adds no debit. Source identity, material
applicability and excited-band admission remain caller responsibilities.
No static pressure prestress, axial shell interaction, evolving geometry or
external wall radiation is introduced.

Authored cell-wall regressions check cylinder numerical-wall bits, independent
conical surface area with unchanged gas storage, full harmonic Maxwell
impedance, independent Kelvin/hereditary dissipation and joint gas/wall volume
balance on odd/even chains. Their presence does not claim native execution.

Authored G1/G3 regressions cover independent compression-volume conservation
for odd/even cylinder, single-cone and joined-frustum chains; their low-frequency
through-flow limit with and without viscothermal memory; physical radiation
work; rigid closure; and continued legacy spherical-source behavior. Independent
interior cell storage and exterior radiation mass/work checks cover unequal
media, while explicit identical media preserve storage, structure and flow bits.

Authored regional regressions additionally check local frustum storage integrals,
interface momentum, independent exterior radiation work and volume conservation
for odd/even chains, varying local Foster budgets and unchanged neighboring
transport, and identical-profile storage/structure/flow bits.

## RMS-domain motor and regulator states (`rms`, FE B-W2-ACNET-RMS.1)

`rms::RmsMotor::reduce` takes an `InductionMotor` to its per-phase circuit at
one supply frequency, with the shaft speed as the only state. `impedance` and
`current` are what the network sees at a slip, and `acceleration_rad_s2` is the
state equation for a load curve of stated points and the bearing's drag. Stall
is an outcome of that equation: the speed falls through `breakdown` to rest,
where `impedance(1.0)` is the locked rotor's. A load holds a rotor at rest and
never turns it backwards. `steady_speed_rad_s` is the highest speed at which
the torques balance, between synchronous speed and breakdown, or `None`.

`rms::TapState` is a step voltage regulator's relay: a tap follows only after
the voltage has stayed outside the band, on one side, for the whole delay. A
return to the band or a change of side starts the delay again, and a tap ends
the caller's time step.

`rms_from_peak`, `peak_from_rms`, `alpha_beta_from_rms` and
`rms_from_alpha_beta` are the only places that conjugate or scale a phasor.
`tests/rms.rs` closes them against the harmonic module's `exp(-i w t)` peak
phasors and against the flux model's torque, phase current and winding
equations, where a second conjugation or a peak value taken for an RMS one is
caught.

A saturable motor is refused, as is a load curve that stops short of
synchronous speed. The module integrates nothing: `fs-time` does.

No claim: electromagnetic transients and their torque, an unbalanced supply,
saturation, deep-bar or double-cage rotors, temperature, a supply frequency
other than the stated one, or which equilibrium a system reaches.

## Wound-field generator (`wound_field`, FE B-W2-GEN.1)

`wound_field::WoundFieldMachine::new` admits a datasheet: the rating,
`X_d`, `X'_d`, `X''_d`, `X_q`, `X''_q`, the short-circuit time constants, the
inertia, the excitation (exactly `shunt`, `PMG` or `AREP`) with its sustained
current, and the voltage-dip curve where there is one. Reactances that fall
from subtransient to steady, a shunt machine with a sustained current, and a
PMG or AREP machine without one are refused.

The rotor has three states. `rates` moves them at a terminal voltage and a
field voltage, `current` is what the network sees, and `equilibrium` finds the
steady point for a load. The states are those of the datasheet's own
short-circuit test, so a bolted fault from no load is the classical decrement
exactly. The exciter's regulator and the governor are the caller's: they set
the field voltage and the shaft torque and read the terminal voltage and the
speed. `Excitation::supply_ratio` is what the exciter has left at a terminal
voltage, which for a shunt machine is that voltage.

`tests/wound_field.rs` puts a loaded steady point into the permanent-magnet
flux model, with the magnet for the field, and requires the same terminal
voltage and torque; a conjugated current and a peak one miss both.

No claim: the DC offset, saturation, an unbalanced load, the winding's
resistance, the change of the reactances and of the field's voltage with
speed, derating, or a value the datasheet does not state.

## Generator set (`genset`, FE B-W2-ACNET-RMS.2)

`genset::Genset::new` puts a voltage regulator with its exciter and a governor
with its engine on a `WoundFieldMachine`. `rates` moves seven states: the rotor's
three currents, the field voltage, the regulator's integral part, the speed and
the engine's torque. `equilibrium` is the steady state at the set voltage for a
current, `frequency_hz` the terminals' frequency, and `field_ceiling_v` the most
field voltage at a terminal voltage, which for a shunt machine falls with it.

The regulator needs an integral part, so it holds its set voltage; the governor
needs a droop. The integral part stops while the ceiling or zero holds the field.
A load that takes more field or more torque than there is, or drives the shaft,
is `OutOfDomain`. Nothing here integrates, and no state of charge is a state.

`tests/genset.rs` runs a set on an isolated resistive load: at rest; after a
small step against `e^(A t)` with `A` by hand, where the difference falls with the
square of the step; the shaft and governor alone against their damped
oscillation; a doubled load against a separate program; and a shunt machine whose
field runs out where a PMG machine's does not.

No claim: a set voltage that falls with speed, a turbocharger, fuel limits beyond
one lag and one ceiling, an unbalanced load, or what `wound_field` leaves out.

## Photovoltaic modules (`pv`, FE B-W2-PV.1)

`pv::PvModule::fit` turns one module's datasheet into the five-parameter
single-diode circuit of De Soto, Klein and Beckman (Solar Energy 80, 2006):
`I = I_L - I_0 (exp(x/a) - 1) - x G_sh` with `x = V + I R_s`. The three stated
points, zero slope of the power at the third, and the open-circuit
temperature coefficient over `COEFFICIENT_STEP_K` give the parameters. The
circuit therefore meets the card's straight voltage line at the reference
temperature and one step above it. It leaves the line elsewhere, and
`cold_voltage` returns both.

A coefficient that needs a negative shunt conductance is met with the ideal
shunt only when the coefficient that gives is inside the card's stated band.
Otherwise the fit is `NotRepresentable` and names the nearest coefficient.

`point` returns Voc, Isc, Vmp, Imp and Pmp, each with its exact partial
derivatives by cell temperature and by irradiance. `PvPoint::array` composes
like modules in series and like strings in parallel. A condition outside the
card's box is `OutOfValidity` with the property, the value and the range, and
no number.

Roots are bracketed and bisected to adjacent floating-point values through
`det`, so results repeat bit for bit. `tests/pv.rs` compares them with a
separate calculation, with central differences and with a module read back
from its own datasheet.

No claim: mismatch, partial shading, bypass or blocking diodes, reverse
breakdown, soiling, ageing, spectral shift, cell temperature from weather, or
the spread of a card that states none.

## Purpose and layer

Layer L2. Port-Hamiltonian systems (bead
frankensim-fsim-port-hamiltonian-8cx9i): passivity as a property of
the FORMULATION — `dx/dt = (J - R) grad H + G u`, `y = G^T grad H`
with `J` skew and `R` PSD — so any power-conjugate interconnection is
passive by construction, discrete gradients give energy-exact time
stepping, and Galerkin reduction preserves the structure.

## Public types and semantics

### Original-coordinate linear mechanics and Maxwell memory

`mechanical::LinearMechanicalSystem` admits the complete original row-major
M, C, relaxed K and force map P for `M*q'' + C*q' + K*q + sum(b*s) = P*u`.
The consistent mass is factored once, with its inverse retained in canonical
kinetic storage; no lumping, modal projection or proportional-damping fit is
introduced. The symmetric PSD part of C is physical resistance, checked by
the existing positive-factor owner and retained with its resistance witness.
The skew part enters J and is gyroscopic, with exactly zero physical loss.
Relaxed K independently passes the existing storage PSD admission after a
diagonal congruence, before unrelated kinetic or Maxwell scales can hide an
elastic direction. Negative original diagonals, including subnormal values,
and zero diagonals with nonzero coupling refuse exactly. The normalized
matrix must retain symmetry and satisfy the native storage PSD tolerance
(1e-10 relative to its matrix scale). This numerical admission accommodates
rigid/gauge roundoff from positive finite-element quadrature; it is not an
exact-arithmetic positivity proof or a source-authenticated Gram witness.
Necessary normalized two-coordinate bounds use that same PSD allowance before
the eigensolve; nonfinite eigenvalues refuse. Symmetric damping uses midpoint
arithmetic so a negative subnormal still reaches the strict physical-heat gate.
The original K remains unchanged in storage and dynamics. Heat resistance
keeps its separate strict positive-factor reconstruction gate.

State order is `[q, p=M*v, z]`. Each original displacement strain b retains
one existing Maxwell memory `z=sqrt(k)*viscous_strain`, including zero strain
maps and distinct equal-time arms. Supplied K contains relaxed stiffness;
the native relaxation owner adds each excess stiffness exactly once. Physical
force inputs and velocity outputs remain reciprocal: `f=P*u`, `y=P^T*v`.
Explicit initialization accepts viscous strains or fully relaxed memory;
velocity and physical branch-stress queries retain every original coordinate.

The returned `PortHamiltonian` uses existing prepared exact-ZOH, continuous-
tone, discrete-gradient, harmonic and interconnection APIs. There is no new
time integrator. Exact preparation retains all mechanical and memory states,
and its independent positive resistance integral includes instantaneous and
Maxwell heat; numerical balance residuals are not material loss. Warm cached
steps retain their original allocation/factorization behavior. The adapter is
bounded dense construction, not a sparse spatial solver, nonlinear constitutive
law, modal reduction estimate or interval conditioning certificate.

`tests/mechanical.rs` checks a dimensional oscillator against closed motion
and independent velocity-squared heat quadrature; source-driven two-coordinate
consistent-mass, nonproportional, gyroscopic and two-time Maxwell dynamics
against an independent physical-variable ODE; exact time partition through
warm caches; zero-loss free and gyroscopic trajectories; independently relaxing
hidden memory; physical port work, and nonphysical/incomplete input refusal.

`tests/mechanical_storage.rs` additionally pins actual P1 acoustic quadrature
coefficient images whose rounded constant-potential ground is slightly negative,
checks unchanged original stiffness after admission, and retains weak/subnormal
negative-diagonal, coupled-zero, normalized-symmetry and scale-separated
indefinite refusals. Valid extreme coordinate scales and free coordinates remain
admitted. A stiffness admission does not authorize that same rounded matrix as
a positive heat resistance. These source-specific checks supplement the existing
mechanical, impulse and full coupled Maxwell transient regressions.


Original-coordinate and force-port impulses use `apply_impulse` and
`apply_port_impulse` with explicit componentwise momentum and absolute work
allowances. They preserve q and every z bit, change only canonical p, and
retain full consistent inertia without advancing a forcing phase or clock.
All ports act simultaneously. Each port's signed work uses its own impulse
and average conjugate velocity; compensated totals retain cancelling sources.
The existing constitutive storage-change owner audits work without subtracting
large endpoint energies. Actual stored momentum must resolve the supplied
impulse independently of background momentum. Heat is exactly zero at this
zero-duration event; finite viscosity, gyroscopic forces and Maxwell relaxation
resume through the unchanged time owner afterward. No contact, restitution,
constraint-reaction or event-localization law is inferred. The returned complete
candidate can continue an already prepared propagator; refusal publishes none.
`velocities_into` observes only the prepared full inverse-mass block without
allocation or evaluating displacement/material efforts. Original M*v state
initialization uses the shared compensated contraction.
`tests/mechanical_impulse.rs` covers coupled inertia, braking, memory retention,
simultaneous signed source work, weak cancellation, large fixed storage, analytic
oscillator continuation, weak negative K, original momentum and refusal/zero events.

### Exact transient calibration of coupled mechanical damping

`LinearMechanicalSystem::prepare_damping_sensitivity` binds one complete
dimensional C direction and one decay-rate direction `d(1/tau)/dtheta` for
every original Maxwell arm. Consistent mass, relaxed stiffness, arm stiffness,
strain projections and physical force map remain fixed. Off-diagonal and
gyroscopic directions are retained; a signed local derivative need not itself
be PSD. The admitted base system retains its original passive-domain contract.
Equal-time and mechanically uncoupled memories remain independent coordinates.

The observer uses the native canonical state `[q,M*v,sqrt(k)*viscous_strain]`.
Its analytic generator direction has momentum block `-C_theta*M^-1` and each
history row `rho_theta*(sqrt(k)*b^T*q-z)`, with `rho=1/tau`. The existing native
upper-block exponential evaluates the Frechet action of the complete held-input
operator. Both the initial-state contribution and force acting throughout the
interval are retained. No perturbed trajectory, eigensystem derivative, damping
ratio, mode truncation or additional physical integrator supplies the result.
Diagonal storage equilibration and numerical direction normalization preserve
original physical units; the result is smooth at critical damping and free
coordinates without pole separation or critical-band switching.

The complete doubled dimension is `N=2*(state_dim+port_dim) <= 256`. Explicit
limits cover `12*N^2*sizeof(f64)` bytes and `96*N^3` multiply-add terms before
allocation, including source assembly and the native exponential. Preparation
polls cancellation during source/map assembly and before/after that bounded
numerical operation. It does not impose an irrelevant physical energy envelope
on derivative coordinates. A changed source, direction or clock needs a new
immutable preparation; no accepted state, memory or forcing clock is retained.

`PreparedMechanicalDampingSensitivity::advance_into` propagates authored state
and held-input derivatives; `pullback_into` writes the original state/input
cotangents and returns the local parameter contribution for a reverse sweep.
Warm methods allocate nothing and use compensated contractions. Canonical
momentum derivatives use the source's original inverse-mass velocity observation.
Physical initial-condition/force dependence must be included explicitly; changing
mass, branch stiffness, projections, or a nonlinear/temperature-changing law is
outside this fixed-source derivative. These motion actions are not derivatives
of an independently integrated heat receipt or a passivity certificate for a
finite parameter update. Output buffers are candidate scratch on arithmetic
refusal; source state remains untouched.

`tests/mechanical_damping_sensitivity.rs` checks analytic free/critical limits,
an independent coupled physical variational ODE with consistent inertia,
nonproportional/skew damping and three original memories, exact subdivision,
complete state/force/parameter reverse actions, physical-coordinate unit changes,
bounded refusal/cancellation/replay, and recovery of one shared physical damping
and relaxation parameter from the actual native transient trajectory.

### Physical mechanical changes with retained Maxwell histories

`LinearMechanicalSystem::prepare_state_transfer` binds two admitted original
mechanical owners and a complete authored branch permutation. Unchanged
coordinates preserve displacement and canonical momentum bits; an invertible
`MechanicalCoordinateMap::TargetFromPrevious(A)` uses `q_new=A*q_old` and
`p_new=A^-T*p_old`. The existing partial-pivot LU prepares the complete map,
with explicit infinity-norm condition and componentwise inverse/state residual
limits. Original Maxwell strain covectors must satisfy `b_new^T*A=b_old^T`
within the declared numerical allowance. No sorted eigenvectors, projection,
truncation, diagonal damping or new time integrator is introduced.

Each physical viscous strain survives: its energy coordinate scales by
`sqrt(k_new)/sqrt(k_old)`. Equal-time and mechanically dark branches remain
independent, and every branch must appear exactly once. Mass, relaxed stiffness,
branch stiffness and relaxation time may change; target C/P and gyroscopic
coupling remain the target's complete original dynamics. Displacement/momentum
and all histories map together. The enclosing event owner retains time, source
phase and accumulated force work/heat; this zero-duration map advances none.

The report separates signed kinetic, relaxed-elastic and Maxwell parameter work
from the complete original storage increment. Pullback coefficients and physical
contractions retain compensated product remainders; small work is not determined
by subtracting large rounded Hamiltonians. An independent original-state/operator
increment gates the transfer. Work is externally supplied or extracted, never
heat, damping, discarded-mode loss or amplitude normalization. Source binding
must establish physical branch identities and the origin of parameter work.

Preparation is bounded dense O(n^3) under the native 256-state ceiling (n<=128),
with explicit coordinate/payload/conditioning limits and cancellation between
bounded rows; the native LU call is one bounded cold operation. Payload covers
preparation, one workspace and both retained relaxed-K arrays, excluding
caller/returned states and other pre-existing source storage. A bound workspace
performs O(n^2+n*b) transfer without allocation, factors or solves. Sources stay
immutable; complete output publishes only after all checks and final cancellation.
Rebuild propagation/observation caches from the target at the same instant.
Continuous coefficient evolution, support impulses, mass flux, remeshing,
branch creation/deletion and changes to physical strain laws need their own
transport/event laws.

Seven actual-source native regressions cover independently integrated new-
coefficient motion/work/heat, reversible parameter work, repeated-spectrum
rotation and equal-time branch permutation, full-inertia nonorthogonal
coordinates, 2^200 coordinate scaling, weak work behind large unchanged storage,
dark-history relaxation, and atomic refusal/cancellation/resume. Together with
the existing mechanical, impulse and storage-admission suites, 22 native tests
pass using the complete fs-phs production source and actual numerical owners.
This scoped lane does not establish the blocked full Cargo dependency graph.

### Physical modal damping and rigid coordinates

`modal_bank[_ports]_with_damping_rates` admits the physical coefficients c
[1/s] of `q'' + c*q' + omega^2*q = B*u`, including exactly zero frequency
with positive drag. `modal_bank[_ports]_with_damping_matrix` retains the full
row-major symmetric PSD C in `p' = -Omega^2*q - C*p + B*u`. Off-diagonal
viscosity, either coupling sign and lossless relative-motion directions remain
in their original coordinates. No damping-ratio conversion, frequency floor,
diagonal/Rayleigh fit, state rescaling or added damping is performed.

The basis is explicitly mass-normalized: `Phi^T M Phi = I`,
`C = Phi^T C_physical Phi`, and force columns use the same Phi. States remain
interleaved q/p with p=q', storage `sum(p_i^2+omega_i^2*q_i^2)/2`, and conjugate
outputs `B^T*p`. The constructor never infers a physical mass from a frequency.
The legacy ratio constructors keep their existing behavior and positive-mode
admission. All existing pHS composition and exact/quadratic propagation owners
consume the new systems without another time integrator.

The full matrix requires exact represented symmetry, finite entries and the
existing positive-resistance factor's componentwise reconstruction admission.
Numerically unresolved negative eigenvalues refuse without clipping. The
unchanged resistance and its factor remain together for composition and
independently integrated heat. Empty/mismatched shapes, nonfinite drives,
negative frequencies/rates, unrepresentable nonzero squared frequencies and
the existing dense admission ceiling refuse before publishing a system.
Preparation is dense and synchronous; this adds no spatial discretization,
modal truncation estimate, interval certificate or cancellation guarantee.

`tests/modal_damping.rs` checks a dragged rigid coordinate beside an oscillator
over five cycles in one exact interval, full nonproportional viscosity against
independent physical equations with unequal masses and separately integrated
dashpot heat/source work, a lossless common-motion nullspace and analytic
relative decay, unchanged legacy matrices, and invalid/nonpassive refusals.

### Reciprocal conducting fields in the original circuit descriptor

`circuit::conductance::ConductanceBlock` carries a complete grounded reciprocal
conductance G [S] and an explicit terminal-to-graph-node map. The first terminal
is the caller's voltage reference; non-reference currents are
`G (V[1..] - V[0])`, and reference current is their negative sum.
`assemble_circuit_with_conductance` adds the complete `B G B^T` stamp to the
original `CircuitDae`. Its capacitor charges, inductor fluxes, ideal-transformer
constraints, source ports, consistent initialization and native time step remain
the only circuit owners. An electrode with no lumped branch can therefore solve
as an ordinary zero-net-current algebraic terminal.

`assemble_circuit_with_couplings` admits signed mutual-inductance links and
conductance blocks together. It retains the complete positive-definite L and
each complete G in the original descriptor: magnetic induction changes the
currents driving spatial Joule loss, while flux storage includes every mutual
term. Its polled form checks cancellation around magnetic preparation as well
as the existing field stamps. Both source work and local field heat still come
from their constitutive laws. Fixed L is required; this entry point does not
invent thermal or mechanical work for changing magnetic parameters.

Original reciprocal coefficients, including either mutual sign, are retained.
The existing resistance-factor owner admits passivity and supplies independent
positive-square `power_w`; heat is never inferred from storage loss or a ledger
residual. Unresolved negative modes, nonfinite arithmetic, duplicate/out-of-range
nodes and asymmetric matrices refuse. A zero block or absent reference cannot
conceal an isolated circuit node. The field caller retains responsibility for
physical source validity, constitutive refresh and spatial heat distribution.

The dense seam admits at most 32 independent block voltages and 64 blocks,
64 graph nodes, 128 branches, 32 transformers and source ports, and 256 descriptor
states. Construction has bounded cubic temporary storage and quartic worst-case
scalar work through the existing resistance factor; block queries are quadratic.
The polled constructor and assembler check cancellation around bounded native
kernels and block stamps. They do not make existing synchronous factorizations
or time stepping interruptible. Ordinary circuit entry points retain their
existing admission behavior.

`tests/circuit_conductance.rs` exercises two analytic RC modes with positive
mutual coefficients, one shared finite C/L step, a field-only floating electrode,
arbitrary reference mapping, independent terminal power, passive nullspaces,
separated physical scales, and malformed/cancelled/over-capacity refusals.
The combined-winding regression independently reconstructs leakage dynamics,
full magnetic storage, terminal power and source work over multiple intervals,
including reversed winding polarity and refused singular/invalid couplings.

### Continuous harmonic response of the complete linear system

`harmonic::HarmonicModel::{from_ode,from_descriptor}` prepares the original
quadratic pHS once. `factor(omega)` factors its continuous AC operator once per
frequency, and the returned `HarmonicFactor::response` reuses that LU for any
number of source phasors. Peak amplitudes follow `exp(-i omega t)`; cycle means
therefore carry the appropriate one-half power and one-quarter energy factors.
No integration clock, frequency warping, peak fitting or artificial damping is
part of this path.

For a descriptor, the solved equation is
`[-i omega diag(I_diff,0) - (J-R) diag(Q_diff,I_alg)] x = G u`.
All algebraic multipliers, mutual storage, internal relaxation states and
original port directions are retained. Algebraic variables enter as efforts,
including source currents and transformer reactions, but store zero energy.
The singular descriptor mass is never inverted, and individual resonant
components are not eliminated through a singular impedance. A genuinely
singular complete operator still refuses. Nonlinear or undeclared storage
refuses; this is not an implicit tangent approximation.

The response exposes state, effort and port-output phasors, mean stored energy,
per-port supplied power, and independently evaluated `Re(e* R e)/2` loss.
Loss minus supply is reported without clipping or inferring heat from balance.
`HarmonicResponse::port_power_components` also retains active, quadrature and
apparent power in original port order. `HarmonicPortPower::from_peak` uses
`conj(u)*y/2` for this peak `exp(-i omega t)` convention. Apparent power is
the product of RMS input/output amplitudes and the amplitude of the scalar
instantaneous-power ripple; signed power factor is mean/apparent, undefined
for a zero-amplitude pair. Quadrature sign reverses when effort/flow causality
is exchanged, so an electrical interpretation must name the voltage/current
chart. These are port exchanges, never additional heat or efficiency factors.
Wave feedback restores these accounts from actual physical inputs rather than
the effective incident-wave forcing. Observation is O(ports), reuses the
original frequency factor, and its payload is included in the harmonic budget.
Real-waveform quadrature/RMS checks, RLC reactive exchange on both sides of
resonance, extreme finite half-products, and loaded wave-port checks pin these
conventions independently of the returned mean-power ledger.
Independent row/column equilibration handles mixed units; the original equations
must pass a componentwise backward-residual ceiling, including small algebraic
constraints. This residual is not a forward-error, linewidth or pole certificate.

Dimension (hard cap 1024), internal numerical payload and dense work are admitted
before matrix allocation through `HarmonicBudget`; no state is truncated to fit.
The payload bound excludes source-owned storage, allocator overhead and process
RSS. Cancellation is polled during assembly, scaling, the existing complex LU,
response and diagnostics; source and prepared factors are immutable on refusal.
Repeat execution on the same host follows the existing deterministic LU owner.
No cross-ISA proof, transient-decay guarantee, nonlinear sounding threshold or
physical validity beyond the supplied coefficient laws is inferred.

G1/G3 regressions in `tests/harmonic_response.rs` compare mechanical amplitude,
phase and power with the damped-oscillator solution; Maxwell dispersion/loss
with its analytic complex stiffness; a high-Q RLC with its Kirchhoff impedance;
mutual-winding resonance splitting in both polarities; pure algebraic
transformer power; and coordinate scales `1e-120..1e120`. True lossless poles,
capacity limits, unsupported storage and cancelled reusable solves are tested.

### Continuous driven-response frequency derivatives

`HarmonicFactor::response_with_frequency_derivative` returns the original AC
response and its derivative with respect to angular frequency, at fixed physical
coefficients/equilibrium. Optional original-port input derivatives retain the
source chain rule. The same scaled LU and original-equation refinement solve
`A x' = G u' + i E x`; only differential coordinates enter `E x`. Every algebraic
reaction, coupled storage coefficient and material memory remains, without mass
inversion, finite frequency differences or a second factorization.

Original effort/output, mean storage, input work and independent dissipation
derivatives accompany the state tangent. Nonlinear equilibrium images retain
their signed incremental `T` work; they do not relabel it as total source heat.
`output_logarithmic_derivative` returns `y'/y`: real log-amplitude slope and
imaginary phase slope. Under `exp(-i omega t)`, positive phase slope represents
a delay when the input phasors are fixed. Exact zero output has no defined
phase/log amplitude and returns `None`; no amplitude floor repairs it.

The complete operation admits twice the ordinary response work score and
additional retained response/tangent payload before allocation. Native
cancellation/refusal leaves the factor reusable and publishes no partial result.
G1/G3 regressions cover high-Q oscillator phase/energy, RLC source and Kirchhoff
derivatives, Maxwell dispersion/history/heat, purely algebraic transformers,
antiresonance, physical scaling, and cancellation/replay. These are continuous
linear/local tangents; a backward residual is not a near-pole forward-error,
physical uncertainty, peak uniqueness, or nonlinear response certificate.

### Physical parameter derivatives of driven responses

`HarmonicFactor::response_with_parameter_derivative` differentiates the full
forced AC solution at fixed frequency, original state chart and descriptor
split. It accepts the same `HarmonicParameterDirection` as prepared free poles:
complete original `dJ`, `dR`, `dQ`, `dG` and optional total resisting-flow `dT`.
The direction's existing `harmonic::response` path remains available; both
forced and pole tangents share matrix admission and physical generator action.
Signed local directions need not be positive semidefinite, but their original
symmetry/skew structure is required and algebraic coordinates cannot gain storage.

For `A=-i omega E-(J-R)W+T`, the existing scaled LU/refinement solves
`A dx=dG u+G du+(dJ-dR)e+(J-R)dQ x-dT x`. Optional complex input derivatives
retain source dependence. Efforts include `W dx+dQ x`; outputs include BOTH
`G^T de` and `dG^T e`. Every original reaction and Maxwell history remains.
Mean storage, each port's work and independent original `R/T` work are
differentiated with all coefficient terms. Nonlinear local results retain
signed incremental work; callers supply complete constitutive/operating-point
chain rules, and no bias solve or total biased-source heat derivative is inferred.

The method admits twice the ordinary response work score plus `8*(n*n+n*ports)`
and the ordinary payload plus `192*n+64*ports` bytes before allocation. It uses
no perturbed solve, finite difference, storage inverse or new factorization.
Cancellation and refusal leave the factor reusable. Eight native regressions
cover high-Q mass/stiffness/loss, descriptor RLC constraints, Maxwell strength
and relaxation time, coupled mutual/gyroscopic/port changes, conjugate port
scales `1e-120..1e120`, nonlinear total `dT`, exact antiresonance and admission.

### Complete physical frequency and parameter jets

`HarmonicFactor::response_with_frequency_curvature` returns the original
response and its first two angular-frequency derivatives.
`response_with_frequency_parameter_derivative` adds the complete physical
parameter and mixed frequency/parameter response. Optional original-port source
laws supply `u_omega`, `u_omegaomega`, `u_theta` and `u_omega_theta`
independently; None means zero. Every original differential state, algebraic
reaction and material history remains. The descriptor `E=diag(I_n_diff,0)`
is fixed by this chart; material directions enter J/R/Q/G/T. Changing descriptor
rank or coordinates and missing bias/material derivatives are not inferred.

The implicit equations reuse one original scaled LU and its bounded residual
refinement. Curvature solves
`A*x_omegaomega=G*u_omegaomega+2*i*E*x_omega`; the mixed right-hand side is
`L_theta*x_omega+i*E*x_theta+G_theta*u_omega+G*u_omega_theta`.
Exactly five state solves supply the complete jet: primal, first/second
frequency, parameter and mixed. The parameter owner reuses the original primal.
Recovery preserves `Q*x_omega_theta+Q_theta*x_omega` and both output-map
terms `G^T*e_omega_theta+G_theta^T*e_omega` through compensated contractions.

Independent cycle-mean storage, per-port physical work, aggregate source work
and original R/T work carry complete curvature and mixed product rules. Signed
nonlinear incremental T work remains distinct from total biased-source heat.
Selected-port source sums remain unrounded for independent boundary accounts.
Curvature admits three ordinary work scores and ordinary payload plus
`256*n+128*ports` bytes; the complete jet admits six scores and plus
`512*n+256*ports`. Failed admission, cancellation, arithmetic or residual
checks publish no partial jet and preserve the reusable factor.

Focused native tests compare
independently differentiated oscillator, Maxwell and Kirchhoff-constrained RLC
laws, source delay/gain, conjugate-port changes, coherent notches with internal
energy, weak work, nonlinear total T/dT, capacity refusal and cancellation.
High-Q stationary work can be ill-conditioned despite a small backward residual;
these residuals do not certify forward accuracy or exact zero derivatives.

### Original nonlinear coefficient-direction contractions

`PortHamiltonian::prepare_parameter_direction` binds complete original
`PhsStructureParameterDirection` derivatives of J/R/G to their immutable source.
J's direction retains skew structure and R's symmetry; signed local slopes
need not be positive semidefinite. No source, storage matrix, basis or finite
parameter interval is reconstructed. The prepared owner applies
`(J-R)e_p+(J_p-R_p)e+G_p*u+G*u_p` and observes `G^T*e_p+G_p^T*e`.
Callers supply the complete original effort and its direct or total derivative,
so nonlinear storage and explicit material-memory coordinates remain available.

Every equation and port output retains all parameter terms in the existing
compensated contraction before rounding. Changing the reciprocal port map
therefore changes both excitation and observation, and opposing strong terms
cannot erase a representable weak remainder by premature separate rounding.
The allocation-free actions cost O(n²+n*ports) and O(n*ports), with constant
scratch; admission happens once in O(n²+n*ports). Incomplete/nonfinite data,
wrong source symmetry or unrepresentable arithmetic refuse. This primitive
does not solve a changing orbit, supply a missing storage/drive chain rule,
differentiate a coordinate chart, or establish derivative passivity.

Three regressions compare independently reconstructed original sources, retain
weak flow/output remainders through strong cancellation, and distinguish signed
loss slopes from invalid symmetry, dimensions and nonfinite inputs. The
`fs-couple` periodic consumer supplies the changing full-state orbit derivative.

### Driven resonance peaks and half-power bandwidth

`HarmonicModel::driven_resonance` resolves a caller-bracketed local maximum of
one fixed real observation of original states, efforts or port outputs, under
fixed complex input phasors. It uses the analytic continuous response derivative
and bounded sign-bracket bisection. Every trial retains the same complete
descriptor equations, mutual storage, physical dissipation and material memory.
The observation weights are never normalized, and their interference is retained.
A stationary candidate is reused while its actual numerical sign bracket shrinks.
Frequency resolution alone does not accept a peak: the dimensionless local
log-amplitude slope times bracket width must also be at most `1/8`. A narrow
finite response continues refining, while an off-grid lossless pole's divergent
slope cannot masquerade as a finite maximum. This additional resolution check
does not certify a forward amplitude error or impose a physical linewidth.

The optional conventional half-power bandwidth resolves both squared-amplitude
half-height crossings inside the supplied interval and reports peak/width as a
response quality factor. This measures the selected observable; it does not
assign it units of watts, infer material heat, or replace a free-pole decay rate.
Driven displacement peaks, velocity peaks and free-decay frequencies can differ.
Cancellation, native residual refusal, an exact lossless pole, silent observation,
missing peak/crossing brackets, unresolvable frequency spacing and exhausted
evaluation capacity return no partial result. Frequency widths and total queries
are explicitly bounded; no fixed frequency grid or fitted linewidth is used.

G1/G3 native regressions cover independent damped-displacement peak/width formulas,
a velocity peak with response Q=200,000, original Kirchhoff-constrained RLC
linewidth, complex excitation/observation scaling, replay and refusals. Numerical
brackets are not interval-arithmetic certificates. The caller must isolate the
desired peak; this query does not enumerate all peaks or prove uniqueness in a
multimode interval, validate a continuum model, or establish nonlinear resonance.
Source-owned and native survey regressions also reject unsampled lossless poles;
a finite velocity resonance with Q about `1.2e9` and linewidth 100 times narrower
than the frequency tolerance retains its gain under `1e-120..1e120` source scales.

`ScatteringModel::driven_resonance` applies the same bounded search to the fully
closed wave-boundary model. Its fixed real `ScatteringObservation` can select
original state, effort, actual conjugate input, output, or outgoing waves.
Inputs/outputs follow original source order; outgoing weights follow authored
wave-port order. Actual inputs retain `(2a-y)/Z` and outgoing waves retain `y-a`,
so incident-wave interference and load reactions can shift their peaks relative
to the motion peak. Every query checks the original physical response/tangent
equations with those actual boundary inputs. No effective-source work is passed
off as physical supply, and a finite loaded bandwidth is not internal heating.
The search adds no dense operator, derivative matrix or per-query projection
allocation. Five analytic tests in `harmonic_scattering_resonance` cover lossless
matched-boundary linewidth, coherent reflected-wave peak shifts, actual reaction
force peaks, displacement/effort consistency, cancellation/replay and rejection
of reflection dips. All ordinary-query limits above still apply.

### Coherent antiresonance and recovery bandwidth

`search_antiresonance` and `HarmonicModel::driven_antiresonance` resolve one
caller-isolated decreasing-to-increasing minimum of the original coherent
observation. They share the resonance owner's numerical sign brackets, total
query budget, cancellation, residual accounting and crossing refinement. A
scaled double-double `Re(conj(H) H_omega)` admits exact cancellation without
`H_omega/H`, squared-amplitude overflow or a phase assigned to a zero. The
reported response and tangent are actual evaluated values: a finite bracket
does not certify exact cancellation, depth or uniqueness. Native queries retain
all original descriptor, material-memory and load states and reuse one factor
for response and tangent. A silent receiver need not imply zero internal energy.

Optional positive absolute `recovery_power` declares the selected original
`|observation|^2` level and requires both recovery crossings inside the supplied
interval. Its width is not a modal Q or material heat. Silent/flat/wrong-sign
observations, missing edges, source refusals and exhausted budgets return no
partial result. Recovery queries skip unneeded tangent solves. Eight focused
native tests cover exact and damped minima, `1e-120..1e120` source scales, total
coherent source slopes, query/residual accounting, refusals/cancellation, and a
damped host with a lossless absorber whose observed host cancellation retains
0.01 J of internal energy.

`ScatteringModel::driven_antiresonance` sends the complete closed-wave response
and exact tangent to the same notch owner. State/effort, actual conjugate input
`(2a-y)/Z`, original output and coherent outgoing `y-a` observations preserve
physical source order, authored wave order, fixed reference loads and ordinary
port contributions. Exact critical matching can give zero reflection while
actual input work, internal energy and material heat remain finite. Recovery
levels retain the selected observation's squared units. Five native regressions
establish exact/partial matching and analytic recovery widths, reversed-order
coherent multiport and reaction minima, refusal of an invented lossless-allpass
notch, and cancellation/missing-edge/replay behavior.

### Physical parameter motion of coherent notches

`HarmonicModel::driven_antiresonance_with_parameter_derivative` and the
corresponding `ScatteringModel` method differentiate one caller-isolated
coherent minimum, including a simple exact response zero. They retain the
complete original dJ/dR/dQ/dG/dT direction and optional source derivative;
the loaded method also retains selected-reference dZ in authored wave order.
State chart, topology, descriptor rank and receiver weights stay fixed. Sources,
source slopes and reference loads are constant in frequency; every material
and operating-point chain-rule contribution must be authored explicitly.

For observation H, the implicit frequency derivative is
`-Re(conj(H_p)*H_omega + conj(H)*H_omega_p) /
(|H_omega|^2 + Re(conj(H)*H_omegaomega))`. The returned complex observation
derivative is TOTAL along that moving minimum: `H_p+H_omega*omega_p`.
Neither expression divides by H. Exact cancellation therefore retains a
meaningful complex derivative without assigning phase, logarithmic depth or Q
to zero. The result exposes the actual minimum, scaled physical power curvature,
finite stationarity residual, total query count and worst original residual.

Optional recovery edges hold the caller's ABSOLUTE squared-observation level
fixed. Each derivative is `-Re(conj(H)*H_p)/Re(conj(H)*H_omega)`; bandwidth
motion is the upper derivative minus the lower. Source gain can therefore move
both edges even when the cancellation frequency does not move. There is no
moving-minimum-height or relative half-height term. The lower and upper slopes
must point away from the selected minimum.

Peak and notch queries share the existing original second/mixed observation
owner and one factor per frequency. Every descriptor reaction, memory state,
storage derivative, source/output dG contribution and wave feedthrough remains
in that owner. Loaded dZ changes both incident forcing and reciprocal feedback.
No perturbed model, finite difference or extra dense operator is introduced.
One minimum query and two optional edge queries are reserved BEFORE search;
the existing six-work and simultaneous native/loaded payload gates still apply.

A strictly positive resolved power curvature and nonzero directed recovery
slopes are required. At H=0, identically zero-weight second/mixed jets are
excluded from conditioning scales so they cannot erase a small frequency shift.
Binary conditioning scales preserve admitted components exactly. Nonzero
normalized subnormal components, products without full double-double residual
range, and unresolved intermediate ratios refuse instead of silently reporting
zero; some mathematically
representable extreme cases remain outside this bounded numerical lane. Flat
or higher-order zeros, branch switching, missing crossings, cancellation and
native refusals publish no partial sensitivity or band. These local numerical
derivatives and finite brackets are not uncertainty or interval certificates.

Six authored physical regression groups cover original absorber stiffness,
mass and damping at source scales `1e-120..1e120`, gain/phase and absolute
recovery motion, nonunit matched and finite-depth wave references, material and
storage directions, resource/query limits, cancellation and replay. Five
private numerical regressions cover a retained `-1e-200` shift at an exact
zero, product/low-word/partial-subnormal loss, and higher-order-zero refusal.
All eleven groups now pass natively, together with seven ordinary and seven
loaded-wave peak-parameter regressions (25 tests total). This focused Cargo
fallback compiles the actual pHS and shared numerical source modules; it is
not a full-workspace build or DSR verdict.

### Physical parameter motion of observed resonance peaks

`HarmonicModel::driven_resonance_with_parameter_derivative` differentiates one
caller-isolated observed peak and, when requested, both half-height crossings,
bandwidth and response Q. It accepts the complete original parameter direction
and a frequency-independent input-parameter derivative. Fixed observation
weights retain their original state/effort/output meaning. Implicit derivatives
of `Re(y_omega/y)=0` use exact second-frequency and mixed frequency/parameter
state solves through the same LU. Source and observation dG terms, storage dQ,
descriptor reactions and material memory remain in the chain rule. The complex
observation derivative follows the moving peak, including its phase.

One peak factor and two optional edge factors are reserved from the original
evaluation cap. The peak factor is released before either edge factor is made.
The native budget additionally admits six ordinary work scores and the ordinary
payload plus `512*n+256*ports` bytes. A strictly negative finite peak curvature
and nonzero edge slopes are required. Cancellation or refusal publishes no
partial sensitivity. Returned stationarity and backward residuals expose finite
numerical resolution; they are not forward or interval certificates. This local
smooth-branch derivative does not predict finite parameter changes, automatic
bias updates, topology changes, peak switching or a complete resonance spectrum.
Seven native regressions check analytic mass/stiffness/damping peak and width
derivatives, a Q=200,000 linewidth, displacement versus free-pole motion, changing
source/port phase, constrained RLC resistance, causal Maxwell relaxation and
transactional cancellation/replay. Production uses no finite differences.

### Finite resonance poles of the complete continuous model

`HarmonicModel::resonance_pole` refines one caller-seeded finite free mode of
the original `s diag(I_diff,0) - (J-R) diag(Q_diff,I_alg)` pencil through the
single residual-gated, cancellable bordered-Newton owner in fs-la. All mutual
storage, Maxwell memory states, algebraic efforts and original port directions
remain present. The singular descriptor matrix is never inverted. Fixed row
conditioning uses the declared spectral scale and retains the analytic
derivative and original state coordinates; an accepted result must also meet
the model's residual tolerance in the ORIGINAL split pencil. For homogeneous
eigenvectors the row denominator is `(abs(s)*||E_row||_1 + ||A_row||_1)` times
the full original state infinity norm. Roundoff in an otherwise zero physical
block therefore does not demand exact componentwise zeros. There is no absolute
floor or clipping; original row equilibration preserves small physical rows.
This normwise eigenpair check is not a coordinate-invariant conditioning bound.
Forced AC keeps its componentwise force-relative residual criterion.

`HarmonicPole` returns the Laplace pole `s`, `omega=i*s` under the existing
`exp(-i omega t)` convention, original state and effort vectors, and original
`G^T effort` observations. Negative `Re(s)` describes decay; growth is never
clamped. The vector has unit numerical 2-norm, not unit physical energy.
Reported `H = x* Q x / 2` and `D = Re(e* R e)` share that amplitude, and
`2 Re(s) H + D` is evaluated independently from the physical storage and
resistance rather than set to zero. Algebraic efforts store no energy.

Separate `PoleOptions` admit dimension, dense numerical payload and total
iteration work before the lazy pencil callback allocates. Cancellation reaches
assembly, bordered LU, iteration and physical observations. Refusal leaves the
prepared model and existing reusable AC factors immutable. The budget excludes
the already prepared source model, allocator overhead and process RSS.

This is local isolated-pole refinement, not a complete spectrum search, contour
mode count, nonlinear limit cycle or global convergence certificate. Infinite,
repeated, defective or unresolved poles can refuse. A finite internal mode may
be unobservable at the selected ports; it is not automatically a transfer
function pole. Physical validity remains that of the supplied linear laws.

The four native regressions in `tests/harmonic_poles.rs` compare mechanical
frequency, damping, original coordinates and port output with the closed form;
a singular-descriptor RLC pole with its Kirchhoff constraints; a hereditary
mode with independently eliminated Maxwell dispersion, memory and loss; and
cancelled/budget-refused solves with deterministic retry and an unchanged
reusable harmonic response. The eight existing harmonic-response regressions
also pass with this owner.

### Loaded-pole forcing participation and physical parameter derivatives

`ScatteringModel::prepare_pole_response` reuses the ordinary conditioned physical
pole owner and its one fs-la bordered LU. It rechecks the supplied complete
loaded pole/state and independently restores the original outgoing-boundary
equations. The prepared gauge is `v[pivot]=1`; its mode observations expose
original storage, material `R/T` work and escaped boundary power separately.
These are complex-envelope exponential-mode quantities, without the forced
cycle-average factor. They are not unit-energy modes or total biased-source heat.

`PreparedScatteringPole::port_residues` maps selected incident sources through
`2a/Z` and retains ordinary source slots. Its complete Laurent state/effort/output
coefficients include descriptor reactions and memory. Actual input residues are
`-Y_res/Z`; outgoing residues equal `Y_res`, because analytic incident feedthrough
has no pole residue. A dark internal pole or zero participation remains valid.
`parameter_derivatives` accepts original `dJ/dR/dQ/dG/dT` and selected `dZ` in
authored wave order. The shared loaded source action retains forcing, feedback
and output-map contributions; the shared physical observer keeps original
material work. An independent original-row tangent check includes `ds*E*v`.
Changing-reference outward-power slopes and differentiated storage/decay/work
balances are independently evaluated, with no boundary resistance added to heat.

Explicit physical and numerical budgets cover the complete batch before work;
failed or cancelled calls publish nothing and preserve the reusable factor.
No perturbed solve, finite difference, storage inverse, separate adjoint or new
spectral solver is used. Seven focused native tests cover mixed sources and
reversed boundary order, analytic mass/stiffness/loss/port/reference tuning,
Kirchhoff-constrained RLC, oscillatory and relaxing Maxwell modes, dark-mode
visibility, complete nonlinear `dQ+dT`, stale poles, capacity and cancellation.
These are local simple-pole diagnostics, not finite-change, repeated-pole,
whole-spectrum, spatial-fidelity or closed-loop passivity certificates.

### Stable constitutive energy changes

Quadratic storage evaluates its midpoint remainder analytically, retaining
represented-midpoint rounding and admitted matrix asymmetry without subtracting
large endpoint energies. Direct sums retain this capability only when both
children provide a complete remainder. Native, descriptor and prepared stepping
use the same constitutive endpoint difference in their energy reports; the
prepared path reuses its scratch buffers. This calculation remains independent
of source work, physical dissipation and the solved update equation. It does not
force a residual to zero or turn numerical error into heat. The regression
source checks a quartic system shifted by an arbitrary 1e30 J datum, composition,
large quadratic states, represented midpoint rounding and finite extreme Q.

The built-in Duffing storage now owns the symmetric polynomial spring secant
and the physical mean velocity separately. Its spring effort is
`k(a+b)/2 + k3(a+b)(a²+b²)/4`; unrelated kinetic storage cannot cancel that
force or divert its potential work into momentum effort. Original energy
accounting uses a complete analytic midpoint remainder for both potential and
kinetic energy, including represented-midpoint rounding. The continuous
Hessian and the secant's endpoint derivative are separate, allocation-free
capabilities retained by existing direct-sum composition and prepared stepping.
Finite parameters, positive mass, nonnegative damping and a bounded-below
potential are required. Positive quartic stiffness also admits negative linear
stiffness: the double well has minima at `q = +/- sqrt(-k/k3)` and barrier height
`k²/(4 k3)`. Its original energy datum stays at the barrier, so negative well
energy is physical stored energy relative to that datum. The linear-exact split
keeps `max(k, 0)` in PSD Q and retains the destabilizing stiffness in the complete
nonlinear remainder; it never replaces negative curvature with positive
stiffness. Negative quartic stiffness and a negative linear stiffness without
quartic stabilization refuse. No material-identification or timestep-fidelity
claim is added. Focused `duffing_potential` regressions cover a 5e17 J kinetic
background, independent scalar motion/work/heat references, rounded midpoints,
analytic tangents, equilibrium stability, barrier crossing and original-energy
accounting through prepared analytic and nonlinear exponential stepping.

A resistor whose terminals are the same node has zero incidence and contributes
neither dissipation nor a ground connection. Its conductance is not stamped, and
it cannot hide a floating node. The circuit regression compares the actual
source work and Joule heat with the independent V²/R result.

### Exact-Bessel circular wall memory

`ZkDiffusive` converts even truncations of the exact cylindrical Bessel
continued fractions into positive viscous and thermal Foster arms. The existing
Jacobi eigensolver owns the spectral decomposition. `series_drag_per_s` is
Poiseuille resistance divided by inviscid inertance; each `ZkDiffusiveTerm`
supplies `gain_per_s * s/(s + rate_per_s)`, normalized by the corresponding
inviscid inertance or compliance. No acoustic baseline storage is duplicated.
The low-frequency total inertance is 4/3 of the inviscid value and total
compliance is gamma times the adiabatic value at every pole count.
At Cp = Cv the thermal channel is absent exactly: the original positive finite
Prandtl admission remains, but an inactive thermal time or Bessel shear cannot
reject the independent viscous spectrum. Every strictly positive Cp-Cv retains
the original thermal-scale and reference-domain checks without a cutoff.

Pole counts 1..=64 are an explicit diffusion resolution axis. Construction
refuses nonpositive rates/weights or unresolved spectral decomposition, and
checks both complex excess wall operators and their real losses against the
existing exact Bessel owner at 129 logarithmic points in the supplied band.
The user supplies the error ceiling; no automatic clipping or fallback occurs.
The reported maximum errors are sampled evidence, not interval bounds. This
owner supplies immutable coefficients, not a time integrator. Focused regression
source in `zk/diffusive/tests.rs` covers a 2/4/8/16 pole ladder over viscous shear
1..30, static storage, physical gas scaling, and refusal boundaries.

### Opt-in linear evolution (IRP M5.2-W1)

`linear_exact::{split_quadratic, step_split}` requires explicit
`Storage::quadratic_part` data; gradient sampling cannot prove a storage linear.
The complete Jacobi energy basis is retained, including zero-energy coordinates.
`LinearSplitBudget.max_modes` counts scalar basis coordinates (two per ordinary
second-order oscillator), and the augmented exponential is capped at dimension
256. No modal truncation is performed. Nonfinite operators, stale splits,
unsupported storage, capacity exhaustion and unrepresentable work refuse.

The complete energy-basis transforms of `J` and `R` use two matrix products
per congruence, `V^T (A V)`. Their combined contraction work is `4 n^3`
accumulated two-factor terms, replacing `2 n^4` three-factor terms; this is
an operation count, not an end-to-end timing claim. Both raw triangles and
all damping entries remain present. The transformed `J` is reused for the
frequency operator and, with the transformed `R`, the complete pole-rate
bound. Original physical storage, generator, states, ports and numerical
admission tolerances are unchanged. Fixed reduction orders remain deterministic;
the reassociation does not promise historical bitwise equality. Focused tests
compare every entry with the original four-index expression over extreme
matrix scales, and verify analytic oscillator frequencies, a zero-storage
coordinate and an overdamped pole bound after dense coordinate mixing and
changes of units.

`linear_exact::exponential_with_budget` exposes the same dense Taylor/scaling
algorithm to explicit cold preparation callers. `DenseExponentialBudget`
declares matrix-dimension, simultaneous dense-byte and multiply-term ceilings;
the opt-in dimension limit is 12288. Checked preflight reserves five square
matrices including the supplied input, plus 32 Taylor products and 48 squarings
before workspace allocation. Overflow, insufficient budgets, nonfinite input,
unconverged series and unrepresentable output refuse. The ordinary
`exponential`, split and ZOH paths retain their original 256-dimensional cap
and arithmetic. This entry permits complete-operator preparation; it supplies
no truncation, hot-path timing or physical-validity guarantee. Its regression
source checks larger explicit admission, unchanged default refusal and exact
byte/work boundaries. Native execution is pending.

The dense product kernel of these exponentials (`linear_exact::gramian::accumulate`) adds every entry of the output as its
own k = 0, 1, ... sum of unfused products, the textbook i-k-j loop's sum bit for bit (a NaN's payload aside), held in
registers by tiles of four rows and eight columns through passes of 256 values of k. Each pass's sixteen-row blocks run on
the workers that a scoped `fs_la::eigen_complex::with_lu_workers` declares, one by default, for side lengths from 128 and
at most 256 threads. A block writes only its own rows, so every product, exponential and integral is bit-identical for
every worker count. The declaration is a scheduling budget: it changes wall time only. A call also holds min(256, n) rows
of the right factor at a time, each padded to a multiple of eight values, which the dense byte admission does not count.

`linear_exact::accumulate_polled(out, a, b, n, cancelled)` is that kernel with a cancellation poll once before each
sixteen-row block of each pass, on the thread that runs the block. It returns `true` when every block ran and `false` as
soon as a poll answers `true`; `out` is then partial and the caller discards it. fs-couple's prepared exact network calls
it for its own dense products, so one threaded kernel serves both.

**Stated accuracy.** This holds for `exponential`, `exponential_with_budget` and
the block upper-triangular variant, under the standard rounding model with no
fused multiply-add. Write u = 2^-53 and gamma_m = m u / (1 - m u). Let X be the
n x n input (duration included) and s the squaring count the algorithm picks,
so that X' = 2^-s X has computed norm at most 1/2. Let theta = ||X'||_inf
(1 + gamma_n) and g = gamma_(n+1). The Taylor stage R_0 then satisfies

    e_0 = ||R_0 - exp(X')||_inf <= T + gamma_32 (1 + gamma_32) exp(theta e^g)
          + (n u / 2 + T) theta / (2 - theta),   T = e^theta expm1(theta expm1(g)).

T covers the rounding of the computed terms and the second term covers the 32
accumulations. The third covers the series beyond the stopping test: the
stopped term's largest entry is at most u/2, so its norm is at most n u / 2.
Each squaring then satisfies e_(i+1) <= (2 G_i + e_i) e_i + gamma_n (G_i + e_i)^2,
with G_i >= ||exp(2^i X')||_inf, and ||computed - exp(X)||_inf <= e_s. If the
caller's entries carry relative rounding delta against the exact operator, add
delta theta exp(theta (1 + delta)) to e_0. The bound is a priori and worst case.
It is not a stability certificate, and the caller supplies G_i: from an exact
solution, or as a computed level's norm plus that level's own bound.

fs-couple's prepared-owner tests (`coupled/exact/prepared/tests.rs`, the
secular KAT) check this bound against a closed form at n = 120, 192 and 600.
The closed form is a 40-, 64- or 200-mode string ladder on one bridge spring
with proportional loss, whose eigenpairs come from the secular equation. The
tests also require the bound to reject two planted wrong answers: the bridge
dropped, and the bridge stiffness times (1 + 1e-6).

`ExactZoh` advances the full coupled `(J-R)Q` operator with held input. Port
outputs are step averages. Physical heat independently integrates
`grad H^T R grad H` along that same complete trajectory. It retains a positive
square-root factor instead of expanding a Gramian whose terms can cancel near
a force-supported equilibrium. Initial loss effort and the original force
imbalance supply numerically stable coordinates; no equilibrium solve, state
reduction or change of physical generator occurs.

Ordinary and prepared base-state exact flows, their positive heat factors,
and the nonlinear exact-flow owner use the same diagonal coordinate scaling
`D_ii = sqrt(Q_ii)` for positive diagonals, with unit scale at zero diagonals.
The original complete `Q/J/R/G` remains in every operator. This avoids
inverting spurious positive eigenvalues of a rank-deficient storage matrix;
weak physical storage is retained at its own scale. The lossless spectrum and
frequency-matched spectral machinery are unchanged. Externally extended flows
retain their original spectral energy coordinates to preserve the existing
logarithmic-growth admission. Prepared interval envelopes additionally bind
the actual inverse-transformed storage by a cached row-sum bound, so correlated
storage is still bounded by half the reported interval norm squared.
`tests/stiff_energy.rs` covers stiff singular Maxwell histories and analytic
heat, coupled storage scales from 1e-200 to 1e200, forced free coordinates,
correlated storage envelopes, and passive stiff external-state admission.

Positive eight-point Gauss quadrature on a norm-bounded short interval and QR
semigroup doubling preserve the heat factor. The existing fs-la Householder QR
owns factorization, and the existing bounded exponential owns every transition.
Absolute resistance scaling retains even very small physical damping; a negative
computed resistance eigenvalue refuses instead of being clipped. Exactly zero
resistance gives exactly zero heat. No inverse-growing passive propagator is
formed. Separate resistance channels still observe the same full original
trajectory. The original state/port admission and 48-doubling limit remain.

Source work and constitutive storage change are computed independently, and
the original 1e-12 relative energy-balance gate remains. Heat is neither an
endpoint discrete-gradient approximation nor an inferred energy remainder.
Generic signed quadratic observations retain their existing Gramian integration.
This is floating-point evidence, not an interval certificate or cooperative
cancellation guarantee; callers poll at their existing block boundary. Purely
quadratic storage is mandatory. `PreparedExactZoh` caches the same heat factor,
and its successful `step_into` reuses all numerical buffers.

Four physical regressions in `tests/exact_heat.rs` compare heat with independent
physical-equation RK4 and analytic limits: exact static silence and 1e-10 motion
with resistance down to 1e-200; high-Q and million-per-second relaxation;
relative-velocity damping nullspaces; and complete off-diagonal damping plus
Maxwell memory, clock subdivision and atomic refusal. Existing prepared-runtime
allocation, exact-flow, stiff-energy and multirate regressions pass in native
numerical testing. This does not claim measured wall-time acceleration or full
workspace qualification.

`FrequencyMatched` replaces Q by a per-mode matched quadratic energy while
retaining every term of the original nonlinear Hamiltonian. For lossless
energy-coordinate eigenfrequency omega its scale is
`tan(omega*dt/2)/(omega*dt/2)`. The ordinary Gonzalez discrete-gradient identity
then applies to the MODIFIED energy. Both the caller's angular-step bound and
`omega*dt < pi` are mandatory; no clamping at the tangent pole is allowed.
Static compliance changes, and damped decay rates are not exact in this mode.
Band admission does not waive finite-representation or Newton admission.
Newton refuses at its strict residual tolerance rather than accepting a best
iterate. The original `step` and prepared step remain unchanged.

G1/G0 tests in `linear_exact::tests` cover analytic held-force damped evolution
over 10,000 steps (1e-12 absolute at unit scale), lossless phase (0.01 cents),
exact damping radius (1e-12 relative), independent energy balance (1e-12
relative), a live quartic remainder, cap/cap+1, the tangent-pole refusal,
static compliance, free inertia, stale splits and unsupported storage.
`linear_exact::gramian::tests` additionally checks million-relaxation-time
decay, independently integrated stiff source work, nilpotent transport and
noncommuting damping/rotation. `tests/stiff_energy.rs` exercises the complete
public propagator across quadratic storage scales, separate physical heat
channels and driven thermal/electrical-style steady states. These retain the
independent 1e-12 energy-balance gate rather than widening its tolerance.

`admit_midpoint_band(rate, dt)` is the one-cent admission for every midpoint
(Gonzalez/Cayley) linear block. The caller supplies a bound on ALL its linear
pole magnitudes, damping and coupled stiffness included. The block is admitted
only if rate*dt <= `MIDPOINT_ONE_CENT_ANGULAR_STEP` = 0.04 rad, which keeps the
Cayley phase error below one cent even near critical damping. Outside the band
it refuses with `ResolvedBandError::Outside`, naming the largest admitted
frequency; invalid inputs refuse with `Invalid`. Coefficients are never retuned
or clamped: the remedy is a finer clock or an exact propagator. `step_render`
uses `ExactZoh` for exactly quadratic storage and otherwise steps midpoint
only inside this band. Tested by
`linear_exact::tests::midpoint_resolved_band_cap_cap_plus_one_and_damped_poles`
(cap, cap+1e-12, invalid inputs). Each render path's integrator and band is
inventoried and measured in fs-couple `tests/integrator_warping_audit.rs`.

- `Storage` trait (`hamiltonian`, analytic `gradient`);
  `QuadraticStorage` (`H = x^T Q x / 2`, `Q` admitted symmetric PSD),
  `SeparableStorage` (per-state scalar laws), `SumStorage` (direct
  sum).
- `PortHamiltonian::new` — admission: `J` skew, `R` symmetric PSD
  (Jacobi eigenvalue check), dimensions; refusal, never repair.
  `from_raw_parts` bypasses admission for trusted callers and mutation
  batteries — the supply-rate audit is what catches violated trust.
- `with_relaxation_branches` appends Maxwell internal strains to any admitted
  storage/port system. Original states and ports retain their order; each arm
  appends `z = sqrt(k) epsilon_viscous`, adds `(sqrt(k) b.x-z)^2/2` to H,
  and adds `1/tau` to R. Thus `z_dot=(sqrt(k) b.x-z)/tau`; arm dissipation
  is `(sqrt(k) b.x-z)^2/tau`, and the existing base H contains equilibrium
  stiffness. Coefficients must be finite, stiffness and relaxation rate positive,
  and the strain projection nonzero. The caller supplies loading history:
  zero z denotes unrelaxed internal strain; fully relaxed z is `sqrt(k) b.x`.
  G1 tests check two-arm exponential stress, analytical dissipated energy,
  second-order convergence, and the hereditary ramp integral through the actual
  stress port. The same step and interconnection machinery applies. No material
  identification, frequency-domain validity or thermal evolution is inferred.
  The composed storage keeps the original nonlinear storage's stable midpoint
  remainder and adds every Maxwell arm's exact quadratic remainder directly
  from coordinate increments, including represented-midpoint rounding. This
  preserves small restoring forces and material work beside a large stored
  energy or arbitrary energy datum; no extra state or hot-path allocation is
  introduced. An unavailable base remainder retains the original fallback.
  `fs-nlmodal/tests/relaxation.rs` checks identical nonlinear motion and work
  after adding a 1e24 J energy datum, nested material histories, and independent
  polarized stored-energy, force-work and Maxwell/Kelvin heat identities.

- `with_mapped_relaxation_branches` uses that SAME Maxwell storage, resistance
  extension and original time owner for an immutable `RelaxationStrainMap`.
  A nonlinear epsilon(x) appends one normalized z per arm and preserves all
  original ports. Its exact force uses gradient(epsilon); its storage Hessian
  includes both the gradient dyad and retained-stress Hessian(epsilon) term.
  It never claims an exact quadratic flow. An explicitly quadratic strain map
  supplies a stable polynomial energy remainder, including represented-midpoint
  rounding; absent geometry support or absent base remainder keeps the original
  subtraction fallback. Mapped reference evaluation uses temporary derivative
  vectors and does not claim allocation-free execution. This is the nonlinear
  discrete-gradient equation, not a separate local midpoint-memory update or a
  guarantee that memory remains in a convex endpoint-strain hull. Composing
  physical owners retain material bands, clock and strain/history envelopes.
  Supported moving strings retain source layer spectra, mean/cosine histories,
  reciprocal endpoint work and their original impact transaction through this
  map. The original linear fast path and its arithmetic order are preserved.
  Production and full test metadata type-check with genuine dependencies. Three
  native tests of the exact production map/energy-remainder excerpt pass without
  substituted owners, including independent 120-digit polynomial references at
  ordinary scale, huge background storage and a rounded adjacent-float midpoint.
  Full fs-couple integration tests are present but were not executed in the
  dependency-constrained validation environment.

- `discrete_gradient` — the canonical symmetric finite-step effort: a
  complete `Storage::discrete_gradient_rule` when declared, otherwise the
  pinned Gonzalez midpoint formula. Both satisfy
  `dg . (b - a) = H(b) - H(a)` in exact arithmetic.
  `Storage::midpoint_energy_remainder` optionally supplies a cancellation-stable
  evaluation of its original correction numerator. It must account for EVERY
  stored-energy contribution and the supplied actual midpoint; `None` retains
  endpoint-energy subtraction. Both the canonical residual and analytic Newton
  use this same value. This changes numerical evaluation, never the Hamiltonian,
  loss law, solver request, rounding-floor policy or iteration cap. fs-dcontact's
  power-law implementation requires a current borrowed quadratic inner matrix
  (or a complete stable inner callback) and retains the total contact storage's
  nonlinear status.
  Native HC regression and independent double-double remainder tests are the
  qualification gates; this hook is not authority to replace an unknown energy
  contribution by zero or waive algebraic admission.
- `step` — implicit discrete-gradient step (approximate-Newton with
  central-difference Jacobian and state-relative target 1e-13). On
  stagnation the best iterate must pass the same quantitative algebraic
  admission as the final returned state; there is no 1e-6 fallback.
  Returns `StepRecord` with the
  ledger: `delta_h`, `dissipated = dt dg^T R dg`, `supplied = dt u^T
  y`, and `solver_residual` (the ACHIEVED residual, disclosed).
  `balance_residual()` restates the update equation for an admitted
  skew-J system (solver diagnostic, NOT a structure audit);
  `supply_defect() = delta_h - supplied` is the independent passivity
  audit, valid to the DISCLOSED band `~n * |dg|_inf *
  solver_residual` — audit thresholds must scale with it (the crate
  states the blind band rather than hiding it).
- `interconnect` — canonical skew pairing `u_a = -y_b`, `u_b = +y_a`
  over chosen port pairs; unpaired ports stay external (a's first);
  the composite is RE-ADMITTED (no false passivity). Associative on
  structure matrices for disjoint pairings.
- `reduce_galerkin` — `V^T J V` / `V^T R V` / `V^T G` with
  `H_r(x_r) = H(V x_r)`; skewness and PSD-ness survive Galerkin
  automatically and are re-admitted anyway. v1 requires quadratic
  storage (probed and refused otherwise); the reduced energy deficit
  at t = 0 equals the energy outside the basis exactly.
- `coupled_mass_spring_damper` stores the inter-stage spring energy
  `kc (q1 - q2)^2 / 2` in the four-state Hamiltonian. State order is
  `[q1, p1, q2, p2]`, with two force inputs and velocity outputs.
  G0 checks parameter admission and the discrete energy balance. At zero
  coupling, G3 compares the step with two independent oscillators.
- Zoo: `mass_spring_damper`, `helmholtz_resonator` (pressure-driven
  lumped acoustic 1-DOF with unflanged neck correction),
  `helmholtz_resonator_flow` (dual port: injected volume velocity
  in, pressure out), `helmholtz_resonator_radiating` (damper =
  compact-mouth `Re Z_rad(ω₀)`), `lc_ladder`,
  `lc_ladder_terminated` (resistive far-end load — compact
  radiation on a discrete waveguide), `acoustic_cylinder`
  (inviscid `ρ,c` cylinder as that ladder; two inlets share the
  mouth so a blow and a transformer body can coexist; open end
  uses compact `Re Z_rad` and the same fit's mass `L = −X/ω`
  — unflanged `Δℓ = 0.6133 a`, flanged `0.8216 a` via
  `acoustic_chain_mouth` — at the quarter-wave pin; a flanged
  mouth above the fit ceiling is the Rayleigh piston;
  closed stays the lossless last inertance),
  `acoustic_waveguide` / `AcousticTap` (`open_fraction` σ:
  compact open neck inertance, or a long neck
  (`kℓ > 0.2` or `ℓ > 4b`, `ℓ` = chimney + Dalmont inner)
  as a two-pressure-cell LC line with three series fluxes.
  Half-cell inlet and outlet legs preserve total axial inertance;
  the terminal flux alone owns the flanged mouth load, and the
  two compression rates sum to neck inflow minus mouth outflow.
  The chimney length includes the Dalmont inner correction;
  the outer radiation correction occurs exactly once at the mouth.
  Closed cavity `C`, or the mix
  `Y = σ Y_open + (1−σ) Y_closed`; a `ViscothermalPin`
  puts series `R` on a lumped neck and thermal `G` on
  remaining `C`, or the bore's per-cell wall law on a
  line; `foster_branches > 0` adds the bore's Foster
  series on each lumped neck, three correctly length-scaled series
  and two thermal Foster families on each long chimney, and the thermal Foster
  shunt on each remaining pad `C`),
  `acoustic_chain` / `AcousticSection` (concatenated LC runs
  with an area jump at each interface — a muffler, a
  constriction, a cone sliced into cylinders),
  `ChainOutlet` / `acoustic_chain_outlet_wall` (the far end:
  `PressureRelease` is `p = 0` behind the last flux, the
  quarter-wave stop family that `mouth: None` has always
  built; `Rigid` cuts the last flux, so `U = 0` and a
  flow-driven inlet sees the half-wave family; `Radiating`
  is the compact mouth load. G1
  `rigid_outlet_converges_to_the_closed_closed_resonance`,
  frankensim-gs17m),
  `WallPin` / `acoustic_chain_mouth_wall` (locally reacting
  wall: per-cell shunt `L = σ/A_w`, `C = A_w/K`,
  `R = r/A_w` on `A_w = 2π a dx` — `×√(1+s²)` on a
  taper; TMM `input_impedance_wall` adds the same
  `Y' = 2π a slant / Z'` to the gas shunt; `None` is
  rigid; not a plate and not mean flow),
  `ViscothermalPin` (exact Bessel ZK pin, with series R/inertance and
  thermal G/compliance evaluated at the same physical frequency;
  zero `μ` is the lossless mutation; `foster_branches`
  collocates Foster networks to Bessel Zwikker–Kosten
  `F(r_v)` at every shear number, and on an open mouth
  to `Re Z_rad(ω)` of the compact / piston load — the
  pin `X` still supplies the radiation mass; tabulated
  `R(ω)` remains the FIR path),
  `zwikker_kosten_f` / `zk_one_minus_f` (also the fs-duct Bessel TMM),
  `foster_sqrt_omega_terms` (positive by construction: the log-trapezoid
  rule of the exact Stieltjes form of the wall law `√ω(1 - i)`, tails lumped
  into the end poles; no collocation and no fallback split),
  `foster_match_re`, `slice_linear_taper`,
  `spherical_cone` (a widening cone as a 1-D wave on `ψ = x p`.
  Physical ports are `p = ψ/x` and `U = x U_ψ + (α/ρ)∫ψ`. The
  near-field term enters only where ψ meets physical flow, so the
  inlet port carries the one shunt `L = ρ x₁/α`; an interior tap
  joins at `1/x` with no near-field term. The open mouth is the same
  compact `(R, X)` on the last ψ-flux with `Z_ψ = x_out² Z_phys`.
  Narrowing tapers are refused. A lone widening taper in
  `acoustic_chain` is this object. Any other taper, alone or in a
  multi-section chain, is frustum LC cells with the exact
  `ρ dx/(π r_a r_b)` inertance and frustum volume.
  G1 `tapered_chains_converge_to_the_spherical_wave_resonance` checks
  the lossless p = 0 resonance against `k L + atan(k x1) = π` and
  the cylinder+cone root. The former per-cell shunt diverged,
  frankensim-d1j6s), `modal_bank`
  (mass-normalized modes -> canonical pHS: the bridge from the
  eig/plate beads), `duffing_oscillator` (non-quadratic exercise).
- `compact_radiation_impedance` — low-`ka` Levine–Schwinger /
  flanged piston `(R, X)` under `e^{-iωt}` (mass-like `X < 0`),
  refused above `ka = 1`. Same numbers as `fs_duct::Termination`.
- `baffled_piston_impedance` — the sole uniform circular-piston owner,
  exact Bessel–Struve closed form in an infinite rigid baffle, acoustic
  `p/U = (rho c/S) [1 - 2J1(2ka)/(2ka) - i 2H1(2ka)/(2ka)]`.
  Area converts to mean p/v; area squared converts to force/velocity.
  No rings parameter or numerical surface discretization. Nonpositive,
  nonfinite or unrepresentable derived scales refuse with `Unadmitted`.
  G2 `piston_closed_form_certified` targets 1e-13 relative at independent
  analytic landmarks, resistance's 1e-12 low-ka band and the high-ka limit.
  At ka=1e-3 the cubic reactance correction is 2.26e-10: the leading-term
  1e-12 absolute band in .101 is inconsistent with the exact solution;
  the test retains the cubic term and explicitly detects this difference.
  Native qualification is batch-pending. No unbaffled-pipe claim.
- `side_hole_inner_length` / `side_hole_neck_length` — isolated
  disc `8/(3π) b`, or Dalmont–Nederveen–Joly `d = b/a` on a
  finite bore, plus wall-flanged `0.8216 b`. Same `t_eff` as
  the fs-duct open-hole shunt. A compact open `AcousticTap`
  uses this length and flanged `Re Z_rad`. A long neck uses
  chimney plus inner on the cells and `0.8216 b` on the last
  flux.
- `side_hole_series_length` — Nederveen `t_s = −0.37 b²/a`. The
  TMM open hole is the T-junction `series(Z_s/2)·shunt·series(Z_s/2)`;
  the ODE tap subtracts that inertance from the station cell.
- `side_hole_mutual_length` — extra series on hole `i` from
  neighbor `j`: `t_m = −0.37 (b_i b_j / a) e^{−s/a}`. Added
  into the same T-junction `t_s` (TMM and ODE).
- `series_impedance_ports` — ODE series of two 1-port impedance
  systems (same `u`, `y = y_a + y_b`).
- `common_effort_capacitor` — two-port `C` with shared pressure
  `p = q/C` and `q̇ = U₁ + U₂`. That is the ODE image of a
  Kirchhoff effort junction.
- `kirchhoff_parallel_step` — index-1 Newton split of an external
  flow across two 1-port impedance systems so their pressures
  match. This is Kirchhoff current law as a time-step.
- `common_effort_dirac` / `common_flow_dirac` /
  `join_port` (1-junction on a named port pair; leftover
  ports stay external — a bow, a blow, a side load),
  `common_effort_star` / `DescriptorPortHamiltonian` /
  `step_descriptor` — the true composite Dirac structure of a
  Kirchhoff star. Two members are a 0-junction
  (`U_a = λ`, `U_b = U_ext − λ`, `y_a = y_b`). `N` members
  use `N−1` multipliers. On admittance ports the same `J` is the
  mechanical 1-junction (common velocity, forces split). Gonzalez
  on the differential block; algebraic rows are the common-output
  residual. The capacitor and the Newton split are regularizations.
  `DescriptorPortHamiltonian::new` admits explicit finite J/R/G matrices and
  a differential prefix, enforcing zero algebraic storage by passing only that
  prefix to the supplied energy law. Read-only `structure()` and `storage()`
  let coupled material owners reuse original circuit stamps and declared Q
  rather than build another circuit solver. Differential quadratic metadata is
  lifted with an exactly zero algebraic block. The descriptor Gonzalez norm,
  cancellation guard and corresponding rounding estimate exclude algebraic
  coordinates; actual multiplier efforts remain their original midpoints.
  Nonfinite state, storage, effort, flow or ledger refuses as `DescriptorDomain`;
  a NaN residual cannot count as convergence. Centered Jacobian probes and Newton
  updates retain their original size when finite, with at most 24 halvings to
  regain the declared storage support. No state clamping, material extrapolation
  or convergence-budget relaxation occurs.
  `tests/descriptor_storage.rs` exercises a nonlinear RC energy defect, changed
  algebraic coordinate scales, native RLC reconstruction, source-law admission,
  a 100-micrometre charged plate with a 100-volt algebraic source, explicit
  nonfinite refusals and a supported nonlinear root requiring update backtracking.
- `transformer(a, b, port_a, port_b, n)` — power-conserving
  `u_a = n y_b`, `u_b = −n y_a`. A plate area, a hydraulic ram,
  and a lever are this object.
- `moving_end_waveguide` — free-fixed taut eigenfunctions with a
  1-port at the free end (`φ(0) ≠ 0`). Fixed-fixed sines cannot
  Dirac-join a body. `modal_bank_ports` is the same bank with
  one drive column per port.
- Three-pHS string–plate–cavity is
  `common_flow_dirac(moving_end_waveguide, transformer(plate, cavity))`.
- Memoryless dissipative ports: `bernoulli_volume_flow` is the
  two-sided jet `U = w h sgn(Δp) √(2|Δp|/ρ)` (dissipative on both
  branches); `quasistatic_aperture_opening` is the zero-mass
  reduction of a linearly restoring slit; `regularized_coulomb`
  is `F = −μ N tanh(v/v_reg)` (dissipative, stick-slip by
  construction). A beating reed, a vocal fold, a relief valve, a
  leaflet, a bow, and a brake are fillings of those ports plus a
  1-DOF `mass_spring_damper` or a `modal_bank`. Music is not a
  special case.

### Viscous slit flow through closure

`GapFlowLaw` solves the same signed Bernoulli--Poiseuille pressure law in
mean slit velocity. The normalized quadratic and its reciprocal-viscosity
branch avoid squared hydraulic-resistance overflow; implicit differentiation
retains the opening Jacobian even when the final volume flow underflows.
Pressure inversion uses that same velocity law. Contracted inviscid apertures
have zero flow and opening derivative at zero drop, with the genuine infinite
pressure derivative; the default inviscid owner's arithmetic is preserved.
Positive viscosity is never silently reclassified as zero because a product
underflows. Unsupported finite coefficients or nonfinite outputs refuse as
`GapFlowError::Unrepresentable` on the typed nonlegacy path.

The allocation-free closed form adds no fitted damping or iterative solve.
Focused G0/G3 tests cover signed passivity, independent Poiseuille and Bernoulli
limits, pressure inversion, finite-difference Jacobians, closure, and scaled
quadratics whose intermediate resistance or discriminant exceeds f64 range.
These arithmetic checks do not extend the slit model's continuum-validity
domain or add turbulence, entrance development, or unsteady boundary layers.

### Complete reciprocal rectangular power-port composition

`interconnect_mapped` composes the original systems with `u_right = M*y_left`
and `u_left = -M^T*y_right`. Physical signed areas, ratios and already assembled
spatial weights use selected port-bank order. Selected inputs close internally;
remaining external ports retain original left-then-right order. All original
states, storage laws, constitutive discrete gradients, losses and source-square
resistance witnesses remain. Zero/rank-deficient maps remove no coordinate.
The existing canonical `interconnect` and `transformer` share this assembly,
retaining their original signs and external-port conventions.

The complete coupled skew operator goes to the existing native integrators.
Declared quadratic owners can use the original exact ZOH/continuous-tone flow,
without a held-interface approximation or an independent coupling split.
Nonlinear storage keeps its original native law and temporal accuracy limits.
This does not certify spatial interpolation or infer work from moving geometry.

Composition chooses the cheaper native matrix contraction and carries both
compensated words through its intermediate buffer; rounding each first-stage dot
product could otherwise erase an entire small coupled mode. The final value and
its opposite transpose come from the same represented coefficient. Nonfinite,
overflowed or unrepresentable nonzero products refuse. `InterconnectionBudget`
bounds states, original ports, conservative dense scratch and product/FMA work;
there is no physical rank threshold, numerical input scale or 32-port cutoff.

Four direct tests of the original production accumulator passed with the pinned
Rust compiler, including product remainders and cancellation between 1e16-scale
intermediate values. Seven native integration regression definitions cover
analytic forced/damped unequal pistons, separate source work and original heat,
full nonlinear pressure convergence, port ordering/orientation, legacy behavior,
weak wide maps, capacities and the recovered unit-frequency mode. Full pHS
compilation/execution remains outstanding under the shared runtime build limit.

## Invariants

The cylindrical ZK owner uses ζ=rv√(-i) in +iω telegraph bookkeeping:
Im F<0 and Re(iωL/(1-F))>0. Double-double defining series evaluate both
F and its cancellation-free deficit below |ζ|=12; the equivalent I1/I0
Lentz fraction is used above it. The admitted range is [1e-6,1e6]; a
16392-iteration cap and the delta stop bound work and refuse exhaustion.
The old 1e-12 stop arithmetic is preserved above the switch to avoid
gratuitous WideTube-chimney golden changes. G0/G2 `zk_f_certified_all_regimes`
targets 1e-12 agreement against a dd backward fraction on 400 log points,
1e-13 switch continuity and 1e-6 two-term wide-limit agreement. The
48th retained series term is checked below 1e-17 of J0 at the switch.
`zk_one_minus_f_small_rv_no_cancellation` targets 1e-14; domain/cap tests
also certify the extended endpoints. `zk_pin_keeps_positive_resistance_and_thermal_compliance`
checks both series/shunt quadratures and refusals. These new tests await
central native qualification. The refusals of `zk.rs` and
`zk/diffusive.rs` are `PhsError::Unadmitted`, displayed as
`refused: {what}`: domain, resolution and convergence refusals that claim
nothing about definiteness (frankensim-986oi). There is one exception. A
negative eigenvalue of the `ZkDiffusive` Jacobi measure is
`PhsError::NotPsd`, the variant that means a negative eigenvalue. The
scalar domain refusals of `lib.rs` are `Unadmitted` as well
(frankensim-4cfql). `NotPsd` in fs-phs now comes only from eigenvalue
tests (`require_psd`, which admits each named `R` and `Q`; the split `Q`
check of `linear_exact`; the ZK Jacobi measure) and from one scalar
site. A finite negative source-resistor coefficient keeps `NotPsd`,
because its rank-one term `value·w·wᵀ` is then not positive
semidefinite. That is a statement about the term, not a proof that the
assembled `R` is indefinite. A non-finite coefficient is `Unadmitted`.

1. Admission rejects non-skew `J`, asymmetric or non-PSD `R`, non-PSD
   `Q`, and bad dimensions by name.
2. Lossless conservation: undriven `R = 0` systems hold `H` to
   1e-10 relative over thousands of steps (state-relative Newton
   tolerance; an absolute tolerance leaks — executed lesson).
3. Damped ledger exactness: per-step balance residual is solver-zero
   and the summed dissipation ledger equals the total `H` drop.
4. Gonzalez order 2 on non-quadratic `H` (Richardson-verified) with
   `H` STILL conserved exactly despite trajectory truncation error.
5. Interconnection reproduces the hand-assembled monolithic system's
   trajectories to 1e-10 and is associative on structure.
6. Supply audit fires on smuggled mutations: symmetrized `J` and
   sign-flipped `R` both violate `supply_defect <= 0` observably; a
   one-sided (broken) coupling map is refused at admission.
7. Reduction preserves structure (re-admits) and the reduced modal
   bank's impedance certifies passive under the INDEPENDENT fs-vfit
   Hamiltonian test.

## Error model

DEF-05 algebraic admission is shared by `step`, `step_descriptor`, prepared
FD/analytic/dense/condensed stepping and the Kirchhoff split. `SolveCertificate`
records the site, residual, scale, iterations, stagnant iterations,
`requested_budget`, `rounding_floor`, `effective_budget` and `floor_raised`.
The strict requested target remains 1e-13 times the existing step scale;
Kirchhoff uses its existing 1e-8 target, including its final assessment.
Residuals at the cap accept; next-up residuals refuse as `NewtonRefused`.
An explicit `SolveBudget` below the evaluated floor refuses as
`BudgetBelowRoundingFloor`, retaining both numbers. Prepared declarations use
`set_solve_budget`; `set_iteration_limit` retains its update-cap semantics.
The default APIs explicitly record an effective ceiling
`max(requested_budget, rounding_floor)` and the corresponding `floor_raised`.
This resolves the bead's contradictory below-floor/default-noise clauses under
MagentaBadger's 2026-10-16 decision; it is never an implicit relaxed tolerance.
Dropping the floor from a raised certificate makes it internally inconsistent
and refuses. Returned Gonzalez records carry `Some(certificate)`; the separate
linear propagators currently carry `None`, with no Gonzalez-admission claim.

The arithmetic model uses `gamma_k = k*EPSILON/(1-k*EPSILON)`, with
`k = 4*n+8` for each dense residual row. It bounds the sum of the evaluated
absolute operands: `|x1|+|x0|+|dt|*(sum((|J|+|R|)*|dg|)+|Gu|+|D|)` for a
differential row; algebraic rows omit the state terms and use factor one.
The propagated discrete-gradient term models the arithmetic actually evaluated
by `discrete_gradient`:
- When `discrete_gradient_rule()` is supplied, or when exact-quadratic storage
  supplies both `exact_quadratic_matrix()` and `midpoint_energy_remainder()`
  (the componentwise quadratic mean-gradient path), neither `H(x1)-H(x0)` nor
  `1/||dx||^2` is evaluated, so no global energy-subtraction term is charged
  (bead `frankensim-rc-1109-root-3gc12.1.5.1`).
- When a non-quadratic storage supplies `midpoint_energy_remainder()` without a
  constitutive rule, `gamma_(4*n+8)*|remainder|` is propagated through
  `|dx_i|/sum(dx^2)` and the absolute flow operator without subtracting endpoint
  energies.
- When raw endpoint-subtraction Gonzalez is active (`discrete_gradient_rule()`
  and `midpoint_energy_remainder()` are both `None`) under its cancellation
  guard, `gamma_(4*n+8)*(|H0|+|H1|+sum(|dg_i*dx_i|))` is additionally propagated
  through `|dx_i|/sum(dx^2)` and the absolute flow operator, and the local
  attainable-residual envelope below applies on exact quadratic storage.
These operands and operation counts compute the pointwise floor; neither an
observed residual nor a fitted noise constant defines it, and the refusal policy
(refuse explicit budgets below the evaluated floor; raise and record for default
APIs) is unchanged. At a vanishing increment under raw endpoint subtraction this
pointwise model alone is insufficient: the best iterate can be `x1=x0`, with no
quotient term, while every nearby Newton trial amplifies energy-subtraction
roundoff.

For storage exposing a borrowed exact quadratic matrix through
`Storage::exact_quadratic_matrix` without `midpoint_energy_remainder`, and no
nonlinear dissipation callback, a local attainable-residual envelope also applies. Write `E` for the energy roundoff
above, `B_i = factor_i*sum_j(|J_ij|+|R_ij|)`, and
`L_i = 1_(i differential) + B_i*||Q||_inf/2`. Descriptor multiplier efforts
replace the corresponding `Q` rows with identity rows, so their effort bound
uses `max(||Q||_inf,1)/2`. The ideal quadratic residual is affine with row
Lipschitz bound `L_i`. Moving a distance at most `rho` from its root changes that
row by at most `L_i*rho`, while a Gonzalez correction evaluated at increment
length `rho` contributes at most `E*B_i/rho`. Minimizing their sum gives
`rho_i^2=E*B_i/L_i` and `2*sqrt(L_i*E*B_i)`. Only when the actual increment
satisfies `||x1-x0||_2^2 <= rho_i^2` is this local envelope added to that row's
pointwise floor. Thus the `x1=x0` endpoint has a finite attainable allowance;
ordinary steps and nonquadratic laws retain the pointwise model. The borrowed
matrix hook preserves prepared stepping's no-allocation guarantee. A nonlinear
dissipation callback disables this extension because its slope is not supplied
by `Q`. Explicit requests below either computed floor still refuse.

Kirchhoff uses `gamma_3*(|y_a|+|y_b|)` for its subtraction.
This conditional floating-point envelope assumes conforming, read-only storage
and dissipation callbacks. It does not bound callback evaluation error,
constitutive error, finite-difference truncation, conditioning of a trajectory,
or discretization error, and it mints no physical validation authority.

G0/G4 `tests/newton_refusal.rs` covers all four sites, a consistent staircase
Hamiltonian, cap/next-up, explicit below-floor, exact update caps, the real reed
lamella's full stationary tail and visible default floor, a dropped-floor mutant,
and unchanged caller buffers after refusal. The native regression and music-baseline lanes remain
required before any closure or golden change.

Typed `PhsError` (symmetry class, PSD, dimensions, Newton stall, port
pairing); no silent degradation.

## Determinism class

Deterministic: fixed iteration caps, deterministic Jacobi/LU kernels
from fs-la, no RNG or time dependence.

## Cancellation behavior

Pure synchronous computation; per-step cost is one small dense Newton
solve. No `Cx` integration (workspace `frankensim-ccmn` effort).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints, except one capsule registered in
unsafe-capsules.json: `src/linear_exact/gramian/avx/mod.rs`, the AVX packed
Gramian tile, which the selector returns only after runtime AVX detection
(SAFETY.md beside it).

## Feature flags

None.

- Circuit DAE battery (`src/circuit.rs`, cases kd-001..kd-005):
  series RLC vs the analytic impedance at three frequencies straddling
  resonance with the supply-defect audit below 1e-9 throughout; the
  pure LC loop (the index-relevant case) holding energy to ~1e-16
  over 1e5 discrete-gradient steps; the ideal-transformer two-loop
  fixture matching the reflected-load current analytically with the
  voltage law pinned; refusals by name; and the audit non-vacuity
  falsifier (a sign-flipped supply fails by >1e3x).

- Device battery (`src/device.rs`, cases dv-000..dv-005): the
  descriptor READ-LAW regression (algebraic efforts are midpoints of
  the stored coordinate — the consistent-IC raw read is 2x and a
  direct potential read is a bug by construction); single-triode
  small-signal gain matching the plate-curve-derived
  `mu*RL/(RL+rp)` from the card's own finite differences (60.9 vs
  60.9); the EMERGENT harmonic ladder (H2 rising 0.26%->3.2% across
  drives 0.05->0.6 with H2 >> H3 throughout — asymmetry from the
  card + bias, nothing shaped); the diode clipper vs an in-test
  bisection oracle at residuals <=1e-19; refusals by name (validity
  region, bias admission); bitwise determinism across re-runs.

## Conformance tests

`tests/phs.rs` (9): admission rejections; Gonzalez identity +
lossless conservation; damped ledger exactness; order-2 Richardson on
Duffing; interconnection vs monolithic; structural associativity;
driven power balance + supply audit; mutation battery (symmetrized J,
sign-flipped R via `from_raw_parts`, one-sided coupling refused at
admission); reduction (structure re-admission, t = 0 energy
exactness, fs-vfit passivity certification of the reduced impedance,
realized H-error inside an authored 2% envelope with the measurement
recorded).

Inline `valve_ports` (2): two-sided Bernoulli jet is odd, dissipative,
and scales as `√Δp`; the quasistatic aperture closes at the named
pressure.

`tests/reed_casebook.rs` (1): single-reed exciter as pHS components —
reed lamella (msd pHS) + modal bore bank + TWO-SIDED Bernoulli valve
(backflow reverses with dp, so `dp * U >= 0` is a property of the
law, not a guard); per-step component supply audits; an integral
mouth-work bound from state-recomputed energies; the per-step closed
accounting is labeled as the consistency restatement it is (implied
by component passivity + valve dissipativity); quasi-static
equilibrium pinned against the hand-derived analytic solution
(`q* = Sr pm / k`, zero bore DC pressure, `U* = w h* sqrt(2 pm /
rho)`) — the casebook's independent evidential content. JSON-lines
summary. The damped-ledger battery test carries its own independent
oracle: trapezoidal quadrature of `c v^2` from recorded states
matches the dissipation ledger within 2%.

## No-claim boundaries

- THE DAE DEFERRAL IS CONSUMED (music bead 3ez8g.9.1; the
  electric-guitar track was the named first consumer): the `circuit`
  module assembles R/L/C/source/ideal-transformer graphs into
  `DescriptorPortHamiltonian` systems where KCL/KVL are algebraic
  Dirac constraints. Each constraint enters the composite `J` once
  and ANTISYMMETRY manufactures its dual (the inductor's KVL row
  transposes into its KCL current; the capacitor branch row into both
  charge dynamics and node currents; the transformer's single voltage
  row into the power-exact current pair) — passivity by construction,
  never bookkeeping. Admission is loud (floating node, shorted or
  parallel ideal sources, non-physical elements refuse BY NAME);
  consistent ICs start with the dt=0 descriptor step. If redundant ideal
  constraints leave that Newton matrix singular, the existing fs-la SVD owner
  solves only algebraic efforts with the original charge and flux held exactly.
  The represented midpoint must satisfy the original unscaled rows under the
  same native solve budget; incompatible clamps still refuse. The minimum-norm
  multiplier choice does not claim uniquely determined initial branch currents.
  Source-free circuits expose an exactly empty n-by-zero G, so their native
  stamps reconstruct through the same descriptor constructor.
  `tests/circuit_initial_constraints.rs` checks compatible and conflicting
  voltage clamps, a subsequent physical RLC step, and source-free reconstruction.
  `assemble_circuit_with_mutual_inductance` accepts signed reciprocal links
  between original inductor branch indices. It admits the complete positive-
  definite L after scaling by sqrt(L_ii), prepares its inverse once, and stores
  H_m = phi^T L^-1 phi / 2 in the existing flux coordinates. The represented
  squared Cholesky pivots must exceed 16*n*EPSILON in that dimensionless matrix;
  this refuses unresolved leakage instead of inventing it through roundoff.
  The represented
  dimensionless inverse must satisfy max|C C^-1 - I| <= 1e-10; nonfinite or
  unresolved inverses refuse. Each pair is unique and names distinct inductors;
  pairwise coupling limits do not replace whole-matrix energy admission.
  `CircuitDae::inductor_currents` evaluates the actual storage gradient,
  including mutual terms. No source, capacitor, Kirchhoff stamp, integrator or
  energy ledger is duplicated. Empty links preserve the uncoupled path exactly.
  G0/G1 tests in `tests/circuit_mutual_inductance.rs` check interleaved branch
  mapping, independent coupled-RL KVL/heat, winding polarity equivariance,
  unequal winding scales, and the finite magnetizing/leakage transient of a
  loaded transformer against its closed form with second-order refinement.
  Negative-energy multiwinding data and perfect coupling refuse; exact ideal
  transformers retain the algebraic TransformerLink representation. Authored
  or measured L/M values carry no inferred core saturation, hysteresis,
  eddy-current loss, moving geometry or temperature law.
  Exact symmetric quadratic storage now supplies the descriptor's analytic
  Jacobian, including the full inverse-inductance block. Its LU is prepared
  lazily and reused for residual corrections within one step, avoiding the
  centered coordinate-probe sweep. Differential residual rows contain the
  timestep; algebraic Kirchhoff rows do not. The original discrete gradient,
  represented residual, solve budget, ports and independent heat/work ledger
  remain authoritative. Nonlinear or tolerably asymmetric storage retains
  centered probes, and a singular analytic matrix retains the original
  rank-aware initialization/failure path. `tests/descriptor_storage.rs` checks
  independently solved coupled RL and RC responses under L/C/time scaling,
  physical heat and supply, and equivalence to the same quadratic law with its
  exact declaration withheld. Callback counts verify removal of coordinate
  sweeps; no wall-clock or real-time speed guarantee is inferred.
  The ledger stays exact
  through constraints, and `step_audited` returns the SUPPLY-DEFECT
  residual |dH + dissipated - supplied| — the independent check
  (balance alone is tautological under sign mutations; the audit's
  non-vacuity is itself tested by a sign-flip falsifier). Remaining
  DAE no-claims: no event switching in v1 (diodes/triodes arrive as
  smooth device laws in the device bead; switching topologies are a
  later, named extension); index analysis is structural (admission
  catches the classic pathologies; exotic graphs that stall Newton
  refuse loudly).
- DEVICE CARDS + ISLANDS (music bead 3ez8g.9.3): the `device` module
  carries Koren-class triode and Shockley-class diode-pair CARDS
  (typed parameters, named provenance, validity regions in the matdb
  shape) and couples them to `circuit` DAEs as nonlinear ISLANDS —
  the split-circuit image: the linear network steps through the
  descriptor machinery while the device iterates against it
  (Gauss-Seidel sweeps with a load-line-damped island update; fixed
  caps; analytic Jacobians only — the laws are smooth). Bias
  admission is a DC Newton refusal, not silent garbage. Distortion is
  CONSTITUTIVE: the harmonic ladder emerges from curvature at the
  operating point. The diode clipper solves the junction load line
  with both the external resistor and the card's common series
  resistance, returning terminal voltage including the internal
  resistive drop. Its bounded current-domain Newton solve admits only
  converged samples within the card's current range, without clipping
  the exponential law. No-claims: the split image is the BUDGET solver —
  the full-DAE monolith is the authority image and the bake-off
  belongs to the electric-gates bead; parameter provenance is
  authored-typical (Koren 12AX7 fit constants, silicon-class diode),
  not a measured-tube ingest; no matdb migration yet (schema is
  migration-shaped by construction).
- ACOUSTIC COMPONENTS ARE QUIESCENT-MEDIUM (decision record
  `docs/DECISION_MUSIC_MEAN_FLOW.md`, music bead 3ez8g.10.5): the lumped
  Helmholtz resonator, the `AcousticTap`s, and the `acoustic_chain`
  inviscid ladders model a medium at rest. Validity boundary: peak
  local acoustic Mach < 0.01 AND zero through-flow; forte-regime
  impedance shifts, vortex-shedding end corrections near tone holes,
  and jet-drive interaction regions are OUTSIDE every claim these
  surfaces mint. Escalation (a named convected uniform-flow card, then
  shear-flow/CAA territory) follows the ladder in that record and fires
  only on registered-corpus measured deviation — never as a silent
  rescale of an existing quiescent result.
- Non-quadratic storage through `reduce_galerkin` is deferred with the
  same trigger; the refusal is typed.
- A-priori trajectory/H-error bounds for reduction are a no-claim; the
  certified statement is the t = 0 energy deficit plus the measured
  realized error under an authored envelope.
- Oscillation-regime reed validation (threshold pressures, limit
  cycles) is not a pHS claim. The casebook validates the
  quasi-static regime where an exact analytic answer exists. A
  time-domain aperture ⊕ traveling-wave composition lives in
  fs-couple as a consumer of these ports, not as an instrument
  algebra.
- The jet and aperture maps are nameless fluid/solid ports. They
  do not mint a clarinet, voice, or valve product.
- fs-time strategy wiring is a follow-up owned at L3 (fs-time depends
  down, not up).

### Frozen storage during algebraic initialization

`CircuitDae::consistent_initial_state` admits a converged zero-duration Newton
result only when every differential coordinate retains its original bits. Any
roundoff drift retries the existing rank-aware algebraic solve at the original
storage, with the original unscaled constraint rows and solve budget. No charge,
flux, or other differential coordinate is projected or newly created to make
an ideal source fit. The source-onset regression covers an interleaved RLC
network with zero stored coordinates and nonzero instantaneous source/capacitor
currents; incompatible ideal clamps still refuse.

### Prepared complete flow and physical multirate coupling

`linear_exact::PreparedExactZoh` wraps the existing `PreparedQuadraticFlow` for
a fixed original quadratic owner and clock. It caches the complete exponential,
original resistance heat integral and all conjugate port integrals; no state,
mode, damping term or port is removed. Warm calls perform matrix-vector products
and quadratic contractions, with allocating result vectors. Heat is independently
integrated from the original loss law, never recovered as an energy remainder.

`PreparedExactZoh::workspace` supplies cloneable `ExactZohWorkspace` scratch for
`step_with_workspace_into(&self, ...)`. Independent trajectories can share one
immutable prepared cache without a lock or warm allocation. The same workspace
can also serve different operators or clocks with identical complete state and
port dimensions; it contains no accepted history. Both dimensions are checked
before evaluation. The unchanged exact-flow, positive-heat, port-integral and
physical balance implementation remains authoritative, and both caller output
buffers publish only after success. Refused scratch is reusable. The
`prepared_exact_workspace` regressions cover interleaved continuing histories,
complete-layout and numerical refusals, reuse across operators/zero clocks, and
independent stiff reciprocal-memory force/heat integrals.

`PreparedExactZoh::step_with_work_inputs_into` independently integrates held
work contributions on that same complete trajectory, retaining integrated port
low words before rounding the mean outputs. The contributions need not sum to
the physical input; they are observations, not additional forcing. Successful
warm calls add only the work contractions, with no allocation or propagation.
Invalid observations leave both caller output buffers unchanged, including at
zero duration. Multirate source and interface work use these native contractions
or the accepted nonlinear discrete effort, never a product of rounded outputs.
Continuous-source interface work likewise uses the original paired power
integral. Opposing ports therefore retain small signed net work even beneath a
large common port output; heat remains independently integrated.

Continuous signed work retains the low words of the original effort-to-port
projection and both conjugate power factors through their final contraction.
The prepared owner reuses leading/remainder scratch; it neither propagates a
second trajectory nor reconstructs work from storage and heat. Positive heat
keeps its independently integrated sum-of-squares evaluation and original
tiny-loss range. Constant and affine source regressions cover steady loss and
regeneration hidden beneath opposing large port outputs.

`multirate::MultiratePair` advances both complete physical states on independently
declared clocks of 1 through 16 native steps per common window. Its held interface
inputs satisfy `u_left = -average(y_right)` and `u_right = average(y_left)` using
the original integrators' actual window-average conjugate outputs. Consequently
interface works cancel over that SAME physical duration. Authored external inputs,
each owner's physical heat, and interface exchange are reported separately. The
whole-window constitutive energy increment is also checked independently against
the compensated sum of native increments; a supplied nonadditive remainder cannot
hide merely because each individual update closes its own equation.

`MultiratePair::new_mapped` additionally accepts a physical `PowerTransfer`
between independently selected port banks: `u_right = M average(y_left)` and
`u_left = -M^T average(y_right)`. Rectangular, signed and rank-deficient maps
retain every native state and uncoupled coordinate. Piston areas, winding
orientation, lever ratios and already assembled spatial transfer weights enter
the physical map; numerical input scales do not alter it. The transpose uses
the same coefficients, so opposite interface works close over the same window.
Sparse traversals are prepared once; ordinary paired ports retain linear
mapping work, and the original quadratic interface LU is reused. There are at
most 32 selected ports on either side. Field coordinates must already be dual
with respect to physical power, including integration measures. This API does
not construct a mortar, certify spatial approximation error, or supply moving
geometry/parameter work. Coefficients are held over a complete window.

The physical forward and transpose maps contract native two-word port integrals
before individual outputs are rounded, and accumulate those mapped integrals
over the complete common window. This preserves small differential motion
beneath a large common output in the actual transmitted force or flow, as well
as in its work. Exact held, continuous-source and nonlinear discrete-gradient
clocks use the same sparse transfer; no extra trajectory propagation or dense
map assembly is introduced. Public per-port average observations retain their
ordinary floating-point representation. The differential-motion regression
checks both map directions, mixed native methods and unequal clocks against an
independent two-coordinate midpoint solution.

Mapped-interface regressions independently solve two unequal, oppositely
oriented pistons sharing one compressible chamber, verify the transposed owner
ordering, preserve the uncoupled momentum combination and show second-order
convergence to its analytic pressure frequency. Further cases cover original
unconnected sources, coordinate permutation/scaling, nonlinear losses,
cancellation/retry, zero coupling and invalid map admission.

`step_subcycled_sources` and its cancellable variant additionally accept one
held external-input row per native substep, independently on each clock.
Discontinuities must align with those clocks. Work is integrated from each
source row and that interval's actual conjugate output, including negative
work returned to the source; multiplying the two window averages is never used.
The held internal connection still closes against the complete window averages.
Zero-mean switched forces can therefore transfer finite work without being
erased by input averaging. No interpolation or observation-rate conversion is
implied. Source histories reuse the prepared quadratic interface LU and the
original native integrators. Native state/output buffers and exact-step scratch
are reused across all substeps, without per-substep solver-buffer allocation.
Incomplete or nonfinite histories refuse before evolution; any later refusal
or cancellation preserves accepted state and the preceding interface guess.

The native source regressions independently solve two force-driven inertias
on 2:4 clocks (including regeneration with zero mean forces), check bitwise
held/repeated-history equivalence with multiple ports, close nonlinear
storage/heat/work, and exercise malformed-history and cancellation retry.

`with_continuous_sources` prepares the original `PreparedExactTones` owner on
either exact-quadratic native clock. `step_sources` then accepts simultaneous
continuous cosine/sine sources and optional affine envelopes, independently on
each side; the other side may retain its original nonlinear held/substep path.
The same source owner composes with rectangular `PowerTransfer` connections.
Both envelope endpoints use the common window's start carrier phase. Native
subintervals restrict that same envelope and rotate its carrier; they do not
replace it by sampled forces. The original physical state, damping and heat
remain complete, and the existing held-interface solve/LU is reused.

External work contracts the declared source against the complete physical
trajectory through the original paired power factors. It is neither total
work minus interface work nor an energy-balance remainder, so a tiny source
remains observable beside a much larger internal exchange. The held interface
still uses actual integrated outputs. Preparation admits added source coordinates
and reusable buffers through an explicit dense budget; warm source steps use
cached phases and factors. Refusal/cancellation preserves both accepted states,
source phases and the prior interface guess. Source-phase helpers rotate accepted
end coefficients for continuation. Common-window refinement remains necessary.

`tests/multirate_coupling/continuous.rs` checks analytic zero-mean regenerative
forcing, independent affine multi-tone motion/work/heat, tiny source work,
continuous piston/chamber transfer, mixed nonlinear clocks, three-rung convergence
to the coupled physical ODE, capacity and input refusals, and cancellation retry.

Quadratic pairs prepare the complete affine interface response and its LU once.
Nonlinear pairs retain the original Gonzalez `StepWorkspace`, with bounded
interface Newton updates and at most 32 selected ports per side. Caller-declared local pole
rate and optional contact-resolution bounds are enforced before preparation.
All subsystem states are returned together only on success; refusal/cancellation
does not publish a state or advance a clock. Numerical scratch may change.

Relative energy gates use a conservative coordinate-dependent numerical scale
from `sum(abs(x_i*gradient_i(H)))`, actual changes, input work and heat. This scale
is invariant under a constant Hamiltonian datum; it is not itself thermodynamic
stored energy. Explicit absolute allowances are never silently enlarged.

This is a held-interface time discretization with second-order convergence on
smooth converged owners, not the exact interconnected flow. Internal subcycling
cannot eliminate common-window phase error: both clocks AND the coupling window
require refinement. Local exact flow does not certify a macro frequency band,
and no observation-rate anti-aliasing, nonlinear tangent-bound inference,
million-step drift certification or full multirate-bead closure is claimed. The
nine focused integration regressions exercise 10,000 lossless windows across four
clock ratios, physical heat/source separation, three-rung full-flow convergence,
nonlinear subcycle convergence, multiple ports and numerical scaling, explicit
clock limits, cancellation retry, stiff analytic heat/work and datum-invariant
rejection of an inconsistent storage law.

## Owned, reusable exact quadratic evolution

`PreparedExactZoh::new_owned` moves the original immutable physical system and
its fixed-clock cache together; `system()` exposes only read access. The
existing borrowed constructor remains. `step_into` reuses complete augmented
coordinates, endpoint, port-integral and energy scratch. No matrix exponential
or owner allocation occurs on a successful warm call with allocation-free
storage callbacks; both caller outputs remain unchanged on every refusal.
The allocating API shares these contractions and the original independent
heat, port-work and storage-change admission. No state or off-diagonal
coupling is dropped. `LinearSplit::is_exact_quadratic` exposes the original
storage classification for consumer dispatch.

`PreparedQuadraticFlow` classifies each cached integral by exact zero structure
during preparation. An affine observation only occupies the constant
coordinate's row and column, so its warm contraction visits O(n+m) entries
instead of O((n+m)^2). With one output per modal force this removes cubic port
observation work from a full damping step. The original left-associated
products and row-major addition order of every potentially nonzero term are
preserved. No tolerance discards a small quadratic term; genuine quadratic
integrals keep their complete dense contraction. The classification adds no
warm allocation or alternate physical loss approximation.

Strictly linear observations now prepare as a batch of compact symmetric
half-rows, using the same Gramian Taylor recurrence and doubling. The complete
generator's constant row and column must be exactly zero; no approximate
support classification is used. Exponential Taylor terms are shared, but each
observation keeps its original joint E/W stopping order. Forms that converge
at one order are immediately doubled from that order's own transition before
the shared series continues. Only one dense group snapshot is live. The first
original observation still selects the endpoint transition, including a
preceding quadratic form; no-observation preparation and full quadratic
integrals retain their existing path.

For d complete augmented coordinates and L linear observations, the cached
observation coefficients occupy L*d doubles instead of L*d*d. For 51 outputs
at d=256 this is 104,448 bytes instead of 26,738,688 bytes (102 KiB instead
of 25.5 MiB), excluding other owner caches and container overhead. Cubic
Taylor work is shared and cubic doubling work is paid once per distinct
convergence group; individual linear rows require quadratic work. These are
storage and operation counts, not a measured end-to-end speed or throughput
claim. Warm contractions still perform the original two ordered half-row sums,
and `linear_integral_map` retains acceptance of dense forms that satisfy its
original exact affine-property check.

The 256-coordinate ceiling, 32-term/48-doubling limits, scaling rule,
double-double selection, finite checks and conservative dense-reference
byte/work budgets are unchanged. At d<=2, the original full kernel runs
sequentially and replaces each compact result row in place, avoiding extra
group bookkeeping within the smaller byte allowance. Preparation polls
cancellation between row conversion, Taylor stages, form updates and group
doublings, and returns no partial batch. No inverse generator, discarded
coefficient, new physical loss law or changed source clock is introduced.

Six batch regressions compare every retained coefficient and the selected
transition bit for bit with the unchanged dense Gramian, including ordinary
and double-double chains, distinct convergence orders, signed zeros,
subnormal rows, many-output tiny operators and cancellation/replay. Together
with the seven original Gramian tests, they pass as the actual production
module in a standalone native harness. Prepared-owner regressions additionally
cover compact payloads, first-quadratic transition selection, dense affine-map
fallback, unchanged byte/work thresholds and cancellation replay; full-crate
execution remains a separate validation requirement.

`prepared_exact_owned` checks 1,000 warm calls with zero allocations, complete
coupled damping and Maxwell states, bitwise borrowed/owned work and motion,
direct exact propagation, energy-datum invariance, capacity and atomic refusal.
The affine-integral unit regression compares the exact output bits with the
original dense contraction across signed states at three numerical scales and
checks that even the smallest positive quadratic coefficient stays dense.
All nine existing multirate tests pass against the changed owner. These are
native numerical and allocation checks, not measured wall-time acceleration or
full workspace qualification.

## Continuous tones through the complete quadratic physical model

`linear_exact::PreparedExactTones` borrows or owns the original quadratic
`PortHamiltonian` and prepares one positive interval for simultaneous cosine
and sine inputs at every physical port. Coefficients are port-major in caller
frequency order; angular frequencies are finite and nonnegative, with explicit
DC. Exact duplicate frequencies combine in original order with compensated
summation; unequal frequencies retain their beat and interference terms. The
existing complete exponential/Gramian owner retains every original state,
off-diagonal coupling, source column and material memory. This entry point
accepts ordinary quadratic ODEs; it does not eliminate descriptor constraints.

Original signed input work is integrated independently as paired source/output
factors. Total heat and optional `ResistanceWitness` channels integrate the
original positive resistance squares on that same forced trajectory. Paired
QR composition retains signed cross-power without expanding differences of
large quadratic forms; positive factors preserve nonnegative heat and small
physical resistance scales. Channel witnesses may overlap and are not assumed
to partition the original R. Actual average port outputs are returned separately
from work: instantaneous or average force times average output is generally
incorrect for continuous tones. The original storage change and 1e-12 relative
physical balance gate remain authoritative; source quadratures have no added
physical storage. Numerical quadrature/composition and balance checks are not
rigorous interval certificates.

Explicit dimension, byte and work admission includes all physical states,
source quadratures and requested channels before dense factor allocation. The
complete augmented dimension remains capped at 256; no state or tone is dropped
to meet a limit. Prepared steps and cached phase rotation allocate nothing and
evaluate no transcendentals with allocation-free storage callbacks. Caller
state and phase remain external and checkpointable; every caller output stays
unchanged on refusal. Source integration imposes no receiver-bandwidth or
observation anti-aliasing guarantee.

Eight focused native tests cover independent oscillator motion and power across
damping regimes, exact secular resonance, a complete two-body Maxwell ODE with
three physical heat channels, duplicate cancellation and DC/free motion, clock
subdivision and replay, tiny heat around static balance, 1,000 allocation-free
warm steps, and atomic/budget/cancellation refusals. Existing positive-heat,
owned exact-flow, stiff-energy and common-flow regressions protect the shared
numerical owners; full-workspace qualification is not asserted.

### Original per-port continuous work and borrowed heat channels

`new_with_resistance_channels_controlled` retains an immutable borrow of the
original physical owner while preparing its declared positive loss channels.
`step_accounted_into` and its controlled variant additionally return each
original port's signed work on the complete coupled trajectory. The original
paired power factors integrate each selected source against the full response,
including startup and cross-frequency transfers; no work is inferred from
average products or from a remainder of the total energy account.

Signed port work must close the independently integrated total supply within
an allowance scaled by uncancelled work. Opposing source/recovery ports remain
observable when net supply vanishes. Reusable source packing and work buffers
are included in explicit capacity admission; warm accounting allocates no
memory. State, average outputs, heat channels and per-port work publish together
after all checks and the final cancellation point. Three G1/G3 regression
definitions cover independent scalar flow/power integrals, zero-net-supply
exchange, and late cancellation followed by retry. Native execution of these
new regressions remains to be completed.

### Affine envelopes on continuous tone sources

The `PreparedExactTones::new_affine`/`new_owned_affine` family opts into
piecewise-affine cosine and sine envelopes while retaining the original
complete physical owner. `step_affine_into` and its observed variant accept
port-major start/end quadratures in the same interval-start carrier basis:
`u(t)=(c0+(t/h)*(c1-c0))*cos(w*t)+(s0+(t/h)*(s1-s0))*sin(w*t)`.
Rotate END coefficients through the existing phase helper to continue. Exact
duplicate endpoints coalesce independently before subtraction, retaining small
ramps among cancelling large sources. The ordinary two-coordinate constant
path remains; affine plans use four source coordinates and `is_affine` identifies
the admitted API family. A mismatched family refuses.

The existing full exponential, paired signed-work and positive-heat owners
retain all envelope/carrier and cross-tone terms. Original resistance channels
follow the same trajectory; their derivative source includes the envelope
slope. `PreparedToneObserver::preview_affine_into` and its controlled variant
reuse the identical source generator and packing for continuous causal pressure.
Original storage/work/heat gates, owner binding, external checkpoint state and
atomic output publication remain. Complete source dimensions and byte/work
limits are admitted before preparation; no coordinate is discarded. Warm
physical/observer/phase calls allocate nothing. This is an affine force
reconstruction, not a chirp or an inferred physical excitation law.

Seven native tests cover a closed-form resonant ramp, independent Maxwell
motion/work/channel-heat/filter integration, DC and constant-envelope limits,
large duplicate cancellation, 1,000 allocation-free subdivision/phase steps,
atomic refusals and an 8/16/32 smooth attack-release reconstruction ladder with
second-order convergence. All eight constant-tone and five existing observer
tests also pass. These are focused numerical checks, not full workspace or
rigorous interval qualification.

### Continuous one-way observation of a prepared tone source

`linear_exact::PreparedToneObserver` prepares `z'=A*z+B*x`,
`y=C*z+D*x` on a `PreparedExactTones` owner's actual within-step physical
trajectory. B and D address the complete original state order, including
coupled coordinates and material histories. It reuses the source's exact
balanced continuous generator and the existing bounded exponential, retaining
only observer endpoint and output rows. All original source quadratures,
DC and exact duplicate coalescing remain; no velocity sample is substituted
for the continuous drive. Zero observer states admit pure direct feedthrough.

An owner identity binds the cache to its original source and clock. Moving that
owner preserves validity; substituting a rebuilt owner refuses. Explicit
capacity includes physical, observer and source coordinates, dense workspace,
retained rows and warm buffers. Warm preview and controlled cancellation allocate
nothing, and caller filter/output buffers publish together only on success.
Physical state, filter state and phase remain external and checkpointable.
The consumer must publish observation candidates alongside the corresponding
accepted physical step; preview adds no physical energy, heat, loading or
reaction, and does not advance the physical owner. Finite matrix admission is
not a stability, passivity, bandwidth or rigorous interval certificate.

Five native tests check independent continuous convolution, retained Maxwell
history against a separate physical ODE, signed/direct transfers, duplicate
cancellation, owner binding, atomic late refusal/cancellation, and 1,000 warm
allocation-free source/filter/phase steps with clock-subdivision agreement.
All eight continuous-tone physical-owner tests also pass; complete workspace
qualification is not asserted.

### Resonance spectrum of the original descriptor model

`HarmonicModel::resonance_spectrum` discovers finite free modes inside an
explicit `ResonanceRegion` ellipse in the Laplace s-plane [1/s], using
`BeynOptions`. It shares the exact same lazy `sE-(J-R)W` pencil, fixed row
conditioning, bordered-Newton refinement and physical observation owner as
`resonance_pole`. This complete linear pencil is entire even when E is
singular. All algebraic constraints, mutual storage and material memory remain;
finite modes with zero port output are retained. E is never inverted.

Every returned `HarmonicPole` passes the original split-pencil homogeneous
row-norm residual gate and reports original coordinates/efforts/ports,
physical energy and dissipation, and independent decay-power balance. The
spectrum reports numerical argument count, resolved rank, unrefined values,
nested-quadrature indicators and contour margin. Physical result storage and
observation work are reserved in addition to the shared numerical budget.
Cancellation or refusal leaves the source model and reusable AC factors intact.

Four native integrations in `tests/harmonic_spectrum.rs` recover an unobservable
mechanical resonance, all three poles of a Maxwell hereditary oscillator,
only the finite poles of an RLC descriptor with original Kirchhoff constraints,
and exact replay after cancellation with unchanged reusable AC output. The
four isolated-pole and eight harmonic-response integrations also pass against
the complete production fs-phs source. These finite-region results provide
numerical convergence and original-equation evidence; they do not certify an
entire spectrum, nonlinear sounding threshold, observable transfer pole, or
resolution of repeated/defective modes.

## Explicit physical load ports beside independent drive ports

`PortHamiltonian::with_parallel_load_columns` accepts the complete finite host-state-by-load-port matrix B. The load receives B^T grad(H_host), and the host receives the reciprocal reaction -B y_load through the existing `interconnect` owner. Every original state, constitutive law and external drive port remains in order. This permits a surface-volume-flow or distributed-velocity port to differ from a point-force drive without changing internal work. Signed, repeated and nonorthogonal columns are retained. The existing indexed `with_parallel_load` delegates to the same owner.

Callers supply physical units and explicit work/state capacities; this is no new integrator, reduction or impedance fit. Three focused native G0/G1 tests check signed reciprocal work, independent force work and total storage/loss, undriven-coordinate reaction, malformed projections, and exact structure equivalence of the indexed API. Full-workspace qualification is not asserted.

## Material histories with zero mechanical projection

`with_relaxation_branches` admits an exactly zero finite projection while still
requiring strictly positive finite branch stiffness and relaxation time. Such a
branch is an independent internal energy coordinate: its initial history stores
energy and decays into its own physical heat through the original relaxation
law. It adds no mechanical stiffness or work. Complete tensor material sources
can contain these directions; a zero observed force does not authorize dropping
their storage or histories. Dimensions, finite coefficients, relaxation-rate
representability and existing time/energy admission remain unchanged.

The authored exact-flow regression checks exponential decay of a nonzero
uncoupled history, unchanged mechanical coordinates, independently integrated
heat and the original energy balance. Native execution remains unverified for
this increment.

## Continuous tangents of the original storage law

`Storage::continuous_tangent` optionally exposes a `ContinuousStorageTangent`
owned by the same boxed Hamiltonian/gradient. Its action is the complete
continuous derivative `D(gradient H)(x) v` in original state coordinates,
including every nonlinear and material-memory contribution. The default is
unsupported. This capability supplies neither a discrete-gradient endpoint
Jacobian nor permission to replace nonlinear storage with its quadratic part.
Declared action failure or incomplete/nonfinite output refuses analytic use;
consumers must not silently switch a declared action to finite differences.

`QuadraticStorage` applies its original sparse-row Q, including admitted tiny
asymmetry, without allocation. `SumStorage` retains the capability only when
both complete child laws supply it and composes their original directional
derivatives over the exact state split. Immutable shared-storage handles delegate
it unchanged. Composition uses no state copies, symmetrization, numerical
probes or altered physical coefficients. Input dimensions and finite inputs
are checked before slice access; all successful output components are finite.
Callback work and scratch remain owner responsibilities. This local derivative
does not establish harmonic truncation, temporal accuracy or orbit stability.

Original Maxwell composition preserves a supported base tangent and adds the
complete arm derivative. With `b(x)=sqrt(k)*strain(x)`, `e=b(x)-z` and
`delta_e=gradient(b).v_x-v_z`, it adds
`delta_e*gradient(b)+e*Hessian(b)*v_x` to the base effort direction and
`-delta_e` to the original memory row. Nonlinear strain retains the actual
prestress-dependent curvature and both state/memory cross derivatives. Linear
arms allocate no scratch. Mapped arms lazily allocate two base-dimension
derivative vectors per action and reuse them across all mapped arms; incomplete
or nonfinite map derivatives refuse. No memory coordinate, dissipation law,
equilibrium stiffness or stored prestress is eliminated or replaced.

## Immutable constitutive sharing for transactional preparation

`PortHamiltonian::share_storage` copies the original J/R/G matrices during cold
preparation and shares its immutable constitutive callbacks. Evolving physical
history remains in the caller's explicit state vector. Hamiltonian, gradient,
declared quadratic data and stable nonlinear energy remainder are delegated
unchanged; this neither approximates the law nor infers a quadratic model.
`storage` exposes the original read-only law. The optional `Storage::shared_clone`
hook lets the internal sharing wrapper duplicate its handle without nesting
another callback wrapper on every cache preparation. Other storage owners keep
the default and require no implementation change. Read-only trial semantics and
accepted-state synchronization remain the caller's responsibility.

The focused `prepared::port_load` regression makes 1,024 cold copies of an
original oscillator with Maxwell memory and checks stable wrapper identity,
complete J/R/G, energy, effort, quadratic data, nonlinear-remainder delegation
and actual step/heat/work equivalence. Existing physical load-port regressions
remain unchanged. This is a composition and numerical-cache reuse seam, not a
new state integrator, threading guarantee or measured performance certificate.

## Additional physical port columns

`PortHamiltonian::with_additional_ports` appends finite explicit work-conjugate
columns after the original external ports, preserving all original coordinates,
J/R matrices and storage callbacks. It is a cold composition operation and
creates no new storage, damping, state reduction or inferred quadratic model.
Column dimensions and finite values are checked, and the existing system owner
admits the resulting structure. The caller supplies physical units and boundary
orientation. The focused Maxwell-oscillator test verifies that independent
force leverages reproduce the original motion, memory, energy, loss and total
physical work, and checks malformed/nonfinite column refusal.

### Positive heat for passive Foster and general material resistance

Exact-heat preparation separates resistance components by exact nonzero
off-diagonal connectivity. Exactly symmetric, diagonally dominant components
use every original edge and ground square. Ground signs use exact expansions
through the existing `fs_math::eft::two_sum` owner; rounded accumulation cannot
rescue a negative ground. The existing QR owner compresses graph factors only
when their row count exceeds the component dimension. General material
components retain the checked eigensolver and strict nonnegative eigenvalue
admission at each component's own absolute scale.

Both paths must reconstruct every nonzero resistance entry within
`128 * component_dimension * EPSILON` relative to that entry; structural zeros
use the local absolute product sum as their roundoff scale. Unresolved factors
refuse. This retains weak thermal components beside strong mechanical damping
without clipping eigenvalues, applying a numerical rank threshold or adding
viscosity. The original R, complete physical generator, heat quadrature,
prepared warm path and independent work/energy admission remain unchanged.

The seven focused exact-heat tests include the four original small-motion
regressions plus actual Foster duct edge-power/work integration and subdivision,
a non-diagonally-dominant material block alongside a compressed passive graph
and separate 1e-200 loss, and refusal of a represented tiny-indefinite matrix
whose negative ground is hidden by ordinary summation. These are native
physical-equation checks, not interval or full-workspace qualification.

### Reusable circular diffusion spectra

`ZkDiffusiveBasis` prepares the original positive dimensionless viscous and
thermal Jacobi measures once at an explicit pole count. `bind` scales them for
one radius, density, viscosity, gamma and Prandtl number and returns the same
`ZkDiffusive` coefficients and sampled errors as direct construction. Each bind
retains the original 129-frequency complex and dissipative Bessel admission;
a successful material state or band never admits another by implication.
At 19 poles, a sampled resolution refusal tries a positive Foster fit to the
same Bessel wall laws under the original error budget. This preserves the
Poiseuille limit, both static storage moments, and the gamma=1 thermal limit.
The original Jacobi coefficients are used whenever they pass. The fitted
quantities are dimensionless rates and weights from analytic Bessel values.
`ZkDiffusive::new_jacobi` uses the same physical admission and can take a
prepared basis of the requested order. The adaptive DG search uses this
Jacobi-only entry point, then tries the fitted 19-pole spectrum when the
whole Jacobi search refuses. Accepted Jacobi points keep their decay rates.
The full-range regression compares both wall errors with the exact
Bessel owner at 4,098 frequencies including the endpoints and checks the
unchanged `1e-4` threshold for shear 1 through 10,000 in air.
Focused tests check bitwise direct/basis equality across material scales, exact
diffusion-time scaling and refusal of an unresolved band after an admitted
binding. Nonuniform molecular ducts reuse this basis across local samples.

### Prepared selected-port scattering with original physical accounts

`linear_exact::PreparedScatteringZoh` owns the complete original quadratic
system and one fixed positive-clock cache. At an explicitly selected port,
the input slot holds an incident wave `a` in original output units and the
boundary law is `u = (2a-y)/Z`, `b = y-a`, with `Z` in original `y/u` units.
All other inputs and every returned mean output retain their original order
and meaning. Storage, physical R, complete material memory and all state
coordinates are retained. Nonlinear storage is refused through its declared
quadratic classification; no unit-state probe infers a different material law.

The existing `PreparedQuadraticFlow` supplies the complete transition and
original output integrals. Its cached linear form gives the current-window
relation `y_bar = free + beta*a` without trial trajectories, constitutive
probes or new exponentials. This lets an exciter close the SAME window rather
than relying on a delayed reflected pressure or a fabricated priming source.

Original physical heat and reference-boundary exchange are integrated
separately. The existing positive-factor owner admits the explicit rank-one
reference factor against its represented matrix; shifting that same factor
by the held incident wave independently integrates nonnegative outgoing
energy, including nearly matched boundaries. Neither physical heat nor
outgoing energy comes from a storage/source remainder. Original physical
energy closes with unselected-port work plus signed boundary work, and the
wave account independently checks incident minus outgoing energy. Reference
loading is never reported as material viscosity or heat.

`step_into` publishes both complete caller buffers only after all physical
and wave checks succeed. It reuses numerical scratch, and a focused native
test observes zero owner allocations over 1,000 steps and current-window
predictions. Four focused tests also cover full nonproportional damping and
Maxwell memory against independent equations, selected-port and other-source
work, clock subdivision, exact/tiny outgoing energy, and atomic/nonlinear
refusal. Seven existing heat regressions remain green. Preparation retains
the shared dense capacity; held-wave bandwidth, nonlinear exciter convergence
and cancellation at caller boundaries remain consumer responsibilities. No
full-workspace or measured real-time performance claim is made.

## Exact quadratic common-flow junctions with retained material history

`PreparedCommonFlowZoh` owns a single pure common-flow descriptor in its original
state and port order. With differential storage Q, constraint column B and
positive S=B^T Q B, its full-dimensional tangent generator uses
P=I-B S^-1 B^T Q, P J P^T, P R P^T and P G. The original compatible physical
state is never projected, reduced, retuned or reset. The trailing zero-energy
multiplier is returned as the instantaneous endpoint reaction for the held
external input. The unchanged descriptor remains available through `system()`.

Preparation reuses the complete quadratic propagator, original G output forms,
and the positive factor of ORIGINAL physical R integrated along the tangent
trajectory. Storage change, physical heat and external source work close
independently at the existing relative energy gate. Initial and endpoint
original velocity constraints are checked at floating-point accumulation scale;
failure does not repair or publish a physical state. `step_into` reuses all owner
scratch and writes both caller buffers only after acceptance.

Only exactly declared quadratic storage, one trailing pure constraint, zero
algebraic storage/resistance/source blocks, positive representable effective
inverse inertia, and existing complete-state/dense capacities are admitted.
This is not a general descriptor, nonlinear exciter, multiple-constraint or
anti-aliasing solver. Source variation within a held interval remains the
consumer's time-resolution responsibility. No benchmarked real-time or
experimental-fidelity claim follows from exact quadratic time evolution.
The focused G1/G3 common-flow tests compare the complete original Newton and
Maxwell equations against independent RK4 and scalar acceleration-constraint
elimination, including full non-diagonally-dominant damping, three external
work ports, original physical heat, mean outputs, and endpoint reaction. They
also retain all 21 states of a viscothermal Foster duct/common-pressure chamber
join at 48 kHz beyond the midpoint admission band, check clock subdivision,
and verify nonlinear/capacity/incompatible-state refusals without publishing
partial outputs. This evidence covers these bounded quadratic fixtures; it
is not a general DAE, nonlinear source, real-time, or workspace qualification.

## Source-derived positive acoustic resistance factors

Acoustic Foster assembly retains its original positive ground and branch
coefficients as resistor-square factors while stamping the same represented
J/R/G/storage. This distinguishes an explicitly authored passive graph from a
matrix whose diagonal is genuinely smaller than its represented edge sum.
Rounded accumulation of several branches can put a source graph's diagonal
below that sum by a fraction of one ulp. No diagonal rounding-up, negative-mode
clipping, added viscosity or weakened heat/energy gate is used to repair it.

An internal optional witness binds the source factor to its exact represented
R snapshot. It is accepted only by the existing componentwise reconstruction
check. Cold sharing, added load ports, appended material states and the existing
block interconnect/transformer/Dirac owners retain the factor; unwitnessed
companions use the original strict factor owner. Prepared scattering and
common-flow evolution integrate that original physical source factor along
their complete trajectory, even when their numerical working R differs.
Arbitrary matrix-only systems keep the existing exact-negative-ground and
unresolved-negative-eigenvalue refusals. No generic numerical rank inference or
new factorization kernel is introduced; any required row compression reuses QR.

The actual 288.15 K dry-air, 0.5 m, two-cell Foster duct regression checks the
formerly refused source against independent physical edge-power quadrature and
original-equation RK4. Its identical matrix without the physical source witness
still refuses. Shared storage, a full-C/Maxwell structural transformer and its
complete common-flow join retain the witness and pass independent physical
energy admission. The seven prior exact-heat regressions remain unchanged.

Common-flow constraint roundoff is measured in the energy coordinates used by
the existing complete propagator. Cauchy-Schwarz bounds an effort-constraint
perturbation by sqrt(B^T Q B) times the energy-coordinate perturbation norm.
The existing datum-independent sum(abs(x_i*gradient_i(H))) supplies a conservative
squared norm, including potential and hereditary energy when instantaneous
velocity crosses zero. The existing dimension/EPS coefficient is unchanged.
This changes no physical state or reaction and adds no projection or drift
repair. Original incompatible input and atomic-refusal regressions remain; an
actual 73-state warm-radiation join now completes 128 audio-rate steps.

## Exact held-input mean port response for nonlinear coupling

`PreparedExactZoh::average_relation(initial, input, selected_port)` returns
`(free, beta)` for the SAME prepared interval's mean output:
`y_bar[p] = free + beta * input[p]`. Every original state, including material
memory, and every other held input contributes to the free response. The
selected input is ignored while predicting its response. Maps come directly
from the existing cached output integrals, not unit-state probes or new
exponentials. Warm queries require O(n+m) contractions and no owner allocation.

`average_output_map(output_port)` exposes immutable original state/input rows
of the same cached mean-output map for coupled multiport consumers. It performs
no propagation, allocation or fitting. Consumers admit their selected response
rank and verify constraints on the accepted original trajectory. The zero-time
input row is empty; the state row remains the instantaneous physical output.

At zero duration, the relation is the original instantaneous output with zero
mobility. A disconnected port may also have zero mobility; consumers requiring
positive impedance must admit it themselves. Existing complete-state, exact
quadratic, finite-value and dense-work admissions remain. Physical port work
is still the held input times the integrated original output; this API adds no
loss, state projection or constitutive approximation.

Focused G1 tests compare a two-port scalar decay with its independent analytical
integral, retain full cross damping and warm Maxwell history, and preserve the
energy-datum invariant. The existing 1,000-step allocation check now includes
mean-port prediction and still observes zero allocations.

## Original positive resistance factors through coupled heat

A producer that composes a larger resistance from systems that already carry a witness reads those factors back with `PortHamiltonian::resistance_witness` and `ResistanceWitness::rows` (row-major `n x n`, `R = rows^T rows` within the componentwise gate the witness passed), stacks them with its own source squares, and builds a new witness with `try_from_source_rows`; nothing is recomputed from `R`, and the reconstruction gate is unchanged.

Physical producers may retain their complete positive resistance source rows in a checked `ResistanceWitness` bound to the exact assembled R. `try_from_source_rows` uses the existing positive QR owner when necessary and checks both represented matrix triangles componentwise. `PortHamiltonian::with_resistance_witness` requires the exact original R; native material-memory and parallel-load composition preserve that witness. `integrated_resistance_loss_with_witness` integrates a declared channel along the same complete system trajectory without replacing the system resistance. Ordinary structural admission, the original matrices, reconstruction bounds, clock and energy checks remain unchanged. Rank-deficient physical loss no longer requires recovering a source-null direction from rounded eigenvalues. Raw matrices, unsupported entries and mismatched witnesses retain refusal behavior; no eigenvalue clipping or artificial damping is introduced.

## Complete nonlinear storage with exponential discrete gradients

`linear_exact::PreparedNonlinearZoh` retains the original declared decomposition
`H(x)=x^T Q x/2+U(x)`, original J/R/G and every physical coordinate. It holds
`f=DG U(x0,x1)` over one interval and uses the existing quadratic propagator
for `x'=(J-R)(Qx+f)+Gu`. A bounded implicit endpoint solve closes f against the
accepted endpoint. This is an exponential discrete-gradient discretization
(Li and Wu, SIAM J. Sci. Comput. 2016, DOI 10.1137/15M1023257), with no modified
Q, modal truncation, state projection, new exponential kernel or added damping.

The original cancellation-stable constitutive numerator supplies the nonlinear
remainder gradient. Newton uses an invertible complete energy coordinate map,
retains null-Q directions, and reuses the existing LU workspace. Preparation
admits the actual 2*n+m+1 propagation and 2*n positive-heat matrices against
the unchanged 256-coordinate ceiling. The private prepared admission shares
every original shape, finite-value, J/R/Q symmetry, PSD, spectral residual and
caller-budget check. The public `split_quadratic` entry retains its legacy
2*(n+m+1) reservation unchanged. Held nonlinear-effort inputs reuse the already
admitted original Q/J/R eigensystems; only the shadow's input layout and exact-Q
declaration change, and its full matching-structure check remains active.

`PreparedNonlinearZoh::fits_reference_capacity(n,m)` is an allocation-free,
overflow-safe dimension suitability check, including n>0. It does not certify
physical data, clocks, work budgets or temporal accuracy. For a complete bank
with two states and one port per mode, the actual bound is 5*m+1<=256, admitting
51 modes. Material-memory coordinates consume the same complete-state budget;
none are discarded. The existing quadratic-flow byte/work and positive-heat
admissions remain active. Larger matrices and additional output forms still
increase cold preparation work; removing a redundant eigendecomposition does
not establish real-time throughput.

Warm
state/output/selected-input publication is transactional after endpoint, finite
value, original storage and independent positive loss/work checks. Controlled
calls poll cancellation between bounded numerical trials. The default Newton
cap is 50 and can be lowered; it controls solve work, not temporal accuracy.

`step_with_port_into` supplies a selected-input callback with the SAME candidate's
affine mean output `free+beta*u`, including the nonlinear effort contribution
`G^T f`. The callback is reevaluated for every endpoint/Jacobian trial and finally
at the accepted endpoint; callers must keep physical source state provisional.
All other held ports retain their meaning.

The positive heat owner now accepts the initial scheme effort `Qx0+f` and
independently integrates its original-resistance square along the prepared
trajectory. Together with original storage change and integrated discrete-effort
port work, this closes the discrete energy balance. Heat and output are NOT
asserted exact for the continuous nonlinear gradient `grad H(x(t))`; only the
quadratic limit is exact. Nonlinear accuracy, contact switching, excitation
bandwidth, root uniqueness and real-time throughput require separate evidence.

The original six focused tests cover full cross damping and stiff warm Maxwell memory,
independent discrete-effort heat/output integration, exact quadratic reduction,
same-window passive feedback, energy-datum invariance, and atomic refusal and
cancellation. Smooth state errors for 8/16/32 steps are approximately
3.751764e-6, 9.373143e-7 and 2.342425e-7 against independent fine RK4.
A 1,000-step full nonlinear warm probe observes zero owner allocations. The
original eight physical-heat, four scattering and four prepared exact-flow tests
also pass after the shared heat extension. These are bounded numerical checks.

Additional capacity regressions exercise the actual 256-coordinate propagation
boundary with 63 retained oscillators, one force port and a driven zero-Q
coordinate, comparing every endpoint and integrated port work with independent
analytic motion. They cover the 51/52-mode dimension boundary, overflow and
preallocation refusal, unchanged public split reservation, caller/clock budgets,
and malformed raw J/R/G/Q admission. The existing nonlinear, contact and memory
physics checks remain necessary: a larger admitted matrix is not a larger
certified nonlinear timestep. Native execution of these added cases remains pending.

## Source-square heat on an unchanged linear trajectory

`linear_exact::PreparedSourceLoss` observes `x'=A*x+B*u` under held inputs and
integrates the explicitly supplied positive source square `||S*x(t)||²`. It
reuses the existing positive Gauss/QR integration kernel without reconstructing
a different generator or advancing physical state. The prepared integral retains
the exact generator, input map, source rows and duration. The complete doubled
observation dimension is capped at 256 with explicit dense-byte/work admission;
no state is truncated. Warm evaluation is a positive quadratic contraction with
cancellation checks. `evaluate_into_controlled` performs the same contractions
with caller-owned `2*n` scratch and no warm allocation. Source-row meaning and
complete domain energy admission remain the caller's responsibility; no passivity
claim for arbitrary A is inferred.

`new_with_feedthrough_controlled` extends the same owner to physical squares
`||S*x+D*u||²`, including source-resistor voltage differences and directly driven
boundary losses. The original held-input generator and 2n observation dimension
remain unchanged: `y'=S*v`, `v'=A*v` start from `y=S*x+D*u`, `v=A*x+B*u`.
Every cross term follows that trajectory, including sources with S=0. Finite
row-aligned D storage is included in admission. Compensated state/source linear
forms preserve weak differences about a large driven equilibrium; an identically
zero D retains the original arithmetic. The existing caller-owned scratch path
remains allocation-free. This is a held-input interval model, not quadrature for
an arbitrary changing source waveform or an additional physical heat debit.

`signed_integral_into_controlled` independently integrates one original
`S*x+D*u` row, retaining its sign. For the existing derivative coordinates z
and positive factor R, the first source basis trajectories have constant output
`sqrt(rate)`; the first n entries of `R^T R z / sqrt(rate)` are therefore the
signed first moments. Compensated initialization and contractions reuse that
SAME factor without another matrix, exponential, coordinate, retained cache or
warm allocation, including when D is empty. An exactly zero selected-column
coefficient excludes its unrelated factor row before contraction, so an
overflowing unrelated observation cannot contaminate a finite selected integral.
This is a linear trajectory observation, never an inferred heat or energy-balance
remainder.

`PreparedQuadraticFlow::new_extended_input_controlled` retains the original
physical storage transform and exact generator/Gramian kernels while accepting
an explicit complete input map for extended coordinates. This permits a force
record to evolve continuously while the record's derivative is held. Its signed
work form and positive source heat still refer to the same original trajectory.
No storage or passivity meaning is inferred for added coordinates. The original
held-port preparation keeps its existing input assembly and arithmetic. Public
`evaluate_into` exposes the unchanged candidate-only contractions with supplied
scratch; callers retain physical admission and transactional publication.

The focused `tests/source_loss.rs` suite covers analytic forced and silent modes,
independent nonnormal-trajectory quadrature, source-resistor voltage differences
near a large equilibrium, multirow state/input cross terms, pure feedthrough,
zero-map bit equality, signed RC currents about large driven equilibria,
selected-source overflow isolation, and budget/nonfinite/cancellation refusals.
Numerical-owner validation does not substitute for full workspace execution.


## Shared complete common-flow constraint algebra

`linear_exact::CommonFlowProjection` admits multiple independent multiplier
columns in the original quadratic physical state. For
`x'=(J-R)Qx+B*lambda+G*u` and `B^T Qx=0`, it solves the complete scaled
`S=B^T Q B` system, checks its original residual and numerical rank, and forms
`P=I-B S^-1 B^T Q`. The resulting `P J P^T`, `P R P^T` and `P G`
retain Q and every state coordinate. Q may have physical zero-storage
directions; S must be positive definite. The differentiated original constraint
supplies explicit state/input reaction maps.

The existing single-constraint `PreparedCommonFlowZoh` now consumes this same
algebra and preserves its original physical heat, source-work and
allocation-free accepted-step behavior. The shared helper supplies no alternate
integrator and assigns no physical meaning to observation forms. Consumers
retain their original resistances and independently integrate heat/work on the
constrained trajectory. Incompatible initial or endpoint flow refuses without
projecting the state, resetting history or repairing an energy residual.

Complete dimensions, finite arithmetic, source structure, work bounds and
cancellation are checked. The new tests exercise two constraints between three
masses, independent accelerations/reactions/heat, a free zero-storage position,
nonorthogonal constraint-coordinate invariance and atomic refusal. Complete
production and unit-test code type-checks with genuine dependencies; three new
tests also execute in the documented original-source algebra seam, which is
not full native crate or consumer-runtime qualification.

## SI-scale charge and current continuity

Descriptor charge/flux continuity and algebraic rows driven solely by multiplier
efforts or held ports also satisfy a componentwise residual criterion in their
own physical units. The requested relative tolerance uses each row's physical
storage and flow operands. Its arithmetic floor also retains the original
coupled multiplier endpoints when forming nearly cancelling midpoint efforts,
including AC zero crossings. Each row keeps its own physical-units certificate;
the largest residual/effective-allowance ratio controls admission. A voltage
row's cancellation allowance therefore cannot mask a separate femtoampere
current or picocoulomb continuity defect.

Strict ordinary convergence remains unchanged. Stagnation fallback and final
publication check the row-specific certificates alongside the original global
certificate. Physical coordinates and native energy/work equations are unchanged.

Optional `Storage::coordinate_scale` supplies only a numerical probe magnitude
for bounded constitutive coordinates. The default preserves existing probing;
a supplied scale never extends source support or changes state units/tolerances.
Original block and differential storage wrappers preserve the declaration.
`tests/circuit_charge_scale.rs` checks independent midpoint RC updates from 1 F
through 1 fF, mixed-size branches, weak-source charging at a biased node, and
simultaneous nearly cancelled AC voltage with femtoampere charge continuity.
The original driven-RLC supply-audit regression retains its assertions.

## Nonlinear capacitor charge and energy

`circuit::capacitance::assemble_circuit_with_capacitor_curves` binds bounded
monotone charge/voltage curves to original capacitor branch indices, preserving
the original descriptor and optional mutual-inductance matrix. Each curve keeps
3..=4096 finite ordered knots, an interior uncharged (0,0) datum and positive
representable differential capacitance. Voltage is dH/dq, differential C is
dq/dV, and H is the exact integral of piecewise-linear V(q), rather than q*V/2
or C(V)*V^2/2. Prepared slopes and knot energies make constitutive evaluation
allocation-free; its midpoint remainder integrates local voltage differences
across retained knots without subtracting large biased endpoint energies.

No extra integrator or numerical loss is added. Original charge/flux order,
Kirchhoff constraints, source ports, resistance and mutual inductance remain.
`CircuitDae::capacitor_voltages` returns actual endpoint constitutive efforts;
finite steps retain their distinct discrete-gradient efforts. The native
numerical probe uses actual charge support, including realistic nF/pF/fF scales.
Unsupported charge, unrepresentable energy, duplicate/wrong branch bindings or
exhausted nonlinear work/domain bounds refuse without state publication.
An empty curve list preserves the original assembled circuit.

The eight `tests/circuit_capacitance.rs` regressions compare independent analytic
piecewise RC trajectories and second-order refinement, nonlinear LC energy,
small-capacitance similarity, uncharged source-driven startup, interleaved
charge/flux and mutual-inductance mapping, biased small energy increments and
malformed/source-domain refusals. Authored curves supply no inferred material
authority, interpolation-error bound, extrapolation, absorption, leakage,
hysteresis, breakdown, temperature evolution or switching behavior.
`fs-couple::MaterialCircuit` retains these bindings through ordinary material,
contact, conductivity and thermal trials. Replacing a law at fixed charge has
its own explicit parameter-work candidate; a retained linear material law may
not silently describe an independently authored nonlinear curve. Prepared
knots, slopes and energies are immutable shared slices, so repeated trial
clones retain the same prepared tables without copying them.
`CapacitorChargeCurve::energy_change_remainder_j` exposes that same retained
piecewise integral relative to a supported reference charge, allowing composite
field/mechanical storage to keep unrelated curves' stable native remainder.

For the default Gonzalez rule, cancellation-stable analytic midpoint remainders
are applied for every finite, nonzero represented squared increment. A large stationary coordinate cannot
suppress the energy correction for a separate picofarad capacitor crossing a
knot. The existing state-scale guard still protects the fallback that subtracts
raw endpoint energies. Neither path invents a correction for an unrepresentable
or zero squared increment.

For storage supplying a finite analytic midpoint remainder, descriptor
constitutive rows also receive componentwise residual admission in their own
physical units. An unrelated stored bias cannot relax a small branch's voltage
law. Arithmetic floors retain the separate midpoint-gradient and Gonzalez
correction magnitudes before cancellation, plus the original coupled multiplier
endpoints. This certifies evaluated residual arithmetic conditional on the
storage callbacks; it does not bound constitutive model error or arithmetic
hidden inside an independently supplied analytic callback. Owners using raw
endpoint subtraction retain the original direct-row policy. The prepared
analytic Jacobian uses the same correction admission as the canonical residual.

## Exact joint scattering at multiple original ports

`linear_exact::PreparedMultiportScatteringZoh` closes a nonempty, explicitly
ordered set of original physical ports simultaneously. Each selected original
input slot supplies held incident wave a in that port's original output units,
with u=(2a-y)/Z and b=y-a for its declared positive reference impedance. Every
unselected input and all returned mean outputs retain their original meanings.
One complete quadratic generator includes all selected rank-one boundary loads;
physical storage, material memory, physical resistance and cross-port dynamics
remain intact. The original single-port owner delegates to this implementation.

Preparation reuses the exact full-state flow and the existing positive integral
factor owner. Each selected port independently integrates its own (y-a)^2/Z;
small reflected energy is not recovered by subtracting large incident/storage
energies. Reference loading is accounted as boundary exchange, separate from
original material heat. The mean reflected wave is reported separately and its
square must not be interpreted as the integrated outgoing power. Full-system
and per-port work balances gate publication of the endpoint, all original mean
outputs and every selected-port account together.

The prepared mean relation is a dense selected-port map, retaining off-diagonal
coupling and work from unselected held inputs. Warm prediction and stepping
reuse bounded scratch with no owner allocations or exponentials. Cold positive
factor work/memory grows with the selected-port count. Existing complete-state,
port and exponential capacities still refuse oversized systems without state
reduction; selected ports need not be fewer than states. Source bandwidth,
spatial refinement, nonlinear closure and render acceptance remain consumers'
responsibilities.

Eight regressions in `tests/prepared_multiport_scattering.rs` compare a
coupled material-memory trajectory and each wave integral against independently
integrated original physical equations; verify interval subdivision, selection
permutation, more ports than states, inactive ports, tiny matched reflection,
single-port compatibility, transactional refusals and warm allocation reuse.

## Independent nonlinear capacitor work

`Storage::discrete_gradient_rule` optionally declares a complete symmetric
constitutive effort and its actual end-state Jacobian action. All contributions
must belong to the original Hamiltonian. Default storage retains Gonzalez.
Canonical, descriptor and prepared execution share this dispatch; direct sums,
differential-only descriptor wrappers and shared storage retain the declaration.

Native charge-curve storage uses each capacitor's own integral mean voltage,
`integral(V dq) / delta(q)`, with the original voltage at coincidence. Other
capacitors and inductors receive none of that curve's nonlinear correction.
The remaining quadratic block retains reciprocal mutual-inductance energy,
represented-midpoint rounding and the symmetric part of the admitted matrix.
Same-segment evaluation is constant-time after bounded knot lookup; only crossed
segments are visited otherwise. Callback execution allocates no memory and
never squares a charge increment to recover its voltage. Both charge polarities,
adjacent representable charges and supported 1e-180 C increments retain their
component law.

Descriptor Newton and explicitly analytic prepared stepping differentiate that
actual finite-step effort. They do not substitute a midpoint Hessian or the
derivative of a global Gonzalez correction. Prepared condensation assembles the
actual base with zero unrelated rank-one correction, and nonlinear dissipative
ports receive both the true effort derivative and their midpoint-state
derivative. Missing owned analytic actions retain bounded descriptor probes;
explicitly analytic prepared requests refuse. An exact quadratic metadata
declaration cannot override an explicitly declared rule. At coincident curve
knots the native right segment supplies a one-sided Newton representative
(the last knot uses its left segment), not a unique sensitivity claim.

Independent Hamiltonian changes, native resistance heat, port work, original
residual ceilings and atomic acceptance remain in force. Descriptor arithmetic
certificates use the actual local mean-effort operands. An owned rule does not
inherit an endpoint-energy quotient rounding allowance it never evaluates.
Prepared Newton carries an accepted line-search trial's residual and discrete
effort into the next iteration. Its analytic Gonzalez tangent reuses the
source-owned midpoint energy remainder already evaluated at that iterate. The
accepted work ledger uses the same evaluated state and effort. A restored best
iterate is reevaluated before admission.
The seven `tests/circuit_local_work.rs` regressions independently check branch
source work, an analytic nonlinear LC root, reciprocal inductor currents,
large unrelated energy bias, SI-scale and adjacent-float increments, actual
Jacobian actions and allocating/prepared/condensed parity. Prepared inline tests
also check nonlinear dissipation, unavailable actions and shared-rule forwarding.
This preserves discrete component work; source interpolation, kink regularity
and temporal accuracy still require their own physical evidence.

## Constitutive rules through quadratic storage wrappers

Frequency-matched storage and the nonlinear exact-flow remainder retain an
original complete constitutive discrete-gradient rule. The matched wrapper
adds the declared quadratic mean effort; the remainder subtracts it, using
the same row order, represented-midpoint correction and symmetric end-action
as the original native quadratic owner. Removing an original linear block
therefore leaves no spurious magnetic effort. Missing original rules preserve
the default Gonzalez path; an identically zero remainder remains zero.

For an owned rule, frequency-matched Newton uses that rule's actual end-state
Jacobian when supplied. Its acceptance additionally checks each original state
equation in its own physical units after the existing global gate passes;
an unchanged large store cannot hide unresolved nF/pF charge evolution. The
original finite-difference fallback, iteration cap, source-domain checks and
independent modified-energy ledger remain. No physical stored energy is
inferred from port work, and no new integration mode is introduced.

Two wrapper tests use original circuit capacitor curves to check component
work, end derivatives, domain propagation and exact cancellation of a coupled
quadratic block, including represented-midpoint offsets. An actual matched-mode
test drives nF and pF stores through separate source knots beside a large held
bias and checks each source's work against its original capacitor integral.

## SI-scale admission for source-owned ODE storage

Allocating and prepared ODE stepping additionally certify each original
coordinate when storage declares a complete constitutive discrete gradient.
The local scale is formed only from that coordinate's two endpoint values and
its own evaluated held, linear and optional nonlinear-dissipative flow terms.
A large independent stored coordinate cannot admit a frozen picofarad charge
while its current port supplies nonzero work. The unchanged global request is
also required, and independent energy/work accounting remains in place.

Strict coordinate scores participate in initial convergence, best-iterate
selection and stagnation tracking. Final and exhausted-budget publication
must pass both global and coordinate certificates. Default arithmetic floors
come from each row's evaluated operands, without a global endpoint-energy
quotient. Explicit caller budgets retain their original strict semantics,
including a below-rounding-floor refusal even when that row's residual is zero.
Inactive zero rows need no fabricated unit-sized scale. Successful records
retain their existing global diagnostic; local refusal reports the failing
coordinate's certificate.

Allocating Newton and ordinary prepared stepping use a supplied complete
constitutive end-state action automatically. Prepared condensation reuses
existing scratch and solver ownership. If an ordinary prepared call lacks
the action or an applicable nonlinear-loss tangent, it retains finite
differences with source-coordinate probe scales. Explicit analytic requests
still refuse missing actions. Storage without a declared rule retains its
previous convergence and probing policy. These additions create no new
prepared buffers or warm-path allocations.

The eighth `tests/circuit_local_work.rs` regression reproduces the old false
acceptance in allocating, ordinary prepared, explicit analytic and condensed
execution: charges remained at 2 nC and 0.25 pC while nonzero source work was
reported. All four now reach 0.5 nC and 1.5 pC and independently close their
capacitor work beside the same unchanged large stored coordinate. Zero-update
ordinary and analytic requests refuse without modifying output sentinels or
publishing a retained effort. This adds physical-unit algebraic admission;
it does not certify temporal accuracy or relax source support.

## Complete memoryless port conductance

`PortHamiltonian::with_port_conductance` closes the physical law
`u_selected = u_external - D*y_selected` in the original continuous generator.
The complete selected-port conductance adds `G_selected D G_selected^T` to
resistance. All mutual terms, original states, storage and external port slots
are retained. It introduces no artificial memory, step delay or fitted rate.
This permits direct and dynamic physical loads to be assembled before one
shared exact propagation; source units and applicability remain with consumers.

The source-witness entry retains an original positive decomposition of `D`,
including low-rank loss nullspaces. Original base resistance witnesses and
the transformed load squares pass through the existing checked positive QR
owner, preserving independent integrated heat. Full matrix shape, unique ports,
finite arithmetic, symmetry and componentwise factor reconstruction are required.
Negative or unresolved directions refuse without clipping or matrix repair.
Empty/zero loads are identities after port/shape validation. Preparation does
the factor work; existing warm runtimes incur no new work or allocations.

Five focused G0/G2/G3 regressions in `tests/port_conductance.rs` cover independent
coupled decay/heat, complete forced physical equations with original and new
source squares, direct power under forty decades of conductance scaling,
selection permutation, inactive ports and invalid/nonpassive refusal. These
checks qualify the declared finite conductance, not a frequency-dependent
radiation law, a general material domain or the full workspace gate.

## Reciprocal coupled-capacitance blocks

`circuit::capacitance::CapacitanceBlock` prepares a complete reciprocal
capacitance matrix on 1..=128 original capacitor branch coordinates. Its law
is q=Cv and H=q^T C^-1 q/2. The declared matrix owns its diagonal and all
cross terms; it is not restricted to positive pair-capacitor realizations.
Either off-diagonal sign is admitted when the complete matrix is positive
definite. Original C values and branch order are retained without clipping,
fitting or symmetrization. Branch orientation defines both charge and voltage.

Preparation diagonally equilibrates C, uses the original fs-la Cholesky
owner, refuses unresolved pivots/gauges, and independently checks the
represented reciprocal inverse against the original scaled coefficients.
Immutable matrices are shared across clones and `with_branches` remapping.
The prepared C is not refactored during circuit rebuild; ordinary native
graph and combined-storage admission still apply. The coordinate cap bounds
the preparation and inverse checks and each subsequent dense block query.
Stable energy increments use mean-voltage work rather than subtracting large
endpoint energies.

`assemble_circuit_with_capacitance_blocks` stamps the inverse into the same
quadratic charge storage, preserving the original descriptor incidence,
charge/flux ordering, sources, resistors, transformers and optional mutual
inductance. Disjoint nonlinear scalar charge laws remain on that same owner.
Duplicate blocks, overlapping block/curve ownership, wrong branch types and
nonrepresentable matrices refuse. Positive scalar graph coefficients are
placeholders on block-owned branches. Empty block lists retain the existing
assembly behavior, and an all-linear assembly retains exact-quadratic access.
No new solver or time integrator is introduced.

The caller supplies the reference/gauge and physical source authority. A
singular unreferenced Maxwell matrix is not silently grounded. Fixed matrices
do not infer geometry evolution, parameter work, dielectric memory, leakage,
thermal entropy, switching impulses or a spatial-error bound. Preparation's
numeric inverse checks are admission checks, not constitutive validation.

Focused native regressions check both cross signs against independent two-node
midpoint RC equations and resistor heat; noncontiguous/reversed branch mapping;
nonlinear knot crossing alongside full mutual inductance; stable small work
beside an unchanged energy bias; shared preparation and ownership/rank refusals.
An independent modal test covers nF/pF/fF matrices and the same dynamics beside
a held 1 F capacitor with 10^8 C charge, checking terminal KCL and physical work.



## Continuous full-state harmonic scattering

`harmonic::scattering::ScatteringModel` consumes an admitted original
`HarmonicModel` and closes every selected power port before factorization.
For original input u and output y, positive output/input reference Z, and peak
exp(-i omega t) waves, `u=(2a-y)/Z` and `b=y-a`. Its complete generator
is `L_closed=L-sum G_p G_p^T W/Z_p`, with dynamic pencil
`A_closed=-i omega E-L_closed`; all differential and algebraic
coordinates, mutual terms, physical storage and material memory remain.
No bare component impedance or descriptor mass is inverted. An otherwise
singular bare resonance can have a finite physically loaded wave response.

The original R and nonlinear-equilibrium resisting tangent remain the physical
loss owners. Reference feedback is accounted as boundary work, never added to
internal material heating. Returned responses restore actual input u and
original port powers. Each selected port independently reports incident and
outgoing wave amplitudes, their cycle-mean powers, conjugate physical work,
and signed power defect. Whole-system physical and wave balances are separate.
The original physical equations are rechecked with actual u, original J-R
and original effort, in addition to the closed solve's residual.

Preparation moves the existing model without copying its original matrices.
Fixed port-output rows assemble closure once; each frequency uses the existing
shared scaled complex LU and reuses that factor for multiple drives. The
additional budget bounds all selected ports, closure/output workspace and
work. Its conservative peak added payload is 8*n*k+256*k+64*m bytes and work
is 2*n*n*(k+1)+n*m+k*k+32*m, where n is complete state dimension, m original
source ports, and k selected wave ports. These are additional to the consumed
model's existing dense resources and exclude allocator overhead/process RSS.
Cancellation is polled during preparation, physical observation and shared
factor/solve work; no accepted physical history is advanced.

Input arrays retain original port order: selected slots are incident output
waves a; other slots are ordinary original inputs u. Reference units are y/u:
pressure/volume-flow impedance for an acoustic port, velocity/force admittance
for a mechanical force input. Zero incident waves impose matched feedback at
the chosen reference. This choice does not infer a physical radiation law or
validate an evanescent characteristic. Source bands, continuum resolution,
finite-amplitude validity and actual boundary model authority remain with
the source. Equilibrium images retain incremental small-signal semantics.
No interval certificate, spectral completeness or measured-data claim follows.

`tests/harmonic_scattering.rs` checks an exactly singular bare oscillator
with and without physical damping, full mutually coupled two-body response and
ordinary forcing against an independent 2x2 mechanical solve, unequal-reference
reciprocity, original hereditary state/heat, constrained descriptor RLC response,
factor reuse, resources and cancellation (G0/G1/G3/G4).

### Loaded physical frequency derivatives

`ScatteringFactor::response_with_frequency_derivative` reuses the same closed
LU through the shared harmonic tangent owner. Original input slots retain
incident-wave or ordinary-input meaning; optional derivatives preserve both
source chain rules. State/effort/output derivatives retain all constraints,
mutual terms and material memory. Actual inputs use `u'=(2a'-y')/Z`; outgoing
waves use `b'=y'-a'`, including their incident-wave contribution. The original
unclosed equations independently admit these actual input derivatives.

Original storage and internal-dissipation derivatives remain separate from
boundary exchange. Physical source-work derivatives are reconstructed from
actual u/u', while independent incident/outgoing power derivatives close a
second wave balance. Reference loading never becomes material heat, including
at an exactly singular bare pole. References and physical coefficients remain
fixed; frequency-dependent materials require retained source states.

The call admits twice the original additional scattering payload/work bound
against the retained `ScatteringBudget`, besides the shared harmonic derivative
budget. Cancellation or refusal publishes no partial result and preserves the
factor. G1/G3 tests compare loaded scalar and mutual mechanical response,
descriptor RLC reactions, Maxwell history/heat, and power-conjugate unit
changes; G4 checks cancellation, capacities and replay. These are numerical
linear/local tangents, without a near-pole forward-error or broadband material
authority claim.

## Original-state outgoing resonance and decay

`harmonic::scattering::ScatteringModel::{resonance_pole,resonance_spectrum}`
resolve finite natural modes with zero incident waves at every selected original
power port. The closure remains `u=-y/Z`; unselected ordinary inputs are zero.
The existing complete continuous descriptor pencil and shared fs-la Newton/Beyn
owners retain all storage, material memory, independent load states and algebraic
constraints. Neither the descriptor mass nor an isolated component impedance is
inverted. Existing continuous modal-line scattering adapters return this same
model and therefore expose these methods without a new time discretization.

`ScatteringPole` reports original state, effort and port output, actual physical
inputs, original `H=x^H Q x/2`, and independent per-boundary outgoing accounts.
Original material resistance is unchanged. Internal loss is `Re(e^H R e)` plus
the already declared nonlinear equilibrium resisting tangent, if present; the
latter remains signed incremental work, not total biased-system heat. Outgoing
power is independently `sum |y|^2/Z`. Complex-envelope decay checks are
`2 Re(s) H + D_internal + P_out` and, separately, original physical input work.
These free-mode quadratic accounts have no harmonic-average factor one half.
The original unclosed physical equations are rechecked with actual inputs using
the same observer as forced wave response. Neither unstable poles nor signed
power defects are clipped or reclassified as material heat.

Pole/spectrum resource limits include additional wave output storage and original
row observation work before calling the numerical owner. Cancellation and any
failed original-row observation refuse the entire query; reusable AC factors and
accepted histories remain unchanged. Spectrum results retain the shared argument
count, numerical rank, nested-quadrature change and contour-conditioning evidence.
Dark internal modes remain eligible. This is numerical finite-spectrum evidence,
not interval completeness, transfer observability, a spatial error certificate,
or validation of a source law outside its declared range. A reference boundary
is the authored matched termination, not a newly inferred radiation law.

Five focused regressions in `tests/scattering_poles.rs` check analytic mechanical
decay with and without internal heat, the full hereditary spectrum including its
real relaxation mode across two contour grids, mutual boundary feedback with a
dark mode and ordinary ports, descriptor RLC Kirchhoff reactions, and resource/
cancellation refusal with unchanged AC replay. The full actual fs-phs library and
these tests were compiled through the available native Rust compiler; all five
new tests and five existing `harmonic_scattering` regressions passed. This narrow
validation does not claim the unavailable DSR/full-workspace gate.

### Complete harmonic response at exact component antiresonances

`fs-phs::harmonic::HarmonicFactor::response` retains its one complete physical LU and original componentwise backward-error gate. If the first solve misses that gate, at most four deterministic iterative corrections solve the original residual with that same LU. Every candidate is rechecked against the original equations; no small state is clipped, no component impedance is inverted, and no tolerance is enlarged. A genuinely singular factorization or a still-unresolved original residual continues to refuse. Cancellation publishes no partial response and leaves the factor reusable.

`HarmonicBudget::max_dense_work` admits `n^2 * (max(n,16) + ports + 8)` work for preparation, factorization or one response, covering all four possible corrections. The existing conservative payload bound includes the additional length-n residual workspace. An already accurate first solve performs no corrections. Physical efforts, energy and heat are evaluated from the admitted final original-coordinate state.

The focused `harmonic_antiresonance` regression uses a real damped hereditary host coupled to an undamped physical mass/spring at the latter's exact bare resonance. It checks a vanishing host, finite load storage, the unchanged original componentwise tolerance, resource admission, cancellation and factor replay. The antiresonance case fails against the previous one-solve owner and passes with bounded residual refinement.


### Constrained parallel impedance composition

`PortHamiltonian::with_parallel_descriptor_load_columns` composes an original constrained load through the existing work-conjugate interconnection owner. The state order remains host coordinates, load differential coordinates, then load multipliers, with `E=diag(I_host,I_load_diff,0)`. The same signed physical columns define host reaction and load flow; no constraint inversion, state removal, storage linearization or time integration occurs during composition. Original immutable storage callbacks, analytic constitutive actions, coordinate scales and resistance witnesses survive. Multipliers remain zero-storage efforts. The public descriptor `output` now includes these original reaction efforts in `G^T e`.

G1 analytic tests cover constrained inertia forcing and finite poles, pure algebraic mutual resistance, original reaction output and independent energy/heat. G3 tests check exact ordinary-ODE harmonic parity and nonlinear quartic trajectories/work against an independent equivalent physical mass, with malformed columns refused. Full native `fs-phs` compilation and all five new focused tests passed using actual source and cached production numerical dependencies. This is not a full workspace gate, descriptor-index classification or guarantee of unique dynamics; callers retain complete resource and initial-consistency responsibilities.

## Nonlinear pressure supplies in the original implicit step

`StepWorkspace::step_into_supplied_controlled` advances externally supplied
nonlinear flows in the same source-owned/Gonzalez equation, using the existing
analytic or finite-difference Newton, condensation, backtracking and cancellation
paths. The callback fills resisting flow `D` and returns `NonlinearPortPower`
with signed external supply and nonnegative physical dissipation in watts.
Every trial admits `dg dot D + supplied = dissipated` within summation roundoff.
The original passive callback retains its original arithmetic and refusal path.

Returning both physical powers preserves small positive heat beside much larger
opposing storage/supply powers; the solver does not reconstruct that heat by
subtracting them. The accepted residual refreshes flow and powers together,
overwriting finite-difference/backtracking probe values. Its exact discrete
effort and those powers supply the existing receipt, without another callback
evaluation or per-step solver allocation. Linear port work remains separate.
Ordinary calls reset the nonlinear account; failures publish neither output.
Supplies and constitutive parameters are held during the step, and callbacks
remain read-only. This is accounting for an explicit physical source, not a
certificate that a caller's supplied constitutive law represents that source.

Fifty-five native prepared-solver regressions pass, including four new groups
for independent midpoint solutions in both power directions, state-dependent
sources, analytic/finite-difference agreement, exact passive parity, preserved
small loss, undeclared work/negative-loss refusal and final-cancel retry.
`fs-couple/tests/pressure_driven_gas.rs` additionally runs the original
`PressureDrivenGasFilm` mass transport and storage inside this same mechanical
step: 100 joint steps close supplied work, gas mass and mechanical/free-energy
storage, with analytic/finite-difference agreement and atomic cancellation.
This gas case retains prescribed same-species/temperature reservoirs and the
isothermal free-energy convention; it adds no isolated thermal balance, finite
reservoir inventory or automatic time-accuracy guarantee.

## Reversible nonlinear inductor storage in native circuits

`circuit::inductance::InductorFluxCurve` admits a bounded, strictly monotone
piecewise-affine current/linkage law I(lambda), with an interior (0,0), both
polarities and positive representable differential inductance. Its original
knots own current, inverse linkage, differential L, the exact integral
H=int I d(lambda), stable finite work and the analytic mean-current endpoint
derivative. Source support is never extrapolated. At a knot the declared
right-linkage derivative applies, except at the final endpoint.

The private scalar integral kernel is shared with the existing nonlinear
capacitor V(q) law. Immutable knots, slopes and integrals are shared across
clones. Segment queries use binary search; finite work crosses only the
intersected segments. Small physical increments do not subtract large stored
energies. Each nonlinear branch keeps its own discrete work and analytic action;
unchanged reciprocal charge and flux blocks keep their original quadratic
efforts.

`assemble_circuit_with_storage_curves` composes nonlinear L and C with
reciprocal capacitance blocks and disjoint mutual-inductance links in the
original Kirchhoff descriptor. Flux/charge coordinates, ports, resistors,
ideal transformers, initialization and time integration retain their existing
owners. Empty nonlinear bindings preserve exact-quadratic access. A bounded
constant curve retains its support instead of becoming unrestricted storage.

Every mutual link touching a nonlinear scalar inductor refuses, including a
zero-valued link: a scalar curve does not define a coupled nonlinear potential.
Duplicate ownership, wrong branch kinds, nonfinite data and unsupported state
queries also refuse. This reversible numerical law supplies no hysteresis,
remanence, thermal entropy or measured material authority.

Focused regressions cover exact saturating RL trajectories and mH/microhenry
scaling, nonlinear LC component work, simultaneous nonlinear L/C with reciprocal
blocks, composed analytic actions beside a held energy bias, a loaded ideal
transformer with saturating magnetizing storage, constant-law parity and source
refusals. The actual scalar kernel passed seven independent native tests,
including 2,000 work/derivative cases and exact piecewise-exponential transients.
The full native fs-phs library subsequently compiled against actual production
dependencies, and all 42 targeted circuit integration regressions passed.
This focused validation is not the complete workspace/DSR gate.

### Biased continuous response of nonlinear circuit storage

The shared original scalar storage now implements `ContinuousStorageTangent`.
Its complete, allocation-free action supplies dI/d(lambda) and dV/dq at the
admitted bias while preserving every untouched reciprocal L/C block and zero
algebraic storage row. Existing stationary and equilibrium harmonic owners
consume this action without finite-difference fits or replacing the nonlinear
transient law. Their local energy remains the second variation of the original
potential, separate from total biased stored energy.

Only genuine two-sided derivatives are admitted. Interior collinear source
knots are valid; unequal-slope kinks and finite-support endpoints refuse, even
for a zero requested direction. Discrete time stepping retains its original
piecewise integral and one-sided Newton representative at these same knots.
Refused continuous actions do not silently fall back to numerical derivatives.

Focused tests compare biased saturating RL admittance at both polarities and
henry/microhenry scales with 1/(R-i*omega*L_diff), including local stored energy
and independent resistor power. Mixed nonlinear L/C with reciprocal blocks,
shared storage clones, algebraic zero rows and source/shape/kink refusals are
also checked. Continuous equilibrium fixtures use physical algebraic efforts,
the native initializer's seed/endpoint midpoint, while retaining original
conserved flux coordinates.

The actual complete fs-phs library compiled with this continuous action; all
four new tangent tests, six existing harmonic-equilibrium tests and seven
nonlinear-inductor regressions passed. Together with the earlier circuit run,
these cover 52 distinct targeted integration tests.

## Joint original field and external reaction arithmetic

`PortHamiltonian::vector_field_with_reaction_from_effort_into` evaluates
`J e-R e+G u-S e_boundary` through one original compensated row accumulator.
Its explicitly supplied state-by-boundary-port columns may differ from G;
all signs, original coordinates and source orders remain unchanged. Both words
of each physical map contraction survive until the complete row is rounded.
The existing `vector_field_from_effort_into` delegates with empty reaction
ports, retaining its previous contraction order and semantics. No boundary
realization, passivity witness, storage law or time integrator is supplied.

The source efforts and flows remain admitted f64 values. This closes the
premature host-field rounding seam, not every possible relative-accuracy loss
at a physical source interface. Shapes, finite inputs and representability are
checked; outputs remain scratch on refusal. The operation allocates nothing.

Three production-row regressions verify a small drive surviving cancellation
between strong native damping and causal history reaction, the corresponding
direct-load/Hessian cancellation, and unrounded input/reaction map remainders.
The exact production row and original accumulator were compiled and executed:
12 tests passed, including nine existing accumulator regressions. The complete
native coupled-owner regression remains unexecuted in the dependency-memory
constrained environment.

## Finite battery power with bounded SOC and polarization

`circuit::battery::{BatteryOcvCurve, BatterySource}` provides a finite electrical
source for native motor/converter composition. The retained state is remaining
chemical charge, polarization charge and physical bus-capacitor charge, all in
coulombs. The current-input/voltage-output bus port has positive power entering
the source; discharged or regenerated energy therefore uses the same reciprocal
port as other pHS components.

The caller supplies usable capacity in coulombs and 2..4096 piecewise-linear
SOC/OCV knots covering [0,1]. Positive nondecreasing OCV permits flat plateaus.
Chemical energy is the source integral `integral OCV(q) dq`, referenced to empty,
not `q*OCV`. Positive finite series resistance, polarization R/C and bus C are
required. The same cell current depletes chemical charge, charges polarization
and charges the bus; losses are `R_series*I_cell² + V_pol²/R_pol`. Independent
physical source-square rows remain available through native composition.

This owner supplies a componentwise discrete gradient, its analytic endpoint
Jacobian and the complete continuous tangent. Chemical work integrates crossed
source segments locally, without subtracting two large stored energies; flat
plateaus need no artificial differential capacitance. Queries use binary source
lookup and crossed-interval integration is bounded by the admitted knot count.
Storage clones share immutable source data, and warm callbacks allocate nothing.
The existing prepared native solver owns iteration, cancellation and output
publication. Unsupported charge, including attempted exhaustion or overcharge,
refuses without clipping or a hidden ideal source. Discrete-gradient Newton
tangents use the right segment at source knots and the last at full charge.
The continuous tangent requires the original law's two-sided derivative:
unequal-slope knots and finite support endpoints refuse, even for zero
directions; smooth segments, plateaus and collinear interior knots pass.
Observation retains the complete driving-voltage difference in compensated
arithmetic before division, and computes polarization heat as `(V_pol/R_pol)*V_pol`
so cancellation or an overflowing intermediate square cannot erase finite power.

The reported source is a frozen reversible equivalent circuit. It does not fit
chemistry or claim electrochemical, thermal, hysteretic, aging, rate-dependent
capacity or protection-event accuracy. The bus capacitor is physical retained
storage, not a replacement for battery chemical capacity. Native discrete heat
is the discrete-gradient quadrature, not exact continuous RMS loss. Regression
coverage checks analytical source integrals, crossed-knot work/tangents,
discharge sag and regenerative charging, component energy and coulomb balance,
second-order convergence against an independently exponentiated constant-OCV RC
transient, and transactional source-bound/cancellation refusals.

`BatterySource::prepare_controlled` now supplies the native reusable three-state
step and a `BatteryStep` with independent `BatteryInterval` accounts. The same
`BatterySource::interval` serves an accepted monolithic composition: chemical
work integrates crossed OCV segments, both capacitor changes use their original
charges, and series/polarization heat uses the actual component discrete effort.
Instantaneous midpoint OCV is not substituted for this effort. Terminal work,
stored-energy change, positive branch heat and the unresolved numerical balance
are separate values; no residual becomes heat. Refusal and cancellation leave
the caller's accepted state untouched. This is a frozen-parameter interval;
thermal owners may refresh resistance while retaining OCV and capacitance.

## Finite battery, converter and regulated electrical demand

`circuit::converter::battery_fed` joins the original battery and averaged
buck/boost stage through positive physical lead resistance. The six retained
states are `[q_chemical, q_polarization, q_battery_bus, lambda_converter,
q_converter_input, q_converter_output]`. Since both buses accept current and
return voltage, their connection is `I_lead=(V_battery-V_input)/R_lead`, stamped
through the existing positive port-conductance owner. A unit skew port map
between these two voltage outputs would describe a different component.
Zero lead resistance requires a common-voltage constraint and is not inferred.

The prepared owner holds additive battery-bus and converter-input source
currents at zero. Its external electrical boundary is the converter output:
a held signed current may draw power or supply regeneration, and optional
`RegulatedPowerLoad` reuses the existing current-limit/voltage-foldback law.
Load current and all battery/converter states participate in the same native
implicit solve. The original battery discrete gradient and analytic endpoint
derivative survive composition, including crossed source knots. A change of
load or output-current command does not reset any charge or flux. Modulation,
OCV, capacitances and physical resistances are frozen during preparation.

`BatteryFedStep` independently closes battery storage/work, lead exchange/loss,
converter storage/terminal work and the full external boundary. Its eight heat
channels are the converter's five existing conduction channels, battery series,
battery polarization and lead heat, in that order. Exported load work is not
deposited in any of them. Each balance uses its own actual-transfer scale and
the supplied `PowerLoadControls` allowances; untouched large stored energy
cannot enlarge the allowance. Preparation allocates fixed six-state scratch;
warm steps allocate nothing and publish no output on refusal or cancellation.

This remains the existing averaged synchronous power stage with discrete
quadrature, not a PWM/device/protection model. A converged negative-incremental
load root does not establish stability, uniqueness or temporal accuracy.
Regressions cover an independently derived finite-capacity plateau operating
point and eight-way power balance, changing regulated/current-limited/foldback
demand on one continuing state, reverse power into chemical storage, and
transactional unsupported-demand/exhaustion/cancellation recovery.


## Finite battery/converter motor drive

`circuit::converter::battery_fed::motor` closes the converter output against the original reciprocal `DcMotor` voltage port in one nine-state discrete-gradient solve, retaining battery chemical/polarization/bus storage, converter flux/input/output capacitors, motor flux and both absolute momenta. Native inputs are zero source currents plus authored rotor/stator torques. Signed armature current supports motoring and regeneration without efficiency clipping; optional regulated auxiliary demand shares the accepted output voltage.

`BatteryMotorStep` carries one actual native nine-state receipt, physical `BatteryFedInterval` constituent accounts, separate magnetic/rotor/stator storage and two shaft works, and ten physical heat owners (the prior eight electrical channels, winding copper and bearing friction). Independent battery/lead/converter/winding/mechanical/full balances gate publication; failed support, energy or cancellation checks publish none of the nine states. Commands retain stored state. The frozen averaged converter and linear commutated motor laws claim no PWM, magnetic saturation, controller or automatic shaft support. Work and heat use native discrete-effort quadrature; closure alone does not certify continuous-time accuracy. Regressions include an independent SI ODE reference with second-order state refinement, finite-inertia regeneration and atomic retry.


### Finite-battery PWM motor drive

`circuit::converter::switching::battery_motor` applies an authored complementary
`SwitchInterval` schedule to the original nine-state `BatteryMotorDrive`.
Chemical and polarization charge, all three bus charges, both winding fluxes
and both absolute shaft momenta continue across every gate edge. Battery sag,
finite SOC support, signed regeneration, auxiliary demand and shaft reactions
participate in the same native solve.

Preparation admits at most 64 physical intervals and 1–256 numerical subdivisions
per interval, preserves each represented gate edge through a compensated last
subdivision and caches identical binary-mode/duration native workspaces.
Immutable OCV data retain their original shared owner. Commands may change per
authored interval even when caches are shared; successful warm cycles allocate
no new storage.

`BatteryMotorSwitchCycleStep` sums the ten original physical heats and
independent battery, converter, winding, electromagnetic, shaft and
auxiliary-load work. Original storage is evaluated again at complete-cycle
endpoints. Separate battery/lead/converter/output/winding/shaft,
component-telescoping, native and full-cycle balances gate publication using
actual transfers, not untouched storage. Means and final auxiliary-load point
are labeled separately; no single algebraic certificate represents the cycle.
Any refusal/cancellation leaves all nine caller coordinates untouched.

The model is ideal complementary PWM with finite on-resistance and native
discrete-effort quadrature. Subdivision refinement remains necessary; closure
does not prove temporal accuracy. No dead time, diode/transition heat, device
safe area, controller, shaft support or battery protection is inferred.
Focused tests cover independent SI ODE and ten-heat second-order refinement,
analytic finite-source regeneration with authored shaft reactions, original
one-gate equivalence, per-edge commands and transactional source/cancellation
refusal.

### Condensed external current at the finite converter output

`AffineOutputCurrent` and `PreparedBatteryFedBuckBoost::step_affine_output_current_controlled` admit `I_into_bus = constant_a + slope_a_per_v * V_discrete` in the original six-state nonlinear equation. Positive current supplies the electrical subsystem. The held term uses the existing linear port; the voltage-dependent term supplies its exact analytic tangent and signed conjugate work through the native supplied-port owner. The existing held-current method shares this implementation with zero slope. Canonical battery/OCV, lead, converter and optional regulated-load accounts and eight heat owners are unchanged.

This terminal can carry an analytically condensed dynamic load or regeneration. It is an external energy exchange, not an added resistor heat channel; its caller owns the coupled component's storage, operating-limit and work admission before publishing either state. Nonfinite coefficients/evaluation, solve/account refusal or cancellation leave output unchanged. It adds no second integrator, lagged terminal current, nonlinear stability/uniqueness guarantee or source protection.

## Shared-core nonlinear inductance on the original circuit descriptor

`circuit::inductance::SharedCoreInductance` admits 1–64 signed nonzero winding
turns, explicit positive leakage inductances and one bounded piecewise-affine
common-flux/MMF source containing both polarities and `(0,0)`. The original
constitutive equations are `lambda_i=L_leak_i*i_i+N_i*Phi` and
`F(Phi)=sum(N_i*i_i)`. The shared core therefore saturates under the combined
signed winding excitation. Core energy is `integral F dPhi`; total storage adds
each positive leakage energy once. Differential inductance is the reciprocal
matrix `diag(L_leak)+N*N^T/F'(Phi)`, with source-sided slopes at knots. The
perfect-coupling zero-leakage limit is not an independent-flux model and refuses.

Preparation inverts the original piecewise-affine scalar constraint
`F(Phi)+sum(N_i^2/L_leak_i)*Phi=sum(N_i*lambda_i/L_leak_i)` once. Queries use
this same immutable inverse and original energy, with compensated winding sums
and leakage arithmetic. A normalized unresolved common-flux pivot refuses.
`MagneticStorageBlock` binds the complete law to original graph branch indices;
`assemble_circuit_with_storage_blocks` retains all Kirchhoff stamps, ports,
resistances, transformers, charge/flux ordering, unrelated scalar storage and
disjoint reciprocal C/L blocks. Duplicate ownership or an external mutual link
touching a bound branch refuses. Placeholder graph self-inductances are removed
from bound energy and are never added to leakage a second time.

The native discrete gradient integrates the inverse core law across every
crossed source segment, with an analytic endpoint Jacobian action. It supplies
reciprocal winding currents to the same descriptor solve; no additional current
integrator or energy projection is introduced. Continuous tangent actions
refuse nonsmooth source knots and finite support edges. Native callbacks borrow
the original state, allocate no scratch, and have work bounded by winding and
source-knot counts. Scalar and matrix observation methods may allocate their
explicit result vectors. Immutable tables share across clones.

This is a frozen-geometry, reversible uniform-path reduction, not a measured
transformer model, field solve, current-dependent leakage, hysteresis, eddy
loss, thermal law or moving core. Native resistor heat uses discrete-effort
quadrature, not an exact continuous RMS-current integral. Source support and
native nonlinear-step refusals publish no accepted state. Time refinement and
source interpolation error remain separate from finite-step work closure.

## Nonlinear winding in the averaged buck/boost stage

`AveragedBuckBoost::with_inductor_curve` consumes the admitted linear stage and
replaces only its magnetic potential with the complete source-bounded
`InductorFluxCurve`. The resulting `NonlinearAveragedBuckBoost` keeps the SAME
three original flux/charge coordinates, reciprocal bridge J, five physical
conduction resistances, finite bus capacitances and two signed current ports.
The former constant L contributes no remaining energy or current. Initialization
inverts the original supported current law; `into_system` retains that nonlinear
owner for native composition. The separate type cannot silently enter existing
linear-only adapters that reconstruct storage from fixed converter parameters.

The prepared native discrete-gradient step uses exact magnetic work and its
analytic source derivative. `NonlinearConverterStep` independently evaluates
the source magnetic-energy change, both capacitor changes, both terminal works
and all five nonnegative heat channels. Original winding, individual bus, native
receipt and whole-stage balances gate publication using actual-transfer scales,
not unchanged stored energy. Native dissipation and conduction-channel totals
describe the same debit. Preparation allocates fixed three-state scratch;
successful warm source callbacks and account evaluation allocate nothing. Source
support, nonlinear solve, physical account and cancellation refusals publish
neither state nor bus-voltage output; a retry starts from caller-owned state.
Relative balance allowances lie in `[0,1)` and are never raised. The default
zero absolute allowance can refuse a correct rounded endpoint when a charge
increment is small relative to the stored charge. Callers must explicitly admit
the corresponding physical energy granularity; no background-energy multiplier
silently enlarges the requested tolerance.

The winding effort is the exact energy secant over the flux interval and bus
efforts are midpoint voltages. Signed terminal work is `dt I_terminal V_discrete`;
negative work represents regeneration or load delivery. These are native
discrete-effort accounts, not continuous-time averages or RMS-current integrals.
Conduction uses `dt R I_discrete^2` with each original duty-weighted resistance.
Saturation adds no PWM ripple, switching loss, hysteresis, core-loss or thermal
law. Source interpolation and time refinement remain separate accuracy duties.

### Regulated demand with the same saturated winding

`PreparedNonlinearAveragedBuckBoost::step_power_loaded_controlled` admits optional
`RegulatedPowerLoad` commands at both buses in the SAME native nonlinear step.
The existing bipolar constant-power/current-limit/foldback law and its branch
derivative are reused, together with the original winding's exact discrete
current derivative. Load current is solved at the accepted discrete voltage;
there is no previous-voltage current command or additional integrator. Commands
can change while the original flux and both bus charges continue.

`NonlinearPowerLoadedStep` retains the complete magnetic/capacitor/conduction
receipt and separately reports held-current source work, exported load work and
curtailed demand. Terminal work and native supply are source work minus export.
All exported load work leaves the converter; native dissipation remains exactly
the same five conduction owners. Both ordinary and loaded paths share the same
independent magnetic, bus, native and full-stage work gates. Loaded terminal
allowances use actual source and exported transfers before their cancellation.
The declared strict energy allowances are unchanged.

Authored load voltage support is checked at initial, discrete and final efforts,
including explicitly zero-power loads; missing loads have no voltage-domain
restriction beyond representability. Every support, solve, account or cancellation
refusal publishes neither output buffer. Callbacks and accounts allocate no
per-step storage. Discrete quadrature, source interpolation and averaging limits
remain unchanged; convergence does not certify continuous-time overshoot,
stability, nonlinear-root uniqueness or regulator bandwidth.


### Original resistive-power effort covector

`PortHamiltonian::resistance_power_effort_gradient_into` supplies the original
power's complete effort covector `(R + R^T)*e` using the existing two-word
accumulator. Row and transposed-row products share one final rounding;
trusted nonsymmetric/active raw sources retain their actual signed law. The
method allocates nothing, uses O(n^2) work and constant scratch, and refuses
incomplete/nonfinite or unrepresentable inputs. Composing it with the original
Hamiltonian Hessian gives the state gradient; it is not a replacement
dissipation model or passivity certificate. Physical harmonic consumers
exercise nonlinear memory, nonsymmetric raw R and weak derivatives between
opposing strong entries.

## Device output capacitance and finite switch-node commutation

`circuit::converter::commutation::capacitance` adds four explicitly authored,
constant positive device output capacitances to the finite-resistance channel
and body-diode laws. `CapacitiveCommutationParameters` constructs five original
coordinates: inductor flux, input/output total bus electrode charges, and
input/output switch-node charges. For each leg the complete grounded matrix is
`[[Cb+Ch,-Ch],[-Ch,Ch+Cl]]`. The existing `CapacitanceBlock` admits and inverts
that reciprocal positive-definite matrix; the original native quadratic storage
and stepper advance all coordinates together. Bare `Cb*Vbus` charges from the
three-state lane cannot be copied into the new total electrode coordinates.
Initial node voltages must be supplied explicitly.

`HalfBridgeConduction::evaluate_at_node` shares the original channel/diode laws,
exact branch tangents and operating bounds without imposing algebraic node KCL.
The native charge equations own displacement current. Gate edges retain every
charge and voltage; there is no topology reset, invented regularizer, default
capacitance, Coss loss debit or separate device stepping loop.
`PreparedCapacitiveCommutatedSwitchCycle` uses one native workspace and bounded
shared gate/duration caches. Held or original-interval voltage/load commands
retain finite terminal impedance, actual regulated-load delivery and current
limits. Every initial, discrete and endpoint device point must remain inside
its authored support. Failure or cancellation publishes neither states nor
reported mean output.

`CapacitiveConverterAccount` reports the original inductor, two bare bus
capacitors and four device capacitors separately. Their signed storage changes
must close against the complete native storage change. Winding, channel and
body-diode heats remain nine distinct dissipative terms; terminal resistor heat,
source work and delivered/curtailed load work have independent accounts.
Accepted discrete-effort work and heat are accumulated with compensated
arithmetic and checked both locally and over the complete gate program.

This lane models constant linear output capacitance and finite conduction,
not a voltage-dependent Coss or recovery/gate-charge model. Temperature-dependent
storage, avalanche, gate-driver energy and empirical device qualification
require separately owned laws. Small physical RC time scales require temporal
refinement: native energy closure does not certify continuous-time accuracy or
resolve a transient on an arbitrarily coarse interval. The focused native
regressions compare independent analytic RC trajectories and individual heat
integrals, including nanofarad/nanosecond similarity, gate-edge continuity,
known-node slopes, and atomic refusals.

## Original nonlinear device charge at coupled bridge electrodes

`commutation::capacitance::charge` retains four complete original
`CapacitorChargeCurve` laws, including their source knots, piecewise voltage/charge
law, stored-energy integrals and finite support. Per leg, total bus charge is
`Cb*Vbus + Qhigh(Vbus−Vnode)` and node charge is
`Qlow(Vnode)−Qhigh(Vbus−Vnode)`. Initialization uses that same law; charges
from a different capacitor law are not interchangeable. Neither sampled
differential capacitance nor `0.5*C(V)*V²` substitutes for the original energy.

The strictly monotone high-device-charge equation inverts the two coupled
electrode coordinates by bounded original-knot searches and an affine-cell solve.
The storage-owned discrete gradient traces the entire electrode-charge chord,
integrates affine efforts in each active cell, and supplies its analytic
end-state Jacobian. Directional cell selection handles source knots; continuous
tangents refuse genuine kinks and finite source endpoints. Supported endpoints
do not suffice when the intervening charge chord leaves the nonlinear source
domain. The caller authors 1..=65,536 active cells per leg/chord; exhausted work
or unresolved intersections refuse.

Independent winding, bus and original device energy integrals supply the
physical storage partition and stable midpoint remainder. Actual electrode
support magnitudes size numerical coordinate probes. No curve resampling,
extrapolation, parameter-change work, extra loss map or new dynamic integrator
is introduced.

`PreparedChargeCommutatedSwitchCycle::new_charge_controlled` and
`battery_motor::PreparedChargeBatteryMotorCycle::new_charge_controlled`
select the original charge curves through the same prepared five-/eleven-state
owners. Existing constant constructors and default parameter types remain
available. Gate plans, accepted-state continuation, channel/body-diode laws,
regulated-load callbacks, finite battery/motor interconnection, cancellation
and physical reports share the step loops. Device energy changes remain
reversible storage; channel and diode heats remain separate constituent terms,
with all fourteen drive heat channels preserved. Combined cycle/Newton/chord
work is checked for representability. Small capacitance and rapid conduction
still require explicit time refinement; no gate-drive or reverse-recovery state
is inferred.

## Reciprocal gate and Miller storage with finite driver work

`commutation::capacitance::gate::GateCommutationStorage` retains intrinsic
drain-source charge, four authored positive gate-source capacitances and
nonnegative gate-drain capacitances. Its nine coordinates are flux, two bus
charges, two node charges grouped with their high-side gate electrodes, then
four gate charges. The conjugate gate efforts are source-referenced Vgs.

With `S=Cgs+Cgd`, `alpha=Cgd/S` and `Ceq=Cgs*Cgd/S`, the reciprocal storage
uses the original nonlinear two-electrode owner at
`y_bus=q_bus+alpha_high*q_gate_high` and
`y_node=q_node_group-alpha_high*q_gate_high+alpha_low*q_gate_low`, plus
`sum(q_gate²/(2*S))`. The analytically composed law
`Qeff(V)=Qds(V)+Ceq*V` retains every original voltage knot. Shared double-double
helpers carry the coordinate transform, original inverse, AVF, endpoint
Jacobian, energy remainder and analytically known shifted source boundaries.
Original support and cell budgets remain authoritative. A positive Miller
augmentation below charge-knot resolution refuses; explicit Cgd=0 is the
exact no-Miller limit.

Intrinsic drain-source, gate-source and gate-drain energies remain independent
physical constituents. Initialization requires the original terminal
decomposition and actual gate voltages. Gate-clamped Coss is not silently
reinterpreted as intrinsic Qds and augmented with another Cgd.

`commutation::gate::GateConductanceCurve` retains a bounded positive G(Vgs)
table and analytic segment derivative. The immutable `GateChannelResponse`
interface also accepts complete original channel-only I(Vds,Vgs) laws, with
analytic drain/gate partials and explicit source support. `GateDriver` retains explicit on/off
source voltages, finite branch resistances and current support. The same
represented gate current supplies signed source work, gate-terminal work and
positive driver-resistor heat. The driver refuses unsupported current rather
than clipping it. Saturation or cutoff comes only from the authored current
response; carrier recovery, temperature-dependent reversible storage and a
finite-energy gate-rail reservoir are not inferred.

## Finite gate-controlled converter and battery-motor trajectories

`PreparedGateCommutatedSwitchCycle` and
`battery_motor::PreparedGateBatteryMotorCycle` extend the existing prepared
owners to nine and fifteen coordinates. The original constant-capacitance and
nonlinear Qds lanes retain their five- and eleven-state layouts. All lanes use
the same bounded interval program, native solve workspace, endpoint admission,
cancellation and physical-account accumulators.

A gate command selects its authored finite-impedance voltage-source branch.
Actual source-referenced Vgs and drain-source voltage evaluate the retained
channel-only response. `GateCommutationParameters<C>` and both prepared gate
aliases default to the original G(Vgs)*Vds law; C may instead retain an immutable
`GateChannelResponse` with full signed I(Vds,Vgs), original support and analytic
drain/gate partials. A zero drain derivative can represent authored current
saturation. The historical `channel_conductance` field names the retained C;
no current surface is converted into a conductance grid. Four gate charges
continue through commands and cycle boundaries. The floating high-side driver injects only its gate
coordinate because the grouped node coordinate already includes the equal
source-electrode reaction. Intrinsic Qds, Cgs and Cgd remain reversible storage.

The accepted channel current enters electrical flow directly, and the same
represented current supplies Vds*I heat. Runtime queries must be finite and
passive, with zero channel current at zero Vds; unsupported or active current
and unrepresentable power refuse the step. The original body-diode law and
operating limits are reused once. Both drain signs require authored source
support. Negative differential slope may remain passive; no I/V division,
reverse symmetry, threshold, clipping or derivative regularization is inferred.
Runtime point checks alone do not establish global passivity for arbitrary
callbacks; a source adapter owns any full-cell admission proof. Immutable
responses are erased once at cold preparation and shared across intervals.

The native nonlinear port includes four signed gate-source works and four
nonnegative driver-resistor heats. Converter `all_heat_joules()` returns thirteen
physical heats; the complete finite drive returns eighteen. Legacy device and
drive `heat_joules()` retain their nine- and fourteen-channel partitions.
Every native, converter, battery/lead, motor/shaft and complete-cycle balance
uses the full heat and signed source-work account. Gate-driver recovery is
negative external source work, never negative resistor heat or an invented
battery transfer.

Each gate's account also keeps the signed charge drawn from its on rail and
from its off rail (`rail_charge_c`). A command selects one rail for its
interval, and the represented current that supplies the source work also
supplies that charge, so each rail's work is its authored voltage times its
charge. A caller that holds each rail at its voltage receives the source work
of a program that switches the gate; a single port at the program's mean
voltage and mean current would not.

The gate and channel evaluations enforce original voltage/current support at
initial, accepted discrete-effort and endpoint states. They do not certify
unresolved inter-step peaks. Temporal refinement remains explicit for small
gate RC and switching time scales. Failed support, work budgets or final
cancellation leave caller state and outputs unchanged. Gate supplies have
finite resistance and audited work; no finite-energy rail inventory, carrier
recovery or avalanche law is inferred.

Focused G0 algebraic and G1 analytical/manufactured native regressions exercise
source-owned saturation, exact cutoff,
asymmetric reverse current and passive negative differential slope. The finite
drive checks all fifteen state equations and eighteen physical heat terms at
the same effort, saturated motoring and regeneration, and transactional
rollback on late source/device/cancellation refusal. A two-interval program
with a negative off rail draws each interval's gate charge from its command's
rail alone; the program's rail charges equal its intervals' own bit for bit,
sum to the gate charge change, and times the rail voltages give the source
work. State, heat and work converge under 8/16/32 temporal refinement against
an independently written SI ODE reference. These manufactured laws and bounded reference cases establish
numerical behavior, not measured semiconductor qualification.

## Finite battery and motor shafts with device capacitor charge

`commutation::capacitance::battery_motor::PreparedCapacitiveBatteryMotorCycle`
composes the original battery, physical lead, five-state capacitive converter
and reciprocal DC motor through the existing native interconnection. Its eleven
coordinates are battery chemical/polarization/bus charge, converter flux and
bus/bus/node/node electrode charge, then motor flux and rotor/stator momenta.
All continue across gate edges in one native workspace. Converter bus charges
are total electrode charges: initialize from explicitly authored bus and node
voltages. Bare bus charges from the nine-state lane are not interchangeable;
no state promotion or node reset is inferred.

The same `ConverterCore` and `CapacitiveConverterAccount` as the standalone lane
own coupled capacitance, winding storage, original device conduction and each
bus/device capacitor energy change. `BatterySource::interval` owns original
chemical/polarization/bus storage and heat. The mapped motor connection retains
equal/opposite torque and bearing reactions. Regeneration, polarization, finite
bus charging and auxiliary demand are solved together. Capacitor energy stays
in reversible electrical storage and never becomes an extra term in the
fourteen physical heat channels or an empirical switching-loss map.

Each substep and complete cycle reconcile battery, lead, converter, magnetic,
mechanical, interface and full native accounts. Endpoint energy is independently
checked against accumulated constituent contributions. Device/load and original
SOC support, bounded refinement, gate/command correlation and atomic refusal
remain binding. Both shaft momenta and external torque impulse are retained.
Constant C/L and original battery/motor laws stay fixed over the electrical
cycle. Temperature-dependent storage work, nonlinear C(V), recovery, gate-drive
energy, protection and automatic control require their own accounted models.
Temporal refinement must resolve the additional physical RC time scales.

`tests/capacitive_battery_motor.rs` defines an independent physical-voltage RK4
comparison with fourteen heats and eight signed works, steady regeneration,
both dead-time diode directions, original node KCL and transactional refusals.
The standalone five-state core was compiled and tested natively; execution of
this eleven-state extension was blocked by loss of the runtime in this delivery.

## Original physical parameter derivatives of supplied and resistance power

`PreparedPhsParameterDirection::supplied_power_from_effort` computes
`e_p^T G u + e^T G_p u + e^T G u_p`;
`resistance_power_from_effort` computes
`e_p^T R e + e^T R e_p + e^T R_p e`. Both retain the original two-word row
sums through outer effort contractions, allocate no heap memory, validate
complete finite efforts/inputs, and refuse unrepresentable contractions.
The existing source/direction admission owns J/R/G. Trusted raw signed and
nonsymmetric R is retained without positivity repair or the symmetric
`2*e_p^T R e` shortcut. Callers distinguish fixed-state partials from total
effort/input derivatives; the source owner does not infer that chain.
A focused actual-source regression preserves weak net work amid opposing
`2^54` terms and checks the original nonsymmetric resistance algebra.

## Nonlinear material memory in exact-linear propagation

The original Maxwell storage exposes a quadratic split for explicitly declared
at-most-quadratic strain maps. It retains the base storage's complete Q and
each original normalized memory's z²/2. Without an explicit zero-constant
linear strain declaration, the full k*epsilon(x)²/2-sqrt(k)*epsilon(x)*z
coupling remains in the existing implicit nonlinear remainder. A declared
linear polynomial row also contributes its exact Maxwell dyad and reciprocal
mechanical/history cross terms to Q. Every geometric coupling stays implicit;
complete mapped storage is marked nonquadratic. No tangent
linearization, frozen strain, constitutive update or memory elimination is
introduced. Linear projection arms keep their original Q arithmetic and exact
flag.

The existing mapped polynomial work, complete gradient and continuous tangent
remain authoritative, including geometric stress curvature and every
mechanical/history cross derivative. PreparedNonlinearZoh propagates only its
declared linear block exactly and integrates the same positive R along its
accepted held-remainder trajectory. The ordinary discrete-gradient path and
its heat are unchanged. Strain maps without an explicit quadratic declaration
still refuse this split.
Caller-owned material bands, strain/history domains, nonlinear refinement and
the existing complete-state/cache limits remain binding.

Three new native groups and the original linear-Q bit/energy/force parity test
passed with actual pHS numerical owners. They cover exact held-strain recovery
through dt/tau=20, independent coupled two-mode/two-arm response, positive
heat and signed work with a 40/80/160-step refinement ladder, opaque-map
refusal, cancellation and retry. The retained finest-response gate is 3e-5;
native execution exited zero. This bounded source run does not claim a full
workspace or physical membrane-host test.

### Complete loaded-wave frequency and parameter jets

`ScatteringFactor::response_with_frequency_parameter_derivative` returns
the original complete physical jet, actual conjugate inputs, selected incident
and outgoing waves, and independently evaluated boundary flux through value,
first/second frequency, parameter and mixed order. Sources author all four
derivatives in original port order. Each positive reference Z is constant in
frequency; its optional real parameter derivative is supplied in selected-port
order. Dispersive boundary laws remain in original material/memory states.

Five solves reuse the already closed LU. Both appearances of changing G,
changing storage/output maps, every source derivative and dZ feedback remain.
The actual input is `u=(2a-y)/Z` and the outgoing wave is `b=y-a`.
Independent incident/outgoing flux and ordinary-port work reconcile with
original R/T work; reference feedback never becomes material heat.
Original unclosed descriptor rows are audited at all orders, including
`2*i*E*x_omega` in curvature and the complete physical mixed action.
The returned work derivatives are signed local slopes, including at a
reflection zero; no phase/amplitude floor is introduced.

Added observation admission uses six constructor payload bounds plus
`512*(n+m+k)` bytes and six constructor work scores plus
`48*n*(n+m)+192*(m+k)`, where k is the selected-port count.
Input, direction and capacity checks precede response allocation. Cancellation
and arithmetic/residual refusal preserve the reusable factor.

Both ordinary and loaded peak/linewidth and coherent-notch parameter queries
now consume the same full response jet for their final second-order observation.
First-order edge queries and existing search/refusal semantics remain.
Focused tests exercise analytic ODE and singular-descriptor oscillators,
ordinary plus selected sources, Maxwell histories, changing source/coupling/
reference, independent heat/storage/flux, exact reflected zeros and reuse.

### Original mechanical directions for complete harmonic response

`LinearMechanicalSystem::prepare_harmonic_parameter_direction` prepares one
complete authored local direction of original M, full C, relaxed K, force map P,
and every Maxwell stiffness, strain projection and relaxation time. The cached
full inverse mass supplies `-M^-1*M_theta*M^-1`; no factorization or model
perturbation is repeated. Immutable complete J/R/Q/G derivatives are borrowed
through `as_harmonic_direction` and reused across frequencies and original
harmonic observations. Root and decay-rate derivative accessors support
physical stress and independent heat recovery.

Authored M/K directions are exactly symmetric; C retains both its symmetric
resistance and skew gyroscopic changes. Signed local derivatives need not be
passive. Original state, port and arm counts stay fixed, and equal-time or
zero-projection arms remain distinct. Each Maxwell coupling
`c=sqrt(k)*b` retains both stiffness and projection contributions. Differentiating
a canonical effort alone does not supply physical stress: the changing sqrt(k)
must also be included by the physical observation owner.

The existing compensated accumulator retains both words through the two
inverse-mass contractions and combined elastic/material contributions. Local
binary scales preserve representable coefficients across extreme coordinate
units. Root/rate slopes avoid premature reciprocal squares. Complete dimension,
payload and work bounds precede allocation, with bounded cancellation and no
partial result. There is no inferred material law, finite-parameter interval,
topology change, fitting derivative or additional passivity certificate.

Focused native tests check independently differentiated oscillator/Maxwell laws,
coupled inertia and gyroscopic damping, changing conjugate ports, equal-time and
initially uncoupled arms, branch reparameterization, weak inverse-mass remainders,
capacity/cancellation/reuse and complete coordinate-unit covariance at 2^+/-400.

## Source-resolved heat in held nonlinear propagation

PreparedNonlinearZoh can retain original ResistanceWitness channels and publish
their integrated positive losses with state and mean output in one transaction.
Each source uses the existing PositiveHeat factor on the complete generator and
the same accepted initial effort Q*x0 + DG(U). Its nonlinear endpoint equation,
physical state, total resistance, supplied work and total-loss acceptance gate
are unchanged. This is not endpoint quadrature or heat inferred from a storage
deficit. The original source rows and their exact represented nullspaces survive.

Channels are read-only observations and need not partition R; their physical
meaning and non-overlap at a thermal boundary belong to the caller. The owner
retains at most the existing 256-channel reference cap, admits complete explicit
byte/work/dimension budgets, and polls cancellation around each bounded cold
positive-integral preparation and warm channel. Warm calls reuse all scratch.
Refusal leaves state, output and channel-heat buffers untouched, including after
a successful nonlinear trial followed by failed source accounting.

Only a quadratic storage with held input gives an exact continuous physical
trajectory. Nonlinear motion and source heat use the original exponential
discrete gradient and require time refinement. Four focused native groups cover
cross-coupled resistance, a 1e-12 history with 5e-25 J heat, independent
same-trajectory quadrature, continuous nonlinear refinement, solver/cancellation
refusal, budget/shape admission and retry. These source tests do not claim full
impact-host or workspace verification.

### Shared original nonlinear resisting-flow evaluation

`NonlinearDissipation::evaluate_into` exposes the existing source-law
evaluation and pointwise conjugate-work admission in caller-owned storage.
It requires complete finite original state/effort vectors and complete
callback writes, returns actual signed `e dot D`, and rejects materially
active resisting flow. Two-word products and sums preserve weak physical
work between opposing strong terms. Equilibrium linearization delegates to
this same owner; the finite-amplitude periodic adapter consumes it directly.
A roundoff-sized negative value is disclosed rather than clipped. This is
neither global nor incremental passivity certification.

`PortHamiltonian::vector_field_with_dissipation_from_effort_into` evaluates
`J e-R e+G u-D` through the existing compensated physical row owner, with one
final rounding and no dense identity map or extra port. It also composes the
full continuous tangent from effort and resisting-flow directions. Complete
J/R/G and argument extents are admitted before slicing, including raw-parts
sources. This allocation-free algebra supplies no additional constitutive
law; external work, native resistance and nonlinear internal work remain
separate accounts.

## Exact linear strain metadata and shared quadratic-strain work

RelaxationStrainMap::zero_constant_linear_strain optionally declares the exact
linear polynomial row b of epsilon(x)=b.x+quadratic(x), with epsilon(0)=0.
It is immutable source algebra, not a finite-difference or trial-state tangent.
The default None retains the previous mapped quadratic split bitwise.
A declared complete finite row adds the same normalized linear Maxwell dyad
and reciprocal mechanical/history cross terms as the original linear branch
owner. Every z²/2 remains, and complete mapped storage is still marked
nonquadratic. All geometric cubic/quartic coupling, stored-stress curvature
and original history-force derivatives remain in the existing implicit owner.
Malformed or unrepresentable row metadata refuses the split.

quadratic_strain_midpoint_energy_remainder factors the original mapped-square
work formula for (scale*epsilon(x)-z)^2/2 into a shared native helper. It uses
the original strain, gradient and constant Hessian, retains the represented
midpoint's rounding, and refuses incomplete/nonfinite arguments or undeclared
quadratic strain. Mapped Maxwell storage delegates to that same arithmetic.
Equilibrium strain storage can use scale one and zero offsets, multiplying
the returned remainder by its actual energy coefficient; no artificial
Maxwell state, constitutive solver or rounded square-root coefficient is
needed. The existing bounded derivative scratch behavior remains.

Nine focused native groups passed with the exact revised pHS sources:
five new groups for tiny cubic work down to 2^-22, rounded midpoints, original
equilibrium coefficients, malformed-input refusal, complete declared-linear
Maxwell matrix/trajectory/work/heat parity and unchanged nonlinear storage/
force/work; the three existing mapped exponential groups; and original
linear-Q bit/energy/force parity. The actual fs-math, fs-la and pHS numerical
owners ran under pinned nightly-2026-07-06, without a substitute solver.
The shared physical support host was not part of that native closure.

### Componentwise nonlinear Maxwell work and coherent material-memory forcing

`RelaxationStorage` supplies a source-owned symmetric discrete-gradient rule
for linear arms and admitted, explicitly globally quadratic strain maps. For
each original arm `e=sqrt(k)*epsilon(x)-z`, the rule adds
`mean(e)*mean(grad(sqrt(k)*epsilon))` to the base effort and `-mean(e)` to its
memory effort. It contracts to the same original branch-energy change. The
base component rule remains intact, so geometric material work does not alter
an independent kinetic effort through a global correction. Its analytic
endpoint action retains prestress curvature and mechanical/history cross terms
when the base action is available. Both linear-inside-mapped and
mapped-inside-linear nesting retain that capability.

Cold preparation may materialize the original analytic gradient/Hessian image
only from the map's explicit globally quadratic declaration, with at most 256
base coordinates and a complete finite symmetric image. An unavailable image,
including an origin outside the source's physical domain, declines the native
cache/rule and preserves the original material callbacks and fallback. Cached
mapped gradients, continuous tangent actions, midpoint remainders and component
actions use bounded scalar contractions without warm scratch allocation; base
and user strain callbacks retain their own allocation obligations. Original
strain evaluation, stored energy, memory state, ports, resistance and the
existing nonexact quadratic split remain authoritative. No polynomial
declaration is inferred from samples. Quadratic strain does not make its
Maxwell energy quadratic or establish convexity/passivity.

The existing `PreparedNonlinearTones` owner consumes this constitutive rule
with coherent constant and affine envelopes, full consistent mass and
nonproportional damping, and independent physical total/channel heat. Its time
integration remains an approximation requiring refinement. Six focused tests
exercise original branch work and analytic endpoint actions, high prestress
with unchanged kinetic effort, generated material overtones, three-level
native refinement against an independent physical ODE including branch heat,
fixed-geometry memory relaxation, duplicate-source cancellation, nested arms,
domain fallback and atomic cancellation. The complete Maxwell dyad supplied
by an explicit zero-constant linear strain row is preserved exactly once in
the quadratic block; a merged-owner regression compares constant/affine state,
output, work and physical heat with the original linear Maxwell owner over
35 relaxation times. Three existing memory-limit tests
preserve the linear and Kelvin-Voigt limits and their work/heat accounting.
General nonquadratic mapped-strain split preparation remains unsupported.


### Nonpolynomial original strain under coherent harmonic driving

`RelaxationStrainMap::discrete_gradient_rule` optionally supplies a symmetric
`RelaxationStrainDiscreteGradient` of the ORIGINAL scalar strain. The existing
Maxwell storage composes its work as mean(sqrt(k)*epsilon-z) times that strain
rule, with the reciprocal original memory effort. Independent base kinetic
coordinates remain unchanged. The endpoint action includes both the change
of material stress and the derivative of the actual scalar rule; the continuous
tangent still includes prestress curvature and every memory cross term. A
missing endpoint action retains the existing bounded Newton probing path.
Incomplete/nonfinite writes refuse; a polynomial is never inferred from samples.

These maps retain the declared base quadratic block plus each z²/2 block for
existing coherent constant/affine exponential discrete-gradient stepping.
They remain nonexact quadratic splits: all nonpolynomial geometry and memory
coupling stays in the original implicit storage. No sampled local stiffness
or effective damping replaces it. Four original-prefix vectors are prepared
once and reused across general arms for gradients, continuous tangents and
component work/actions; source callbacks retain their own resource behavior.
Existing quadratic images and exact declared linear Maxwell dyads are unchanged.
Maps without an explicit scalar work law retain their previous fallback.

`LogarithmicStrainMap` supplies epsilon=ln(reference_stretch+projection.x),
its original gradient/Hessian, symmetric strain divided difference and exact
analytic endpoint action. Positive stretch is required; projection units must
make stretch dimensionless. Near-coincident stretches use analytic normalized
series, and an independent original strain remainder retains small geometric
work beside prestress. It does not derive energy change from the update or
port/loss account. The native scalar map has no warm allocations. This is not
a tensor finite-strain material model or authority for a material's strain range.

Four G0/G1/G3 tests pass natively: original component work and both tangents;
near-coincident stretches and geometric-unit rescaling over 1e-100 to 1e100;
constant/affine coherent drive with separate viscous/Maxwell heat and 24/48/96
step convergence against independently written 8192/16384-step original ODEs;
and fixed-extension exact memory decay over 20 relaxation times, invalid
stretch, cancellation and atomic output. Six existing mapped-material tests
also pass. Only the quadratic propagation is exact; nonlinear temporal error
still needs refinement. No measured material/instrument fidelity is claimed.

### Complete loaded-wave frequency curvature with three solves

`ScatteringFactor::response_with_frequency_curvature` reuses one closed
factor for the original state and its first two angular-frequency derivatives.
Authored coherent source jets retain incident-wave and ordinary-input amplitude
and phase dispersion. Every descriptor constraint and material-memory state
survives; positive wave references are constant in frequency. Actual inputs,
physical outputs, incident/outgoing waves and independent wave/conjugate-work
balances include all three orders. Boundary feedback never becomes internal
material heat. A linearized nonlinear image retains signed incremental-work
semantics rather than asserting global passivity.

The original unclosed second-order equations are audited with the recovered
physical inputs. The existing five-order parameter response shares this same
second-frequency solve. Curvature performs three state solves, without a dummy
parameter direction or extra factorization, and admits its own lower resource
bound before allocation. With n original states, m ports and k selected wave
ports, the added payload bound is
`3*(8*n*k+256*k+64*m)+256*(n+m+k)` bytes; work is
`3*(2*n*n*(k+1)+n*m+k*k+32*m)+24*n*(n+m)+96*(m+k)`.
Native curvature admission also applies. Cancellation, invalid source jets,
original-row failure or insufficient capacity returns no partial response and
leaves the factor reusable. These backward checks do not certify forward
accuracy near a poorly conditioned response.


### Original nonlinear-loss parameter work and complete physical directions

`NonlinearDissipation::prepare_parameter_direction` binds a signed explicit
partial D_p(x,e) at fixed original state and effort. A missing explicit partial
means the constitutive law is held fixed; the complete effort chain D_e*e_p
still enters. `PreparedDissipationParameterDirection::evaluate` uses the
original pointwise e dot D admission and original tangent callback with a zero
independent state direction. All memory coordinates remain. It returns borrowed
original flow, effort-chain and direct-flow images plus independently contracted
power and power derivative e_p dot D + e dot(D_e e_p + D_p). Neither parameter
work nor incremental slopes are constrained to be nonnegative.

Preparation retains four n-vectors, respects the native harmonic dimension cap
and requires one permitted original tangent action per query. Warm owner calls
allocate nothing; callbacks retain their own resource behavior. Incomplete or
nonfinite original flow, tangent or parameter output refuses. Cancellation
returns no evaluation and permits reuse. No numerical differentiation or
one-sided corner representative is substituted.

`PreparedPhsParameterDirection::vector_field_with_dissipation_from_effort_into`
contracts (J-R)e_p+(J_p-R_p)e+G_p*u+G*u_p-D_e*e_p-D_p using the SAME compensated
row owner as the ordinary physical direction. The two loss contributions remain
separate until final rounding, retaining weak motion when large physical terms
oppose them. The previous no-D operation keeps its original arithmetic.

Four G0/G1 tests pass natively: simultaneous physical matrices/drive/effort and
constitutive parameter changes against independently perturbed source equations;
fixed-law effort chains and signed heat derivatives; weak unit-sized flow/work
beside opposing 2^54 contributions; and incomplete source actions, action limits,
active-loss refusal, cancellation and reuse. These are local smooth parameter
derivatives; they do not establish global material validity or physical
admissibility of a finite parameter update.

### Source-owned Hamiltonian evaluation roundoff

`Storage::energy_evaluation_error_bound_j(state) -> Option<f64>` optionally
declares an absolute error bound [J] for evaluating the original Hamiltonian at
that state. The source computes it from its arithmetic and absolute stored-term
magnitudes, including any energy datum or internally cancelling terms. It is
independent of an observed balance defect, supplied work and solver residual.
A declared bound must be finite and nonnegative; the consumer validates it.
`None` supplies no additional allowance beyond the consumer's ordinary
arithmetic bound. Owners whose internal terms cancel must declare a sufficient
bound when their endpoint evaluations are audited. Other composed storage laws
must own the bound for their complete evaluation; a child bound alone does not
certify added terms or arithmetic.

`PortHamiltonian::energy_evaluation_error_bound_j` forwards the capability
unchanged. `share_storage` retains it on both immutable handles. This capability
does not change the Hamiltonian, native constitutive energy difference, step
equation, heat or physical balance admission. Component adapters may add the
two endpoint bounds to their receipt's evaluation allowance; they must not use
them to admit unphysical generation as numerical loss. The regression source in
`fs-system/tests/phs.rs` covers a shifted scalar quadratic whose rounded endpoint
subtraction loses 0.5 J, preservation through shared storage, invalid bounds at
either endpoint and overflow of their combined allowance.

### Controlled exact ZOH and original physical-heat input derivatives

`PreparedExactZoh::new_controlled` and `new_owned_controlled` retain the
original complete quadratic owner, fixed duration, split admission and dense
capacity limits. They call the existing controlled quadratic-flow preparation.
Cancellation polls additionally bracket the original split and positive-heat
construction and occur between mean-output rows. The split, storage callbacks
and one complete positive-heat construction remain bounded atomic operations;
the new wrappers do not promise interruption inside them or hard real time.
They return `PreparedStepError::Cancelled` without publishing a partial cache.
Existing constructors use the same arithmetic with cancellation disabled.

`step_with_workspace_into_controlled` evaluates the original exact transition,
retained port integrals, independent positive heat and physical balance gate.
It polls around the bounded matrix-vector/work, heat and energy-admission
blocks and before publishing both caller buffers. Refusal or cancellation
leaves both outputs unchanged and reusable scratch may serve another state,
input or admitted duration with the same complete state/port dimensions.
The original unpolled APIs retain their numerical behavior and error types.

`heat_input_gradient_into_controlled` returns that same physical resistance
heat and fills every derivative with respect to the original held inputs, at
fixed initial state and duration. It differentiates the retained positive
factor directly: for `D = ||L z||²`, `dD = 2 (L z)^T (L dz)`. Initial loss
effort is fixed; only the original force-imbalance block varies, through
`forward * G[:,p] / rate`. No expanded heat matrix, finite difference,
equilibrium subtraction, new trajectory or energy deficit supplies the
derivative. The native weak-loss coordinates and all original input columns
remain. Zero duration or identically zero resistance gives exact zero heat
and derivative. Nonfinite or unrepresentable contractions refuse.

The derivative reuses existing workspace arrays, allocating nothing on warm
calls when original storage callbacks do not allocate. Polls bracket native
heat evaluation and occur per derivative column and factor row. Public gradient
output changes only after the final cancellation check. It is a source
observation; consumers still run the native step's independent physical and
source-support admission for the trajectory they linearize. Together with
`average_output_map`, it supplies the complete heat-bearing port tangent.
That complete map is generally nonlinear even though its trajectory is exact
for the retained held-input linear system.

`PreparedExactZoh::port_work_magnitude(workspace, input)` is an immutable view of the
retained two-word port-integral magnitudes before opposing works cancel. Call
the method on the same owner immediately after its successful step with the
same input, before reusing the workspace for another owner or duration. Layout
and finiteness are checked; scratch stores no physical history or provenance.
This magnitude can scale arithmetic allowance for native-integral/mean-output
wire conversion; it is neither an integration-error bound nor permission to
weaken the original physical balance gate.

Six regressions in `tests/prepared_exact_tangent.rs` cover independent scalar
two-port exponential state, work, heat and every input derivative; analytic
oscillator heat and derivatives for 1e-10 motion about force-supported silence;
coupled storage and off-diagonal resistance; exact zero-duration/loss limits;
all exposed cancellation boundaries and atomic refusal/reuse; and cancellation
requested inside original storage callbacks. Compilation and native execution
remain separate validation requirements.

## Identity words of a storage and of a system

`Storage::identity_words(&self, words) -> bool` is a provided method, false by
default. A storage appends the bits of everything it is and returns true only
if two storages with the same words return the same value from every method
of the trait. The words start with one that names the kind of storage, so
that no two kinds write the same words. `QuadraticStorage` implements it: its
kind, its size and every entry of `Q` (its sparsity pattern follows from
`Q`). The shared handle that `PortHamiltonian::share_storage` puts in a
storage's place forwards it: its own kind, then the shared storage's words,
or nothing and false. A handle has a kind of its own because it is not the
storage in every method (it leaves `coordinate_scale` at the default), and it
must forward the method because fs-system's exact owner shares its system's
storage when it is built: before the handle did, no owner's system could
name itself, which the first run of the owner's tests showed. Every other
storage of this crate keeps the default: the six others of `lib.rs`
(`SeparableStorage`, `SumStorage`, `RelaxationStorage`,
`DifferentialStorage`, `ReducedStorage`, `DuffingStorage`), the two that
`linear_exact` puts around a borrowed storage (`MatchedStorage`,
`Remainder`), `harmonic`'s `LocalQuadratic` and the eight circuit storages.
So does a storage defined elsewhere until its author says otherwise. Of
these, the sum, the relaxation, the differential and the reduced storage and
the two of `linear_exact` hold another storage and do not forward the
method, so a system on one of them has no words. A wrapper that forwards its
methods to another storage has no identity until it forwards this one too.
An exact quadratic part does not make a storage nameable: it may still shift
its energy by a constant or declare its own evaluation error bound.

`PortHamiltonian::identity_words(&self, words) -> bool` appends the two
dimensions, every entry of `J`, `R` and `G`, the storage's words, and the
resistance witness as a tag and then its matrix and its root, each run of
entries behind its count. It returns false, appending nothing, for a storage
that returns false: words for part of a system would name two systems alike.
The system, the quadratic storage and the witness are each written out by a
pattern with no rest, so a new field does not compile until it is bound or
named as left out. A caller uses the words to tell one system from another;
fs-system's exact owner does, for the identity of a durable snapshot.

Two unit tests in `lib.rs`, module `system_identity`. The first (claims
written before the first run): the words are equal for a system built again
and different for another entry of `J`, of `R`, of `G` or of `Q`, a second
port, another state count and a resistance witness; a Duffing oscillator,
with a cubic term and with none, returns false and writes nothing, and so
does a shared handle on it. The second (claims written after the first run
had shown the gap above): a system that shares its storage, and the copy it
shares it with, have the same words; they are not the bare system's; and
they follow `Q`. The three items are additions: no other line of `lib.rs`
or of `prepared/port_load.rs` changed with them.

## Descriptor MNA with structural index and PO-12 impulse honesty (`circuit::descriptor_mna`)

`circuit::descriptor_mna` (`#![forbid(unsafe_code)]`, `frankensim-ext-circuit-descriptor-mna-htfy`,
`e4.descriptor_mna`) adds exact integer incidence (`IncidenceMatrix`, `KclKvlTellegenReceipt`),
graph-theoretic structural DAE index and rank analysis (`analyze_structural_index`:
`Index0Ode`, `Index1RegularDae`, `Index2Constrained { cap_v_loops, ind_i_cutsets }`,
`SingularOrInconsistent`), PO-12 topology-aware distributional impulse projection
(`project_switch_transition`, `ImpulseTransitionReceipt`, `ImpulsePolicy::{AdmitDistributionalWithReceipt, RefuseImpulse}`),
consistent initialization (`verify_consistent_initial_state`), energy-conserving implicit-midpoint
MNA stepping (`step_mna_implicit_midpoint`), certified ideal-diode complementarity event
commutation with bounded Zeno/chatter refusal and `ModeLedger` replay (`advance_hybrid_diode_step`),
and regularized parasitic export to `fs_phs::circuit::CircuitDae` (`export_regularized_dirac_phs`).
Event-time bracketing explicitly declares `event_time_certifies_post_switch_well_posedness = false`;
post-switch well-posedness and energy defects are audited independently by `project_switch_transition`.
No claim: mutual magnetic couplings across ideal-switch impulse graphs and multi-terminal nonlinear
controlled sources remain outside this linear/ideal-switch lane.

## Power semiconductor devices and three-lane converters (`circuit::power_devices`)

`circuit::power_devices` (`#![forbid(unsafe_code)]`, `frankensim-ext-power-devices-e0cr`,
`e4.power_devices`) adds temperature-dependent semiconductor cards (`PowerDeviceCard` for
`SiMosfet`, `SiCMosfet`, `GaNHemt`, `Igbt`, `FastRecoveryDiode`) with explicit junction-temperature
validity envelopes and safe-operating-area checks (including stray-bus-inductance turn-off
overshoot `V_dc + L_bus * di/dt <= V_max`), PO-2 anti-double-counting loss reconciliation
(`reconcile_converter_losses_po2` refusing simultaneous circuit-resolved switching dissipation and
switching loss maps), exact 6-sector SVPWM (`svpwm_phase_duties`), half-bridge dead-time voltage
distortion (`dead_time_voltage_error_v`), and three unified converter lanes (`AveragedStateSpace`,
`CycleAveragedLoss`, `SwitchedPwm`) over buck, boost, and 3-phase two-level SVPWM inverters with
quantified inter-lane discrepancies (`quantify_inter_lane_discrepancy`).
No claim: sub-nanosecond electromagnetic gate-drive ringing, multi-chip thermal cross-heating,
and EMI common-mode spectra remain outside this converter lane.


