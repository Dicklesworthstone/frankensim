# fs-duct — Contract

## Pressure transfer on a uniform frequency grid

`reflectance::ReflectionPlan` converts finite harmonic transfer samples
(`exp(-iωt)`) to a real circular impulse response. All channels on a grid
share one FFT plan and window. Each channel overwrites all frequency bins.
The static response passes unchanged, the remaining bins are conjugated
before windowing and only the real Nyquist component contributes.
The plan rejects mismatched grids and requires a power-of-two transform
of 2 through 1,048,576 samples. It does not infer propagation delay, choose
a taper or certify convergence, causality or passivity. The reflection
tests in `dg_scattering_reflection` exercise a delayed pressure impulse
and compare reused channels to an independent one-shot transform.

## Reservoir feed and commanded pressure (`live_duct`)

`MatchedRestriction` connects a duct inlet to a restriction of effective
area A and a matched continuation. A positive pressure command D draws
flow Q out of the duct. For density ρ and wave speed c, the steady loss is
R Q |Q| with R = ρ/(2 A²), the mean flow is U = sign(D) √(|D|/R), and
Z = ρ c/A. The inlet midpoint pressure p and outward flow satisfy
p + D + s = R Q |Q| + Z (Q − U). The caller can supply an additional
pressure s in Pa once per substep from U in m³/s. The restriction
dissipates R |Q|³ on either flow direction. Commands and external sources
can supply work. This quasi-steady model assumes a prescribed effective
area and does not predict choking, discharge coefficients or turbulence.

`BranchedDuct::from_profile` takes nodal areas in m², one gas and a
termination. It uses the underlying grid's eight-cell minimum, last-area
extension and 1 mm² area floor. The axial Courant number must be below
one on the actual grid. `MatchedRestriction::interval` samples a pressure
ramp on a half-open interval and returns outward *far-end* flow averaged
over the declared substeps. Discard state after a failed step or partial
interval. G1/G3 check the implicit equation and dissipation on a pneumatic
pulse and the reversal of draw and propagated flow under injection.

`SupplyLine` connects a straight viscothermal pipe and optional blind
pocket to a common junction. Its opposite end uses the unflanged
radiation impedance. Read the pressure perturbation in Pa, then supply
the simultaneous interval-mean demands in m³/s. Positive flow leaves
the junction. The input sum uses slice order. An optional passive
shunt of admittance Y in m³/(s Pa) sees the same midpoint pressure p
as the demands. For Q = Σq + Yp and p = p_free − ZQ the total draw is
(Σq + Yp_free)/(1 + YZ). No lagged shunt current is stored. A nonfinite
draw or invalid Y is refused before advancing. Discard the line after
an internal nonfinite solution. The main line has 8–512 cells and
Courant number below 0.9.

Both checked line constructors also test the lossless axial time step
on the actual cell volumes and edge inertances, including the two pocket
cells when present. For compliance C, incidence B and inertance L, they
require positive tridiagonal pivots of 4 C/Δt − Δt B L⁻¹ Bᵀ. This catches
short pockets and local pressure modes at abrupt changes of area. G3
checks refusal and time refinement of a 40:1 constriction and a 4 mm
blind pocket. This screen covers the axial chain only. Radiation, wall
dynamics, lateral branches and external feedback need separate checks.

`StagedValve` samples a two-stage opening and a linear closure in
seconds. Reversals retain the current nominal pressure. External
supply fluctuations in Pa are gated by the commanded fraction and
do not change the next command. This describes a prescribed regulator
trajectory. It does not predict moving valve inertia or a flow curve.
G1 checks the shunt equation and dissipation as a compressor and tool
exchange roles. G3 checks repeated commands, reversal and isolation.

## Moving walls on a vented pressure line (`live_duct`)

`BranchedDuct::elastic_midpoint` uses each cell's own midpoint pressure for
work on its walls. In a side port the barrel and covered fraction of the
end plate share that pressure with the inlet and nonlinear outlet. In a
blind pocket both rings move, and the far cell also drives the end plate.
Their swept volumes enter the gas equation together, including the scaling
of the pocket's thermal memory. Axial transport remains staggered. The pocket
requires a Courant number below one on its two axial cells.

G0 checks swept volume and pressure work on a pulse for three valve openings
and the simultaneous wall and branch flows at the junction. This local check
does not establish stability of every network or include axial shell waves,
plate radiation or valve mechanics. The original split `elastic` path remains
available for existing descriptions.

## Radial flow below a moving disk (`live_duct`)

`BranchedDuct::set_vent_covers` adds an optional low-frequency series
inertance to the existing side cells. Examples include a pneumatic relief
valve, a muffler bypass and a lift damper in a ventilation duct. The fixed
port radius b, annular land width and disk radius are in metres. The
input F is exposed curtain area divided by πb², capped at 1. A parallel
disk giving that area would stand h = Fb/2 above the rim.

Use the length correction L from Dalmont & Nederveen (2001), Eq. 48,
reproduced in [Lefebvre, Eq. 1.3.35](https://www.researchgate.net/publication/50279126_Computational_acoustic_methods_for_the_design_of_woodwind_instruments).
The exterior mass coefficient is ρ[L(h) − L(b/2)]/(πb²). Subtracting
the equal-area value is a modelling choice because F carries no height
information above that point. The fully open boundary is unchanged.
Below the existing closure threshold the branch seals and discards its
outlet motion. The underlying formula assumes a rigid parallel disk.
Short ports, tilted soft covers, asymmetric gaps and the thin viscous
layer in a narrow gap lack experimental qualification here.

G1 `g1_valve_pulse_load_and_momentum` checks the fully open pulse against
the uncovered port, a tabulated added length, momentum on narrowing,
flow on widening and the sealed limit. Only the mass exchange is passive
by this argument. It supplies no bound for the complete excited duct.

## Physical resistance source rows on `DgContinuous`

`DgContinuous::resistance_source_rows` exports the exact row-major physical
positive-square dissipation rows `W` (`W^T W = -sym(L)`) covering boundary
characteristic absorption, uniform and spatial viscothermal wall memory,
compliant-wall viscous and Maxwell relaxation loss, molecular gas thermal and
reservoir relaxation, and porous diffusive loss. Coupled PHS consumers pass
these rows directly to `fs_phs::ResistanceWitness::try_from_source_rows` so
rank-deficient diffusion arms retain their exact zero nullspace without
eigensolving `-sym(L)`. Verified in
`crates/fs-duct/src/dg/continuous/tests.rs`.

## Thermoviscous propagation through actual annular passages

`fluid::annular::AnnularSection` retains the original concentric inner/outer
radii and every declared logarithmic radial P1 coordinate. Exact area-weighted
mass and stiffness integrals resolve cylindrical momentum and thermal
diffusion with both rigid no-slip/isothermal walls. The section mean follows
the actual annular measure; an equal-area cylinder or hydraulic-radius loss
law is not substituted. A zero inner radius belongs to the existing circular
owner because an axis is not a no-slip wall.

Each frequency queries one coherent original `ThermoviscousFluid` snapshot.
Separate viscosity and heat diffusion use the native complex tridiagonal
owner in O(N) work and storage; thermal work is absent exactly when Cp=Cv.
Well-scaled velocity or complementary wall fields retain weak fractions, and
compensated area integration produces the native `SegmentWave` and stable
finite-length `TwoPort` in exp(-i omega t). Actual-area impedance, scattering
composition, loads and pressure/volume-flow propagation remain native.

Caller-declared transverse phase, radial cell diffusion phase, backward/work
residual and payload bounds are enforced, alongside the hard 4096-element
limit and cancellation checkpoints. The conservative plane-pressure envelope
uses the actual outer radius and both lossless and complex propagation
wavenumbers. The residuals establish discrete solve and work consistency;
they do not certify radial discretization or full three-dimensional error.
Radial refinement and the low-reduced-frequency model remain independent
admission axes.

Scope is fixed, concentric, fully developed linear Newtonian continuum
acoustics. End fields, eccentricity, slip, mean flow, moving walls, bulk
viscosity and axial heat diffusion require their own physical owners. The
five groups in `tests/annular_thermoviscous.rs` cover exact annular Poiseuille
and isothermal limits, radial refinement against an independent primitive
ODE, slit and slowly vanishing inner-wall limits, original scattering power
and long-duct composition, and material/geometry/budget/cancellation refusals.

### Resolved annular fields and physical acoustic dissipation

`AnnularSection::prepare_fields` retains those SAME radial diffusion solutions
and the original material owner. Its averaged `AnnularWave` keeps the existing
arithmetic. For coherent peak pressure/volume-flow amplitudes at that frequency,
`field_in_cell` returns the original P1 axial velocity and radial gradient,
the pressure-normalized thermal response, and separate positive shear and
heat-conduction dissipation densities. Both stationary walls have exact zero
velocity and excess temperature. The complementary wall solution remains
available for gradients even where the core velocity has rounded to uniform.

Each complete radial ring and the whole cross section expose irreversible
power per unit axial length. Actual `2*pi*r*dr` integration of the gradients
supplies these channels, independently of boundary-power subtraction. The
thermal weight `(Cp/Cv-1)*D_t/(2*K_s)` follows from the original thermodynamic
compressibility identity, so an admitted liquid uses its own calorics and
transport. Cp=Cv gives exact zero thermal coupling. Actual excess temperature
in kelvin is exposed for `GasState`, using its original `1/(rho*Cp)` pressure
derivative; a general fluid's expansion sign or temperature is not guessed.

Preparation is O(radial cells), retains at most two original solution vectors
within the existing payload cap, and polls at solve boundaries and every 64
cells. Subsequent field, ring and total-section queries use constant work
without allocation or another material query. The axial owner supplies the
local amplitudes; these local W/m values are not finite-length heat integrals
or an inferred wall/fluid heat partition. Original geometry, continuum,
uniform-pressure and frequency limits remain. Molecular relaxation, radial
velocity and axial-gradient/bulk dissipation are not added by this ordinary
field view; molecular preparation below retains its original reservoirs.
`tests/annular_fields.rs` checks independent annular Poiseuille/temperature
limits and h refinement, physical volume-flow recovery, both heat mechanisms
against the local coherent-wave power gradient, Cp=Cv, source retention,
one-query reuse, invalid fields, budget admission and cancellation.

### Finite coherent annular fields and thermal-cell integrals

`PreparedAnnularFields::prepare_excitation` connects these retained radial
fields to the original stable finite-length two-port. Both incident pressure
waves combine coherently; the actual pressure, volume flow, local velocity and
temperature retain their standing-wave pattern. Forward and backward waves
are anchored at opposite faces, so opaque passages use only decaying
exponentials. The shared `compose::TwoPortPower` boundary account also remains
the original porous-layer/stack account through its `PorousLayerPower` name.

`dissipation_between` integrates the original radial shear and heat-conduction
forms over an axial interval; `cell_dissipation_between` restricts that volume
to one original radial ring. The shared positive two-wave integral retains
interference and the cubic heat near pressure/velocity nodes in very short
cells. Each query performs constant work without allocations, material
queries, acoustic solves or axial quadrature. Radial and axial partitions sum
to the original whole-segment acoustic loss. These watts already include the
original volume measure and peak-to-mean scaling. Viscous work is direct
caloric heating; the Fourier channel is thermal availability loss (T0 times
conductive entropy production), not another local caloric source. The signed
boundary-power balance is an independent diagnostic, not a heat source.
No mean heat transport, wall/fluid heat partition or temperature feedback is
inferred.

The original fully developed, plane-pressure and radial-resolution envelope
still applies. `tests/annular_excitation.rs` compares physical radial viscous
and thermal gradients with an independent axial quadrature, checks original
face fields and partitioned power, resolves subwavelength node heat, covers
opaque two-sided propagation and reversal, and verifies one-query source
reuse, zero thermal coupling and physical-domain refusals.

### Molecular temperature fields and coherent finite-volume absorption

`AnnularSection::prepare_molecular_fields[_controlled]` retains the original
`RelaxationState`, its evaluated complex Cp, and the SAME radial solutions as
`evaluate_molecular`. Both molecular propagation and observation use one
complex-Cp energy equation with the actual inner and outer isothermal walls.
No equilibrium thermal shunt, bulk viscosity, Stokes–Kirchhoff correction or
separately fitted molecular attenuation is added. Empty reservoir lists reuse
the original constant-Cp field preparation and arithmetic exactly.

In the native exp(-i omega t) convention the physical temperature is
`T'=p*conj(h_t)/(rho*Cp)`. Three separate positive channels are exposed:
`mu*|du/dr|²/2`, `conductivity*|grad T'|²/(2*T0)`, and
`rho*omega*Im(Cp)*|T'|²/(2*T0)`. The last expression is the original sum of
reservoir temperature-difference losses, not an attenuation-to-heat conversion.
Fourier and molecular values describe acoustic availability loss; they do not
by themselves establish local caloric deposition or a second-order thermal
transport model. Viscous heating remains separately identifiable.

The molecular ring integral uses the same exact weighted P1 element mass as
the radial diffusion assembly, including the off-diagonal term. It evaluates
a positive factorization instead of squaring a midpoint or averaged
temperature. The existing `AnnularExcitation` integrates all three channels
over finite axial intervals, retaining coherent pressure nodes and stable
opaque propagation. Its original total-loss accessors include the new
molecular channel; the old channels retain their meanings. Observation
allocates nothing and performs no new material query, reservoir sum, radial
solve or axial quadrature. The original geometry, source, phase, payload,
mesh-resolution and cancellation admission remain in force.

`tests/annular_molecular_fields.rs` checks source/wave identity, independent
reservoir-temperature and Fourier-gradient loss forms with physical radial
quadrature, coherent axial integration and partitions, cubic molecular loss
at pressure nodes, opaque segments, exact empty-reservoir reduction,
isothermal suppression, fast/frozen reservoir limits, and native refusals.

### Finite thermal storage and heat transfer at annular walls

`AnnularSection::prepare_thermal_wall_fields[_controlled]` binds an original
gas to independent inner and outer thermal boundaries. The molecular
counterpart uses the original `RelaxationState::caloric_response` in the same
energy equation. The boundary is explicitly isothermal, adiabatic, or a
finite areal heat capacity `C_A` with conductance `G` to the unchanged
background bath. Perfect local gas/wall thermal contact gives
`q_out=(G-i*omega*C_A)*T_wall` in the native convention. Gas conduction is
resolved by the original radial operator, so no guessed gas-film distance,
second thermal shunt, fitted molecular loss or extra bulk viscosity is added.

Both boundary temperatures are retained in the SAME weighted radial P1
mass/stiffness matrix and native complex tridiagonal solve. Wall capacity
adds reversible storage; wall conductance adds positive bath exchange.
Insulated walls preserve the exact uniform thermal field, while mechanical
walls remain no-slip. The prepared result exposes the native wave and
finite-length `TwoPort`, local gas velocity/temperature and gradients,
wall temperature, outward fluid-to-wall heat flux, bath heat flux, and
cycle-mean wall thermal storage. Isothermal flux uses the original weak
boundary reaction, without substituting an adjacent-cell gradient.

Analytic positive P1 integrals separate shear, fluid Fourier availability
loss, original molecular availability loss and each wall's bath-exchange
availability loss. Their sum is checked independently against the acoustic
pressure/flow shunt and series work. Wall storage is
`2*pi*r*C_A*|T_wall|²/(4*T0)` per axial metre and contributes no dissipative
power. Fourier, molecular and bath-exchange acoustic losses are not
automatically caloric deposition or a prediction of mean thermal transport.

Preparation is O(N); cell, wall and whole-section queries are O(1), allocate
nothing and perform no material evaluation or new solve. The existing
`AnnularAdmission` requires at least `320*(elements+1)+4096` payload bytes
for this path. Polls occur every 64 cells and around the bounded native solve
of at most 4097 nodes. Original transverse-phase, cell-diffusion-phase and
residual admissions remain; radial refinement is the spatial accuracy axis.

Finite wall coefficients are explicit boundary data with no inferred material
authority. The one-temperature wall requires a justified lumped-capacity
domain; through-thickness or axial solid conduction, contact resistance,
thermoelastic motion, radiation and evolving background temperatures remain
outside this boundary model. The original linear continuum, fully developed,
plane-pressure annular assumptions also remain.

`tests/annular_thermal_walls.rs` compares finite and mixed thermal boundaries
with independent dimensional radial ODE integration on a three-rung P1 mesh
ladder; recovers isothermal and insulated limits; tests shared gas/wall
capacity, oscillatory heat-flux/storage identities, separate positive-channel
power balance and physical-volume quadrature; and checks material binding,
payload, invalid coefficients and bounded cancellation. Manufactured
reservoir data establish numerical constitutive checks, not measured accuracy.

### Finite-thickness source-bound solid conduction at annular walls

`fluid::annular::thermal_wall::conduction` resolves the radial temperature
field inside an actual hollow cylindrical solid shell. An `AnnularSection`
and `PreparedThermalTransport` prepare one reusable
`PreparedRadialThermalWall` at explicitly supplied background temperature,
positive angular frequency, gas-contact face and opposite-face bath. Density,
the selected constrained specific heat, and radial conductivity come from one
original source-path evaluation; its identity and receipts remain borrowed
from that source. No material constants, heat-capacity constraint, isotropy,
contact resistance or environmental conductance are inferred.

The solid obeys `C_vol*dT/dt=k*Laplacian(T)` around uniform equilibrium.
It reuses the SAME exact area-weighted radial P1 mass/stiffness geometry and
native complex tridiagonal owner as the annular gas. The gas may contact
either shell face. The other face is explicitly isothermal, insulated or
coupled to the unchanged background bath through a nonnegative conductance
per physical bath-face area. Gas/solid contact is perfect, so interface
temperature and heat flux are shared; inner and outer wall flux orientations
and their unequal physical perimeters are retained.

For a unit interface temperature, positive solid Fourier and bath-exchange
forms give the real interface admittance; the original positive heat-capacity
mass form gives its native negative imaginary part. This discrete Green
identity avoids recovering small dissipative work by subtracting nearly
equal boundary fluxes. The result is checked independently against the
original weak interface reaction and the complex integrated heat balance.
Isothermal bath flux also uses the weak reaction. Local fields expose
temperature, radial temperature gradient and signed Fourier flux. Analytic
P1 integrals and physical-volume queries distinguish solid conduction loss
`integral(k*|grad T|²)/(2*T0)`, external bath loss
`G*P_bath*|T_bath|²/(2*T0)`, and cycle-mean reversible thermal storage
`integral(C_vol*|T|²)/(4*T0)`, per axial metre. Oscillatory heat flow is not
identified with acoustic availability loss or mean caloric deposition.

`AnnularSection::prepare_conjugate_wall_fields[_controlled]` and its
`prepare_molecular_conjugate_wall_fields[_controlled]` counterpart combine
each resolved solid or original explicit boundary with the existing
`PreparedAnnularThermalWalls` gas solve. The exact same-frequency condensed
admittance enters that owner once; the original molecular Cp is unchanged.
The equivalent single-frequency boundary coefficients stay private.
Public queries return separate gas shear, gas Fourier, molecular, solid
Fourier and actual bath-exchange losses, solid storage and local gas/solid
fields, alongside the original wave and finite-length `TwoPort`.
Incompatible contact orientation, interface radius, frequency or background
temperature refuses instead of silently reusing another state's response.

Solid preparation is O(N); local, face and integrated queries are O(1)
without allocation, source evaluation or another solve. The explicit solid
admission bounds cell width times `sqrt(omega/alpha)` in (0,1], solve/reaction/
heat-balance residuals, and at least `320*(elements+1)+4096` numerical payload
bytes including original geometry and native solve scratch. The gas and
retained solid/material owners have separately declared budgets. Cancellation
polls precede source evaluation and allocation, occur every 64 nodes and
surround the native tile of at most 4097 nodes. Mesh refinement remains the
spatial accuracy axis; residual checks do not certify continuum/model error.

The new owner removes the lumped-temperature restriction for homogeneous
radial solid shells in the original linear, fully developed, plane-pressure
annular acoustic domain. It does not infer axial solid conduction, an axis
condition at zero radius, material layering, thermal contact resistance,
phase evolution, thermal expansion, moving walls or an evolving bath.
The background and sufficiently small perturbation must remain in the
original source material's valid regime.

`tests/annular_conductive_walls.rs` checks the logarithmic cylindrical
resistance with both contact orientations and mesh convergence, an independent
dimensional coupled gas/solid ODE solution with molecular relaxation, physical
solid-volume quadrature, complex heat conservation, separate positive
channels against original acoustic work, the area-correct thin-wall and
semi-infinite effusivity limits, empty-reservoir/original-boundary parity,
source binding, state mismatches, budgets and early/late cancellation.
The material fixtures are explicitly synthetic; these establish numerical
and constitutive checks, not experimental material qualification.

## Purpose and layer

Layer L3 (FLUX). 1D viscothermal duct/horn acoustics
(bead frankensim-fsim-duct-acoustics-zdmm1): transfer matrices over
cylinder/cone segment chains with Zwikker–Kosten wide-tube losses,
low-`ka` radiation terminations, and input impedance. Generic by
doctrine: instrument bores, mufflers, HVAC runs and waveguides are the
same object, and every medium property derives from
its `fs_material` gas owner or shared fluid acoustic/thermoviscous interface
— no hardcoded air.

### Shared gas and liquid pressure-wave propagation

`fluid::{segment_wave,duct_chain,input_impedance_load}` consumes the original
`fs_material::fluid_acoustics::FluidAcoustics` owner. Density and adiabatic
sound speed are evaluated together once per chain; no ideal-gas caloric law or
invented liquid transport coefficients are required. The existing gas
`LossModel::Lossless` delegates to the same wave-coefficient owner, after its
original complete gas-coherence admission. Sourced liquid water, IF97 fluids
and resolved real gases therefore reach actual pipe impedance and transmitted
pressure/volume flow through the same acoustic interface as ideal mixtures.

The fluid path reuses the exact cylinder/cone wave bases, the original stable
scattering composer, and the same fourth-order Magnus profile integrator.
Rigid, lossless, uniform-fluid cones use one exact spherical-wave block.
Compliant or thermoviscous cones use explicit `ConeSlices`; profiles retain
their authored Riccati steps.
`WallModel::{Pin,Law}` supplies local storage/loss at the actual radius and
surface slope. Thus fluid bulk compressibility and a source-owned wall law
act through one pressure/volume-flow equation, rather than an output filter.
The terminal load is explicit in Pa s/m3 and may come from the material-driven
BEM owner or a supported tabulated load. `None` closes the end; zero releases
pressure. A rigid cap retains its physical pressure transfer and zero flow.

`fluid::{input_reflection_load,input_reflection_load_with_loss}` returns the
same material chain's direct input wave reflection, in its positive real inlet
reference. `input_reflection_boundary` shares one original thermoviscous
snapshot with the selected radiation, porous or other native terminal owner.
No complete-duct impedance is formed, so a lossless pressure antinode remains
a finite reflection even when its input pressure/flow ratio is singular.
`InputReflection::referenced_to` changes the real numerical reference without
passing through that pole. This does not change the original complex fluid or
wall impedance. The existing condition and work limits still apply, and
`compose_chain_reflection_controlled` polls cancellation during composition
and the load-to-input recurrence.

The original material error is retained as `FluidDuctError::Material`; native
geometry, wall, conditioning and work refusals remain `FluidDuctError::Duct`.
Cancellation is checked before material admission and at each segment/slice
or profile step, publishing no partial chain. Existing block/condition limits
apply. The caller retains the original material/query receipts; a numerical
snapshot does not acquire additional source authority through this adapter.

The lossless entry points require only density and adiabatic sound speed;
wall and terminal dissipation remain optional. Neither the lossless nor the
thermoviscous path supplies mean flow, evolving cavitation, finite-amplitude
water hammer, a shell solve, or automatic liquid tone-hole radiation.
`FrozenHomogeneousMixture` feeds the original lossless wave owner under its
frozen-mass, common-pressure, long-wavelength assumptions. Its void-dependent
compressibility changes phase speed and impedance; bubble resonance, phase
transfer, slip and mixture transport losses remain outside that closure.
Tone-hole branches refuse
until their own boundary physics is explicitly represented. G1/G3 tests in
`tests/fluid_acoustics.rs` compare native pressure/flow and matched travel
phase for source-backed ideal mixtures and IF97 liquid states with independent
line formulas, check gas pressure scaling and the combined liquid/wall
compliance equation, and retain existing gas response through mixed
cylinder/cone/profile geometry. These are numerical model checks, not
experimental qualification.

`fluid::{segment_wave_with_loss,duct_chain_with_loss,input_impedance_load_with_loss}`
adds the actual material's viscosity, conductivity and caloric ratio through
`fs_material::fluid_acoustics::thermoviscous::ThermoviscousFluid`. A single
coherent snapshot drives all local samples. Existing gas and generic fluid
routes share the same Bessel/wide-tube numerical kernels; legacy gas callers
retain their original checked gamma/Pr arithmetic and gas-coherence admission.
The same numerical owner enforces the physical diffusion-layer validity for
both routes. The generic
route never constructs a GasState from liquid coefficients or substitutes a
gas EOS for the actual adiabatic modulus and Cp/Cv.

The full cylindrical Zwikker–Kosten law uses the existing cancellation-free
`1-F_v` and thermal `F_t` owners: in +i omega telegraph bookkeeping,
`Z'=i omega rho/[A(1-F_v)]` and
`Y'=i omega A/(rho c^2) [1+(Cp/Cv-1)F_t]`. The actual Cp/Cv controls the
isothermal low-frequency compliance; viscosity controls Poiseuille resistance.
Cp==Cv omits the uncoupled thermal evaluation exactly. No-slip, isothermal
thermal boundaries, Newtonian fluid and the plane-wave approximation remain
the model assumptions. Bulk viscosity and molecular absorption are not added.

Every `WideTube` entry point requires viscous shear >=10 and, when Cp/Cv>1, thermal
shear >=10 and `(Cp/Cv-1)/thermal_shear <=0.1`. This is an explicit conservative
first-order approximation envelope, not a certified error bound. Low-Pr or
strong caloric coupling can therefore require full `Bessel` even when the
viscous layer is thin. The existing Bessel function domains remain binding.
Lossy cones sample actual local radii on the declared slice axis; profiles
sample both native Magnus nodes. The returned minimum shear covers all those
actual evaluations. Boundary diffusion, mechanical wall loss and terminal
absorption enter the same pressure/flow solve as separately owned physics.

`tests/fluid_thermoviscous.rs` adds G1/G3 comparisons with independent
Poiseuille and isothermal-compliance limits, the Kirchhoff wide-tube limit,
loaded-line attenuation and power balance, viscosity/Cv substitutions,
mixed geometry and existing gas/mixture responses, plus physical refusals for
unsupported thermal approximations. Manufactured liquid inputs are numerical
fixtures, not measured attenuation data or experimental qualification.
`tests/fluid_acoustics/thermoviscous.rs` additionally refreshes the original
six-claim liquid bundle and verifies actual transmitted pressure/flow and heat
loss against an independent Kirchhoff line solution, preserving claim identity
and refusal beyond the source domain. The source-backed liquid and gas share
independent Poiseuille/inertance/compliance limits. A gas with viscous shear
above ten but thermal shear below ten must now refuse consistently through
both public entry points; full Bessel remains available at that same state.

### Actual rectangular and slit thermoviscous sections

`fluid::rectangular::RectangularSection` retains the actual two side lengths
and area. One original `ThermoviscousFluid` snapshot supplies momentum and
heat diffusion, density, adiabatic modulus and Cp/Cv. No hydraulic/equal-area
radius or substitute gas state is used. The uniform-pressure, fully developed
Newtonian model has rigid, no-slip, isothermal walls; entrance fields, shape
transitions, moving walls, mean flow, rarefaction, bulk viscosity and axial
heat diffusion are outside this owner.

The transverse solution of `(s-D Laplacian)h=s`, with zero wall values, uses
the rectangular sine eigenfunctions. The longer-direction sum is analytic;
the shorter-direction prefix contains an explicitly authored 1..=4096 terms.
Preparation caches O(N) geometry, and each frequency uses O(N), allocation-free
work with cancellation polling every 32 terms. Positive omitted-mode estimates
bound both real and imaginary mean-diffusion components. Admission also bounds
the error relative to the real wall fraction, retaining small boundary losses
at high shear. These are analytic truncation bounds, not floating-point
interval enclosures; unresolved work refuses rather than silently clipping.

The +i omega telegraph pair is `Z'=i omega rho/(A H_nu)` and
`Y'=i omega A/K_s [1+(Cp/Cv-1)(1-H_alpha)]`. The shared branch conversion
produces native exp(-i omega t) waves; Cp==Cv skips thermal work exactly.
An explicit ceiling below pi bounds `max(omega/c,|k|)` times the longer side.
This excludes the first lossless transverse cutoff but is not a certified
three-dimensional error estimate. `RectangularWave::two_port` supplies the
actual area to `TwoPort::from_uniform_wave`, preserving the bounded cylinder
scattering arithmetic and native pressure/volume-flow composition.

`tests/rectangular_thermoviscous.rs` covers independent Poiseuille/isothermal,
parallel-slit and thin-layer limits; three Fourier refinements against a
double sine sum; side interchange, reciprocity, passivity, subdivision and
matched propagation; unchanged cylindrical scattering; and material,
resolution, phase-envelope and cancellation refusals. These are numerical
checks of the declared model, not measured-material qualification.

### Resolved rectangular and slit fields with physical dissipation

`RectangularSection::prepare_fields` retains the same original Fourier modes
and coherent material snapshot as the mean wave. The separated long-direction
diffusion solution supplies actual axial velocity, both transverse velocity
gradients, the pressure-normalized thermal field, and both thermal gradients.
All four no-slip/isothermal wall values are exactly zero. Coordinates follow
the canonical short and long sides, so interchanging the constructor's side
arguments preserves the same physical query.

Preparation shares the mean-response modal owner and uses only decaying
exponentials. An expm1/half-angle wall factor retains fields arbitrarily close
to a wall without subtracting nearly equal cosh values. The material is queried
once; warm point queries allocate nothing and cost O(N), while whole-section
work costs O(1). Storage is bounded by two arrays of the original at-most-4096
terms, with fallible allocation and cancellation polling every 32 modes.

Positive cycle-mean shear work is `mu |grad u|²/2`; thermal-conduction work is
`(Cp/Cv-1) D_t |p grad h_t|²/(2 K_s)`. Orthogonality and analytic integrals
of each retained mode's two gradients provide their cross-sectional W/m
channels independently of axial boundary-power subtraction. Cp=Cv removes
thermal coupling exactly. `gas_temperature_at` uses the original ideal gas's
`1/(rho Cp)`; no general fluid expansion sign or reference temperature is
invented. Local pressure and volume flow remain coherent peak phasors in
exp(-i omega t), supplied by the caller's original axial solution.

The mean-wave Fourier-tail and transverse-phase admissions are unchanged.
They do not bound pointwise fields or gradients: local accuracy, especially
near corners, needs refinement of the authored Fourier count. These are
frozen-background, fully developed, uniform-pressure fields, with no entrance
flow, transverse velocity, axial-gradient/bulk/molecular dissipation, thermal
deposition or inferred wall/fluid heat partition. The existing molecular
mean-wave route is not silently reinterpreted as this equilibrium field model.

The `rectangular_fields` regression target specifies the slit Poiseuille and
thermal Poisson limits, exact wall values, independent two-dimensional sine
series refinement, volume-flow recovery and gradient-power quadrature,
coherent counterwave power balance, liquid Cp=Cv, source retention, native-wave
parity, and cancellation/domain refusals. These are numerical model checks,
not experimental material qualification. The governing transverse equations
are Stinson (1991), equations 55–69, <https://doi.org/10.1121/1.400379>.

### Molecular heat storage in rectangular and slit passages

`RectangularSection::evaluate_molecular` binds the original `RelaxationState`
caloric response to the same rectangular diffusion operator. The linear
energy equation uses `z=s*rho*cp(s)/conductivity` and
`kappa(s)=[1-R*H(z)/cp(s)]/(rho*R*T)`; wall and molecular heat capacities
therefore share one compression law. No separate SK attenuation, equilibrium
thermal shunt or fitted molecular loss is added. A gas declaring no reservoirs
uses the unchanged equilibrium path exactly. Transport, density, pressure,
temperature and reservoir rates retain their original material source.

The diffusion argument now has a nonnegative real part. Its real omitted
tail includes the additional `Re(z)/N^3` term; the former pure-imaginary
`Im(z)^2/N^5` bound alone is insufficient. Both bounds also propagate through
the joint compliance to admit storage and real loss. Frequency work remains
O(N + reservoirs), with no allocation and the original bounded cancellation.
Native wave convention, actual area, stable scattering and the declared
plane-pressure envelope remain unchanged. This is frozen-background linear
acoustics with rigid no-slip isothermal walls, not species/thermal evolution.

`tests/rectangular_molecular.rs` supplies a three-rung independent double
Fourier energy-equation reference, exact zero-reservoir parity, isothermal
storage, equilibrated/frozen caloric endpoints, pressure/rate/geometry scaling,
passive reciprocal scattering and resolution/cancellation refusals. Its
reservoir fixtures are manufactured constitutive checks, not measured data.

#### Resolved molecular temperatures and irreversible work

`RectangularSection::prepare_molecular_fields` retains the same immutable
`RelaxationState`, native mean wave, actual rectangular modes and authored
resolution. It exposes axial velocity, both transverse velocity gradients,
actual gas temperature and both temperature gradients. Each original
species/reservoir can be observed separately through
`T_j=T/(1-i*omega*tau_j)`; its source identity, heat capacity and relaxation
time remain borrowed from the original material. Fast-reservoir thermal lags
are evaluated directly, avoiding subtraction of nearly equal temperatures.

The same prepared modes give three independently positive cycle-mean channels:
`mu*|grad(u)|²/2`, `conductivity*|grad(T)|²/(2*T0)`, and
`rho*C_j*|T-T_j|²/(2*T0*tau_j)`. Analytic cross-section integrals expose their
separate work per axial metre and each reservoir's contribution without a
spatial quadrature or a pressure-flux residual. Molecular dissipation and wall
heat conduction share the same dynamic heat-capacity diffusion field; an
equilibrium thermal shunt, Stokes--Kirchhoff coefficient or extra bulk viscosity
would double-count those owners. A source with no reservoirs preserves the
original equilibrium wave and fields, with exactly zero reservoir work.

Preparation uses two fallibly allocated, originally capped mode arrays and at
most the material's 32 evaluated reservoirs. Work is O(N+R) at preparation,
O(N) for allocation-free point observations and O(1) for integrated work.
Cancellation polls each reservoir and every 32 transverse terms. The existing
mean-tail bounds do not certify pointwise temperatures or gradients; local
observations need authored mode refinement, particularly near corners. The
original linear continuum, plane-pressure, no-slip, isothermal-wall and
no-axial-heat assumptions remain; these are harmonic thermal observations,
not a background-heating, species-evolution or wall-temperature solver.

`tests/rectangular_molecular_fields.rs` checks independent two-dimensional
energy-equation convergence, original no-reservoir parity, each reservoir's
temperature equation and source identity, all four walls, fast/frozen limits,
positive conduction/relaxation separation, local-work quadrature and native
pressure/flow energy balance, including bounded cancellation and domain
refusals. The reservoir data are manufactured constitutive fixtures.

### Homogeneous bulk viscosity with traction ports

`fluid::bulk::BulkTractionCylinder` propagates the original
`ClassicalBulkAbsorption::thermoviscous_wave` acoustic mode through a uniform,
constant-area cylinder. The prepared response uses the native stable wave
basis, complex LU, scattering and load composition; no growing exponential or
weak-loss attenuation fit replaces that solve. Its mechanical effort is total
compressive traction `t = p - (4 mu/3 + zeta) du/dx`, paired with volume flow.
The exposed scattering matrix and loads explicitly use traction, with positive
real reference `rho c/area`; the internal pressure-named algebra stays private.
`BulkTractionResponse` separately reconstructs inlet/outlet thermodynamic
pressure using the material's same pressure/traction ratio for both traveling
directions. The generic pressure-port `*_with_wavenumber` path assumes inviscid
longitudinal momentum and must not silently receive a viscous traction law.

Radius, length and frequency must be positive and finite. Original material,
geometry and composition refusals propagate; unresolved pressure reconstruction
refuses. `None` imposes zero outlet volume flow within the acoustic subspace.
Thermal end conditions, the independent thermal mode, transverse/wall diffusion,
variable area and material interfaces are outside this constant-medium model.
Traction/flow work is mechanical power; the independent thermal acoustic-energy
flux is not included in this port. Native tests check matched traction,
pressure and transmitted flow, segment splitting including opaque propagation,
and exact viscous-heating integrals against mechanical work for reflecting and
zero-flow loads, with invalid geometry/frequency/load refusal.

### Full homogeneous thermal diffusion and end conditions

`fluid::bulk::thermal::BulkThermalCylinder` retains the complete homogeneous
one-dimensional Navier--Stokes--Fourier system, including both acoustic and
thermal diffusion modes. `BulkThermoviscousEquilibrium` supplies one coherent
original equilibrium, signed expansion, temperature, shear/bulk viscosity and
conductivity. Physical efforts are total traction and `theta=T'/T0`; conjugate
flows are volume flow and heat power. Their rightward quadratic energy flux is
`Re(t conj(U) + theta conj(Q))/2`. The full 4x4 scattering is exposed with
explicit real power references and left/right inward-wave orientation.

Independent isothermal (`T'=0`) or adiabatic (`Q=0`) axial ends reduce the
thermal channels before mechanical traction-load composition. The response
returns distinct traction and thermodynamic pressure, physical temperature and
rightward heat power at both ends. Pressure follows the actual constitutive
equations, avoiding subtraction of nearly equal pressure/viscous-stress terms.
A dimensionless power scaling balances the acoustic and thermal lengths; the
native exponential solves only a bounded short span, followed by at most 48
native Redheffer doublings. Local inverse and feedback condition limits are
explicit, and original numerical refusals propagate without mode removal.

Native tests recover the exact uncoupled viscous acoustic mode, adiabatic versus
isothermal static compressibility, signed-expansion symmetry and stable opaque
propagation. Independent dimensional NSF integration closes endpoint states and
equates work loss to integrated `eta*A*|u'|²/2 + kappa*T0*A*|theta'|²/2`, with
`eta=4 mu/3+zeta`. Radius supplies area only: lateral no-slip/thermal wall layers,
transverse modes, varying area, interfaces and nonlinear evolution remain
outside this uniform-medium model.

`BulkThermalCylinder::from_relaxation` and its controlled variant put the
original `RelaxationState` reservoirs into this same complete axial NSF
operator. The original gas supplies the coherent equilibrium, shear viscosity
and conductivity; its evaluated `Cp(omega)=Cv(omega)+R` enters the energy
equation once. Momentum, ideal-gas continuity, the EOS pressure/traction map,
both spatial modes and both thermal end conditions remain coupled. There is
no additional constant bulk viscosity, ISO term or weak Stokes--Kirchhoff
attenuation. A law without positive reservoir strength follows the original
classical zero-bulk-viscosity cylinder bitwise.

For `s=-i*omega`, dimensional heat transport is
`Q'=A*s*(p-rho*Cp(s)*T')`. The real equilibrium still owns the power references;
the normalized energy row uses the full dynamic capacity without subtracting
nearly equal equilibrium and frozen capacities. Positive molecular work adds
`rho*A*T0*omega*Im(Cp)*|theta|^2/2` to the original shear and Fourier losses.
Equivalently, each original reservoir contributes
`rho*A*T0*C_j*|theta-theta_j|^2/(2*tau_j)`, with
`theta_j=theta/(1-i*omega*tau_j)`. These are small-signal acoustic energy losses,
not a nonlinear mean-temperature evolution. Caloric convention and limits follow
Petculescu and Lueptow, PRL 94, 238301 (2005), equations 2/4, conjugated to the
workspace phasor convention; no new reservoir fitting or material data is added.

The original bounded exponential, complex LU and scattering doublings retain
authority. Cancellation is checked around the exponential, inside native
composition and before publication. This molecular constructor remains
homogeneous, constant-area, frozen ideal-gas NSF with slip walls; it does not
attach reservoirs to regional general fluids, introduce lateral wall layers,
mean flow, reactions or changing thermodynamic state.

Six focused G1/G3/G4 regressions check exact empty-law parity; agreement with
the material's coupled `causal_wavenumber` acoustic mode; independent dimensional
NSF integration and separately evaluated positive shear/Fourier/reservoir heat;
equilibrium and frozen compression limits; opaque-span composition; and
admission/cancellation refusal. All 18 native bulk-duct tests pass through the
established original-source facade, including the 12 retained classical and
regional tests. This is scoped numerical verification, not a full constellation
build or a measured-gas accuracy claim.

`BulkThermalCylinder::from_regions` and its controlled variant extend the same
full four-field owner to authored `BulkThermalRegion` segments at one constant
area, frequency and exact common equilibrium temperature. Each segment retains
its original independent shear/bulk viscosity, conductivity and thermodynamic
derivatives. Ideal interior contacts preserve traction, volume flow, `T'` and
heat power; thermal ends are imposed only after the entire chain is composed.
Lossless two-channel reference junctions and the original Redheffer owner
change numerical power coordinates without averaging physical coefficients.
Both endpoint pressure maps retain their original material references, so
thermodynamic pressure may jump while total traction remains continuous.

The region cap, numerical condition limit and cancellation remain explicit.
Mixed temperatures, invalid geometry and unresolved solves refuse without a
partial chain. Mechanical/phase compatibility of the frozen regions belongs to
the caller; thermal contact resistance, capillarity, mixing, phase transfer and
evolving interfaces are not inferred. Independent native tests close regional
NSF fields and integrated positive heat, retain reference/split/regrouping
invariance through opaque spans, and recover the closed adiabatic static
compliance `sum(beta_T V) - T0*sum(alpha V)^2/sum(rho Cp V)`. Opposite-expansion
regions distinguish internal heat continuity from artificial local adiabatic
resets, which give the wrong compliance even at zero frequency.

`BulkThermalCylinder::from_relaxation_regions` and its controlled variant
extend those SAME four-field contacts to `BulkThermalRelaxationRegion` values
borrowing original `RelaxationState` sources. Each region evaluates its own
complex heat capacity once at the requested frequency and retains its own gas,
shear viscosity, conductivity and reservoir spectrum. The common reference
temperature is required; different original compositions and relaxation times
are supported without averaging. Interior thermal fields remain connected
through the original reference junctions and Redheffer composition. Only the
two external ends receive thermal boundary conditions. The first region fixes
the outer power references while both endpoint pressure maps retain their
own original material. No extra bulk-viscosity or ISO absorption is added.

A single region preserves the homogeneous molecular arithmetic exactly, and
all-empty spectra reproduce the original classical regional chain bitwise.
Complete region-count admission precedes preparation; cancellation is checked
inside each native exponential/scattering preparation, across contacts and
after thermal-end reduction before publication. The same frozen, common-T0,
constant-area, slip-wall scope applies. This supplies no background heat or
species transport, mixing, contact resistance, mean flow or lateral wall loss;
mechanical and phase compatibility remain the caller's responsibility.

Four focused G1/G3/G4 tests in `thermal/molecular/tests/regional.rs` check exact
single/empty-source parity, full dimensional NSF field continuity through two
independently authored gases in both orders, and independent positive shear,
Fourier and original-reservoir heat against boundary work (relative gate
`3e-9`). They also retain opaque splitting/regrouping, reciprocal scattering,
common-temperature/capacity refusal and early/late cancellation. Native
verification uses the complete original thermal/traction source modules and
their original gas/coherence/caloric, complex-LU, exponential and scattering
owners; unrelated full-workspace adapters/runtime remain outside that closure.

### Regional shared-fluid pressure and flow

`fluid::regional::{duct_chain,input_impedance_load}` and their `_with_loss`
variants bind one original acoustic/thermoviscous material per authored axial
segment. Each source is evaluated once; its own density, adiabatic sound speed,
viscosity, conductivity and Cp/Cv drive every local wave evaluation. Existing
cylinder/cone/profile, material wall and stable composition owners are reused.
All blocks share one numerical scattering reference while retaining distinct
physical impedances, so the original composer enforces pressure/volume-flow
continuity and interface reflection without averaging materials or synthesizing
a GasState. A single work cap covers every region, slice and profile step;
cancellation and original source failures publish no partial chain.
`input_reflection_load` and its `_with_loss` counterpart retain that same
regional solve directly in reflection coordinates, including at input
impedance poles. Their reference belongs to the first region; each terminal
load still belongs to the actual outlet material. The focused
`fluid_acoustics::reflection` regressions cover gas and liquid pressure
antinodes, interface phase and transmitted power, thermoviscous/mechanical
wall response, coherent terminal material evaluation and sweep cancellation.

Sources may be heterogeneous trait-object references. Interfaces coincide with
authored segment ends. These are prescribed frozen backgrounds whose mechanical
equilibrium the caller establishes, not a phase-equilibrium, heat/species,
mixing, moving-interface or capillary model. Terminal loads remain explicit and
must be resolved for the actual outlet medium/geometry. G1/G3 tests in the
`fluid_acoustics` target retain uniform gas results exactly through mixed
geometry/walls/loss models, compare IF97 and mixed-source interface pressure,
flow and work to independent plane-wave formulas, and compare regional
source-backed liquid diffusion to an independent Kirchhoff two-line solution.

### Independent exterior gas

`exterior::{input_impedance,input_impedance_and_holes,input_reflection,input_impedance_load,
input_impedance_load_and_holes}` use a separately admitted `GasState` for the
terminal radiation and every open/vented side-hole mouth. The finite chimney
keeps its local interior gas, viscothermal transport and material wall; its
pressure/volume-flow port receives the exterior radiation impedance directly.
Closed chimney compliance and internal junction/mutual corrections remain
internal. The existing low-ka vortex reference estimate converts exterior end
masses to interior equivalent lengths with `rho_exterior/rho_interior`.
Identical media retain the original arithmetic. Different hole media cannot
fall back to the old single-medium ABCD path.

`exterior::input_impedance_holes_and_ports` returns `input_impedance_and_holes` plus, for the first `ports`
(`MAX_ORIFICE_PORTS` = 16, a budget, not a validity limit: it bounds the solver's fixed arrays and the `N^2 + 2N` kernel cost; it was 3 until the
oboe D5 page (11 open holes), then 12 until the clarinet G4 (14 open holes) and Gb4 (13)) open holes, the row-major `ports x ports` admittance `Y` of the LINEAR network seen at their
orifice terminals: `U_i = - sum_j Y_ij dp_j`, `U_i` the flow leaving the bore through hole `i`'s open chimney fraction
and `dp_j` the pressure drop across hole `j`'s orifice, in series with that chimney. Every other hole stays linear, the
inlet is the chain's matched reference and the load is the termination's own. It is built as a nodal ladder of the
blocks' admittances (a port's T-junction split into its two series halves around a node, a block with no series part
such as a sealed hole stamped as a shunt on its node), so no block is inverted and no ABCD product is formed. The nodal
matrix is tridiagonal (every stamp joins a node to the next), so it is solved with `fs_la::eigen_complex::solve_tridiagonal_complex`,
the dense `lu_complex` operation graph without its structural zeros: the same bits as the dense factorization (pinned
against a frozen dense copy over the sweep bins of a 113-segment bore), in O(size) per frequency instead of O(size^3). `Y` is
reciprocal and passive; for one port `1 / Y_11` is the `Z_net` of `OpenHoleFlow::shunt_port_reflection`, and `Y_11` does
not depend on how many further holes are made ports. More ports than open holes use all of them; more than
`MAX_ORIFICE_PORTS` refuses. The coupled orifice law that consumes it lives in `fs-couple` (`open_hole_orifice N`).

The flanged aperture's radiation matrix and piston term use exterior density
and sound speed. Its eliminated duct modes retain the local density, sound
speed and axial wavenumber. `flanged_pipe_impedance_with_exterior` therefore
uses `(rho_i c_i)/(rho_e c_e) K_i/sqrt(K_i^2-alpha_n^2)` for the modal diagonal
in exterior-normalized coordinates. Both media retain the existing `ka` cap;
identical states reproduce the original flanged load. A dimensional two-mode
continuity oracle straddles the internal cutoff, while a double-double
T-junction cascade checks flanged terminal loading, input reflection and open/
vented chimney-mouth volume flow. The existing unflanged approximations retain
their prior scope.

`GasFieldDuct::chain_with_wall_exterior_controlled` carries the same explicit
exterior through continuously varying fields, including local chimneys.
Response and reflection use it together. An omitted exterior preserves the
historical local-gas hole convention; every explicit gas must be coherent and
at the common static pressure. These are frozen acoustic interfaces, with no
mean flow, species diffusion or condensation. Several open/vented holes may lie
in a gradient: the mutual open-hole correction is Nederveen's near-field series
length `t_m = -0.37 b_i b_j / a exp(-s/a)`, a geometric length that does not
depend on the gas, added to each open hole in that hole's own local gas, so no
averaged medium is substituted and no mutual term is omitted (the law and its
size bounds are stated in the `GasFieldDuct::new` doc).
G1 tests compare independent finite-line ABCD assembly and chimney/outlet flow
continuity; G0/G3 cover identical-gas bits, closed-hole isolation, pressure
scaling, invalid media, a warm field feeding a complete hole cluster, and the
mutual law across a gradient (gas-independent `t_m`, continuity in the
gradient, supersaturated chords and inexact fractions still refusing).
`GasFieldDuct::uniform(duct, gas)` binds a coherent material snapshot to
the same uniform propagation path. This permits dry-air controls with either
hole law below. It carries no axial station data or species provenance.
A G3 test compares input impedance and outlet flow against a constant
source field with both laws enabled and rejects inconsistent density.

`GasFieldDuct::with_open_hole_interaction(OpenHoleInteraction::new(eps))` is an
opt-in law and off unless declared. The open holes and the bell radiate into
one exterior and are coupled through the monopole mutual radiation impedance of
Lefebvre, Scavone and Kergomard (Acta Acustica 99, 2013, arXiv 1207.5490, "TMMI")
Eq. 16, `Z_nm = j k rho c exp(-j k d) / (eps pi d)`, conjugated here for
`e^{-i omega t}`, with `eps = 2` as printed for every pair of openings (4 is a
full space). Each hole keeps its own chimney, loss, wall, local gas and flanged
self radiation as the diagonal term. The bore retains its original scattering
two-ports. The reduced solve is used only while the bore and chimney
eliminations AND the final loaded nodal matrix pass the caller's condition
bound. Chimney loading is assembled jointly as `M = A Z + B`, with diagonal
chimney coefficients, before solving `U_mouth = M^-1 p_junction` and
`U_chimney = (C Z + D) U_mouth`. No isolated `A_i Z_ii + B_i` is inverted;
mutual loading can regularize that isolated chimney pole.

If either elimination or the final nodal condition fails, the native bore
scattering equations retain their inward currents and each opening retains its
mouth flow through `p_junction = (A Z+B) U_mouth` and
`U_chimney = (C Z+D) U_mouth`. Mouth pressure remains `Z U_mouth`, without
an impedance inverse. Exact or ill-conditioned `A Z+B` therefore does not by
itself imply a singular instrument. The fallback checks the actual infinity-norm
condition of the complete pressure-unit, row-equilibrated system and reports it
with propagation conditions, excluding rejected component-chart conditions.
It inherits the native caps of 32 retained mouths (including an open bell) and
800 total unknowns. Genuine nonunique or over-bound complete systems still
refuse, without damping or impedance perturbation.

The nonlinear orifice-port admittance uses those same retained equations when
either component chart or the loaded nodal solve refuses. Its matched inlet
remains loaded; a unit orifice pressure drop drives
`p_junction-(A Z+B) U_mouth=dp`, and `Y=-U_chimney/dp` retains every other
linear opening and the bell. Half-wave bore runs and joint chimney poles no
longer replace this perturbation network with independent radiation. A genuinely
singular complete orifice network still refuses.

A frequency where the coupled solve returns a NEGATIVE input resistance (a passive one-port has a nonnegative one) no longer refuses the
card: that frequency solves the SAME bore with the mutual impedance switched off (`OpenHoleInteraction::independent()`, `epsilon` infinite:
each opening keeps its own flanged self radiation), marks its response `CompositionMode::ScatteringIndependentHoles`, and takes the
independent network for its orifice ports (`interaction::solve` around `solve_coupled`; bead `frankensim-1xe5t`). The independent network is
passive by construction, so a fallback is never a fallback of a fallback. Wherever the coupled solve is passive nothing changes, bit for bit
(`an_active_coupled_window_falls_back_to_independent_holes_and_stays_passive`, the doubled-hole setup at 55 kHz). Cause, open as its own bead:
the TMMI mutual impedance uses AXIAL distances, an upper bound, and for large adjacent holes (the WIAT alto holes 23 and 24, `b/a` 0.69 and 0.60,
centres 56 mm apart) it makes the loaded system active in narrow windows between 11 and 16 kHz (n3d sweeps of the flanged neck cards, 5-cent
grid: 10.96, 11.75 to 11.99, 14.3 to 14.7, 15.4 to 16.0 kHz; none below 4.6 kHz). The outlet compile of `fs-couple` counts and lists the
fallback frequencies on the observer (`OutletPressure::interaction_fallback_hz`).

G2 reactive fixtures check the analytic two-mouth inverse through an isolated
pole and the complete instrument through exact/near joint chimney poles.
Unequal lossless chimneys and the complete retained solve are checked against
primitive pressure/flow equations and acoustic power. Signed half/full-wave
inlet runs retain the original phases. A real undamped circulation mode and an
ordinary globally ill-conditioned load both refuse. These checks do not extend
the radiation law's physical scope.
A G2 fixture near 858 Hz checks all four half/full-wave phase combinations
against an analytic two-aperture radiation matrix, retaining signed mouth
flows and input/bell pressures for radiating and closed ends. Thus `eps -> infinity`
reproduces the independent response to rounding (tested to 1e-8 on both fields,
both terminations, response, reflection and hole flows). Response, reflection
and the hole mouth flows use the coupled solve (reported as `Scattering`); it
has no per-block chain, and `chain_*` refuses by name. Scope: the distances are
the AXIAL distances between hole stations, because the hole azimuths are not
known, which is an upper bound for holes on opposite sides of the bore; every
open hole must be fully open (a vent fraction has no single mouth flow);
`Termination::IdealOpen` and a tabulated (baked) mouth load refuse; the
nonlinear orifice port of each hole keeps its independent chimney. The monopole
matrix exceeds the finite-size self resistance by 1 to 9 per cent between
0.1 and 8 kHz, so it is not positive semi-definite and the `admit_coupled`
check is deliberately not used: each solve refuses a negative input resistance,
and a test checks `|r| <= 1` on a 50 Hz grid up to 24 kHz for the 14-hole G4
card. An independent plane-wave transfer-matrix model (Zwikker-Kosten losses,
the same chimney and radiation laws) predicts the passive-peak shift on the
posted F4 and G4 cards (-8.57 and -8.87 cent in the test gas) and the Rust
solve agrees to 0.01 cent; D3, with no open hole, is bit-identical.
`GasFieldDuct::with_printed_hole_lengths()` is a second opt-in, off unless
declared and independent of the interaction: every hole takes the thick-wall
equivalent lengths that Lefebvre and Scavone (J. Acoust. Soc. Am. 131(4), 2012)
print, in place of the engine's inner length alone (module `hole_lengths` lists
each equation): the open inner length `t_i` (Eq. 31 times the frequency factor
`G` of Eq. 32), the matching length `t_m` on open and closed holes (Eq. 8), the
radiation length `t_r` (Eq. 11), and the series inertance `t_a` of open (Eq. 33)
and closed (Eq. 34) holes, the closed-hole series element being new. The
engine's open series length `-0.37 b^2/a` is replaced by Eq. 33 (0.78 to 0.95
`b/a` times as large, because the engine's form is `b d` where the paper prints
`b d^2`: 0.42 times as large for `b/a = 0.53`). A partly open hole weights the open and closed lengths by `sigma`; the
Nederveen near-field mutual length between open holes is kept. `t_r` moves only
the low-frequency mass of the flanged mouth, as a constant length offset; its
radiation resistance is the engine's. Not applied: the closed-hole `k t_i` of
Eq. 16 (the paper calls it negligible at low frequency; under 0.01 cent at D3,
F4 and G4 in the scratch model), the `-t_a/4` of Eq. 13 (Eq. 31 is the fit
used) and any pad law. The fits are printed for `b/a <= 1` and `ka <= 1`: a hole
with `b >= a` keeps the engine terms and `G` holds its `ka = 1` value above
that. Feedback, reflection, the observed hole flows and the coupled solve all
read one set of lengths; the receiver's pre-arrival travel times keep the
engine's inner length. Hand-computed single-hole values of every term, the
symmetric-T block of Eq. 2 for a closed hole to 1e-9 and an open hole to the
low-frequency Eq. 7 reactance, and the engine terms bit for bit, are tested; the
independent transfer-matrix model predicts the passive-peak shift of the set on
the posted D3 (+14.2 cent), F4 (+1.8) and G4 (+1.0) cards, and with the
interaction F4 -6.8 and G4 -8.0 cent, agreed to 0.3 cent in the tests.
The module is public (`fs_duct::hole_lengths`) so that the lengths have one
home: fs-couple's lumped closed hole (`duct_node closed-hole ... [matching]
[series] BORE_RADIUS_M`) reads `HoleLengths::Printed`'s `sealed_extra_m` (`t_m`, Eq. 8)
and `series_m` with the hole closed (`sigma = 0`, Eq. 34) from it.
`GasFieldDuct::response_with_wall_and_holes` retains open/vented chimney flows
from their actual locations in that same stable cascade. Uniform and varying
fields share one chimney/series-branch preparation and flow-reconstruction
owner. `open_hole_sites` exposes their physical geometry and the original
quadrature travel times, including local chimney travel. This feeds the
`fs-couple` bell-and-hole observer without dropping sources when a continuous
field is selected. A separate warm-prefix/uniform-cluster cascade checks both
chimney entrance and mouth transfers; closed holes never radiate. Existing
frozen-field, mutual-hole and infinite-baffle observation limits still apply.

`GasFieldDuct::response_with_wall_holes_and_ports(omega, loss, termination, exterior, wall, ports)` is
`response_with_wall_and_holes` plus, for the first `ports` (<= `MAX_ORIFICE_PORTS`) open holes, the same row-major
orifice-terminal admittance `Y` as `exterior::input_impedance_holes_and_ports`, on a continuous field: each hole's chimney,
junction and orifice read the hole's own local gas (one `PreparedChain` and `PreparedOpenHole` per hole, as for the flows),
and the segments between them are the field's Riccati-integrated ones. A uniform field returns the homogeneous result bit
for bit; one port is the inverse of the one-port network impedance; `Y` is reciprocal and passive and does not depend on
how many further holes are ports (tested on a graded two-gas field). With `open_hole_interaction` the mouth and chimney flows
(and so the radiated sound) are the coupled solution AND `Y` is the coupled network's: `interaction::port_admittance(chain, holes,
ports, bell, exterior, omega, interaction, maximum_condition, orifices)` returns `Y = Yj - Yj G Yj` on the first `ports` rows and
columns (`Yj` the coupled chimney admittance seen from the junctions, `G` the junction block of the inverse nodal matrix with the
matched inlet and every opening stamped; every other opening stays linear), in the convention of the independent function (orifice in
series at the bore junction, `U = - Y dp`), so the nonlinear drops perturb the network the reed's base reflectance, the hole flows and
`s12` come from. It equals the independent `Y` as the coupling goes to zero (tested at `epsilon` 1e15 and 1e-8) and is reciprocal,
passive and independent of the port count (tested at `epsilon` 2). At a frequency where the coupled network is singular (a half-wave
run keeps its waves) `response_with_holes` keeps the independent `Y` there. `solve` is `check_openings` plus `assemble_bore` (pure
code motion). `response` and `response_with_wall_and_holes` are unchanged.

## Public types and semantics

### Smooth plane-wave profiles (IRP M2.1-W3a)

`profile::RadiusProfile` admits SI data through `exponential(r0,area_flare,L)`
(`S=S0 exp(area_flare*x)`), `power(r0,x0,exponent,L)`
(`r=r0 ((x0+x)/x0)^exponent`) and `spline(stations,endpoint_slopes)`.
Spline stations remain accessible unchanged; None chooses natural ends and
Some([left,right]) supplies dr/dx for a clamped C2 cubic. Every cubic span
must have a strictly positive Bernstein control hull. This is conservative
positivity admission, not clipping or a certificate of specimen uncertainty.
The measured-data owner (e.g. fs-scenario's BoreProfile::stations()) retains
source records and uncertainties; this acoustic image consumes its SI values.

`Segment::Profile { profile: Arc<RadiusProfile>, steps: RiccatiSteps }` embeds
that data in the existing Duct chain. Segment is Clone, no longer Copy; no
second duct type or global profile registry exists. `Segment::axial_length`
also includes profiles. The profile carries no material defaults: propagation
takes the caller's GasState, frequency, loss model, mouth load and step axis.

`RadiusProfile::geometry` integrates the enclosed volume and true lateral wall
area of any nonempty axial interval. Its fourth-order two-node Gauss rule splits
at original spline knots and uses the caller's explicit `RiccatiSteps` per smooth
span, with at most 65536 total panels. `geometry_controlled` polls cancellation
at panel boundaries and publishes no partial result. The returned
`ProfileGeometry` retains actual work; its error is a refinable numerical error,
not a certified enclosure. The integral uses `2 pi r sqrt(1+(dr/dx)^2)` for wall
area and excludes end caps. G1 checks independent cylinder/cone measures and
fourth-order exponential volume/area ladders; G0/G4 check work and cancellation.

`profile_matrix` integrates [p,Z_ref U] backward with fourth-order, two-node
Magnus and a traceless 2x2 exponential. Forward off-diagonal coefficients are
`i k Zc/Z_ref` and `i k Z_ref/Zc` under exp(-i omega t), from the existing
`segment_wave` at BOTH quadrature radii. Exact Bessel ZK therefore has one
constitutive owner. `profile_impedance` returns inlet p/U and mouth-pressure/
inlet-flow and mouth-flow/inlet-flow ratios; (+infinity,0) is a rigid load.
Transfer evolution crosses scalar impedance poles without dividing by p or U.
Extreme transfer conditioning/overflow still refuses; arbitrary long strongly
evanescent chains need the separate scattering-composition work item.

`RiccatiSteps` and `ConeSlices::{Auto,Fixed}` admit 1..=65536. Auto preserves
the old minimum-two, relative-radius rule whenever it was <=12, removes its
upper clamp and refuses above the named cap. `cone_matrix` returns the actual
slice count. Existing 12-slice narrow-cone comparison now requests Fixed(12)
explicitly; Auto is a different, live axis. Cylinder/tone-hole golden arithmetic
is unchanged. `profile_matrix_wall` and ordinary `input_impedance_wall` chains
apply the existing locally reacting `WallPin` at both quadrature points, with
the actual local radius and `sqrt(1+(dr/dx)^2)` surface-area factor. Per-area
mass/stiffness/resistance are explicitly supplied and constant over this wall
image; no material or shell parameters are inferred from the gas or profile.
`WallLaw` is the shared local specific-impedance seam for source-owned material
walls. `WallModel::{Rigid,Pin,Law}` keeps the existing constant-pin API and
arithmetic while `input_impedance_with_wall`, stable composition and smooth/
continuous-field methods pass a complete frequency law through every actual
cylinder, cone slice, profile quadrature point and admitted chimney radius.
Geometry supplies the same circumference and slant factor; gas and wall
admittance still enter the one original telegraph-to-wave conversion. The law
must return a passive, finite, nonzero impedance under exp(-i omega t) and
refuse unsupported material, frequency or geometry. General laws stay on the
stable cascade, never a constant-pin legacy reconstruction. The source-bound
thin-membrane/Maxwell adapter and original material receipts live in fs-couple;
fs-duct does not duplicate that constitutive law or infer shell physics.
The multimodal profile image remains separate: this module converges to
Webster's plane-wave equation, not to 3-D.

Determinism is fixed-order sequential det:: arithmetic. `profile_matrix_controlled`
polls a caller cancellation closure before each step and returns
FS-DUCT-CANCELLED with the completed count, publishing no partial transfer.
The ordinary profile/chain calls are synchronous, with no ambient Cx claim.

G2 profile tests compare 100-frequency exponential and order-3/2 Bessel-horn
impedances to independent analytic solutions at1e-9, including exponential
cutoff/evanescence. Constant cylinders (lossless/Bessel) and lossless cones
match existing exact bases at1e-12. Finite lossy-cone coefficients vary with
radius, so that image is checked against the continuous limit with the cone
slice ladder, not asserted equal to one frozen-radius cone. G1 fs-mms gates
Magnus order4, clamped-spline station order4 and spherical-slice order2 within
0.2; mandatory coarse rungs remain visible and finer slices reach1e-8.
`duct_conformance::dt_007_smooth_profile_chain` checks the existing chain with
a TabulatedLoad against independent ABCD impedance/peak positions at1e-9.
G0 cap/cap+1, invalid data, cancellation and G5 bitwise-repeat tests accompany
these claims. Native verification is required before promotion.

Coordinator ruling2858 corrects two incompatible literal bead criteria:
closed-form exponential and lossless conical two-ports satisfy1e-12; finite
lossy cones instead converge under the2±0.2 gate, with a bitwise check of
every midpoint material sample against the shared exact-ZK owner and of the
resulting64-slice cascade. The4/8/16/32/64 rungs remain, extended through4096
so the actual finest pair meets1e-8. No acceptance band is widened.

### Continuous material fields on the same profile propagator

`profile::gas_field::GasFieldDuct` binds the existing `Duct` geometry to
`fs_material::gas_field::AxialGasField`. The latter remains the only primitive
field/source owner. For a varying field, the acoustic binding evaluates the
NASA-9/material state at the actual two Gaussian quadrature points of each
Magnus step, then retains those admitted states for frequency sweeps. Derived
density, sound speed, viscosity, conductivity, gamma and Prandtl number are
never interpolated. Both constant-gas profiles and fields call the same local
generator, exact-ZK law and traceless Magnus exponential.

Cylinders, cones and smooth radius profiles compose in one pressure/volume-flow
chain. Authored geometry boundaries, primitive field stations and profile
spline knots split smooth intervals before integration; derivative jumps do
not pass through an allegedly fourth-order step. `RiccatiSteps(n)` requests n
steps per such interval in the varying-field image. Its explicit field axis
replaces the original uniform-profile integration axis, and the actual total
is available as `steps_used()`, capped at `MAX_RICCATI_STEPS` without clamping.
A uniform field performs no field discretization and delegates the original
duct and its original profile/cone axes bit-for-bit.

Each resolved step becomes a `compose::TwoPort`; the existing stable chain
owner produces impedance, outlet flow/pressure transfer, and direct input
reflection. A frequency sweep never needs a global growing ABCD product.
The exact inlet state supplies the port impedance; the default radiation
medium is the exact outlet state. An explicit exterior must be coherent and
at the same static pressure. All loads retain their existing validity checks.
Travel delay integrates local 1/c with the same quadrature. Cancellation during
material binding or block construction returns the completed-step count and
publishes no partial result.

The `fs-couple::RegionalDuct::from_continuous_gas_field` adapter sends this
operator into its existing characteristic-line and baffled-outlet paths;
`ReedBoreVoice::new_with_continuous_gas_field` drives the original reed loop
with it. The older midpoint `from_gas_field` route remains an explicit
piecewise-constant comparison rung. Scheduled `ReedPerformance` selects
`GasFieldResolution::Continuous(RiccatiSteps(n))` through
`from_bytes_with_field_resolution`; its existing schedule, massive reed,
terminal loading and baffled microphone share that binding. The existing
midpoint constructor and input records retain their behavior.
Tone-hole junctions retain their exact authored station and use its resolved
gas in the original junction and homogeneous-chimney law. Closed holes and any
number of open/vented holes may lie anywhere in the field. Every open hole
retains the mutual-hole correction in full: Nederveen's geometric near-field
series length, which does not depend on the gas, added to that hole in its own
local gas. A varying inter-hole span is therefore admitted; no effective
medium or omitted mutual term is inferred. The chimney is explicitly the local homogeneous
model, not transverse heat/species transport. Junction blocks consume the
same work budget and cancellation checkpoints as propagation blocks.
`chain_wall_controlled`, `response_wall` and `reflection_wall`
apply the SAME local wall-admittance owner at each retained gas/geometry
quadrature point. Regional responses, characteristic feedback and baffled
outlet observations all pass through this wall-aware path. Uniform fields
delegate the original wall-aware chain exactly. Missing or invalid wall data
refuses; it does not select rigid walls or air defaults.

Verification covers exact uniform bits, independent analytic linear-temperature
cylinder transfer and closed/open impedance (a convergent Frobenius form of
the J0/Y0 solution), fourth-order joint temperature/composition/radius
refinement with Bessel losses, local primitive-state evaluation, pressure and
mixture changes reaching physical transfer, and real rendered-pressure changes
above their step-refinement discrepancy. Source coefficients in these tests
are declared analytic fixtures, not experimental material validation.
Additional G1/G3 tests check an independent elastic-cylinder compliance
solution, a tapered wall against spherical-slice refinement, fourth-order
joint material-field/wall convergence, passive reflection, and actual feedback
and observer-pressure changes. These prove numerical model composition, not
experimental wall validation. The wall is a locally reacting supplied law;
axial shell modes, thermal evolution and nonlocal wall radiation are absent.
The operator remains a frozen, no-mean-flow, plane-wave model; it does
not generate breath fields, advect species, evolve wall temperature, model
condensation or qualify a complete instrument.

### Segment chains and terminations

`levine_schwinger::{LsQuadrature,LsSolution,levine_schwinger,
levine_schwinger_impedance}` adds the original thin-wall unflanged-pipe
Wiener–Hopf solution (Levine & Schwinger, Phys. Rev. 73, 383–406, p.383 and
Eq.V.16, DOI:10.1103/PhysRev.73.383). `LsQuadrature { nodes }` explicitly
selects 16..=1024 fixed Gauss–Legendre nodes. `LsSolution` retains ka, |R|,
ln|R|, l/a and the realized node count; `reflection()` and
`normalized_impedance()` use exp(-i omega t), `R=-|R| exp(2 i ka l/a)` and
`Z/Zc=(1+R)/(1-R)`. The physical impedance is in Pa s/m3, with
`Zc=rho*c/(pi*a²)`, referred to the geometric mouth plane.

`Termination::UnflangedThinWall { quadrature }` is additive and does not
change any existing termination/default/golden. `LS_MAX_KA` is a lazy value
computed and refined with the shared J1 root finder, not a transcribed
constant. ka at or above it refuses as `FS-DUCT-LS-CUTOFF`; nonfinite/nonpositive
ka or SI parameters and out-of-budget nodes refuse as `FS-DUCT-BAD-PARAMETER`.
The model is for an axisymmetrically excited semi-infinite rigid circular pipe
of zero wall thickness. Finite walls, bells, external obstacles, flow, nonlinear
edge loss, evanescent feedback from a nearby upstream discontinuity and
propagating higher modes need their own model.

The WH tail is over **0..infinity**, with denominator `x sqrt(x²+(ka)²)`.
Its quartic compactification integrates the entire domain; the propagating
integral uses `x=ka sin(theta)`, with `theta=(pi/2)(3u²-2u³)` smoothing both
angular endpoints. `atan2(J1,-Y1)` retains the continuous phase
through the Y1 zero. DLMF 10.8.1/10.31.1 series and 10.32.9 scaled K1 integral
avoid cancellation/overflow; the auxiliary Gaussian integral's u>12 tail is
below 1e-60 for x>=1. At x>=32, the 24-term DLMF 10.40.1/2 expansions provide
scaled I1*K1 without ever forming exp(+x). Quadrature refinement is numerical
evidence, not an interval certificate; accuracy is not uniform arbitrarily
close to the higher-mode cutoff.

The original article's numerical low-frequency constant 0.6133 is historical:
the original integral gives **0.61270103593...**, consistent with Rienstra,
Fundamentals of Duct Acoustics (2015), section 7.2, delta=0.6127:
<https://sjoerdr.win.tue.nl/papers/VKI_Rienstra.pdf>.
Rienstra & Hirschberg, An Introduction to Acoustics, section 7.9 p.214
(6 Sep 2026), also gives delta=0.6127; V.V. Tupov's 2019 recalculation,
AIP Conf. Proc.2195,020034, DOI:10.1063/1.5140134, reports the correction
in its abstract. `ls_historical_fit_retains_its_distinct_end_correction`
pins the historical load coefficient and its 0.00100654 relative discrepancy
from the exact l/a at ka=0.01 without changing that load.
Independent 35-digit mpmath integration gives l/a(0.01)=0.6126826892082684
and |R|(0.05)=0.9987549288169632. Thus the leading loss `(ka)²/2` at 0.05
has relative error 0.00394305, and is not a 1e-3 oracle at that finite ka.
The low-frequency test uses the exact-integral constant and ka=0.01/0.005/0.0025;
at ka=0.05 it also bounds the leading loss expansion's measured relative
remainder between 0.0039 and 0.0040, alongside the exact-reflection oracle.
The old UnflangedOpen fit and its frozen TMM sweep remain unchanged.

Model-form error of the legacy fit `[(ka)²/4 - i*0.6133*ka]` against the WH
normalized load, from independent mpmath Bessels and 256/512-node quadrature:

| ka | relative complex impedance error |
| --- | --- |
| 0.1 | 0.002556512 |
| 0.25 | 0.009532061 |
| 0.5 | 0.028737865 |
| 1.0 | 0.094032364 |

The first 1e-3 crossing is near **ka=0.0113471** (about 0.01135), so the
legacy validity ceiling of ka=1 does not imply a 1e-3 model-form error band.
These are independent mathematical reference calculations, not native build
qualification; `ls_low_ka_fit_model_form_band` recomputes the errors/crossing
on the production path. The L2 fs-phs MouthFlange retains its disclosed low-ka
fit and cannot call this L3 owner; no default consumer is migrated here.

- `Segment::{Cylinder, Cone}` — geometry in SI; a cone is a linear
  taper propagated with exact 1D spherical waves. Lossy cones
  cascade spherical substations at each slice's own mid-radius
  (lossless stays the one-shot `e^{±ikx}/x` 2-port).
- `LossModel::{Lossless, WideTube, Bessel}` — lossless, the retained
  first-order wide-tube benchmark, and exact frequency-by-frequency
  Bessel Zwikker–Kosten `F(r_v)`. The interpolated variant is removed;
  no Bessel refusal falls back to another material model. A cone still
  uses the spherical `e^{\pm ikx}/x` basis.
- `Termination::{Closed, IdealOpen, UnflangedOpen, FlangedOpen}` —
  ideal limits plus the classic low-`ka` radiation fits (end
  corrections 0.6133a / 0.8216a) with a named `ka` ceiling.
- `compact_radiation_impedance` — the radiating-mouth load as a
  named primitive (same fit the TMM already uses).
- `absorbed_spherical_pressure` — free-field observer: spherical
  spreading times ISO 9613-1 molecular absorption. Humidity is an
  explicit `[0, 1]` argument. Do not add Stokes–Kirchhoff on top.
  It needs an `fs_material::iso9613::TerrestrialAir` admission of the
  state's own composition. Anything else is refused by
  `DuctError::NonTerrestrialAir`, which names the species.
- `segment_wave` — complex `k` and characteristic impedance from the
  gas state: `k = k0 [1 + (1+i)/(sqrt2 rv)(1 + (gamma-1)/sqrt Pr)]`,
  `Zc` with the `(1 - (gamma-1)/sqrt Pr)` factor; shear number
  `rv = r sqrt(rho omega / mu)` reported, refused below 10.
- `input_impedance` / `impedance_sweep` / `impedance_peaks` —
  `Z_in = p/U` at the inlet with per-solve diagnostics (minimum shear
  number, mouth `ka`).
- `Duct::from_area_sections` converts inlet-first area and length pairs
  (m², m) to circular cylinders. `impedance_resonance_peaks` scans a
  half-open frequency grid in Hz and queries the chosen load in rad/s.
  It estimates strict interior peaks by fitting three log magnitudes.
  A zero flank leaves the peak at the sampled centre. Resolution limits
  what the scan can find. It makes no claim about linewidth or hidden
  peaks. G0 covers invalid input and early termination. G1 compares
  the first three peaks of a viscothermal pipe to its ideal quarter waves.
- `resonance::refine_response_resonance` — frequency, original complex
  response and half-power bandwidth of one caller-isolated finite magnitude
  peak. The callback evaluates the original duct, prepared multimodal or driven
  network response at every frequency; no loss fitting, interpolation, gain
  clipping or coarse-grid maximum is substituted. Golden-section and crossing
  searches cache exact queried frequencies, retain their final brackets, and
  obey explicit evaluation/cancellation limits. The peak bracket must resolve
  both frequency and measured linewidth; lossless poles or unresolved widths
  refuse instead of manufacturing a finite Q. The input interval must contain
  one unimodal peak and both half-power crossings. Observed reversals and
  missing crossings refuse; finite probes do not certify absence of hidden
  features. Reported Q is `omega_peak / bandwidth` for the selected observable,
  not a natural-frequency, complex-pole or decay-rate estimate. Validation uses
  exact damped-oscillator peak/crossings, an off-grid Q=1e7 mobility peak,
  extreme gain changes, and the original viscothermal cylinder on three
  numerical-resolution rungs against the independent Kirchhoff loss limit.
- `Segment::ToneHole` + `HoleState` + `tone_hole_shunt` — side
  branch (`[[1,0],[1/Z_h,1]]`). The chimney is a short cylinder:
  OPEN is that run plus a flanged mouth (inner length on `b/a`,
  Lefebvre and Scavone 2012 Eq. 13 from Dubos et al. 1999 Eq. 73, without its
  `-t_a^(o)/4` term; `0.8216 a` or the Rayleigh piston lives in the
  termination). CLOSED is the same run with a rigid cap. A
  compact chimney reprints lumped `L`/`C`; a long one carries
  its own quarter-wave. `tone_hole_shunt_wall` and
  `input_impedance_wall` put the same `WallPin` on that
  chimney cylinder. WideTube on the neck is Bessel so
  a narrow chimney does not raise the bore's `r_v` refusal
  or jump at a narrow/wide material-model boundary.
  An OPEN hole is still the T-junction
  `series(Z_s/2)·shunt(Z_h)·series(Z_s/2)` with Nederveen
  `t_s = −0.37 b²/a`. Hole radius must stay below the bore
  radius.
- `DuctError` — stable `FS-DUCT-*` refusals: bad parameter, too-narrow
  (wide-tube floor), radiation-`ka` ceiling, empty duct, singular.

Time convention `e^{-i omega t}` (matching `fs_bem::helmholtz`):
`Im k > 0` decays, mass-like reactance is negative imaginary, closed
pipe `Z_in = +i Zc cot(kL)`.

- `modal` module: the multimodal (m = 0 radial mode) image —
  `mm_input_impedance(duct, state, omega, loss, termination, n_modes,
  extra_slices) -> ModalResponse` with the N x N input impedance matrix,
  the plane (0,0) element, and per-mode local cutoffs at the throat.
  Modes `psi_n = J0(gamma_n rho/R)/|J0(gamma_n)|` with `gamma_n` the
  roots of `J1` found in-crate (double-double power series + bisection —
  no transcribed constants); per-mode `k_n = sqrt(k0^2 - (gamma_n/R)^2)`
  from the LOSSY plane wavenumber, evanescent modes kept decaying, never
  clipped; `Zc_n = Zc_0 k_0/k_n`. The chain recurses a REFLECTION matrix
  (bounded under evanescence) from the mouth backward; junctions couple
  mode sets through closed-form Lommel projection integrals; cones and
  flares STAIRCASE into short cylinders whose density is one arm of the
  convergence-ladder disclosure. Tone holes refuse in this image
  (`BadParameter`); the plane-wave image keeps them (mm-001..mm-006).
  `modal_characteristic_impedances` and
  `modal_reflection_from_impedance` are the public seams for runtime
  consumers (the fs-couple MM characteristic-line realizer), keeping
  the `Im k >= 0` branch rule and the `Zc_n = Zc_0 k_0/k_n`
  derivation single-sourced here.
  `PreparedModalDuct::input_reflection{,_tabulated,_load,_flanged}` retains
  that recurrence's `ModalReflectionResponse` before any input-impedance
  inversion. `at_references` converts its pressure/flow waves by a right solve
  into positive real per-mode references; signed power uses `diag(1/Zref)`.
  `plane_reflection` imposes zero higher-mode inlet flow, the `Z00` source
  closure, rather than matching those incident ports. Both avoid an `I-R`
  inverse at inlet flow nodes. Existing impedance queries retain their true
  poles, and load, cutoff, staircase and loss-model admissions remain intact.
  A plane source excites only its exactly connected native modal block;
  disconnected free resonances have zero forced amplitude. Both directions
  of every nonzero coupling remain in that solve, without tolerance pruning.
  A singular source-connected block still refuses, and mouth observation
  retains the complete original modal coordinates with those free amplitudes
  zero.
  `PreparedModalDuct::mouth_waves{,_tabulated,_load,_flanged,_matrix}` also retains
  the native mouth map `U_mouth=H a_native` from that same recurrence.
  `MouthWaveResponse::excite` resolves arbitrary coherent incident modal
  pressures at positive real references with one source-boundary solve for
  both reflection and mouth flow. Its plane-source observation keeps zero
  higher inlet flows. Neither forms `Z_in` or `U_mouth/U_in`, so a moving
  mouth can remain observable at an inlet flow node. Strict tables retain
  their original mouth reference and support; existing impedance APIs and
  their physical poles are unchanged.
  `ModalReflectionResponse::drive_sources` applies the existing
  `network::PortExcitation` law in original retained-mode order: prescribed
  complex volume flow, or `P + Zs U = p_open` with a finite passive complex
  source impedance. Zero prescribed flow closes that mode; zero pressure
  leaves its impedance connected and able to absorb other coherent sources.
  `MouthWaveResponse::drive_sources` observes the same solved native waves.
  This admits simultaneous higher-mode drives and mixed pressure/flow
  conditions without an input-impedance inverse. Only exactly disconnected
  unforced components take zero amplitude; every nonzero modal coupling is
  retained and driven singular components refuse. Source equations use
  bounded impedance weights and row scaling, retaining native evanescent
  phases. Returned physical inlet fields carry signed generator work,
  independently computed nonnegative source resistance loss, and actual
  power into the duct. One generator may absorb another's work; powers are
  never added from separate incoherent runs. These are independent scalar
  source impedances at one harmonic frequency, with the original complete
  duct coupling, not a source-bank or arbitrary causal impedance fit.
  `Closed` imposes zero normal volume flow on every retained mode, and
  `IdealOpen` imposes zero pressure on every mode. Their terminal pressure
  reflection matrices are respectively `+I` and `-I`, including evanescent
  modes; propagation retains the original decaying round-trip factors.
  These conditions feed both input impedance and the complete mouth-flow map.
  Junctions solve the original pressure/flow constraints in forward-wave
  coordinates with one LU shared by reflection and mouth transmission.
  Internal pressure or flow nodes need no impedance/admittance inversion.
  Focused outlet regressions compare quarter-/half-wave junction nodes with an
  independent simultaneous wave solve, enforce both continuity equations at
  exact mixed `R=+1/-1` eigenvalues with propagating and evanescent modes, and
  check full lossless cross-mode power conservation. These checks do not
  extend the existing modal truncation, staircase or loss-model claims.
  `mm_input_impedance_load` supplies an explicit finite plane-mode impedance
  with nonnegative resistance to that same recurrence. It retains every
  interior modal coupling and the matched higher-mode mouth closure. Runtime
  consumers use it for an independently declared DC limit without extending a
  positive-frequency table. It establishes neither causality of an arbitrary
  supplied impedance law nor experimental validity of a radiation bake.

- `modal::mm_profile_impedance(profile, state, omega, loss, load, modes,
  steps) -> ModalResponse` (IRP M2.1-W3b): CONTINUOUS multimodal m = 0
  propagation on a smooth `RadiusProfile`, after Pagneux, Amir &
  Kergomard (1996, Part I). It integrates the coupled modal equations
  `P' = (R'/R) A P + Z' U`, `U' = Y' P - (R'/R) A^T U` from the mouth to
  the inlet with no staircase. The coupling is closed form:
  `A_mn = 2 gamma_n^2 s_m s_n / (gamma_n^2 - gamma_m^2)`, `s_n = sgn J0(gamma_n)`.
  It is derived in the module doc from the Bessel ODE and orthogonality,
  with no quadrature.
  - Each fixed step is a fourth-order two-node Gauss-Magnus exponential
    of the `2N x 2N` generator, applied to a homogeneous pair
    `P/Zref=X a`, `U=Y a`. Normalizing by `X+Y` uses a positive real
    reference wave and crosses internal standing-wave nodes. Only the
    final inlet impedance forms `Zref X Y^-1`; true input poles remain.
  - `MAX_EVANESCENT_STEP = 8` refuses a step whose `max_n |Im k_n| |h|`
    would put the O(1) propagating entries below accuracy. The error is
    "refine Riccati steps"; it never silently degrades.
  - `ModeCount` is admitted up to `certified_mode_cap()`, which is
    computed as 1 plus the number of `J1` roots below
    `BESSEL_CERTIFIED_X = 64` (21 modes). `RiccatiSteps` uses the W3a caps.
  - `MouthLoad` selects `Analytic`, `Tabulated`, or `Matched`
    (Pagneux's infinite-pipe end). Analytic `Closed` and `IdealOpen`
    impose the exact ideal condition on every retained mode, as in the
    staircase. Scalar radiation and tabulated loads retain the disclosed
    matched higher-mode closure; `Matched` matches every mode.
    The continuous matched boundary stores modal admittance
    `U_n/P_n = k_n/(k_0 Zc_0)`. At a transverse cutoff it retains finite
    pressure with exactly zero axial modal flow, instead of first forming
    an infinite characteristic impedance. The tapered-field regression
    checks this limit from propagating and evanescent sides and closes
    acoustic work through the same pressure/flow solution. A genuine inlet
    impedance pole still refuses.
    The staircase admits an exact transverse cutoff inside a finite section
    or at either endpoint for physical impedance and mouth-flow observations,
    through a private finite reference and the exact pressure/constant-flow
    transfer `P_left = P_right - i k_0 Zc_0 L U_right`,
    `U_left = U_right`. Its junction equations and retained mouth-flow map
    use that same response. Ordinary propagation is unchanged; native inlet
    and mouth characteristic coordinates still refuse at cutoff. A scalar
    mouth load retains the zero-admittance limit of its matched higher modes;
    a pressure-release mouth or full physical matrix retains its own boundary
    equation. The conserved cutoff flow is formed directly, so a truly closed
    channel retains its exact input-impedance pole. G1/G3 tests
    compare full input-impedance and mouth-flow matrices with independent
    simultaneous pressure/flow equations, approach cutoff from both frequency
    sides, and verify invariance under subdivision of the cutoff section.
  - Losses follow the staircase rule: `segment_wave` for the plane mode,
    `k_n` from the lossy `k_0`, `Zc_n = Zc_0 k_0/k_n`. A uniform section
    reproduces both exactly.
  - `ModalResponse` gains `steps_used` and, for the continuous image,
    `tail_bound_estimate = |Z00(N) - Z00(N/2)|`.
  - `RadiusProfile::slope` supplies the analytic `R'` for every shape.
  - `bessel_j0` keeps its double-double series below 26, so every
    staircase argument keeps its bits. Above 26 it switches to the
    generated Hankel expansion.
  - The staircase retains its physical projections and `MAX_MODES = 8`
    as the O(dx) comparison rung; wave-coordinate junction arithmetic changes.
- `modal::mm_profile_field(profile, state, omega, loss, load, modes, steps,
  inlet_flow) -> ModalField` (IRP M2.1-W3b): the continuous field behind
  that impedance, driven by a prescribed inlet modal flow (a plane piston
  of volume flow `q` is `[q, 0, ..]`).
  - It keeps both normalized pressure/flow maps and each step's backward
    reference-wave map. After solving the inlet flow constraint once,
    it reconstructs pressure and flow separately at every station. A closed
    end and internal zero-flow nodes retain their finite pressure.
  - `ModalField` holds the stations (ascending from the inlet), `P_n`, `U_n`
    and the axis pressure `sum_n P_n psi_n(0)`, `psi_n(0) = 1/|J0(gamma_n)|`.
  - It refuses invalid inlet flows and singular inlet impedance, while
    admitting closed mouths. Memory is `O(steps N^2)`, with no growing
    cumulative inverse-flow matrix. Observation leaves impedance bits intact.

- `profiled_tone_hole_shunt` / `profiled_tone_hole_junction` (IRP M5.5-W2
  seam qualification): a tone hole whose chimney is a chain of duct sections
  (cylinders, cones, profiles) from the bore outward, for example an undercut
  cone under a cylinder. There is no new `Segment` variant.
  - The chimney is the plane-wave chain of its sections, terminated flanged
    open, rigid closed, or as the vent admittance blend.
  - The junction keeps the cylindrical hole's inner length (Lefebvre and
    Scavone 2012 Eq. 13 from Dubos et al. 1999 Eq. 73; it
    extends a cylindrical first section, otherwise a cylinder of the
    bore-side radius is prepended) and the Nederveen series length, at the
    bore-side radius. There is no mutual term.
  - One cylindrical section is `tone_hole_shunt` bit for bit.
  - Refuses: no sections, a tone-hole section, an invalid section, or a
    bore-side radius not below the bore.
  - `PROFILED_CHIMNEY_LIMITATION` states the 1-D model's omission of the
    junction's evanescent near field. Comparisons through it carry that
    limitation, so they never authorize omitting a real undercut; the 3-D
    multiport (M2.4-W2) is the acceptance route.
  - Tested in `fs-couple/tests/simplification_equivalence.rs`
    (`profiled_chimney_reduces_to_cylindrical_tone_hole`): the shunt is bit
    identical, a constant-radius profile agrees to 8.2e-14, and the 2-port
    agrees with the `Segment::ToneHole` chain to 1.9e-15. Refusals are tested
    there too.

- `dg` (IRP M2.2-W3a): the lossless variable-area plane-wave system
  `(A/ρc²) p_t + q_x = 0`, `(ρ/A) q_t + p_x = 0` in the time domain, by
  nodal DG on Legendre–Gauss–Lobatto elements of order `p`.
  - `DgDuct::new(duct, gas, DgMesh { elements, order }, inlet, outlet)`
    meshes `Cylinder`, `Cone` and `Profile` segments (at least one element
    each). Its mass matrices integrate the exact `A(x)` by Gauss–Legendre
    rules doubled until they repeat to 64 ulps.
  - `DgDuct::new_with_gas_field` consumes the same `AxialGasField` as the
    frequency-domain propagator. The material owner reevaluates primitive
    temperature/composition at every mass quadrature point, giving the actual
    `A/(rho*c*c)` and `rho/A` weights. Derived gas coefficients are never
    interpolated. Both matched boundaries use their own exact endpoint gas.
    Geometry boundaries and nonuniform-field stations are exact element
    boundaries; the requested total element count must cover those spans.
    A uniform field delegates the original constructor bit-for-bit. The
    complete primitive field and source cards remain available through
    `gas_field()`; `gas()` is the inlet reference state, with explicit
    `inlet_gas()`/`outlet_gas()` accessors. Unequal field/geometry lengths,
    insufficient elements and material/source/phase refusals return before
    publishing an operator. Temperature and composition are prescribed and
    frozen: no mean flow, heat/species evolution or viscothermal loss is added.
  - `DgDuct::with_viscothermal(poles, band_hz, maximum_relative_error)` adds
    both viscous-flow and thermal-pressure memory from `fs_phs::ZkDiffusive`.
    This attachment admits identical circular cylinders with uniform material
    gas only; taper, profile and nonuniform gas-field requests refuse explicitly.
    Density, viscosity, gamma and Prandtl number come from the bound material.
    Constant normalized wall coefficients commute with the exact DG mass maps.
    Every positive arm adds a negative-semidefinite coupling to its retained
    storage coordinate. Poiseuille drag and both complex Bessel wall operators
    are retained without adding the inviscid L/C twice. The declared pole band
    is a separate error axis from spatial and exponential convergence.
    `total_dofs()` includes every memory state; the same 2048-DOF cap applies.
    The augmented physical operator changes the state identity, so pre-attachment
    states cannot silently enter it. Initialization starts wall memory at zero.
  - `DgDuct::with_spatial_viscothermal(DgWallResolution)` extends the SAME
    memory/state/exponential owner to the original cone/profile geometry and
    primitive gas field. Positive Gauss points reevaluate the source gas and
    original radius; derived transport is never interpolated or taken from
    the inlet. Each arm couples through `sqrt(w*C0)*Mp^-1/2*phi` or
    `sqrt(w*L0)*Mq^-1/2*phi`, preserving the full DG mass maps.
    Wall quadrature (order+1 through 64), mesh and pole count are independent
    convergence axes. The reported band errors are sampled constitutive
    errors at those points, not a spatial or broadband accuracy certificate.
    A single exclusive memory enum prevents attaching either wall route twice.
    `wall_stored_energy_j` retains wall energy; `wall_dissipated_power_w`
    independently evaluates nonnegative physical drag/relaxation squares for
    BOTH routes. The cumulative ledger still infers loss rather than separately
    integrating it. Uniform exact-mass and spatial routes are compared against
    each other, exact-Bessel cylinder impedance, Poiseuille drag and the closed
    volume isothermal limit. Native execution of the new spatial tests is pending.
  - `DgDuct::with_molecular_relaxation(RelaxationState)` consumes the shared
    material's evaluated internal heat capacities and relaxation times. It
    couples molecular and circular thermal diffusion in one pressure law,
    `kappa(s)=1/(rho R T) [1-R sum_n w_n s/(s cp(s)+d_n)]`, where
    `cp(s)=cp_inf+sum_j C_j/(1+s tau_j)` and the original positive Bessel
    measure supplies `w_n,d_n`. It REPLACES the old thermal block and retains
    the old shear block; adding independent thermal and molecular shunts would
    count compressibility twice. Frozen pressure mass and positive thermal/
    molecular loss squares advance in the same augmented exponential.
    Original equilibrium gas/source metadata and physical p/q observations
    survive. Empty/zero-capacity reservoirs preserve the old operator bitwise.
    The attachment accepts uniform gas with either uniform cylindrical wall
    memory or the original spatial wall quadrature on cones and radius
    profiles, or a bare variable-area adiabatic duct. Each spatial point keeps
    its original local Bessel measure and normalized pressure projection;
    surviving viscous coordinates are explicitly reindexed before the joint
    thermal/molecular coordinates are appended. No radius average is used.
    A spatial attachment adds `elements * quadrature_points * poles * J`
    states for J active molecular reservoirs. That evaluated-state API refuses
    nonuniform gas; the pointwise-law API below handles the original field.
    Evaluated-only attachments lack a source law for live gas changes. The
    source-backed uniform transfer is described below.
    Compliant and Maxwell material walls can subsequently use the frozen
    pressure map. Independent molecular loss is separate from wall loss in
    harmonic responses and their coupled power accounts. The existing dense
    cap includes every new radial/reservoir coordinate.
    The frozen mass rescaling preserves the original pressure mass, not a
    quadrature-lumped replacement. At finite axial quadrature, the effective
    pressure operator is `s [I + sum_q (B_inf*kappa_q(s)-1) v_q v_q^T]`.
    The quadrature projectors sum to identity only when that rule resolves
    the original area-weighted mass. Consequently the exact isothermal or
    equilibrium storage limit is not claimed at unconverged quadrature on a
    tapered or curved profile. Axial quadrature, mesh and radial pole counts
    remain independent refinement axes. This is the local-cylinder Webster
    wall model; spherical-cone and three-dimensional corrections are absent.
    `with_molecular_relaxation_field[_controlled](RelaxationAbsorption)`
    resolves that SAME material law through the original `AxialGasField` at
    every original thermal quadrature point and adaptive pressure-mass point.
    A varying field requires the spatial wall owner. The frozen pressure mass
    is integrated on the original element basis, retaining all source/geometry
    station splits. For `T=Mp_inf^(-1/2) Mp_eq^(1/2)`, retained pressure
    couplings use the congruence `T L T^T`, and ports use `T B`; the roots are
    not assumed to commute. Every old thermal functional becomes
    `sqrt(C_inf(x)/C_eq(x)) T v_eq`, with its own local cp and reservoir rates.
    Shear histories, original matched boundary impedances and physical p/q
    remain intact. Subsequent compliant walls consume the frozen mass map.
    Uniform fields delegate the original path bitwise; an all-zero law keeps
    the original operator. Non-relaxing regions retain their thermal arms.
    `molecular_relaxation_field_dofs[_controlled]` counts the exact complete
    state before dense allocation; inactive zero-capacity reservoirs do not
    consume states. Count admission validates field stations and thermal
    points, while construction also checks adaptive mass points. At finite
    quadrature the physical pressure map is the exact frozen mass plus the
    quadrature of `A(x)*(kappa(s,x)-1/B_inf(x))`; its isothermal limit still
    needs axial refinement. No temperature/composition average, background
    transport or live molecular-history transfer is substituted. Five native
    regressions cover local constitutive Schur elimination, quadrature
    refinement, original port/wall/loss work, uniform/zero parity and local
    reservoir count/domain refusals; their native execution remains pending.
    The original equilibrium Bessel band/error is retained; it is NOT a new
    accuracy certificate for the combined constitutive approximation. No bulk
    SK term, axial heat conduction, evolving chemistry or finite wall thermal
    feedback is implied. Four focused regressions cover shared adiabatic
    compliance, combined isothermal storage, physical loss, time/spatial
    refinement and rate-data pressure changes. Spatial regressions additionally
    compare the actual augmented Schur complement with the independently
    integrated local heat equation, refine a curved-profile quadrature, compare
    the uniform and spatial coupled pressure/loss observations, and check
    remapped shear loss, side ports and exact-time halving. Native execution
    of these new molecular tests is pending.
  - States carry a reproducible identity of the assembled operator, geometry,
    mass-coordinate transforms, boundaries and typed ports. `step`, fallible
    `sync_nodal`, and fallible `l2_pressure_error` refuse incompatible states
    before mutation, including same-sized states from a different medium.
    Independently rebuilt identical operators remain compatible. Changing
    `dt` on the same operator reanchors the lossless modal cache at the current
    physical state; it does not reinterpret elapsed steps with the new `dt`.
  - Interior faces use the alternating flux (`q̂` from the left, `p̂` from the
    right). It is energy-conserving and optimal (`p + 1`) for every `p`;
    `K_q = -K_pᵀ` holds exactly through LGL summation by parts.
  - Boundaries: `Closed`, `IdealOpen`, `Matched` (upwind characteristic),
    `Resistive(DgResistance)` and `Port(PortId)`. A port holds an inflow `q` over a step and returns
    the exact impulse `ΔX = ∫ p dt`, so its work is exactly `e ΔX`.
    `DgBoundary::resistive(R)` admits a finite positive pressure/volume-flow
    resistance [Pa s/m3]. Its reflected pressure coefficient is
    `(R-Zc)/(R+Zc)`, using the original endpoint medium and area; the outlet
    and inlet use opposite outward-flow signs. The characteristic flux and
    native positive boundary-loss squares belong to the same generator in
    transient, harmonic, frequency-derivative and pole paths, including
    molecular memory and material rebuilds. The legacy `matched_absorption_w`
    field includes physical load absorption AND the nonnegative upwind residual
    penalty. For peak phasors, `alpha=R/(R+Zc)`, `beta=Zc/(R+Zc)` and outward
    sign `s`, physical load power is `R*|beta*(p/Zc+s*q)|²/2`; the extra
    numerical loss is `|beta*p-s*alpha*Zc*q|²/(2*Zc)`. Their sum is the native
    boundary loss used for the DG energy balance; it is not all physical heat.
    This is a constant real load,
    with no reactive, frequency-dependent or measured-radiation claim.
  - `propagator(dt, tol)` is the exact exponential, with no RK, trapezoid,
    implicit-midpoint or generalized-alpha step.
    - Without wall memory and with lossless boundaries the energy-coordinate operator is skew. It is
      diagonalized by the SVD of its coupling block, from the symmetric
      Jordan–Wielandt matrix (`householder_eigh`). The certificate is the
      larger of the relative singular residual and the basis orthogonality
      defects.
    - `Matched`, `Resistive` and viscothermal memory are dissipative and non-normal. They use a scaled Taylor
      series with squaring, certified by a rigorous truncation bound carried
      through the squarings plus an a-posteriori halving estimate.
    - A certificate above `tol` refuses (`FS-DUCT-PROPAGATOR-CERTIFICATE`).
    - Where the series certificate refuses with a finite value on a duct of at
      most `SERIES_DD_MAX_DOFS = 512` DOFs, the series is re-evaluated once in
      double-double (`dg/series_dd.rs`) against the same `tol`, never loosened:
      `A = L dt / 2^s` is formed exactly, the Taylor series runs to a scaled
      1-norm remainder of 1e-32, `halving` is the Frobenius distance between
      the double-double `phi_0` at `s` and at `s + 1` squarings, and the
      rounding of the result to f64 is counted as one ulp per entry (`2^-52`
      times the Frobenius norm of the largest of `phi_0`, `phi_1`, `phi_2`).
      The certificate is `max(carried, halving) + rounding`. A duct that passes
      the f64 certificate keeps the f64 series bit for bit and never reaches
      this path; one the double-double series cannot certify returns the f64
      refusal with the f64 residual. Measured (dry air at 305 K, 1 element of
      order 1, 6 mm, 60 poles over 50 Hz to 20 kHz, 244 DOFs, dt = 1/96000, 13
      squarings): the f64 certificate is 1.03e-11, 1.10e-11 and 1.27e-11 at
      radii 1.5, 1.55 and 1.6 mm (`halving` is the f64 rounding floor; `carried`
      is under 4e-14) against `tol` 1e-11, the double-double certificate is
      2.4e-15 in about 6 s of release CPU, and the f64 matrices differ from the
      double-double ones by 5.4e-12, 6.8e-12 and 5.0e-12 (Frobenius).
      `certificate_residual()` of a duct that took this path is the
      double-double certificate (about 2e-15, dominated by the rounding term).
    - There is no Krylov path: more than `MAX_DG_PROPAGATOR_DOFS = 2048` DOFs
      refuse in `new` and `propagator`.
  - `DgPropagator::step` returns each port's `ΔX` and an `EnergyLedgerRow`
    whose stored energy is that of the reconstructed physical state.
    - For the lossless image and lossless boundaries `E(t) - E(0) - W` is a conservation check.
    - For `Matched`, `Resistive` or wall memory the absorbed energy is inferred from the deficit
      (unclamped), so `balance_checked` is false.
  - `prepare_boundary_energy` independently integrates the physical characteristic
    load power and its numerical upwind mismatch on the same complete held-input
    trajectory. Each channel comes from its original positive source square;
    neither is inferred from storage disappearance. Endpoint material, area,
    outward orientation, all retained memories and every source/history cross
    term remain. Only `load_absorbed_j` is physical boundary work;
    `numerical_loss_j` must never become deposited heat. Warm observations use
    caller-owned scratch without an exponential or allocation. The existing
    source-integral owner bounds the full state to 128 coordinates; the two
    caches share explicit preparation byte/work limits.
  - `step_with_boundary_energy` advances the original `DgPropagator` and uses
    `candidate_from_trajectory` to check its independent interval energy closure
    before publishing the state. For this complete balance, internal porous,
    viscothermal, molecular and compliant-wall attachments refuse until their
    independent losses are supplied by a composed accounting window. Read-only
    boundary integrals still support those full trajectories. Wrong source or
    clock, nonfinite data, excessive residual or cancellation leave the original
    state and accepted clock intact. Earlier history keeps its original scope;
    this does not certify spatial accuracy, the entire historical balance, a
    reactive load, or a measured radiation model.
  - Origin: QuietLotus's uncommitted 2026-10-16 work, reworked (see the
    commit for what changed).

- `TabulatedLoad` + `input_impedance_load` / `input_impedance_tabulated`
  / `modal::mm_input_impedance_tabulated`: the measured/baked mouth-load
  lane (bead zolja). The TABLE is the source of truth: admission
  enforces strictly increasing positive omegas, finite rows, and
  passivity (`Re Z >= -tol |Z|`); queries linearly interpolate and
  REFUSE outside the support (`FS-DUCT-OUT-OF-TABLE`) — nothing
  extrapolates. THE `ka` LIFT: the low-`ka` analytic fits keep their
  `MAX_RADIATION_KA` refusal exactly as before; only tabulated loads
  play above it, inside their own support. In the modal image the table
  loads the PLANE mode; higher modes keep the disclosed matched-mouth
  closure (tl-001..tl-004).

  `TabulatedMouth` optionally binds that table to an explicit axial mouth
  reference, radius, resolved exterior gas and finite nonnegative real DC
  impedance. `validate_mouth` requires geometry agreement within 1 nm, exact
  gas agreement and every stored impedance row to be passive at a fixed
  1e-12 relative tolerance, regardless of the source import tolerance.
  This is caller-declared metadata, not validation of the source measurement
  or bake. The root `MouthLoad` re-export is the same selection type used by
  the modal authority. Existing frequency-domain calls remain compatible;
  scalar time-domain consumers require the physical reference and full band.

- `FingeringTable` / `Fingering` (music bead 3ez8g.6.1 — the deferred
  fingering-tables slice consumed): typed chart-side fingering data
  over a duct template. The template's tone-hole GEOMETRY never
  changes; a fingering re-states only the hole states, and both the
  TMM and characteristic images consume the same table. Admission:
  template must carry holes, one state per hole per fingering, unique
  labels; an unknown label REFUSES by name (never a silent no-op).

## Invariants

1. Segment 2-ports are built numerically from exact analytic basis
   solutions (plane/spherical waves with the transmission-line
   relation `U = S p'/(i k z_specific)`) — never transcribed matrices.
   Oracles: lossless closed/open cylinder matches `+i Zc cot(kL)` /
   `-i Zc tan(kL)` to 1e-9; the cone reproduces the cylinder in the
   zero-taper limit; the (p, U) determinant is exactly 1 (constant
   Wronskian, `r` proportional to apex distance); half-cone
   composition equals the whole cone to 1e-9.
2. A near-complete closed-open cone resonates at ALL harmonics
   `n c / (2 L_apex)` (the classic conical-bore result, within 3% on
   the committed fixture).
3. The lossless unflanged quarter-wave ladder lands on
   `(2n-1) c / (4 (L + 0.6133 a))` within 0.5%; the viscothermal
   ladder sits below it by the independently computed dispersion
   deficit (measured ratio 1.006/0.998/1.000 across three peaks).
4. Resonance Q of a closed viscothermal cylinder matches the
   closed-form Kirchhoff wall-loss `Q = k/(2 alpha)` within 3%
   (measured 0.6%) — the loss model validated through the full TMM
   machinery against an independent expression.
5. The thermal loss share for air is the `(gamma-1)/sqrt(Pr)` factor
   (measured 1.475x viscous): a dropped thermal term fails loudly.
6. `Re Z_in >= 0` across the band for radiating viscothermal ducts
   (sign pin); lossy peaks flatten below lossless ones (dispersion
   sign pin).
7. Ambient parameterization: lossless resonances scale with
   `sqrt(T_hot/T_cold)` against the independently computed constant.
8. Repeat evaluations are bitwise identical.
9. MEASURED-DATA VALIDATION: the Ernoult 2021 four-hole cylinder
   (Acta Acustica 5:47, CC-BY Table 1 geometry; measured curves
   published via openwind, GPLv3) — the five-fingering first-peak
   ladder reproduces the measured 283/332/449/619/770 Hz within an
   authored 30-cent envelope (Dalmont inner matching on `b/a`
   removed the old systematic -8..-20 cent flat bias) with the
   monotone fingering-ladder doctrine check; plus the exact-cascade
   tone-hole algebra pin
   (1e-12), open-raises/closed-perturbs contrasts, and hole refusals.
10. (Review round) The Zc/impedance correction is pinned by the
   INDEPENDENT sqrt(Z_series/Y_shunt) transmission-line route (complex
   square roots, physical-branch selection) with the review's three
   surviving eps_z mutants asserted OUTSIDE the second-order band;
   contracting cones match port reversal and the lumped
   cavity-compliance limit (9.5e-4); the flanged ladder lands on
   0.8216a; chained same-radius halves equal the whole through
   input_impedance to 1e-10 in both loss arms.

11. Multimodal gates (music bead 3ez8g.4.1): the N = 1 modal image
    degenerates to the scalar plane-wave path on stepped-cylinder
    chains within 1e-9 relative (measured 1e-10 class); modal
    wavenumbers are the analytic `sqrt(k^2 - (gamma_n/R)^2)` in both
    regimes. Their shared normal-wave calculation subtracts dimensional real
    wavenumbers before scaling and factors the difference of squares, so
    adjacent representable frequencies retain their long axial wavelengths
    on either side of cutoff. Double-double expanded-dispersion controls cover
    those neighbors, finite exact-cutoff references, original wide-tube/Bessel
    phase and attenuation, weak-loss evanescence and wave-scale invariance.
    Modal impedance forms `Zc_0 * (k_0 / k_n)` without an intermediate
    dimensional product; the original plane-mode values remain exact.
    The junction projection matrix matches independent in-test
    quadrature to 5e-9; a sudden expansion's evanescent modes add a
    purely reactive, convergent impedance shift; and on a trumpet-like
    flare the mode ladder is settled at the top (N=4 vs N=5 <= 1 cent,
    measured 0.19) while the plane-wave and multimodal peaks differ by
    3.22 cents at worst (mm-001..mm-005). The recorded 8-cent trigger
    floor was set from a reading with the wrong peak sign; it stays on
    the record as the ignored `mm_005_plane_wave_trigger_floor`, failing.

12. Tabulated-load gates (bead zolja): admission refuses short,
    unsorted, non-finite, and non-passive tables; interpolation is
    exact at nodes and linear between them; out-of-table refuses on
    both sides; the analytic `UnflangedOpen` still refuses at
    `ka > 1` while a table covering the same frequency plays
    (tl-001/tl-002); and an fs-bem-baked bell table moves a throat
    cylinder's dominant peak by hundreds of cents relative to the bare
    unflanged fit, on the record (tl-003: 1188 -> 852 Hz, -576 cents).
    The committed bake artifact `data/radiation/bell-fixture-zl.tsv`
    is schema-, resolution- (ppw >= 6), and passivity-gated on every
    run; minting is an explicit `--ignored` test.

## Error model

Typed `DuctError` refusals with stable codes; validity is refused by
name (narrow tubes, radiation `ka`), never silently degraded.
Diagnostics (`min_shear_number`, `mouth_ka`) ride on every response.

## Determinism class

Bit-deterministic across runs on a platform: sequential fixed-order
assembly, `fs_math::det` transcendentals, dense 2x2 complex solves via
`fs_la::eigen_complex::lu_complex`.

## Cancellation behavior

Pure short-running functions; sweeps are caller-chunkable per
frequency. No `Cx` integration (tracked with the workspace-wide
`frankensim-ccmn` effort).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None.

- Breath vs hall (music bead 3ez8g.3.5): the emergent demonstration
  that ambient state is physics — one clarinet-scale bore, three
  moist-air states, first-impedance-peak pitch in cents. Cold dry
  hall (10 °C) vs warm saturated breath (37 °C): 94.7 cents; at fixed
  body temperature HUMIDITY ALONE moves the peak 17.5 cents, within
  0.2 cents of the analytic sound-speed-ratio prediction (17.3) — the
  executed duct and the mixture rule agree independently.

## Conformance tests

`src/levine_schwinger.rs::tests` (IRP M2.1-W1): G2 eight independent
35-digit WH reference rows at ka=0.01/0.1/0.5/1/2/3/3.5/3.8 (1e-3 relative),
plus independent fsci-special Bessels and tanh-sinh quadrature (1e-8 relative);
the corrected static/low-ka limits; G1 32/64/128/256-node refinement, final
pair below 1e-10 and informative coarse rung; G0 cutoff and node cap/cap+1
refusals, passivity and negative mass-like reactance; G3 measured legacy-fit
model-form band; G5 bitwise repeat. `tests/duct_conformance.rs::dt_006_levine_schwinger_thin_wall_termination`
checks the lossless 0.30 m x 8 mm cylinder against an independent closed-form
load transfer at 50 frequencies through ka=3.8 (1e-10 relative), with per-check
JSONL receipts. The existing cross-ISA sweep golden must remain unchanged.

`tests/duct_conformance.rs` (bead 3ez8g.13.2; the reimplementation
contract through the public surface, independent oracles): dt-001
the closed lossless cylinder matches `Z_in = +i Z0 cot(kL)` under
e^{-i omega t} to 1e-16 (the -i form belongs to e^{+i omega t});
dt-002 the vanishing-taper cone degenerates to the cylinder (8e-6)
and the ideal-open pipe peaks at c/4L (2e-4); dt-003 wide-tube Q
follows the sqrt-frequency law across the first two resonances
(0.3%); dt-004 refusals by name (narrow-tube shear floor,
non-physical parameters, empty duct); dt-005 the unflanged
(0.6133 a) and flanged (0.8216 a) end corrections move the
quarter-wave peak by the textbook effective-length ratios (3e-4).
`tests/ernoult_corpus.rs` carries the registered corpus fixture.
Inline unit modules stay where they are cheap; nothing was weakened.

Inline `tests` module: lossless closed forms; quarter-wave end
correction + dispersion deficit; four cone oracles; Kirchhoff-Q;
passivity/flattening/thermal-share pins; hot-duct sqrt(T) law; named
refusals; bitwise determinism.

`src/modal.rs` `modal_tests`/`modal_flare_tests`, cases mm-001..mm-006 —
Bessel self-certification (J0' = -J1, root residuals 1e-14, mode
orthogonality and junction projections vs independent quadrature),
analytic cutoffs both regimes, plane-image degeneracy (stepped chains
1e-10 class; cone staircase converging with slice density), evanescent
junction inertance (reactive, two-step-net convergent — equal-N mode
matching has the classic oscillating truncation tail, disclosed),
refusals + bitwise repeats, and the flare convergence ladder + trigger
(peak tables logged per N and per staircase density; the first
measure-mode run caught a coarse-staircase artifact posing as a treble
mode shift — the trigger is therefore judged with BOTH arms on the fine
staircase).

`src/dg/tests.rs` (IRP M2.2-W3a), one JSON line per rung:
- `dg_lgl_nodes_exact` (G0): exact to degree `2p - 1` (1e-14), and
  summation by parts.
- `dg_mass_matrices_integrate_the_exact_area` (G0): a unit field mapped
  through `to_energy_coords` gives `1ᵀ M 1` per cone element, which matches
  the closed-form `∫ A/(ρc²)` and `∫ ρ/A` to 1e-13; measured 2.7e-15.
- `dg_cylinder_ir_matches_dalembert` and `dg_cone_ir_matches_spherical_exact`
  (G1/G2): Gaussian pulses at rest travel 0.75 L and reflect once.
  - Exact solutions use images: even at a closed end and odd at an open end
    for the cylinder; `r p` with odd images for the open/open cone.
  - The h-ladder, K = 24..96, is gated at `p + 1 ± 0.2` through fs-mms.
    Measured orders: p = 2 gives 3.01 and 3.06, p = 3 gives 4.02 and 4.03,
    p = 4 gives 5.00 and 5.02 (cylinder, then cone). K = 16 was
    pre-asymptotic.
  - The p-ladder at K = 16 at least halves the error per order.
  - A linear `Profile` reproduces the `Cone` to 2.4e-14.
- `dg_energy_ledger_lossless` (G0):
  - Over 1e5 steps on closed/closed and closed/open, physical-energy drift
    is 1.3e-15 and 1.6e-15 (1e-12 allowed). The ledger agrees with the
    independently computed nodal energy to 6e-16.
  - Two ports balance their exact `e ΔX` work to 2.7e-13.
  - A matched end is passive and absorbs the pulse.
- `dg_impedance_matches_tmm_lossless` (G2): the first 6 peaks of a port/open
  cylinder against the Lossless TMM poles, within 0.1 c.
  - The DG impedance's own poles (port-coupled `σ_k / 2π`) match to 7.2e-8 c.
  - FFT of a 1 s windowed impulse response matches to 0.0065 c. The window
    biases peaks as `σ²`: 0.25 s gives 0.099 c.
- `dg_port_coupling_dt_ladder` (G1): a step-averaged held effort converges
  at order 2 ± 0.2 in Δt; measured 2.05.
- `dg_propagator_certificate` (G0): measured 1.5e-15 (skew) and 1.3e-14
  (matched) against 1e-13; an unachievable tolerance refuses by name.
- `dg_refusals` (G0): order and element caps at cap and cap + 1, the DOF
  cap, `A <= 0`, tone holes, an empty duct, shared port ids, `dt` and
  `tol`, and unknown, non-finite or foreign port inputs.
- `dg_bitwise_repeat` (G5).

`src/modal/riccati/tests.rs` (IRP M2.1-W3b), one JSON line per rung:
- `mm_bessel_certified_to_gamma16` (G0): `bessel_j0_certified`, `J1` and
  the `J0' = -J1` identity match an independent spectral quadrature to
  1e-13 on [0, 64]; measured about 1.7e-15. It reports, without gating,
  the legacy `bessel_j0`'s 1.4e-7 at 26.
- `mm_mode_cap_refusal` (G0): the computed cap is 21; cap and cap+1;
  steps 0 and cap+1; the evanescent-step guard at its boundary.
- `profile_slope_matches_central_differences` (G0).
- `mm_riccati_n1_equals_plane_riccati` (G2): N = 1 matches the W3a
  plane Riccati to 1e-10.
- `mm_riccati_cylinder_decouples` (G2): closed-form `i Zc cot kL` and
  its long-evanescent-span limit `Zc_n` to 1e-12; off-diagonals zero.
- `ideal_mouth_reflects_every_mode_in_both_modal_solvers` (G1/G3):
  a short cylinder retains measurable evanescent returns and exercises
  higher propagating modes. Both solvers compare every reflection entry
  with `+/- exp(2 i k_n L)` to 5e-11 absolute.
- `pressure_release_field_annihilates_every_mouth_pressure_mode` (G1)
  checks zero terminal pressure and `U_n(L)=U_n(0)/cos(k_n L)`.
  `rigid_cap_blocks_all_modal_mouth_flow_after_junctions` (G1/G3)
  checks the complete zero-flow map across expansions and contractions.
  These are ideal-boundary regressions, not measured radiation validation.
  Native execution of these new regressions remains unverified.
- `mm_riccati_matches_extrapolated_staircase` (G1/G3): the staircase is
  O(dx), gated at order 1 +- 0.2 on slice multipliers 4/8/16/32. Its
  first-order Richardson limit agrees with the continuous result to
  1e-4 on a cone and a 400-cone exponential polygon; measured 2.5e-5
  and 1.3e-5. Multipliers 1/2/4/8 were pre-asymptotic (order 1.38).
- `mm_riccati_step_ladder` (G1): order 4 +- 0.2 via fs-mms; observed
  4.00.
- `mm_riccati_mode_ladder` (G1): uses the Amir, Pagneux & Kergomard 1997
  Table I trombone bell. `|dZ00|` shrinks monotonically for N = 1 to 16.
  Liveness: N = 1 vs N = 8 moves its peaks by -15.5, -36.6 and -61.0 c.
- `mm_riccati_pagneux_cases` (G2): the exact one-mode exponential horn
  (Part I App. E) to 1e-9, above and below cutoff; measured 9e-14.
  Also the Part I 45-degree cone at 7 and 17 modes: reciprocal, with a
  shrinking tail.
  - It also checks the one open figure by the same authors: Amir, Pagneux
    and Kergomard 1995 (WIT Computational Acoustics, Fig. 1). That is `|p|`
    on the axis of a 0.5 to 4 m exponential horn at 0.3 and 0.9 f_c, read
    at 20 points under OD17 with half-widths 0.005 and 0.015.
  - The reads follow the paper's ANSYS line, a converged reference. So the
    comparison uses our converged value: |p| at the admitted mode cap (21).
    The allowance is the half-width plus the declared algebraic mode tail
    (`mode_tail`, shared with `mm_riccati_mode_ladder`). That tail is fitted
    per point on the N = 1..16 increments, carried to the cap and multiplied
    by the safety factor 2.
  - The agreement is reported, not gated. Measured: 18 of 20 reads agree.
    - z = 4 m at 0.9 f_c misses by 0.0003 (0.0168 against 0.0150 + 0.0015).
    - z = 4.5 m at 0.9 f_c has no declared tail: its fitted order is 0.26,
      against the model's own order > 0.5 condition. The on-axis series
      alternates between even and odd N near the mouth.
  - Gated: N = 1 misses both piston reads by more than the half-width (it
    misses 19 of 20 reads), and step refinement moves every compared value
    by less than 1e-3 of the half-width (at most 3.3e-9).
- `mm_field_cylinder_modes_closed_form` (G2): per-mode outgoing and
  decaying waves on a cylinder, with axis weights checked against quadrature,
  to 1e-12; measured 9.4e-14.
- `mm_field_n1_equals_exact_webster` (G2): the one-mode field of the
  exponential horn station by station to 1e-9; measured 8.5e-13.
- `mm_field_power_flux_conserved` (G0): the lossless axial power flux is
  constant over every station to 1e-10, with propagating (8 kHz) and
  evanescent (600 Hz) higher modes; measured 4.9e-14. Also checked: the inlet
  `P = Z U_in` and the matched mouth `P_n = Zc_n U_n`.
- `mm_field_refusals` (G0).
- `mm_riccati_reciprocity_and_power` (G0): `Z = Z^T` and lossless power
  balance to 1e-10.
- `mm_riccati_bitwise_repeat` (G5).

`src/lib.rs` `tabulated_load_tests` + `bell_bake_artifact`, cases
tl-001..tl-004 and the committed-artifact gate — table admission /
interpolation / refusals, the `ka` lift (analytic refusal and tabulated
success at the same frequency), the fs-bem end-to-end bell bake with the
logged peak shift, and the modal plane-mode table lane. The bake driver
itself is certified in fs-bem (`radiation_bake`, zb-001..zb-003:
pulsating-sphere oracle inside the solver's own tested bands, sweep
refusals including too-coarse-never-extrapolate, and the
divergence-theorem closure/orientation pin on the lathe).

## No-claim boundaries

- Time-domain DG is frozen, no-mean-flow plane-wave propagation. Spatial wall
  memory uses the local cylindrical ZK/Webster approximation on a taper;
  it is not the spherical-cone correction or a full 3-D wall solution.
  - Finite wall-temperature feedback, independent integrated wall dissipation
    and the full impedance-peak gates of M2.2-W3b remain open.
    There are no side branches or radiation (W3c), moving geometry (W3d) or
    valve dynamics (W3e). Tone-hole segments refuse.
  - The matched boundary's certificate includes an a-posteriori estimate,
    not an enclosure, and its absorbed energy is inferred, not checked.
  - Propagators are dense, `O(N³)` to build, and capped at 2048 DOFs; there
    is no Krylov path.
  - Port coupling holds the effort for a step, which is first order in Δt
    for point-sampled inputs and second order for step averages.

- Continuous multimodal image (M2.1-W3b): published Pagneux benchmark
  results exist only as figures, so no 1 % comparison against printed
  values is claimed. The one open figure (WIT 1995 Fig. 1) agrees at 18
  of 20 reads, at read error (1 to 5 %) plus the declared mode tail. That is
  reported, not gated. Otherwise agreement is shown against exact
  solutions, the independent staircase limit and conservation laws.
  - Mode convergence is algebraic. On the 45-degree cone, 7 vs 17 modes
    differ by 3.1 % in `Z00`, so `tail_bound_estimate` is an indicator,
    not a bound.
  - Scalar radiation and tabulated loads terminate higher modes matched;
    closed and pressure-release ends impose their exact condition on all
    modes. Per-mode boundary-layer loss is approximated as in the staircase,
    and holes and C0 profiles are out of scope.
  - Accuracy above `MAX_EVANESCENT_STEP` is refused, not degraded.

- Wide-tube first order refuses `rv < 10`. `LossModel::Bessel` uses
  the shared fs-phs exact law on its admitted shear range [1e-6,1e6],
  with cancellation-free `1-F` below |ζ|=12. Invalid/out-of-domain data
  refuse; there is no interpolated narrow branch or silent zero-loss result.
  Both store Helmholtz `k` (`e^{ikx}`), not telegraph `γ`.
  G2 `bessel_small_rv_series_matches_poiseuille_limit` checks derived
  finite-rv R/L/C corrections at 1e-10 relative with explicit omitted-term
  bounds. The leading Poiseuille/isothermal limits alone differ by more
  than 1e-10 at rv=.1. `bessel_refuses_instead_of_falling_back` covers
  bad inputs; `narrow_cone_bessel_no_fallback` requires decreasing
  12/24/48-slice errors against a 96-slice A coefficient, order 1.5..3
  and final error <1%. The specified 0.5..2mm cone at 50Hz has rv approximately 2..10
  in room air, below the wide-tube floor rather than below one.
  Native qualification, before/after peak shifts and golden replay remain
  batch-pending. No continuous-profile/3-D convergence claim is made.
- Straight smooth isothermal walls. A [`fs_phs::WallPin`] on
  `input_impedance_wall` adds the locally reacting shunt
  `Y' = 2π a slant / (r − iωσ + i K/ω)` to the gas `Y'`
  (`slant = √(1+(dr/dx)²)`, `1` on a cylinder; same pin
  as the ODE cell shunt). `input_impedance` is rigid.
  No roughness or distributed porous liners; the network's separate
  `PorousRigid` termination is a normal-incidence boundary. No mean flow (QUIESCENT medium,
  `M̄ = 0`; through-flow absent by construction), no nonlinear
  (high-amplitude) propagation. AMPLITUDE BOUNDARY: these claims hold
  for peak local acoustic Mach < 0.01; beyond that they shrink or
  escalate one rung per the falsifier in
  `docs/DECISION_MUSIC_MEAN_FLOW.md` (rung A; the `k/(1-M²)` hack is
  NEVER-listed there).
  slice's own mid-radius (lossless without a wall stays the
  exact one-shot `e^{±ikx}/x` 2-port; a wall follows the
  local radius and slant, so that path slices too). The multimodal
  expansion for strongly flaring horns now EXISTS (`modal` module;
  plane-wave and multimodal peaks differ by 3.22 cents at worst on a
  trumpet-like flare). Its own v1 boundaries: m = 0 modes only
  (axisymmetric bores and sources), no tone holes, no mean flow (the
  same quiescent/amplitude boundary as the plane path above; escalation
  per `docs/DECISION_MUSIC_MEAN_FLOW.md`);
  scalar radiation and tabulated mouth loads terminate higher modes
  into their own characteristic impedance (a matched-mouth approximation;
  exact closed/pressure-release ends act on all modes). The plane
  mode can play a TABULATED bell load via
  `mm_input_impedance_tabulated` (bead zolja), while the analytic
  plane load keeps its `ka` refusals; the higher-mode radiation coupling
  remains the disclosed boundary. Per-mode viscothermal loss is carried through the
  LOSSY plane wavenumber (`k_n^2 = k_0^2 - (gamma_n/R)^2`), so the
  wide-tube validity boundary binds per mode through the plane
  mode's shear number, and no independent higher-mode boundary-layer
  model is claimed; validation against measured instrument
  impedance remains the brass-gates bead's scope.
- Unflanged radiation is the low-`ka` Levine–Schwinger fit
  (ceiling 1.0, refused by name). A flanged mouth, a bell or an open
  tone hole, is ONE multimodal flanged-pipe model at every `ka`
  (`flanged_pipe_impedance`, Zorumski 1973). The aperture radiation
  matrix over `FLANGED_MODES = 16` axisymmetric duct modes comes from the
  King spectral integral, and evanescent modes are eliminated by Schur
  complement. One mode is exactly the closed-form piston
  (`fs_phs::baffled_piston_impedance`). Measured ladder at `ka = 1e-3`:
  end correction 0.8488 → 0.8330 → 0.8263 → 0.8236 → 0.8224 → 0.8221 a
  for 1/2/4/8/16/24 modes, toward the flanged-pipe 0.8216 a (Norris &
  Sheng 1989).
  - The previous fit-below / piston-above switch jumped by ~0.19 z0 at
    `ka = 1`, which no causal characteristic line can realize.
  - Refused above `FLANGED_MAX_KA = 28`. This is the fixed-node
    quadrature's design limit, not a validity edge of the model (the
    multimodal load is exact for every `ka`). It was 24 until MB 13958 (a 59.5 mm
    saxophone bell reaches `ka` 26.2 at the 24 kHz Nyquist of a 48 kHz clip), and 20 before that, until
    `flanged_design_is_measured_across_and_beyond_the_cap` measured the
    design: the quadrature `Z_00` against the closed-form piston is 3.5e-14
    at `ka = 20`, at most 6.5e-14 through 26, 2.9e-13 at 28, and loses the
    1e-12 gate at 30 (2.0e-11; 3.6e-8 at 34, 1.5e-5 at 38). The 16-mode
    against 24-mode load differs by 1.1e-3 to 1.4e-3 over `ka` 20 to 28, flat
    in `ka`, so mode truncation does not worsen with the lift. A mode exactly
    at cutoff drops out of the Schur complement (`ζ = ∞`, the continuous
    limit), so the new cutoff inside the band (`α_7 = 22.76`) is handled the
    way `α_1` to `α_6` were. Values at `ka <= 20` are bit-identical to before.
    The raise to 28 is measured on the FULL 16-mode matrix: against a design of
    twice the nodes on every rule, the largest entry difference over the largest entry is
    1.3e-14 at `ka = 24`, 6.7e-14 at 26 and 7.6e-14 at 28 (gate 1e-12; receipts
    `IRPDUCT_FLANGED_MATRIX_CAP`). 28 is the last measured point that holds the Z_00 gate (30 has lost
    it). The cutoffs `α_7 = 22.76` and `α_8 = 25.90` both lie inside the admitted band and are
    straddled by `flanged_lifted_band_holds_the_gates_across_a_cutoff`. The equivalent-load
    builder (`modal::equivalent`) keeps its own band, `ka` 24, the one its claims were measured to.
  - The plane-mode TMM above a bore's first cross-mode cutoff stays the
    disclosed 1-D boundary.
  - A full exterior BEM of an unflanged pipe is still the recorded successor.
- Tone holes are the compact T-junction (Nederveen series + Dalmont
  inner + chimney wall law + `Y = σ Y_open + (1−σ) Y_closed` vent
  mix + mutual series `t_m ∝ e^{−s/a}` from neighboring open
  holes). That mutual series term is a bore-junction correction, not an
  exterior radiation matrix. The Ernoult dataset is the regression floor.
- The gas state inherits `fs_material::gas` boundaries (ideal gas,
  phase validity unchecked, calorically perfect gamma).

## Generic frequency-domain networks (IRP M2.1-W8)

`network::{DuctNetwork,NetworkNode,NetworkEdge,network_port_impedance}` solves
connected pressure/volume-flow graphs, including parallel paths and self-loops.
Every edge owns a complete `Duct` chain, oriented input->output; nodes are ideal
common-pressure junctions, explicit loads or labelled external ports. Currents
are positive into the network. `NetworkResponse::z` is row-major `p=Z U`, in
Pa s/m³ under exp(-i omega t). The port list follows caller node-array order.

Stable node/edge IDs are required. Assembly and LU use canonical integer indices
sorted by those identities, not a hash-map traversal; reindexing nodes changes
only the returned port permutation. Each edge consumes the existing chain owner
through its stable local-wave scattering composition and physical admittance
stamp. If an edge's pressure-to-flow chart or the resulting nodal solve is
singular or exceeds its condition allowance, the same composed edge scattering
operators are retained in the complete graph solve. The equations
`(I-S)p - (I+S) R U = 0` and nodal volume-flow balance preserve finite loaded
half-wave resonances and antiresonances without an artificial loss, frequency
shift or geometry subdivision. No opposite signed load probes or global
growing ABCD product are needed. Propagation, loss and local chimney physics
have one owner; this alternate algebraic elimination does not change them.

`JunctionCorrections::ChainLocal` retains existing compact-hole corrections.
`Disabled` retains each complete chimney and mouth, but removes its compact
inner/series/mutual junction corrections. Bare graph junctions are ideal;
corrections are never added implicitly. `JunctionMultiport` instead supplies
an explicitly identified, frequency-specific plane-port admittance, with exact
bindings to every incident edge end. Its terminal pressures remain distinct.
The supplied matrix must be reciprocal within its existing relative 1e-12
transpose tolerance and have a positive-semidefinite complete Hermitian work
form. The shared impedance/admittance check forms `(Z+Z^H)/2` with safe
midpoints, rejects negative diagonal work and nonzero work on an exact zero
diagonal, then applies diagonal congruence and pivoted complex LDL with a
1e-12 numerical allowance on the equilibrated work form. Reactive magnitude
and another port's larger resistance cannot hide active work. Imaginary mutual
work is checked even when its transpose defect lies inside the separate
reciprocity tolerance. This is not evidence that a 3-D/modal
producer's geometry, discretization or evanescent-to-plane projection is valid.
No such producer or local junction correction is synthesized by this module.

Caps are 128 graph nodes, 256 edges, 32 labelled ports, 4096 aggregate segments
and 256 pressure unknowns after feature expansion. Structural admission runs
before dense allocation. Disconnected graphs, invalid indices, duplicate IDs,
zero axial-length edges and absent ports refuse. The retained-wave route adds
two inward-flow unknowns per edge, capped at 768 total unknowns before allocation.
It uses pressure-valued currents `R_edge U` and row equilibration; the ordinary
nodal route retains its original arithmetic and smaller factorization. Both
complete solves have full infinity-norm condition estimates and refuse above
1e10 or on nonfinite/singular operators. In particular a genuine undamped
closed-network pole still refuses. `wave_constraint_edges` records the selected
representation (zero for the nodal route). Accepted edge estimates report
composition and admittance conditioning on the nodal route, and composition
conditioning alone when currents are retained. The graph condition then refers
to the dimensionless row-equilibrated constraints. These are floating-point
solves, not interval accuracy certificates for every graph. The returned
open-circuit N-port impedance itself must exist: a load attached later through
`drive` cannot regularize an already singular open-circuit network query.

G1/G3 tests `network_retains_scattering_at_half_wave_and_low_frequency`,
`network_half_wave_subdivision_preserves_loaded_response`,
`network_half_wave_antiresonance_is_not_a_closed_cavity_pole` and
`network_half_wave_multiport_retains_reciprocal_mutual_loading` compare analytic
matched loads, complex terminated cylinders, zero-pressure antiresonances and
reciprocal rank-one N-port impedances. They retain the exact queried frequency;
the subdivision comparison includes detuning on both sides of the edge poles.

Loads are explicit closed, pressure-release, passive finite impedances,
tabulated loads, a material-backed rigid porous termination, or an explicit radiation model/radius. Exact thin-wall LS is
consumed through its existing owner and explicit quadrature; legacy fits keep
their own refusals. `NetworkResponse::drive` / `driving_point` require exactly
one assignment for EVERY other external port, and the same `GasState` as the
network solve. They return pressures and currents as well as input impedance;
there is no omitted-port load, medium, wall or clock fallback. The uniform API
keeps its single explicit gas; the regional API below binds each edge separately.
Continuous axial fields within an edge and time-domain characteristic networks
are not claimed here. Calls are synchronous and bounded; frequency sweeps can be
caller-chunked, with the same existing no-Cx boundary.

### Directly loaded driving-point response

`network_drive`, `network_drive_coupled` and their `_regional` variants impose
unit flow at one active port and an explicit scalar or coupled load at every
other port. They preserve the existing open-circuit query followed by `drive`
operation order whenever that solve succeeds. Only `Singular` selects the
complete loaded scattering system; invalid inputs retain their original refusals.

The loaded KCL rows retain external currents, while boundary rows impose
`p + Z U = 0`, with `U` into the graph. Closed ports impose `U=0`. The load matrix
is never inverted, so pressure-release boundaries and singular passive mutual
loads remain valid. At most 31 external currents add to the retained edge
currents for prescribed-flow driving; finite-impedance pressure sources retain
their currents too, admitting 32 external currents and a shared cap of 800
total unknowns before the dense allocation. The same
row equilibration and full infinity-norm condition ceiling of 1e10 apply; a
true pole of the fully loaded network still refuses. Labels, active-port
partition, frequency, passivity, edge gas records and exterior admission remain
mandatory. This solves the supplied load problem without requiring its
open-circuit N-port impedance to exist.

All four `fs-couple::NetworkDrivingPoint` response methods use these entry
points, including their causal line, tract and radiation consumers. The original
N-port query continues to require finite open-circuit `Z`.
`network/tests/loaded.rs` defines regressions for half-wave scalar and mutual
loads, pressure release, a rank-one passive load with a pressure-release
combination, mean power balance, regional gas binding, bit parity with the
original admitted route, and invalid load refusals. The driving-point adapter
has a matching half-wave regression.

### Coherent simultaneous network excitation

`network_drive_coherent` and `network_drive_coherent_regional` prescribe 1..=32
`PortFlowSource` values at the same physical angular frequency. Each source is
a complex peak volume flow in m3/s under `exp(-i omega t)`, with its authored
phase retained. Every remaining external port has exactly one explicit scalar
or coupled impedance boundary. A zero source remains a prescribed zero-flow
boundary; source ports are never silently terminated or normalized. The source
model is ideal prescribed volume flow, with no implicit source impedance.

The existing network operator, regional material bindings and complete loaded
scattering equations remain authoritative. All source amplitudes share one
factorization per loaded representation, including when the actual loads
regularize an open-circuit pole. The source vector is combined before the
passive-port closure. `NetworkResponse::drive_coherent` reuses a previously
admitted open-circuit operator. Single-unit-source entry points delegate to the
same equations and retain their original arithmetic. Source order cannot change
the summation order; compensated complex sums retain cancellation residuals.

`NetworkCoherentResponse` returns physical peak pressures in Pa and inward
volume flows in m3/s, followed by signed mean port powers
`0.5 Re(p conj(U))`. Source work, external-load work and net work into the graph
use the combined fields, including the interference cross terms. Individual
sources may absorb work and individual mutually coupled mouths may receive
work; neither is clipped. Net graph work includes internal nodal terminations,
gas losses and mechanical wall work and is not a heat-source attribution.
Frequency, source finiteness/uniqueness, full boundary partition, passive load
admission and original graph/conditioning caps remain mandatory.

`network/tests/coherent.rs` compares unequal-arm pressure and flow to independent
line equations; checks constructive and destructive interference and signed
source work at an exact half-wave open-circuit pole; closes full mutual loads;
and exercises regional-gas dephasing, common-phase rotation, source-order
invariance, unit-source bit parity and invalid/zero-source boundaries. These
are harmonic linear-model checks. The API does not infer source statistics,
cross-frequency coherence, nonlinear excitation, or time-domain beat envelopes.
The `coherent_network` example takes the relative source phase in degrees and
prints physical pressure, flow and signed power for two equal duct arms feeding
an explicit matched scalar load; 0 and 180 degrees exercise addition and cancellation.

### Coherent finite-impedance generators

`network_drive_sources`, `network_drive_sources_regional` and
`NetworkResponse::drive_sources` admit mixed `PortSource` values. Each
`PortExcitation` is either an ideal peak volume flow or a pressure generator
with `p + Zs U = p_open`, all on the existing `exp(-i omega t)` clock. `p_open`
is complex peak pressure in Pa, `Zs` is finite source impedance in Pa s/m3,
and `U` points into the network. Re Zs must be nonnegative; zero admits an
ideal pressure source. These are externally declared linear source laws,
not inferred transducer models or an active-feedback controller.

The actual source flows are solved together with all other source, graph and
exterior interactions. An unexcited pressure generator retains its impedance;
setting `p_open=0` does not open or remove that port. The source resistance can
therefore dissipate energy even when coherent interference cancels radiation.
Source ports and explicit scalar/coupled loads must partition every port once.
Independent `PortSource` impedances remain diagonal at the source boundary.
`CoupledSourceBank`, `network_drive_source_bank`, its regional counterpart and
`NetworkResponse::drive_source_bank` additionally close a complete reciprocal
driver-internal impedance matrix: `p_i + sum_j Zs_ij U_j = p_open_i`. The bank
reuses the labeled, frequency-bound `CoupledTermination` operator carrier;
its full diagonal and mutual terms belong to the source itself, independently
of the full exterior operator. An additional scalar/flow source list may be
empty or mixed with the bank. Every source bank port is unique and disjoint
from all other sources and loads. Independent banks can share a block-diagonal
operator. Zero open-circuit pressure retains every internal mutual term.

The complete source matrix must be finite, reciprocal and passive under the
shared diagonally equilibrated Hermitian-work admission above. Negative mutual
resistance and either sign of reactance are valid;
entrywise clipping or diagonal-only passivity checks are not used. Reciprocity
is checked on the full complex matrix with the same relative tolerance. Exact
query frequency, original source identity and finite peak pressures bind the
input. Shared source/exterior admission uses only the dissipative work form
for passivity scaling, retaining rank-deficient and lossless operators without
a resistance floor. Admission does not repair the operator.

The ordinary closure adds the complete source impedance to the same loaded
port equations and combines pressure and flow excitation in one right-hand
side. The retained scattering closure adds `p + Zs U = p_open` directly,
without inverting Zs or its diagonal.
It therefore keeps ideal pressure sources, rank-deficient exterior loads and
regularized open-circuit poles. All 32 ports may be finite-impedance sources.
Each representation uses one factorization for the complete source vector,
with the existing condition cap, canonical port ordering and compensated
complex reductions. A maximum of 32 total source ports is checked before
allocation; source-bank admission uses at most 32-by-32 complex Hermitian
scratch and O(N^3) preparation work. The prescribed-flow and single-unit source APIs use the same
boundary assembly, retaining unit-source arithmetic.

`NetworkSourceResponse::fields` contains actual pressure, flow and signed
interface work. Additional per-port and total generator powers use
`0.5 Re(p_open conj(U))`. `source_dissipations_w` retains signed per-port
internal work `0.5 Re((Zs U)_i conj(U_i))`; an individual mutually coupled port
can exchange negative work, including through purely reactive coupling, and
is not a local heat attribution. For scalar impedances this reduces to
`0.5 Re(Zs) |U|²`. The total `source_dissipation_w` contracts the complete
Hermitian source operator after solving the combined coherent fields. This
avoids cancellation of large reactive port exchanges hiding a small real
loss. The passive total is nonnegative up to numerical admission/solve error;
individual terms and total roundoff are never clipped.
Flow generators have no modeled internal impedance, so their generator work
equals interface work. Passive-load ports have zero generator/internal-source
entries. Generator work can be negative; internal reactive work is not heat.
The balance is generator work = source dissipation + source-interface work,
and source-interface work = exterior-load work + net graph work, to numerical
solve accuracy. Source loss is never folded into exterior radiation or clipped
out of an interference null.

The additional `network/tests/coherent.rs` regressions compare matched-line
pressure dividers (including ideal pressure and half-wave poles), independent
unequal-line elimination, destructive interference with nonzero source loss,
negative generator work, mixed pressure/flow drive with full mutual loads,
regional gases, source-order invariance and 32 simultaneous pressure sources.
They reject nonfinite excitation and active/nonfinite source impedance. The
`network/tests/source_bank.rs` regressions additionally compare full complex
mutual source laws to independent two-line elimination, including regional
media; recover the diagonal limit; preserve bank permutation and common phase;
retain internal loss at a radiation null; keep signed resistive/reactive port
exchange; close simultaneous scalar/flow sources and a full exterior load at
an open-circuit pole; and refuse active/nonreciprocal, mislabeled, wrong-clock,
oversized or incomplete banks and a true loaded differential pole. These
new regressions require native execution before claiming numerical validation.
The `coherent_network` example optionally accepts a second argument for source
resistance / Zc, holding `|p_open|=Zc*1e-6 Pa` and reporting actual source flows
and internal source work. Optional third/fourth arguments add mutual source
resistance and reactance / Zc, retaining the complete passive reciprocal bank
and signed per-port exchange (`-- 180 0.5 -0.25 0.1`). The model remains linear
and harmonic: it does not
synthesize a source's impedance from geometry, supply nonlinear excitation,
cross-frequency phase statistics, or a time-domain feedback dynamics model.

### Prepared source response and partial coherence

`network_prepare_sources`, its regional counterpart and
`NetworkResponse::prepare_sources` freeze the admitted source/network/exterior
boundary at one angular frequency. Preparation supports the same independent
flow/pressure sources, full reciprocal source bank and full exterior load as
the deterministic drive APIs. Those APIs now share reusable ordinary and
retained-wave boundary assembly with preparation. One loaded boundary inverse
serves every source right-hand side; preparation never repeatedly solves an
isolated generator or discards the unexcited generators' impedances. The
retained-wave route remains available at regularized open-circuit poles, with
the existing dimension, equilibration and condition-number refusal policies.

`PreparedNetworkSources` stores complete row-major pressure/flow transfers and
the corresponding internal-source effort and Hermitian-loss effort transfers.
Output rows follow the graph's port order. Input columns are sorted by exact
source labels and carry `NetworkSourceQuantity`: peak prescribed flow [m3/s]
or peak open-circuit pressure [Pa]. Cross moments between different input
quantities therefore carry the product of those SI units. The original
amplitudes remain available as the default vector in this canonical order.
Changing medium, geometry, frequency, source impedance or loading requires a
new preparation; amplitude/phase and source-statistics sweeps reuse it.

`response_buffer` and `drive_into` reuse the existing coherent field/work
response without heap allocation during application. Every actual source
vector is combined before power evaluation. Finite-input/field/work failure
preserves the previous coherent output. `statistics_buffer` similarly owns
reusable matrices and compensated sums. `coherence_into` accepts factor-major
vectors B with `E[x x^H]=B B^H`: each factor's sources remain fully coherent;
different factors have mutually uncorrelated unit latent coefficients. Rank
one is the deterministic coherent limit. This is an explicit uncentered source
second moment, not inferred covariance, unknown random phase, or a bandwidth
model. `independent_into` accepts declared `E[|x_i|²]` and zero cross-source
moments. Its direct-column contraction avoids dense one-hot factors while
retaining the complete coupled boundary in every column.

The output contains full `0.5 E[p_i conj(p_j)]` [Pa2],
`0.5 E[U_i conj(U_j)]` [m6/s2] and `0.5 E[p_i conj(U_j)]` [W] matrices, not
diagonal powers alone. The real pressure/flow diagonal is signed mean work
into each graph port. Per-port generator and internal-source work retain
negative exchange. Total internal dissipation contracts the complete
Hermitian source operator; source/interface, exterior and graph work remain
separate. A radiation null does not erase internal source loss. The harmonic
peak-phasor average 1/2 is included exactly once; these are spectral-line
second moments, not per-Hz power spectral densities. No clipping, normalization,
cross-frequency interference or spatial coherence is inferred.

Source/port counts remain at most 32. Statistical rank is explicitly bounded
by 32 and by `NetworkCoherenceBudget::maximum_rank`. The declared complex
product budget admits at most 262144 products: rank times
`4*ports*sources + 3*ports² + 6*ports` for full factors, or source count times
`4*ports + 3*ports² + 6*ports` for independent sources. Prepared storage has
four bounded transfer matrices; statistics use bounded output and compensation
matrices. All application paths allocate nothing and contain no factorization
or passivity eigenanalysis. Refusal invalidates every statistical getter, so
partial contractions cannot be published as a valid statistic.

`network/tests/prepared.rs` contains G1/G3 regressions for independent regional
two-line response columns and repeated coherent application; analytical complex
covariance contractions of every port-pressure/flow matrix entry and source
work; common/differential-mode statistics at an exact half-wave pole;
independent-source/direct-factor parity; mixed Pa and m3/s generators with full
internal/exterior matrices; negative reactive port exchange and small real loss;
canonical ordering; bounded-work and invalid-output behavior. The native tests
require execution before claiming numerical validation. The `coherent_network`
example uses preparation and accepts a fifth coherence-magnitude argument,
e.g. `-- 180 0.5 -0.25 0.1 0.6`, to compare the declared partial-coherence
statistics with its coherent reference using the same physical boundary.

### Finite-window observations of solved network port fields

`network::observation::PreparedNetworkObservation` observes the actual solved
pressure p [Pa] and boundary volume velocity U [m^3/s] from multiple
`NetworkCoherentResponse` lines. It preserves each frequency-specific duct,
source and exterior-load solution; it does not substitute or re-solve a network.
`NetworkObservationScope` explicitly declares one ordered set of physical
ports, their existing flow orientation, and a common source clock. Labels and
order are checked, but those checks cannot certify equal original topology or
material ownership: `NetworkCoherentResponse` does not retain that owner.
The caller must provide responses for the declared common physical scope.

An optional deterministic mean field may be combined with explicit joint
proper-complex factor banks satisfying E[xi_r] = 0,
E[xi_r conj(xi_s)] = delta_rs and E[xi_r xi_s] = 0. Frequencies interfere
within each bank; deterministic and factor second moments then add.
No Gaussian, stationary, PSD-bin-width or cross-frequency independence
assumption is inferred from an ordinary list of phasors. Authored frequencies
remain in rad/s, matching the original solver and shared
`fs_fft::harmonic_window` kernel.

Equal-frequency pressure and volume-velocity fields are coalesced in
double-double arithmetic before forming products. All retained high/low
cross-products pass through the shared finite-window kernel, preserving small
beat residuals and contributions that would disappear if grouped fields were
rounded back to f64. The observer reports deterministic means, ensemble
uncentered pressure and volume-velocity mean squares, signed mean pU [W] per
port, and the signed sum of boundary work. U is volume velocity, not particle
velocity. Finite-window boundary work includes reversible acoustic storage;
it is not a material-heating, dissipation or radiated-power attribution.
There is no certified relative guarantee at every cancellation null.

The immutable prepared owner copies only admitted line data and scope labels;
observations borrow its labels and source clock. Explicit port, line, pair-work
and workspace budgets are checked before allocation, with hard caps of 256
factors and 4096 total lines. Kernel work is shared across ports, and
equal-frequency grouping reduces the retained quadratic work. Preparation and
evaluation poll cancellation, refuse nonfinite/invalid states, and publish no
partial result; the same owner remains reusable after a cancelled observation.

Eight authored regression tests cover real solved network responses against
analytic propagation and direct time integration, proper-factor phase ensembles,
sub-ulp beat residuals, retained low components in later cancellation, coherent
versus independent sources, signed reactive boundary work, clock-shift
covariance, scope and budget checks, nonfinite inputs, cancellation and replay.
These Rust tests are unexecuted because the native process runner is unavailable.
Independent JavaScript time-integration references agreed within 1.56e-14
absolute error for the tested port moments, and retained both a 1.38e-25 weak
beat moment and negative reactive boundary work. They validate reference
equations, not Rust compilation.

### Regional material and exterior binding

`network::molecular::MolecularNetwork` binds each exact edge identity to its
original evaluated `RelaxationState` and optional circular shear/thermal
diffusion spectra. At every requested angular frequency, the original
`MolecularDuct` owner supplies its complex storage and absorption two-port.
Those blocks enter the existing fully loaded scattering equations, without
constructing an equilibrium-gas network impedance or fitting attenuation.
The joint molecular/thermal pressure law is retained; independent thermal and
molecular shunts are not added. Radial diffusion eigensolves occur at binding
and their positive spectra are reused throughout a frequency sweep.

The returned `PreparedNetworkSources` retains complete pressure/flow transfers,
coherent source phases, scalar or coupled source/load impedances, signed work
and existing statistics/finite-window consumers. It can close a loaded graph
even when an open-circuit impedance would be singular. The original
`NetworkMedia` records and explicit exterior remain accessible. Each molecular
state must exactly match its edge's gas; matching only equilibrium sound speed
does not admit a different material. Gas heat and internal boundary work are
not separately attributed by the graph's net work balance.

This path admits frozen cylinders, cones, profiles, branches and loops with one
gas state per edge, common static pressure and an optional original locally
reacting mechanical wall per edge. Chimneys must be explicit graph branches
with declared mouth boundaries; embedded compact tone holes refuse. The aggregate propagation-block cap, original wall
frequency support, graph condition/capacity bounds and cancellation are
preserved without resolution reduction. The focused tests in
`src/network/molecular/tests.rs` compare independent complex line equations and
source work, regional branch interference with a full reciprocal source bank,
joint wall/molecular chain subdivision, half-wave loaded closure and exact
binding/capacity refusals. Native execution is pending because the current
checkout lacks required sibling repositories.

#### Interior fields on original molecular branches

`MolecularNetwork::prepare_fields` accepts a `MolecularNetworkFieldRequest`
with physical frequency, source clock, complete source/load conditions,
original geometry probes and the existing `NetworkFieldBudget`. It returns
`PreparedMolecularNetworkFields`, which borrows the original molecular network
and exposes its native `PreparedNetworkFields`. That same loaded inverse
supplies external ports and internal pressure/directed volume-flow transfers.
Cycle-mean particle velocity uses the actual section area. Coherent samples,
proper-factor finite-window moments and recorded Welch cross spectra reuse
the existing contraction and observation owners without another graph solve.

The original molecular owner prepares each edge's caloric response once per
frequency. Its joint molecular/thermal diffusion waves, authored segment cuts
and actual cone slices are retained through field preparation. A cylinder or
cone interior point splits its original local-wave block; it does not evaluate
an equilibrium wave or resample material at a nearby radius. Profile probes
use original Magnus-panel cuts. Prefix/suffix scattering avoids growing reverse
propagators on opaque paths. Regional edge identities, reservoirs, wall spectra,
source-bank coupling and the independent exterior remain on the borrowed
network. Sound-speed location metadata is the equilibrium reference; the
complex molecular wave determines actual phase, storage and attenuation.

No independent `LossModel` overrides this path. In particular, the equilibrium
`prepare_cylinder_absorption` API explicitly refuses these fields rather than
reporting zero loss or assigning Bessel heat to the coupled molecular law.
The molecular wrapper supplies the source-bound cylinder absorption below.
Signed internal power is transported work, not a caloric-deposition partition.
Original `NetworkMedia` wall pins and source-owned mechanical walls now enter
the same composed molecular waves, as described below. Their gas diffusion
and mechanical displacement remain separate constitutive contributions.
The original aggregate block cap, probe/transfer bounds, frequency support,
loaded conditioning and cancellation remain; no numerical axis is reduced.
The dense loaded solve is bounded and polled immediately before/after.

`src/network/molecular/tests/fields.rs` compares independent complex traveling
waves at loaded half-wave poles and opaque lengths, regional branch fields
and coherence with a full coupled source bank, original joint wall/molecular
fields across cylinder/cone/profile segment cuts, and independent converging
and diverging spherical-wave fields. It also checks unsupported equilibrium heat, retained native mechanical pins,
original frequency support, budgets, probe bounds, cancellation and
deterministic replay. Native execution requires the actual pinned dependency
graph; source review is not a native runtime result.

#### Positive volume absorption of original molecular cylinders

`PreparedMolecularNetworkFields::prepare_cylinder_absorption` binds pairs of
existing probes in the same authored cylinder and returns the actual cell
volume together with independently positive viscous, Fourier and molecular
losses. `sample` combines coherent source amplitudes before squaring;
`observe_coherence` uses the same complete source coordinates and retains
interference inside each covariance factor. Distinct factors add positive
cycle-mean powers. No Gaussian, proper-process, finite-shutter or additional
cross-frequency assumption is imposed.

The source-owned spatial preparation retains each probed cylinder's exact
native complex Cp, propagation wave and borrowed material/diffusion spectra.
Optional absorption preparation queries no new material, solves no new radial
problem and evaluates each selected original cylinder's coefficients once.
For the original circular thermal mode, `w_n=g_n/[lambda_n*(gamma-1)]` and
`D_n=Cp+i*Cp_eq*lambda_n/omega` in exp(-i omega t). Fourier and reservoir
pressure-loss coefficients are respectively proportional to
`sum w_n*Cp_eq*lambda_n/|D_n|²` and `sum w_n*omega*Im(Cp)/|D_n|²`, with the
original wall-law factor `A/(rho*T0)`. Their sum is the SAME native shunt's
real part; no equilibrium thermal shunt is added to molecular absorption.
The bare molecular modulus retains its original `A*R/p0` normalization.
Empty-reservoir wall response retains the original equilibrium shunt exactly.
Viscosity uses the native positive Foster series resistance.

The existing endpoint-anchored positive two-wave integral and double-double
source contractions now serve both equilibrium and molecular cylinders.
There is no boundary-power subtraction, growing reverse propagation,
radial/axial resampling or inferred attenuation-to-heat conversion. Peak-to-mean
factors occur once. Pressure/velocity nodes, opaque intervals and cell
partitions retain coherent interference. Equal endpoints give zero volume and
loss. Overlapping cells are not automatically summed or deposited.

Only `viscous_power_w` is declared direct caloric heat. `thermal_power_w` and
`molecular_power_w` are availability losses and do not themselves specify local
mean caloric deposition or transport between gas and walls. The existing `absorbed_power_w` is their
independently positive gas sum. `wall_work_w` separately records mechanical
work delivered to a bound wall; `total_removed_power_w()` adds gas and wall
work. End loads and numerical loss are excluded from both physical channels.
This cylinder method refuses cone/profile cells, probe pairs from different
cylinders, reversed or invalid pairs, unsupported coefficients, excessive
cell/factor work and cancellation. Spherical-cone cells have the separate
source-retaining method below.
An optional absorption refusal leaves the admitted pressure/flow field usable.

`src/network/molecular/tests/absorption.rs` checks the original series/shunt
work against independent thermal-mode and individual reservoir-temperature
losses, physical interval work, coherent partitioning and cubic pressure-node
loss, independent spatial quadrature and source factors, opaque and empty-law
limits, geometry/source/budget refusals and cancellation. These are synthetic
implementation fixtures, not empirical gas validation. Rust formatting/parser
and whitespace checks passed; native execution remains pending because the
host cannot build the actual pinned dependency graph within its resources.

#### Positive spatial losses in original molecular spherical cones

`PreparedMolecularNetworkFields::prepare_cone_absorption` binds pairs of
existing probes contained in one original spherical-wave slice. A whole
native cone is covered by cells at its original slice cuts; crossing an
unprobed cut refuses. Each probe retains at most its two adjacent original
slice records. The source network, exact Cp, diffusion spectra, composed wave,
mechanical wall admittance and original midpoint radius remain the owners.
There is no new graph factorization, material query or radial eigensolve.
The returned cells retain authored coordinates, slice identity, actual endpoint
radii and frustum volume; equal endpoints give exact zero. Overlap is explicit
and neither powers nor cells are automatically summed or thermally deposited.

For the native exp(-i omega t) spherical solution, define
`q=r*p/r_ref`, `Z_ref=z_specific/A_ref` and `alpha=s/(i*k*r)`.
The normalized flow is
`U*r_ref/r=[(1-alpha)*F*exp(i*k*x)-(1+alpha)*B*exp(i*k*(L-x))]/Z_ref`.
Both wave amplitudes are anchored at their respective cell endpoints, so no
growing reverse propagation is evaluated. The existing positive analytic
pressure-wave integral supplies Fourier, molecular and mechanical-wall forms
exactly for this native slice. Viscosity includes the spherical induction
term; replacing it by a uniform-cylinder velocity form is not valid.
Specific constitutive coefficients remain frozen at the ORIGINAL slice radius.
Their area scaling, including the effective mechanical shunt, is the scaling
of that original spherical approximation, not a newly evaluated pointwise
wall law. Refining observation quadrature does not refine the native radial
model, cone slices, reservoir law or locally reacting wall approximation.

The viscous Gram form reuses the native Gauss-Legendre rule with positive
four-node panels. The initial panel count resolves `|k|h<=1` and relative
radius change at most one half; successive panel doubling must meet the
caller tolerance. `ConeAbsorptionControls` caps cells, panels per cell and
all node evaluations, including discarded coarse rules. Exhaustion, unresolved
quadrature, cancellation or an unrepresentable positive factor refuses without
publishing partial output. The accepted DD positive factor has constant-size
warm work. Zero viscosity bypasses quadrature exactly; the native uniform-cone
limit uses the existing analytic cylinder form.

`ConeAbsorptionQuadrature::operator_change_m` is twice the maximum change of
a diagonal or COMPLEX off-diagonal Gram entry. Multiplying it by
`|F/Z_ref|^2+|B/Z_ref|^2` bounds the change between the last two integrated
velocity forms. This is a matrix-scale refinement estimate, not a certified
error enclosure or a relative accuracy promise for a nearly cancelling
excitation. The report retains panel/evaluation counts and relative change.

The existing coherent source/factor contraction and historical
`MolecularNetworkCylinderAbsorption` channel carrier are shared. Only viscous
loss is direct caloric heat; Fourier/molecular availability and mechanical
wall work remain separate. Pressure/flow work differences are independent
checks, never the source of a positive loss channel. Magnus profiles still
require their own native within-panel fields and spatial forms.

Three tests in `src/network/molecular/tests/cone_absorption.rs` cover independent
widening/narrowing spherical fields and positive spatial work with induction,
native slice partitions and coherent factors with retained material identity,
and exact-zero/opaque limits plus work/domain/cancellation refusal and retry.
They are manufactured implementation fixtures, not empirical validation.
Rust formatting/parser and whitespace checks passed; native Cargo execution
was unavailable because the original dependency graph lacks required sibling
manifests. Source review is not a native runtime result.

#### Reciprocal material-wall loading on original molecular networks

`MolecularNetwork::new_with_compliant_walls[_controlled]` binds exact edge ids
to the original `MolecularCompliantWall` Arc owners. The complete resolved
material, membrane reduction, retained relaxation response and radius/frequency
support stay in that law; the existing `LocalMaterialWall` implementation
can pass through this seam without a new constitutive model. Existing network
constructors also consume original `NetworkMedia` pins through the native
`fs_phs::wall_specific_impedance` owner. An absent binding remains rigid.
Duplicate/unknown wall ids and overlapping media-pin/custom-wall declarations
refuse before radial spectra are prepared. Edge gas and exterior records are
retained independently.

Each edge uses the original `MolecularDuct` compliant-wall composition:
`Y_mechanical = 2*pi*r*sqrt(1+(dr/dx)^2)/Z_surface` per axial metre in
exp(-i omega t). The original gas series response and joint molecular/Fourier
pressure law remain intact. Wall compliance changes the loaded pressure/flow
solution itself. It does not add another gas thermal shunt or fit attenuation.
Cylinders, cone slices and profile quadrature use their actual source-bound
radius and surface slope. Graph branches and loops use the same reciprocal
pressure/volume-flow continuity and complete loaded source bank.

A single native frequency preparation caches the composed propagation wave
AND the checked mechanical admittance at each original material-point/slope
key. The existing chain, local field splits and cylinder work all consume
that cache. A probe neither reevaluates the wall nor changes cone material
normalization. Original block/probe/source budgets, loaded conditioning,
source-domain refusals and cancellation remain live.

For an authored cylinder, the existing positive coherent interval kernel
integrates `Re(Y_mechanical)*|p|^2/2` as `wall_work_w`. The three original gas
loss channels and the meaning of `absorbed_power_w` are preserved.
`total_removed_power_w()` includes gas absorption and mechanical wall work
without subtracting endpoint powers. Coherent source phases and covariance
factors retain their original contractions; repeated observations query no
new material. Wall work may contain structural dissipation or radiation.
It is not automatically a gas or wall caloric-deposition source.

This is a frozen small-signal, locally reacting harmonic boundary. It does not
supply axial shell propagation, mutual structural coupling, moving geometry,
mean flow, thermoelastic transport or thermal feedback. Cone/profile fields
are admitted, while their finite-cell loss integration remains outside the
current cylinder API. The native explicit rigid-admittance limit leaves the
cylindrical gas propagation and loss observations unchanged.

`src/network/molecular/tests/mechanical_wall.rs` compares independent complex
telegraph equations, original gas diffusion and a manufactured Maxwell wall's
physical work; unlike branch reciprocity and coherent source factors; tapered
fields against independent variable-area RK4 integration; and rigid/pin limits,
original source identity/domain, binding conflicts and cancellation. These are
implementation fixtures, not measured material validation. This extension's
native tests and Rust parser/formatter checks were not executed because the
workspace was unavailable; the source received a bounded independent review.

`NetworkMedia` binds a complete original `GasRecord` to every exact edge id,
plus one independently specified homogeneous exterior. Mixture composition,
NASA-9 query states and source-pack receipts remain in those records and in
the resulting `NetworkResponse::media()`. Immutable shared ownership avoids
copying all source records for each frequency. Duplicate, omitted and unknown
edge ids, incoherent media or unequal static pressures refuse before assembly.
No temperature, composition or transport coefficient is inferred or averaged.

`network_port_impedance_regional` uses the same nodal assembly and dense solve
as `network_port_impedance`. Each edge's own rho, c, gamma, viscosity and thermal
transport feed the existing wave/viscothermal owner. Embedded chimneys retain
their edge's interior gas while their exposed mouths receive the declared
exterior. All graph radiation and porous loads use that same exterior. A flanged
mouth also retains its actual incident interior gas in the original higher-mode
Schur load. Multiple unlike incident gases at one mouth do not define one modal
port plane and refuse that load; an explicit finite/coupled boundary remains
available. Exact thin-wall Levine–Schwinger radiation retains its single-fluid
domain and refuses an interior/exterior contrast rather than reinterpreting it.
`drive_bound` and `drive_coupled_bound` retain it for deferred labelled-port
loads. Pressure and volume flow are continuous at the original graph junctions;
there is no added reflection law or material-dependent output gain.

This is a stationary, pressure-matched gas field. Mixing, diffusion, mean flow,
moving interfaces and heat/species evolution are absent. Each edge is spatially
uniform; callers may explicitly subdivide geometry into edges. Cross-edge
exterior interaction still requires the existing full `CoupledTermination`
matrix from its physical producer; a regional binding does not supply one.
Existing chain-local compact-hole and radiation validity limits remain in force.

`tests/network_media.rs` defines seven focused regressions: uniform bit parity
and original-record retention; independent serial/parallel branch solutions
with N2/O2, He and CO2; separate interior/exterior and deferred load equivalence;
embedded chimney equivalence; reciprocity, incoming power and lossless pressure
scaling; ambiguous or unsupported modal mouth media; and invalid
identity/pressure/coherence refusal. These definitions and
source checks are not native numerical or experimental validation.

`NetworkLoad::PorousRigid` uses the existing `PorousGasLaw` and JCA(L)
material owner in both graph-boundary assembly and labelled-port termination.
The exact solve gas refreshes drag, inertia and thermal relaxation while pore
geometry and intrinsic permeability remain fixed. Its normal-incidence surface
impedance is conjugated from `exp(+i omega t)` to the network convention and
divided by exposed area to obtain `p/U`. Invalid geometry, incoherent gas,
source-band departure and unrepresentable conversions refuse. The existing
response gas check also prevents using an old network with a new atmosphere.
Independent cylinder solutions and `0.5 Re(p conj(U))` power balances cover
both routes, lossless and Bessel duct walls, and data-only gas/pore changes.
This uniform-pressure termination does not establish distributed lining,
moving porous frames, liquid saturation or transient thermal deposition.

`NetworkLoad::Cavity { volume_m3 }` is a closed cavity's lumped compliance
`C = V / K`, with `K` the adiabatic bulk modulus of the fluid that reaches it:
`rho c^2` of the node's one incident gas in a graph, or the chain's own
`FluidAcousticState`. The load is `Z = i / (omega C)` in the network's
`exp(-i omega t)` convention, purely reactive and shapeless. Both routes share
`network::cavity_impedance`. A node joining unlike gases, a non-positive volume
and a non-positive frequency refuse. Tests in `network/tests/cavity.rs` check
it against `V / (rho c^2)` behind a lossless and a Bessel neck, against an
equal-volume closed tube at low `ka` (within that tube's own `(kL)^2`), and on
the shared-fluid chain against the same impedance supplied directly. It holds
below the cavity's first internal mode and adds no wall loss. It is not a
distributed cavity, a moving wall or a measured sinus.

`NetworkLoad::Tabulated` plays inside its own support, linearly interpolated,
and refuses above it. Below its first row, a table bound to its mouth
(`TabulatedLoad::with_mouth`) answers that binding's explicit static limit
`dc_impedance` (0 for an exterior radiation load) on the whole gap below that
row; the series lines read the same value at their one DC probe point,
1e-3 rad/s. An unbound table refuses there as before.
The network does not check the binding's plane, radius or gas against the
port: the consumer that binds a table to a port does
(`TabulatedLoad::validate_mouth`). A test in `network/tests.rs` checks both
cases, inside and above the support as well.

`NetworkResponse::drive_coupled` also takes one `CoupledTermination`: a
row-major acoustic impedance matrix [Pa s/m³] over named external ports, with
`p = -Z U` for currents into the network. It carries the response's exact
`omega` (bitwise) and a nonempty `source_id`, for example an fs-bem aperture
matrix declaration. Its ports are always unknowns and are disjoint from the
SISO `loads`; together they terminate every non-driven port exactly once. The
block enters the port Schur complement whole, `A = Z_live + Z_L`. Admission
refuses non-finite or non-square matrices, a frequency mismatch, and active
Hermitian work under the shared dissipative-only admission above. Reciprocity is not
required: a collocation radiation matrix is reciprocal only to its
discretization error. `drive` is the no-coupled case with unchanged arithmetic.

G0/G3 `network_passivity_*` regressions exercise resistance hidden by huge
reactance or another port, negative work from complex mutual terms, an
indefinite three-port matrix whose two-port principal minors are positive,
independent factorized passive work, exact nullspaces, lossless cross-coupling,
subnormal coefficients and port-unit rescaling. These checks are pointwise;
they do not establish causality or passivity between sampled frequencies.

Compact chains retain independent exterior self loads for embedded tone-hole
mouths. The automatic six-iteration scalar correction has been removed: it
assumed a flanged downstream bell before the actual terminal was supplied and
clipped signed mutual work/reactance. It did not solve the declared coupled
boundary problem. Existing compact bore-junction corrections remain intact;
axial hole spacing alone does not declare three-dimensional mouth geometry.

Exterior interaction requires explicit mouth ports and a complete
`CoupledTermination` from the physical radiation owner, such as the shared
fs-bem aperture matrix consumed by fs-couple. Passivity constrains the whole
Hermitian matrix; a particular opening's mutual work may be negative. The
standalone `tests/compact_boundaries.rs` regressions check local linear stamps
under different actual terminals and an analytic passive matrix with negative
mutual resistance and opposite-signed even-mode reactance. They are numerical
test definitions, not experimental validation of an instrument or aperture.

Unit tests in `src/network/tests.rs`: G2 T-branch parallel admittance, lossless
and Bessel (1e-12); G2 200-frequency Herschel–Quincke TL (1e-10 dB), independently
re-derived from Selamet, Dickey & Novak, JASA 96,3177 (1994), Eq.(8)
<https://mae.osu.edu/sites/default/files/2021-12/J11_0.pdf>. The bead's 1997
attribution differs from this primary paper. Finite TL notches are included;
an infinite-TL pole is checked as zero transmission within 1e-10, without a
finite dB clamp. G3 long-chimney ToneHole equivalence with corrections disabled
(1e-10), G0 reciprocity/PSD at 100 fs-rand frequencies (1e-12), cap/cap+1 and
invalid/singular cases, G3 exact node-reindexing and G5 bitwise repeat. Additional
tests cover self-loops, supplied-junction stamps and actual exact-LS consumption.
`network_coupled_termination_even_mode_and_diagonal_limit` drives a symmetric
Y-branch. A coupled `[[z,m],[m,z]]` load equals the SISO even-mode load `z+m`
within 1e-12 and differs from the uncoupled answer by more than 1e-3. The
diagonal-matrix limit and a mixed one-port coupled case are bitwise equal to
SISO `drive`, and each admission rule refuses.
The existing `cross_isa_golden` chain is unchanged and must still pass centrally.
The new tests emit stderr JSON receipts. Numeric claims await native execution.

## Stable composition (IRP M2.1-W9)

`compose` derives local power-wave two-ports from the existing cylinder/cone
bases and constitutive `SegmentWave`. Forward and backward amplitudes are
referenced at opposite endpoints, so only `exp(i*k*L)` with Im(k)>=0 is
evaluated. Spherical endpoint slopes and area factors are retained. Lossy
cones keep their existing midpoint slice axis. Smooth profiles expose the
same local Magnus steps through a shared callback; the stable chain never
forms their global ABCD product. `profile_matrix` retains its explicit matrix
export and original operation order inside its representable envelope.

`compose_chain` offers load-to-input reflection recursion and an independently
ordered Redheffer cross-check. Mouth transfers accumulate local forward-wave
ratios, with log magnitudes and fixed-order unit phases to avoid intermediate
product underflow. A final unrepresentable attenuated tail rounds to zero;
this is not an interval enclosure of subnormal amplitudes. Feedback ratios may
exceed one in a standing wave or at an area change: that physical gain is not
clipped. Cancellation estimates for the internal denominators and input-flow
normalization must not exceed the declared bound, inclusively. Above it the
call returns `Singular`, with no partial/nonfinite physical response published.
The default bound is 1e12; block/mode caps are 131072/32. A strongly damped
matched line remains well-conditioned even when its ABCD chart is unusable.
These are numerical sensitivity estimates, not certified forward-error bounds.

The ordinary `input_impedance_core` first evaluates this stable rule, including
the pole guard. To preserve the existing cross-ISA/reed bit semantics, it may
then use the EXACT historical ABCD operation graph only when the unloaded
transfer-condition indicator `4/|S21|^2` is <=1e8 and that evaluation is finite.
`DuctResponse::composition` records `LegacyAbcd` or the stable route and
`condition_estimate` reports terminated feedback sensitivity. An unrepresentable
ABCD indicator is `None`, not a fabricated finite bound. Outside this numerical
compatibility envelope the raw product is not evaluated. No golden constant or
baseline is re-pinned; the compatibility feedback estimate must also be <=1e8.
Debug/release cross-ISA proof remains a native gate under
`docs/GOLDEN_POLICY.md`. The driving-point LineLadder is not changed here.

`ChainResult` includes the physical closed-cap pressure transfer. The historical
`DuctResponse::p_mouth_over_u_in==0` closed-mouth radiation sentinel is retained,
as required by its existing contract/tests. Both return zero closed-cap flow.
The positive real power-wave reference must match at connected ports. Supplied
feature scattering matrices own their passivity, units and evanescent-basis
qualification; algebraic composition does not mint that evidence. Generic
equal-mode Redheffer products use the existing complex LU; modal diagonal
reflection propagation calls the same bounded primitive with its exact prior
multiplication order. No second factorization or loss model is introduced.

Network assembly consumes the finite admittance `(I-S)(I+S)^-1/R` from this
same owner, including long opaque edges, when that pressure-to-flow chart is
admissible. It retains the original scattering constraints at component poles
as described above. `network_chain_two_port` remains an
explicit finite, conditioned ABCD export; graph assembly no longer depends on
its envelope or reconstructs ABCD through opposite signed load probes. Existing
network complete-solve condition caps remain 1e10. Local compact corrections
remain explicit and disabled means no inner/series/mutual correction.

Controlled composition polls cancellation between blocks, profile/cone steps,
matrix rows and existing LU rows. Default APIs remain synchronous with an
uncancelled caller; supplied external matrix entries are not themselves a
convergence certificate. All new arithmetic uses deterministic shared owners;
there is no stochastic seed, material default or instrument-shaped solver.

`src/compose/tests.rs` contains G2 1e-12 closed-form/DD fixtures: the 10m, 1mm
Bessel tube at 20kHz (and 100/1000m overflow extensions), a declared 50-segment
18kHz staircase stop-band horn and a 24-closed-hole 15kHz lattice. Their first
native receipts report the old response defect/refusal and determinant digit
loss alongside the independent DD result. Further gates cover 1e-13 legacy
overlap across cylinder/cone/profile/hole/wall data, exact cylinder transfers,
the two rules, condition/block/mode cap boundaries, cancellation, multiport
unit-column solutions, opaque network admittance and G5 repeats. No previous
tolerance, assert, golden or line-ladder baseline is weakened. Native proof,
wasm compilation, causality and reed rerender remain pending centrally.


## Lossless one-way Burgers diagnostic

`burgers::march_lossless` accepts one sampled period of inlet gauge pressure,
a coherent uniform gas, and axial stations in a continuous chain of rigid
cylinders or cones. The result carries the pressure in retarded time and the
linear delay for each station. It reports the first crossing of reconstructed
characteristics when that crossing lies inside the duct.

The radius-weighted pressure `q = r(x) p / r(0)` follows inviscid Burgers
with velocity `-β q/(ρ c³)` and distance `s = ∫ r(0)/r(x) dx`. A separate
axial step is unnecessary for these exact cylinder and cone exposures.
The solver inverts the periodic piecewise-linear inlet before the first
crossing, then minimizes the integrated inlet plus the Hopf–Lax quadratic
over the possible characteristic feet. The output is a point-sampled
waveform. At an exact tie it takes the left foot.

The native diagnostic controls cover Fubini harmonics under sample-rate
refinement, sinusoidal shock distance, the post-shock branch and pressure
jump, and pressure scaling through a cone. The matched pre-reflection DG
control also inverts the full isentropic simple-wave travel time to measure
the model difference introduced by the Burgers expansion. This model
excludes backward waves, wall loss, tone holes and abrupt area jumps.

### Bessel viscothermal path

`burgers::march_bessel` shares the lossless geometry and station admission.
It takes a power-of-two periodic sample count and a maximum axial step in
metres. Steps stop at segment joins and requested stations. Its returned
pressure uses the same retarded-time convention as the lossless trace.

Each axial step places the quadratic nonlinearity between two equal
Zwikker–Kosten half steps. The half-step law uses the original Bessel
wavenumber at the midpoint radius. It removes the reference delay from the
positive-frequency phase and keeps the Bessel attenuation. Equal-radius,
equal-width consecutive steps reuse the same coefficient table.

The nonlinear step integrates the Galerkin derivative of the quadratic flux
using RK4 and the analytic cone exposure. Twice-length FFT padding keeps the
quadratic aliases outside the retained band. The radius-weighted mean is
conserved. The Nyquist cosine is split between the positive and negative
spectra so dispersion can change its phase before sampling. A nonlinear
spectral CFL bound and a total sample-step cap refuse unsupported work.

The axial ladder runs the Bessel path on a taper. The complex linear limit
uses the outgoing termination of the original Bessel transfer matrix.
The classical Cole–Hopf and Fay controls replace the linear generator with
quadratic diffusion while exercising the same split kernel. The Fay control
propagates the exact periodic family. The fixed sinusoidal comparison reports
the far-field model discrepancy separately.

## Isentropic nonlinear duct DG

`DgDuct<GasState>::nonlinear_isentropic` starts a quiescent, bidirectional
Euler state on the existing axial elements and LGL rule. The isentropic law
uses the bound uniform gas as its reference. Each step admits two held
characteristic, rigid-end or right-end radiation conditions. Incoming pressure
is gauge pressure for the incoming simple wave. Returned node samples give
gauge pressure and axial particle velocity in SI units.

The volume flux uses the entropy-conservative pressure-to-enthalpy divided
difference and a paired pressure-area source. Element faces use a common
local Lax–Friedrichs flux. The optional elementwise highest-mode indicator
blends a subcell flux using the same faces. The isentropic mechanical entropy
is relative to the reference gas. The time stage inverts its discrete
gradient, giving the exact temporal chain rule without changing the spatial
entropy flux. A bounded solve checks every element's entropy residual against
`1e-14` before it publishes the state. The step reports boundary entropy,
interface and subcell dissipation, and viscothermal wall loss in joules.
Overdrive, a step beyond the subcell clock bound, or saturation above the
declared limit refuses without changing accepted fields or physical histories.

This rung admits rigid, continuous-area ducts with uniform reference gas.
It carries uniform or spatial circular viscothermal channels previously
admitted by the Bessel wall owner. The entropy variables are the wall
efforts. Spatial channels use the original quadrature projection composed
with the pressure and volume-flow coordinate maps. Uniform channels use
the nonlinear LGL nodal mass. The adjoint projection applies the integrated
wall force to the conservative variables. The wall coefficients retain the
original reference material and geometry.

Each held entropy stage gives an exponential pole slip `s(t) = s(0) exp(-r t)`.
The update integrates this slip for field and memory exchange and integrates
its square separately for physical loss. The static series drag is
integrated over the same step. Accepted storage includes the relative
fluid entropy and quadratic wall memory. Discontinuous junctions, linear
circuit ports, compliant walls and molecular relaxation require further
nonlinear coupling.

`bind_baffled_piston_outlet(step_s)` adds a quiescent circular piston at the
right endpoint's actual area in an infinite rigid baffle using the reference
gas. Use `IsentropicBoundary::BaffledPiston` at the right endpoint and keep
the fixed clock for subsequent steps. The outlet solves the subsonic
outgoing characteristic against the acoustic piston impedance and uses the
resulting physical flux. Its work is relative stagnation enthalpy times mass
flow. At the linear limit these coordinates become gauge pressure times
volume flow. The exterior is a linear acoustic model with this conjugate
extension at finite amplitude.

The lagged weights come from the shared semicircle impulse quadrature.
Each lag contributes a quadratic storage window and a nonnegative square
to the radiation loss. The shared DG face accounts for any excess entropy
as numerical interface loss. A refused trace, changed clock, or different
outlet condition leaves the history at the last accepted step.
`boundary_energy_j` is the signed energy supplied from outside the combined
fluid, wall and piston state. The report gives signed internal piston work
as `outlet_radiation_work_j` and irreversible exterior loss as
`radiation_dissipation_j`. Total storage changes by the supplied energy minus
interface, subcell, wall and radiation losses.

The 1 Pa limit compares both fields against the original augmented linear
propagator. It uses gauge pressure divided by `rho c²` and particle velocity
divided by `c` and also reports the maximum pressure difference in pascals.
The clock refinement compares adjacent nonlinear clocks on the same mesh.

## Full-energy Euler DG

`DgDuct<GasState>::nonlinear_euler_spatial` with the `nonlinear-euler`
feature binds an original `MixtureGas` to the closed, rigid LGL mesh. The
area-integrated volume pair includes the momentum area source. Elementwise
subcell blending retains the shared interelement conservative flux.

The closed SSP-RK2 step uses one oriented physical entropy transport from
the actual numerical flux on each interface at both stages. The rigid ends
have zero entropy transport. Each element's production is its original
source entropy change in the common species-reference chart, minus incoming
transport plus outgoing transport. The local scale is the element's
extensive constant-volume heat capacity plus the magnitudes of both face
transfers. Production divided by that scale must be at least `-1e-14`.
The whole-duct source entropy, species inventory and total energy have
separate checks.

A refused local balance participates in the same bounded clock retry as
caloric admission. The caller advances by the accepted duration. The step
publishes the state and local entropy ledger together after all checks.

`DgDuct<GasState>::nonlinear_euler_viscous` binds the admitted uniform
Bessel series resistance and poles from `with_viscothermal`. The clock applies
a wall half-step on each side of the locally admitted inviscid step. Each pole
uses the exact integrals of its held slip and squared slip. The held gas
velocity is the mean of the two momentum endpoints divided by the actual
nodal gas mass. Pole storage uses the fixed material density of the stamped
law. Changes in gas density during transport leave the pole normalization
fixed.

Resolved gas motion supplies the sum of the signed pole storage change and
nonnegative viscous heating. The source deposits the heat into the gas and
checks gas total energy plus pole storage across the complete split step.
The whole-duct entropy check covers the actual gas endpoints and the local
ledger covers the inviscid transport leg. A refused or cancelled step leaves
both accepted gas and pole histories available for replay.

`DgDuct<GasState>::nonlinear_euler_viscothermal` also binds the thermal
shunt of that same uniform circular law. It converts the pressure-rate
shunt to a temperature-rate admittance at the stamped reference state.
The interlacing zeros of the positive pole measure determine positive heat
capacities and conductances in parallel with a fixed-temperature reservoir.
Construction checks the reconstructed pressure shunt against the original
at its fit-grid frequencies.

The wall half-step takes viscous exchange before thermal exchange on the
first leg and reverses that order on the second. The thermal exchange holds
the gas at the ratio of its isochoric energy and entropy increments and
advances each wall branch at that temperature. Gas total energy supplies
the signed heat retained by the branches and transferred to the reservoir.
The step reports each heat transfer, the reservoir and branch entropy
change, and the nonnegative contact production. The combined check includes
gas, viscous poles, thermal capacities and reservoir heat. The local
element ledger continues to audit inviscid transport separately. Gas state,
both wall histories, reservoir heat and the transport ledger commit together.

`DgEulerStepper::bind_baffled_piston_outlet` attaches a circular right mouth
to a full-energy stepper. The caller supplies the stationary ambient partial
densities at the material pressure. Their source EOS must reproduce the
stamped density, sound speed and temperature. At each SSP stage the
outgoing acoustic invariant supplies the subsonic trace along the original
caloric isentrope. Composition and entropy continue from the duct on both
flow signs. The exterior model represents acoustic exchange about a
stationary reservoir and advects the continued trace's species and entropy.

The conjugate head is specific stagnation enthalpy minus the reservoir
temperature times specific entropy and the species chemical reference
terms. It multiplies outward mass flow to give acoustic work. The actual
stage fluxes carry species, momentum and referenced total energy. The
thermochemical entropy account contracts those fluxes at the trace and at the
ambient state to measure acoustic work independently of the impedance solve.
The outlet element and whole-field admission checks include outward entropy
and species transport. The combined energy balance includes reservoir energy,
both wall histories, piston storage and radiation dissipation.

The semicircle memory holds the same lag through the two stage solves. It
stores their mean normalized mass flow and includes the nonnegative
feedthrough loss from the difference between the stage flows. The clock is
fixed at binding. A clock mismatch, a refused trace or a cancelled step
leaves all accepted gas, wall and piston histories available for replay.

`DgEulerStepper::enable_shock_capture` selects the existing conservative
subcell residual automatically. It projects source pressure perturbation
and momentum in the stamped acoustic units onto the highest LGL mode.
The isentropic and full-energy steppers share that projection and ramp.
An enabled sensor takes an empty explicit fraction slice and holds its
selected weights across both SSP stages. The saturation allowance is
checked before advancing. The accepted fractions publish with the gas,
wall and outlet histories, so a refused or cancelled step preserves them.

`DgEulerStepper::bind_acoustic_inlet` binds a stationary ambient gas chart.
`advance_driven` supplies the signed incident pressure at the beginning
and end of the requested clock. Each stage continues the outgoing
characteristic, entropy and species from its interior state, and imposes
the incoming simple-wave invariant using the original caloric EOS. The
bound clock must pass the CFL and physical gates at both stages. A refused
step leaves the state available for replay with the caller's clock.

`bind_matched_outlet` supplies a right characteristic termination with
zero incident wave. The matched termination and piston are alternative
right-face laws. The driven inlet composes with either. Each face reports
signed outward mass, energy and entropy from its actual numerical flux.
The two faces share the same source inventory and participate in the
local and whole-field entropy admission with any bound wall exchange.

## Continuous DG response and retained-state composition

`DgDuct::continuous_operator()` borrows the original complete energy-coordinate
generator and original typed inflow columns: `x' = L*x + B*U`, pressure `B^T*x`,
and storage `x^T*x/2`. Gas, geometry, endpoint laws, side ports, spatial mass
maps, every viscothermal arm and compliant/Maxwell wall coordinate are retained.
The view carries the original operator identity. It permits joint assembly at
an isolated duct impedance pole without dividing by that impedance.

For lossless boundaries, the stored generator is exactly `[0,-G;G^T,0]`, the
operator already advanced by `SkewModal`. The independently mass-normalized
`H` must first agree with `-G^T` within `64*n_local^2*epsilon` of their common
maximum norm (`n_local <= 9`). Larger or nonfinite transpose defects refuse;
floating-point normalization roundoff is not represented as physical damping.

`DgDuct::harmonic_response` solves `(-i*omega*I-L)*x = B*U` with the existing
cancellable complex LU. Phasors are peak amplitudes in `exp(-i*omega*t)`.
`DgContinuous::observe_harmonic` observes a complete supplied original state,
including one solved jointly with another physical owner, and checks those
same equations using the actual supplied port flows. Undeclared or duplicate
input ports refuse; omitted declared ports receive zero flow. The admitted
viscothermal frequency band is enforced. Accepted time histories are untouched.

Responses include physical nodal pressure/axial flow, conjugate port pressure,
mean gas/wall storage, original positive wall-loss squares and matched-boundary
absorption. The latter is `(|p|^2/Zc + Zc*|q|^2)/4` at each matched endpoint,
using its actual local gas and area. Mean port work is `Re(p*conj(U))/2`.
The independently computed power residual is diagnostic. The infinity-norm
backward residual is gated by the caller's explicit tolerance; it is not a
conditioning or forward-error certificate near an undamped resonance.

Before allocation, the standalone solve charges `n^2*(n+ports+8)` work and
observation charges `n^2*(ports+8)`, with the existing complete-state DG cap.
Cancellation, singular LU, invalid budgets/tolerance, nonfinite solutions or
observations, and failed original-equation residual checks return no response.
This is the frozen linear DG spatial model, with its original plane-wave,
constitutive-band and geometric validity limits. It is not the finite-step
held-flow transfer or a replacement for spatial, wall-pole or coupling-clock
convergence. External loads enter only through an explicitly composed owner.

## DG interior point-flow junctions

`DgDuct::with_side_ports` attaches at most 32 explicitly identified interior
mesh faces. The downstream pressure trace is the original alternating-flux
trace. Its held inflow changes the local through-flow jump by that inflow and
uses the same pressure integral for exact port work. Only conjugate port
columns and their operator identity change: the acoustic, constitutive wall,
energy-coordinate and exponential owners remain unchanged. Existing states
cannot be reinterpreted after changing this port basis. An empty attachment
preserves the original owner and identity.

`side_port_source` returns the actual face station, local bore area and complete
original gas-field evaluation; a bore area is never presented as a hole area.
Finite chimneys, aperture geometry, junction corrections, moving pads and
exterior radiation require explicit coupled owners. All unknown loads must
consume the complete `multiport_response` together to retain their same-step
interaction; independent scalar boundary solves are not equivalent. This is a
zero-volume plane-wave junction, not a resolved three-dimensional tone hole.

Focused regressions cover pressure/work conjugacy, integrated discrete
continuity, source identity and local material fields, wall attachment order,
and equal-pressure/opposite-work composition with a second original DG duct.
Native execution and instrument qualification remain pending.

## Reciprocal compliant walls in the DG time domain

`DgDuct::with_compliant_wall` appends the original `WallPin` radial displacement
and velocity to the same energy-normalized DG operator and dense exponential.
For circumference P, area A and gas bulk modulus B, continuity receives -P v
while the wall receives pressure through sigma v_t = p - K w - r v.
The reciprocal terms cancel in the complete energy rate; wall storage is
integral P(sigma v^2 + K w^2)/2 and its independent loss is integral P r v^2.
`compliant_wall_state` reads physical motion and storage; the existing
`wall_dissipated_power_w` includes both material and gas-wall loss once.

This cold attachment requires uniform gas and identical circular segments.
Viscothermal memory must be attached first and is retained unchanged. New
states start with the wall at rest; old states refuse by operator identity.
All boundary/side ports see wall reaction through their original pressure
columns. A matched end remains the gas characteristic resistance, not an
assertion of reflectionless termination for an elastic tube. Source bandwidth,
small-displacement applicability and refinement remain caller responsibilities.
Axial shell waves, thermal evolution and external wall radiation are not
supplied. The dense ledger still labels dissipation inferred from its
deficit; the independent instantaneous loss is not an integrated heat proof.

G0/G1 regressions compare actual pressure, wall displacement and velocity to
the independent sealed-tube oscillator, check conservative port work and total
storage, and reconstruct the combined gas/material dissipation from x^T L x.

`with_compliant_wall_relaxation` consumes the original `GeneralizedMaxwell`
spectrum using the same equilibrium thin-wall reduction, K_j=(K_inf/E_inf)E_j.
Each positive arm adds radial reaction pressure z_j with z_j'=K_j v-z_j/tau_j,
work-conjugate reaction -z_j, storage integral P z_j^2/(2K_j), and loss integral
P z_j^2/(K_j tau_j). Every arm advances together with gas and radial motion in
the existing exact-ZOH exponential; no midpoint or separately lagged material
step is introduced. Exact zero arms add no state and preserve the original
operator identity. Positive coefficients that cannot be represented and total
states beyond the original dense cap refuse. New memories start relaxed.

`compliant_wall_state` reports each arm's physical radial pressure and its
spring energy; complete wall storage and loss include all arms exactly once.
Original source provenance and frequency applicability belong to the material
adapter. Frozen geometry/state and uniform-gas restrictions remain in force.
An independent decaying sealed-gas eigenmotion exercises pressure, wall motion,
branch pressure, complete energy and physical loss. Further regressions cover
unchanged original gas/port blocks, combined passivity, zero-arm equivalence,
foreign states and invalid spectra. These new tests await native execution.

## Nonuniform material gas coupled to the same compliant DG wall

The original prescribed `AxialGasField` now composes with elastic, Kelvin and
source-Maxwell walls on identical circular segments. The existing pointwise
material evaluations still own each acoustic pressure mass
`Mp = integral A/(rho c^2) phi phi^T dx`. Wall inertia and stiffness instead use
the exact geometric polynomial Gram matrix `G = integral phi phi^T dx`.
For circumference P and surface density sigma, the shared energy operator uses
`C = sqrt(P/sigma) Mp^(-1/2) G^(1/2)`: pressure receives `-C` and wall velocity
receives `+C^T`. These matrices need not commute. No inlet, nodal or averaged
bulk modulus is substituted for the field. Physical wall velocity is recovered
by `G^(-1/2)/sqrt(P sigma)`; displacement and every original Maxwell reaction
use the corresponding spring-energy maps. Gas and material memories remain
separate, and all evolve in the original exact DG exponential.

The uniform gas and uniform-field routes retain their original operator and
identity. Existing gas diffusion, boundary/side pressure ports, Maxwell terms,
energy coordinates and dense state caps remain authoritative. The controlled
wall constructors support bounded cold cancellation; no interrupted candidate
is returned. Frozen gas/material state, uniform cylindrical geometry, local
thin-wall applicability and caller-resolved source bandwidth still apply.
This does not supply evolving gas composition, tapered shell dynamics or a
separately integrated heat receipt; the existing dense-ledger limitations remain.

Three exact-production coordinate tests passed natively: independent two-region
sealed-pocket oscillators, noncommuting mass roots with physical force/storage,
and uniform limits plus invalid/cancelled preparation. Five full DG/source-pack
regressions cover pointwise weak continuity, Maxwell force/storage/loss, retained
gas memory and port work, original uniform identity and caps, actual composition
and solid-source changes in propagated pressure/wall motion, and source refusals.
Those full crate tests await native execution; leaf evidence does not certify
the complete material-query/DG exponential integration.

`with_compliant_wall_regions` extends the same operator to one independent
elastic/Kelvin--Voigt `WallPin` per original element. Material boundaries align
with element boundaries; each region retains its own surface mass, stiffness
and resistance. The existing gas/wall coupling is rescaled by the local wall
mass, with opposite transpose entries retained exactly. Physical displacement,
velocity and loss use those same local coefficients. Gas mass matrices,
viscothermal memories, boundary/side ports and the time integrator are retained.
Identical regional coefficients take the original homogeneous path bitwise.
`compliant_wall_at_element` reports actual base assignments; `compliant_wall`
returns no homogeneous pin for differing base coefficients. Equal base pins do
not imply equal hereditary spectra. Preparation is cancellable and old states
refuse by operator identity. G1 tests reconstruct each local physical
equation and independently integrate energy/loss for uniform and spatial gas;
G3 tests exercise original pressure-port evolution and data-only region swaps.
`with_compliant_wall_relaxation_regions` retains each element's independently
declared generalized-Maxwell spectrum beside its original base pin. Every
positive arm allocates only that element's nodal state, with its own stiffness
and relaxation rate. The same reciprocal gas/wall operator supplies its force,
storage and loss; no common spectrum or additional constitutive stepper appears.
Homogeneous assignments retain the original full-field ordering and operator
identity. Regional pressure rows follow element then arm order and are exactly
zero outside their support. Native source, pressure, force, storage and port
regressions cover differing spectra and mixed hereditary/Kelvin regions.
The local membrane model still omits axial shell waves and stress transfer at
material joints. These attachment APIs initialize cold mechanics; no internal
history is silently discarded. Live elastic/Kelvin--Voigt and explicitly mapped
Maxwell transfers use the separate continuing-state operations below.

## Live material updates on the native gas/wall state

`DgDuct::rebind_compliant_wall_regions` changes fixed-geometry wall coefficients
on an accepted trajectory. It preserves gas wave and viscothermal coordinates
exactly, radial displacement, and conjugate wall momentum. The original native
reciprocal operator is rebuilt with each element's new coefficients. The actual
spring/kinetic storage change enters `cumulative_parameter_work_j` once, apart
from port work, initial energy and inferred dissipation. The parameter-changing
physical owner must settle that signed work; this operation does not infer heat
or a mass-transfer process. A finite explicit work budget bounds each update.

Original state/operator identity, passive coefficients and cancellation are
checked before publication; old propagators refuse after an operator change.
The elastic/Kelvin--Voigt API refuses retained Maxwell histories; callers use
`rebind_compliant_wall_relaxation_regions` with a complete per-element
`DgWallRelaxationTransfer` mapping for hereditary updates. The source owner must
establish each arm's physical identity. The native transfer preserves every
elastic extension `z_j/K_j` and hence viscous offset `w-z_j/K_j`, including when
uniform and regional storage order differ. It requires one-to-one coverage of
every original and replacement positive history on its original element.
Missing/duplicate histories, activated/extinguished arms and unsupported maps
refuse. No projection or reset substitutes for correspondence.

Each normalized memory coordinate scales by `sqrt(K_new/K_old)`. Its actual
spring-storage change joins the existing parameter-work account exactly once.
A relaxation-time-only change owes zero instantaneous work and changes future
native dissipation. The same regional assembler and propagator continue the
trajectory. Native tests check analytical post-change wall
motion/pressure, physical quadrature of parameter work, retained gas-memory
coordinates, one-time energy accounting and transactional refusal. This does not
remap gas, mesh or expanding geometry, or infer physical arm identity. Five
focused native/source regressions add analytic Maxwell continuation, physical
storage quadrature, source-temperature response and nonzero-history rollback.
Rust parsing and source review passed; these new native regressions have not
been executed in the implementation environment.

## Live uniform gas changes on a continuing DG trajectory

`DgDuct::rebind_uniform_gas` and its source-field counterpart retain acoustic
compression `p/B` and axial momentum `rho*q/A` through a prescribed,
zero-duration uniform material intervention at fixed geometry. The original
energy coordinates scale by `sqrt(B_new/B_old)` and
`sqrt(rho_old/rho_new)`. Native geometric mass maps, the wave operator,
matched boundaries and pressure/volume-flow ports receive the same gas
coefficients; physical pressure and flow change consistently.

Wall displacement, velocity, elastic/Kelvin response, regional Maxwell
histories, clock, initial energy and prior dissipation remain intact. The
actual acoustic storage change enters signed parameter work once. Physical
wall observation maps are updated consistently with the gas normalization.
This work belongs to the owner changing the background material; it is not
heat, loss or an inferred mass/species injection.

Source-backed updates retain the complete original replacement field catalog,
queries, receipts and phase policy, including catalog species whose local
fraction is zero. The complete field must cover the original length and be
spatially uniform. Unsupported nonuniform gas and native viscothermal gas
closures refuse; their histories are neither averaged nor reset. Regional
Maxwell wall histories remain supported.

All owner/state, work-budget, arithmetic and cancellation checks precede
publication. A new native propagator is required; the old operator identity
cannot continue the changed state. This interface supplies no background
thermal/species dynamics, mean flow, static pressure traction or nonuniform
temporal-interface model.

Three native regressions cover an independent one-element wave continuation,
signed work and subsequent ledger closure, regional wall memory and physical
acceleration, port/matched-boundary equivalence to fresh assembly, and atomic
refusals. Source-wall integration tests live in fs-couple. Parsing and source
review do not establish executed native or empirical validation.


### Live uniform gas changes with native viscothermal history

`DgDuct::rebind_uniform_viscothermal_gas` and
`rebind_uniform_viscothermal_gas_field` extend live material intervention to
the original uniform circular `ZkDiffusive` owner. Fixed radius, mesh, exact
angular band, pole count and dimensionless Jacobi sections identify the
physical arms. This is not arbitrary state-space matching. The replacement
gas independently passes the original band's complex-response and real-loss
admission under the supplied error budget. Spatial/nonuniform memories,
changed support and creation or removal of thermal arms remain refused.

Each viscous arm preserves momentum and each thermal arm preserves compression
volume. Their physical inertance/compliance are respectively
`(rho/A)*(gain/rate)` and `(A/B)*(gain/rate)`. Main acoustic compression
and momentum retain their original invariants. The same native stamping
owner rebuilds mass matrices, reciprocal wave/diffusion operators, matched
impedances and physical port maps. Structural coordinates, regional wall
data and Maxwell histories remain attached; only the reciprocal pressure
couplings and corresponding observations rescale.

The actual changed wave plus diffusion-memory storage enters cumulative
parameter work once. Viscosity/conductivity-only changes with unchanged
density, bulk modulus and gamma produce zero instantaneous work while
changing subsequent losses. The transfer never labels coefficient work as
heat or infers mass injection, mean-pressure traction or a thermochemical
background balance. Its external owner owes those exchanges. Native callers
must rebuild the propagator after an accepted operator change; stale operators
refuse. All numerical/source/band/work/cancellation failures retain the
original duct and state.

Three focused native regressions specify independent closed-form viscous
continuation, every arm's momentum/compression invariant, independent
instantaneous dissipation, cold-operator/port equivalence, regional wall
history retention, transport-only changes and atomic late refusals.
Bounded independent source/API/physical-account review found no concrete
defect. The reconstructed final Rust sources/tests received whitespace and
source checks but could not be parsed, compiled or numerically executed
after the executor became unavailable.


### Live regional viscothermal gas-state transfer

`DgDuct::rebind_spatial_viscothermal_gas_field` updates the existing spatial
viscothermal owner at the original element boundaries, basis, Gauss points,
radii and native Jacobi-arm support. The complete replacement `AxialGasField`
feeds the original gas-mass, local Bessel, matched-boundary and pressure-port
assemblies. Every new quadrature state retains the original band/error admission.
The uniform exact-mass transfer API keeps its separate existing rules.

The main conserved quantities are the weak coordinates `Mp*p` and `Mq*q`.
For `x=M^(1/2)u`, the transfer is
`x_new=M_new^(-1/2) M_old^(1/2) x_old`; the roots need not commute.
This does not claim exact pointwise conservation under unresolved spatial
variation. Each fixed physical diffusion section separately preserves its
viscous momentum or thermal compression volume. Gas-independent Jacobi weights
cancel from the old/new scalar arm storage-root ratio. Main and ALL diffusion
storage changes enter one signed external parameter-work account, without
subtracting unchanged large structural storage or advancing the physical clock.

Original structural displacement, velocity and regional Maxwell coordinates
remain unchanged. Reciprocal pressure/wall coupling is transformed with the
same pressure map and its opposite transpose; physical wall observation retains
its original geometric map. Rebuilding the gas must not reinterpret those
unchanged wall coordinates with the new gas mass root. The state keeps its
initial energy and prior work/loss history, and receives the new operator
identity and current physical pressure/flow.

Changed element subdivision, quadrature/pole/thermal support, invalid source
states, unresolved band, stale state, excessive/unrepresentable parameter work
and cancellation refuse before publication. The source owner prescribing the
background update owes the recorded work. This is not a mean-flow,
thermochemical heat/species evolution, pressure-prestress, remeshing or history
projection model.

Two focused native regression definitions independently integrate weak
compression/momentum and main energy at 32 Gauss points; check every physical
arm's stored quantity and energy, noncommuting roots, current-pressure wall
force, dissipation and continuing motion; and exercise uniform/spatial
observation retention and late refusal rollback. Changed source and test files
passed Rust syntax parsing and source/API review in the implementation
environment. Native compilation and execution were unavailable (no Rust/Cargo,
DSR or RCH); these definitions are not executed or experimental evidence.
Focused native command:
`cargo test -p fs-duct --lib dg::viscothermal::spatial::update::tests`.

## Experimental nonlinear Euler propagation

Feature `nonlinear-euler` exposes `nonlinear::NonlinearDuct`, an inviscid
finite-volume propagation image of the existing `Duct`. It consumes the
original source-owning `fs_gas::dynamics::FrozenGas` and delegates every
accepted step to the shared `Euler1d` solver. Density, momentum, total energy,
temperature-dependent heat capacities, shock heating and bidirectional
reflections are evolved together. No separate instrument-specific gas law is
introduced.

### Sounding bores: radius steps, wall memory and a radiating end

`nonlinear::bore::NonlinearBore` keeps one `Euler1d` field of the original
NASA-9 source and adds what a played bore needs:

- **Mesh.** Equal axial cells over each stretch of the `Duct` between radius
  steps, none longer than the declared maximum (cylinders, cones and profiles;
  tone holes refuse); a bore with no step is one stretch with the same equal
  cells as ever. A junction face lies exactly on every abrupt radius step, so no
  cell contains one, and a stretch shorter than 0.4 of the maximum cell refuses.
  Cell volumes are the exact piecewise volumes; an optional compact inlet volume
  (a cup) is added to the first cell. The cell on each side of a step sees its
  own side's area; the face flux is the stationary adiabatic isentropic area
  change of `Euler1d::new_on_stepped_mesh` between the two cells' wave curves,
  on the original NASA-9 source: mass and total enthalpy are conserved across
  the step, the pressure difference is the Bernoulli term of the source's
  isentrope, and in small signal it is exactly the plane-wave transfer matrix of
  the step (equal pressure, equal volume flow). The momentum the step annulus
  gives the gas is part of the reported area impulse. There is no friction or
  mixing loss (a Borda-Carnot loss at an expansion is a different closure with
  its own source), no evanescent step modes are resolved (as in the plane-wave
  transfer-matrix chain), and a step whose junction has no admissible state (the
  chord iteration does not converge in 100 iterations, or lands within 0.1 percent
  of sonic; a pressure drop across a contraction that nearly chokes the throat)
  refuses. A smooth taper keeps the plain
  quasi-one-dimensional `p dA` source. Before this face existed the step sat
  inside one cell, and the bore lost about 0.95 Gamma^2 of the acoustic energy per
  traversal of a step (0.5 to 0.6 Gamma^2 of the 1/Q of the first mode; Gamma the
  pressure reflection coefficient), linear and independent of the grid.
- **Wall memory.** Per distinct cell radius, the `fs_phs::ZkDiffusiveBasis`
  binding of the gas's own density, viscosity, gamma and Prandtl number on a
  declared band and error: viscous drag plus series arms on the momentum,
  thermal drag plus series arms on temperature relative to the room wall.
  The density and gamma in a supplied `WallGas` must match the field's original
  source at the declared room temperature and pressure within relative
  roundoff (2e-12); stale caloric or density snapshots refuse before binding.
  `WallGas::from_source` accepts the original `FrozenGas`, that reference state,
  and the caller's viscosity and thermal conductivity; it derives density,
  gamma = Cp(T)/Cv(T) and Pr = mu Cp(T)/k from the same local source state.
  The reference is evaluated directly within the field's declared caloric
  domain, without an energy-to-temperature round trip. Transport source
  applicability remains the caller's responsibility.
  Each cell's arms advance between accepted steps
  by the exact propagator `exp(G dt)` of a symmetric negative-semidefinite
  generator, held in the generator's eigen-coordinates (fs-la cyclic Jacobi,
  residual-checked): a step replaces the mean coordinate along one row of the
  eigenbasis and decays each coordinate by `exp(lambda dt) <= 1`, so it is
  contractive and costs O(arms) per cell. Only dissipated arm energy heats the
  gas (the arms store the boundary-layer kinetic energy); thermal exchange
  changes temperature at the current cell density. The thermal kernel is
  `H(s)=gamma*s*F_t/(1-F_t)`, obtained from the same positive series spectrum
  at thermal diffusivity `nu/Pr`, with gamma multiplying drag and gains. The
  independent band admission covers this kernel. Its coupling to the original
  density equation retains the acoustic compliance
  `[1+(gamma-1)*F_t]/(gamma*p0)`. Temperature coordinates keep transported
  density from reinterpreting thermal history as heat, and constant-density
  cooling reaches the wall temperature instead of retaining a pressure offset.
  Finite viscous heating and subsequent wall heat exchange use the original
  NASA-9 caloric inversion and integral of Cv(T), including source-temperature
  admission; a frozen local gamma is
  not substituted for either finite energy change. Zero thermal exchange
  retains the conservative viscous energy transfer without a caloric round
  trip. The update is transactional (`apply_cell_sources`), including every
  cell's viscous and thermal histories. The wall propagators themselves retain
  their declared, fixed linear transport coefficients; this is not a nonlinear
  radial boundary-layer model.
- **Radiating end.** A rigid piston in an infinite baffle. Its exact impulse
  response `rho c/S [delta(t) - (4/(pi T)) sqrt(1-(t/T)^2)]`, `T = 2a/c`
  (Stepanishen 1971), is product-integrated against the piecewise-linear end
  flow (hat weights, which sum to one: `Z(0) = 0`) and solved implicitly with the
  interior's end wave at both RK stages. Inflow carries the room's entropy along
  the source's wave curve. The end runs on one declared fixed step and refuses
  any other `dt`; a field whose CFL bound cannot take the step refuses rather than
  shortening it.
- **Driven end.** A caller-owned `PortStage` closure (fs-couple's lip).

Not claimed: flare or radial modes at the bell, an unflanged lip, moving or
vibrating walls, wall heat conduction beyond the Zwikker-Kosten layer, tone
holes.

Tests (`nonlinear::bore::tests`): the piston weights sum to one and reproduce
`1 - J1(2ka)/ka + i H1(2ka)/ka` within `(omega dt)^2/6 + 1e-11`; step meshes
keep exact volume and move faces off steps; wall propagators equal an
independent Taylor exponential of their generator within 1e-13, square to the
doubled step and never grow energy; a step the field cannot take refuses by
name; `g3`: a small-amplitude bore (48 wall poles, 20-8000 Hz, 1 %) is compared
with the transfer-matrix input impedance (Bessel loss, the same piston load)
on the first six peaks, with limits of 10 cents and 1.5 dB; `g2`: a 2 kPa,
1 kHz sinusoid steepens to the lossless shock distance `rho c^3/(beta omega p)`
within 5 %, measured 3.2394 m against
3.2317 m (+0.24 %). The caloric wall regressions compare heating and cooling
against an independent analytic Cv(T) integral, combine viscous heating with
thermal exchange, preserve total gas energy for pure drag, and refuse an
out-of-domain thermal endpoint without publishing any cell or wall history.
Density regressions preserve zero heat across isothermal density variations,
retain thermal history through density changes, and reach the wall temperature
at different densities. A bounded frequency oracle compares the actual thermal
generator with the exact Bessel acoustic compliance across density, gamma and
the admitted band. Source-bound bore regressions additionally refuse stale
gamma and density, retain the declared caloric domain, and compare constant
and variable-Cp wall bindings at different room temperatures with that Bessel
oracle. Accepted bore steps preserve the corresponding quiescent room states.

### Conservative molecular transport in nonlinear bores

`NonlinearDuct::with_molecular_transport(law, cancelled)` attaches the original
gas `TransportLaw` before the first accepted step and returns
`nonlinear::transport::DissipatingDuct<L>`. This is an executable nonlinear
Navier--Stokes--Fourier/Maxwell--Stefan propagation image: axial Newtonian
stress, Fourier conduction and species enthalpy diffusion accompany the same
conservative shock-capturing gas step. Viscous stress work enters total energy
through its shared flux; no separate heating term double-counts the loss of
kinetic energy.

The duct keeps its original geometry, exact face areas and volumes. The law's
NASA-9 models must match the frozen source exactly, including canonical
species order and source cards. The initial mole fractions supply the partial
mass densities, with the density remainder assigned to the largest constituent
instead of a trace species. Both caloric owners use the same Tmin sensible
energy convention; momentum and stored energy transfer unchanged. This avoids
subtracting large rounded formation-energy references and corrupting a small
sensible-energy signal. The original frozen source remains inspectable and
the evolving species fields stay available through `solver().branches()`.

Every accepted step delegates the existing `DissipatingNetwork1d` single-branch
composition. Molecular halves cover the actual accepted advective duration;
shortening restarts the complete attempt. Prepared workspaces are reused.
Failure or cancellation preserves field, time and last accepted report. The
report exposes both molecular halves, the intervening hyperbolic step, species
balances and physical-energy residuals. `sample` and `samples` recover pressure,
temperature, sound speed and flow from the actual evolving composition.

This image requires constant area and the molecular owner's admitted endpoint
conditions. Tapers and frozen reservoir boundaries refuse; attachment after an
accepted inviscid step also refuses rather than resetting time. Longitudinal
molecular loss is not radial viscothermal boundary-layer loss or ZK memory.
No entropy theorem, high-order nonlinear DG, converged physical shock thickness,
chemical reaction, moving wall or validated instrument-render claim follows.

Five focused integration tests retain mixed-source geometry and physical
energy, preserve the inviscid shock in the zero-coefficient limit, propagate a
finite shock with conservative molecular exchange, exercise atomic refusal,
and compare pressure/velocity attenuation and phase with the independent exact
linearized viscous Fourier mode. For 16/32/64 cells, the combined relative mode
errors were 0.0222769, 0.00580902 and 0.00154474 (observed orders 1.94 and 1.91).
All thirteen original-plus-molecular nonlinear tests pass against the complete
production duct and gas libraries in a narrow native diagnostic build. The
repository-wide DSR gate and unrelated external oracle dependencies remain a
separate verification boundary.

### Original inviscid image and geometric preparation

Each original segment boundary is a mesh face. Cylinder and cone cell volumes
are integrated analytically. Profile areas use the original radius evaluator;
four-point Gaussian quadrature is split at original spline knots and refined
within a 256-subdivision cap until repeated integrals agree to roundoff.
This is a bounded numerical estimate for nonpolynomial profiles, not a
certified enclosure. Physical face areas and integrated volumes feed the
shared pressure-area balance and local CFL calculation.

Construction requires explicit source gas, per-segment mesh counts, physical
boundaries, and initial absolute density/velocity/pressure. Every call to
`step(Time, StepControl, cancelled)` accepts at most one CFL-limited step;
refusal/cancellation leaves that step's original state and time unchanged.
Construction and snapshot allocations are fallible. The gas solver reuses
its numerical workspace.

`sample` and `samples` expose pressure, temperature, density, sound speed,
axial velocity, volume flow and mass flow at original geometric cell centres.
These local diagnostics are not a substitute for accepted boundary fluxes or
the gas solver's extensive conservation report.

Empty geometry, invalid counts, tone holes, and abrupt radius steps refuse.
A side branch or abrupt junction needs its own conservative interface law.
This image does not inherit linear DG's exact exponential or high-order
certificate, viscothermal memory, radiation-impedance boundaries, wall
compliance, multidimensional modes or an entropy-stability theorem. It
contributes to `frankensim-irp-v5-instrument-realism-pexfp.91` without closing
that full nonlinear DG/physical-loss program.

Eight focused integration tests cover exact conical volumes, exponential and
spline profile integrals, tapered rest, Sod propagation, finite-amplitude wall
reflection with reversed volume flow, evolving source-dependent heat capacity,
source identity retention, unsupported topology and atomic cancellation.
Focused native checks compile the complete gas solver and the actual duct
geometry source; a full `fs-duct`/DSR run remains a separate verification gate.

Run the source-backed, finite-amplitude tapered-horn consumer with:

```bash
cargo run -p fs-duct --features nonlinear-euler --example nonlinear_horn -- 160
```

It emits solved gas observables as CSV and conservation diagnostics on stderr.
The example's nitrogen source association is explicitly declared; it is not
an experimentally validated horn or shock-tube prediction.

Focused native execution of this consumer at 32 and 160 cells reached 0.0024 s
in 89 and 435 accepted steps respectively. Both stayed within the declared
200--1000 K source domain. The 160-cell run's mass residual was zero and its
physical total-energy balance residual was -1.421085e-14 J. These checks used
the complete wall-enabled gas source and exact production duct geometry;
they are execution/conservation evidence, not a spatial-convergence study.

## Full multimodal flanged-mouth radiation

`flanged::flanged_modal_impedance` exposes the existing finite-basis Zorumski
aperture matrix as row-major `P=ZU` in the signed `J0/|J0|` radial basis,
with impedance in Pa s/m³. Signed congruence and one aperture-area conversion
retain mutual work; peak-phasor mean radiation power is `Re(U^H P)/2`.
`modal::{mm_input_impedance_flanged,mm_profile_impedance_flanged,
mm_profile_field_flanged}` load every retained radial mode through the
original staircase and continuous propagators. The continuous boundary does
not require infinite characteristic impedance at a transverse cutoff.

Interior propagation and exterior radiation retain separate coherent gases
at equal static pressure. The exterior ka ceiling, flanged mode ceiling and
original axial-step/refinement limits remain mandatory. The continuous
half-order indicator rebuilds the radiation matrix at that smaller order.
One retained mode is the baffled piston; the legacy scalar `FlangedOpen`
continues to use its condensed higher-mode correction. This finite-mode,
infinite-baffle axisymmetric operator does not add independent higher-mode
wall-loss physics or establish arbitrary-geometry radiation accuracy.

`modal/flanged_tests.rs` checks signed mutual power against an independent
Rayleigh far-field integral, physical cylinder transfer through both original
propagators, full field work conservation, cutoff continuity and a 1/2/4-mode
resonance-frequency/linewidth ladder. Mode and axial refinement remain
separate convergence axes; a single retained order is not continuum truth.

## Plane-mode equivalent of the flanged mouth

`modal::equivalent_plane_mouth_impedance` is the one load a plane-wave interior
(the nonlinear Euler bore) can take in place of the complete flanged mouth:
`Z_eq = p_0 / U_0` at the actual last station, with `p = Z_rad U_mouth`, `Z_rad`
the flanged matrix of that radius and `U_mouth = flow_map[:, 0]` the original
mouth flows of a plane inlet flow (higher inlet flows zero, the `Z00` source
closure of the line bank). Convention `e^{-i omega t}` like every modal and scalar
impedance here, so a flanged piston has negative reactance. One mode returns
the baffled piston at the actual mouth radius exactly (a test pins it to 1e-10).

`modal::plane_mouth_kernel` realizes it as causal real weights in the form of the
nonlinear bore's piston radiation, `p = Z_inf (U_t - sum_j w_j U_{t-j})`, `sum w_j = 1`.
The target is `Re Z_eq` (the even part fixes the causal kernel, so causality is
exact; the reactance follows by Kramers-Kronig and is checked against `Z_eq`).
The resistance omitted above the evaluation would leak into the reactance as an
error growing with frequency, so `Z_eq` is evaluated up to the flanged radiation
band (`ka = 24`, its own measured band, not the flanged cap) and the builder REFUSES a step whose Nyquist frequency stops
that short of 0.9 of it, and a claimed band above a third of the evaluation.
Measured on a cylinder with a Bessel bell to 40 mm (claim 4 kHz, bins 10 Hz): a
12.5 us step matches `Z_eq` at off-grid midpoints to 3.5e-5 `Z_inf`; the 25 us step
that stops at 19.6 kHz missed 1e-3 (1.36e-3) and is therefore refused.

Two gases (MB 24783): `state` is the bore gas and `exterior` the room, at one static pressure. `Z_eq` is the two-gas flanged law: on a
uniform pipe of radius 50 mm at 60 to 900 Hz it equals `flanged_pipe_impedance_with_exterior(bore gas, exterior)` to 3.5e-16 (the one-gas
law at the exterior differs from it by 3.5e-4 to 5.2e-4, so the gases matter), and the plane transfer matrix of the bore gas closed by it is
`mm_input_impedance_flanged(duct, bore gas, exterior)` to 1e-6. The kernel's `z_inf` is the BORE gas's `rho c / (pi a^2)`: the time-domain
bore end is matched to the gas it holds, and `NonlinearBore::with_mouth_kernel` checks that to 1e-6; the flanged radiation limit stays the
exterior's. With equal gases `z_inf` is the exterior's as before, bit for bit: the digest of the realized kernel (every field and weight bit)
of a Bessel bell bore (181 taps) and of the trombone-like bore with Lossless propagation (525 taps) was read on the unchanged builder and is
pinned in the tests (0xdc680437c3927380 and 0xe87b717913be4757, same values after the change). Above the evaluated top the realized load is the
bore gas's `Z_inf` where the flanged radiation resistance tends to the exterior's, a mismatch of `(rho c)_exterior / (rho c)_bore - 1`: for the
27 C saturated breath state against dry 20 C air 1.3 % (a reflection of 0.64 % in amplitude, computed from the two gas states by a test in
fs-couple); the realized load's worst error against the two-gas load between its bins, inside the claim, is measured at 3.98e-4 `Z_inf` at 3525 Hz (bell bore,
bins 10 Hz, 12.5 us step, claim 4 kHz, Bessel loss, 301 K against 293.15 K dry air, whose `rho c` ratio is 0.98687), against 3.5e-5 for one gas.

Passivity is measured, not certified: `Re Z_eq / Z_inf` stays above +3e-3 from 40 to
3000 Hz on the tenor-trombone slide and bell. On a uniform cylinder the plane
transfer matrix terminated with `Z_eq` is the multimodal input impedance to
rounding (the plane mode decouples from the higher modes inside a uniform tube).

Not claimed, measured: a plane-wave interior has no evanescent higher modes at
radius steps and in the flare (the step end correction), and `Z_eq` cannot supply
them. On the Braden tenor-trombone slide and four-horn bell (two radius steps,
64 cones, mouth 108 mm, three modes, Bessel loss) the plane bore terminated with
`Z_eq` sits sharp of the multimodal flanged bore at its first eight impedance peaks
(42, 122, 189, 256, 326, 391, 455, 530 Hz) by +0.4, +0.9, +1.8, +2.4, +3.6, +5.6,
+4.6 and +5.2 cents, and in `|Z|` by +0.04, +0.03, +0.04, +0.25, +0.96, +1.8, +1.6
and +5.3 %. It is not the multimodal reference's own cone staircase: at 1, 2 and 4
slices per cone the worst is 5.59, 5.51 and 5.49 cents. The mouth load carries
about 1 cent of the 5 to 6 cents the multimodal bore shifts at the sixth peak.
A bound of 5 cents fixed before the run was missed, and no test asserts this
remainder. The receiver is separate: a plane-wave interior carries no higher mouth
modes, so the finite-distance observation of every signed mouth mode of the linear
brass path is not available to it.

`modal/equivalent/tests.rs` checks the one-mode piston, the resistance floor, the
uniform-cylinder equality, the kernel's sum, tail energy and off-grid accuracy, and
the refusals.

## Full physical modal mouth matrices

`modal::ModalMouthImpedance` admits one original row-major boundary matrix
`P = Z U_outward` [Pa s/m³] at an exact positive frequency, circular mouth
radius, coherent exterior gas and retained radial basis. The public
`AxisymmetricMouthBasis` exposes the same certified J1 roots and signed
`psi_n = J0(gamma_n r/R)/|J0(gamma_n)|` shapes through the continuous mode cap.
With `P_n = integral(p psi_n)/S` and `U_n = integral(v psi_n)`, a unit modal
flow trace for an exterior solve is `psi_n/S`. Higher modes have zero net
volume flow; dividing their loads by individual net-flow gains is invalid.

The complete Hermitian resistance, including imaginary mutual entries, must
be positive semidefinite within `512 eps N` of its largest component. The
native symmetric eigensolve also checks its normalized residual. Resistance
sets the admission scale independently of reactance; no clipping, matrix
repair or reciprocity assumption changes the supplied physical entries.
This is single-frequency passivity, not a causal fit or a source-validity
certificate. The caller retains the source geometry and frequency band.

`mm_input_impedance_matrix`, prepared `input_impedance_matrix` and
`input_reflection_matrix`, and `outlet::mouth_response_matrix` use the same
staircase wave recursion with all mutual mouth loads. The prepared object's
`mouth_radius_m` identifies its actual last discrete station: a sliced cone
ends at its last midpoint radius. Continuous `mm_profile_impedance_matrix`
and `mm_profile_field_matrix` attach the same full matrix at the physical
profile outlet and remain finite at bare transverse cutoffs. Their half-order
indicator uses the matrix's leading principal block, a Galerkin truncation
with omitted modal flows set to zero. Exact frequency/mode binding, radius
agreement within `128 eps`, common interior/exterior static pressure and
existing mode/axial-step bounds are mandatory.

`modal/load/tests.rs` checks 12-mode signed area orthogonality and zero higher
net flow, full complex passivity, independent cylinder pressure/flow transfer,
work conservation with evanescent modes, exact native flanged-route parity,
cutoff fields, and physical resonance frequency/linewidth movement when
mutual radiation is retained. The matrix interface adds neither azimuthal
modes nor independent higher-mode viscothermal loss laws.

## Finite-amplitude manifold consumer

`NonlinearDuct::into_solver` transfers the exact original geometric mesh,
source and accepted conservative field into the shared gas-network owner,
without resampling. `nonlinear_manifold` connects a cylindrical feeder and
cylindrical/conical daughters through a finite rigid 30 mL plenum, retaining
the existing NASA-9 nitrogen source and reflecting exterior ends.

Run with:

```bash
cargo run -p fs-duct --features nonlinear-euler --example nonlinear_manifold -- 64
```

The example emits branch fields and compact-volume thermodynamics as CSV,
plus common-step and conservation diagnostics. At 64 cells per branch it
executes 527 steps to 4 ms with maximum stage CFL 0.3627042, no halvings, and
zero reported aggregate mass and physical-energy residuals. Its two daughter
snapshot peak overpressures are 12.108 kPa and 7.575 kPa; temperatures range
from 295.107 to 388.735 K. These are actual execution observations, not a
resolution-converged or experimentally validated manifold prediction.

The existing eight nonlinear duct tests and the 160-cell horn example also
pass against the network-enabled gas source. Checks compile the complete
gas implementation and exact production duct geometry source slice; the
full workspace/DSR verification boundary remains explicit. The plenum is
an acoustically compact storage assumption and introduces no empirical
junction-loss or multidimensional-mixing claim.
## Harmonic molecular and wall propagation

`molecular::MolecularDuct` binds existing cylinder/cone/profile geometry to the
original `RelaxationState`. It consumes `caloric_response` once per frequency
and combines molecular heat capacity with the same positive circular thermal
diffusion spectrum used by the DG owner. Shear diffusion retains `ZkDiffusive`;
there is no added ISO, bulk-viscosity or Stokes--Kirchhoff loss. Slip/adiabatic
walls recover the material's exact relaxing wave; empty reservoirs recover
the existing lossless or finite-spectrum Bessel law. One isothermal compliance
remains in the low-frequency wall limit.

Distinct radius spectra are prepared once and reused because the admitted
gas is homogeneous. Existing stable two-port composition solves inlet
impedance and outlet pressure/flow, including strongly attenuating lines.
Cone slices retain the local-radius spherical approximation and profiles
retain their fourth-order Magnus axis. The explicit load owns exterior
radiation; no exterior medium is inferred. Molecular tone-hole chimneys use
explicit mouth loads as described below.
No mean-flow, evolving-composition or multidimensional claim is added.
Source-owned deformable walls are supported by the explicit binding below. Wall band admission is the original sampled equilibrium Bessel
comparison, not a bound for the full coupled molecular response.

`molecular/tests.rs` covers closed-form molecular waves, the original DG
operator and its power balance, empty-reservoir and isothermal limits,
pressure/rate changes, split invariance, attenuation and spatial refinement,
plus budget/band/cancellation refusal. The `molecular_duct` example accepts
the existing gas and relaxation grammars and reports solved impedance,
through-flow and input/output power across six frequencies. Its terrestrial-air
invocation composes existing engineering gas and relaxation models; it does
not establish experimental calibration.

### Molecular finite tone-hole chimneys

`MolecularDuct` now admits open, closed and partially vented compact tone holes.
The original inner, series and mutual junction corrections retain their
existing owners. Finite chimneys use the same original gas reservoirs and
cached radial wall spectra as the bore. Every open/vented mouth needs an
explicit finite passive pressure/volume-flow load, in authored open-hole order;
closed holes need no exterior load. `response_with_holes` and its controlled
variant return physical junction/mouth pressure and flow per unit inlet flow,
plus independent branch-input, exterior-load and dissipated work coefficients.
The existing partial-vent admittance weights scale flow and work once.

Decaying homogeneous cylinder coordinates use expm1 and sine/cosine identities
to preserve low-frequency compliance, quarter-wave pressure nodes and strongly
attenuating spans without growing exponentials or impedance-pole division.
The original bounded scattering owner reconstructs incoming waves with its
logarithmic transmission products. Prepared chains validate the existing
composition options before assembly; cancellation and complete block caps
apply to each junction and original propagation block. No loss is clipped.

Independent tests cover finite-line open/closed/vent responses, integrated
molecular volume work, compact gas-spring limits, three-rung wall refinement,
long attenuating chimneys, source sensitivity and explicit-load admission.
The scalar response API retains compact junctions, plane-wave chimneys and
independent exterior mouth loads. Partial venting retains the existing
admittance-mixture model; resolved pad motion and exterior radiation data are
not inferred. The field and coupled-matrix APIs extend this path as below. Original diffusion accuracy and geometry limits
remain separate from molecular-rate data quality.

### Molecular propagation through primitive gas fields

`MolecularDuct::from_gas_field` binds the original `AxialGasField` and declared
`RelaxationAbsorption` to the existing geometry/field Magnus quadrature. Local
temperature and composition are resolved through the thermochemical material
owner at each original sample and exact tone-hole station. Density, transport,
heat capacities and rates are not independently interpolated. The field covers
the exact duct length at common static pressure; geometry boundaries, source
stations and profile knots remain integration boundaries. Uniform fields
delegate the original homogeneous constructor and preserve its arithmetic.
`state()` is the exact inlet state; `outlet_state`, `gas_field` and
`field_relaxation_law` expose the retained binding.

Frequency preparation evaluates each distinct caloric state once. Exact state
and gas/radius caches use ordered maps. One `ZkDiffusiveBasis` supplies the
dimensionless radial spectra for the nonuniform field; each local binding keeps
the original complex/loss Bessel band admission. Wall poles and axial steps are
separate refinement axes. Chimneys use their local gas, including density in
the compact series correction. A varying primitive field between multiple open
holes still refuses: the existing internal mutual-junction law is homogeneous.

Focused tests compare with independent mass/momentum integration and a
modified-Bessel radial heat/momentum oracle, exercise three-rung axial and wall
ladders, and check source sensitivity, uniform identity, local chimney work,
cache reuse, coverage, caps and cancellation. Scope is frozen, no-mean-flow,
rigid-wall plane-wave acoustics; no gas transport, condensation, evolving
reservoir transfer, resolved pads or three-dimensional qualification is added.

### Molecular multi-aperture exterior feedback

`MolecularDuct::prepare_exterior_ports` exposes authored open/vented mouths,
followed by the terminal/bell, as one frequency-prepared scattering operator.
The inlet is port zero. `MolecularPortScattering::response` closes the exterior
ports with the existing frequency-specific `network::CoupledTermination` in
physical pressure/outward-volume-flow coordinates: p = Z_rad U. Self and mutual
entries participate in the loaded solve. The matrix is never inverted,
symmetrized or clipped; singular, rank-deficient and zero passive loads are
admissible. A rigid infinite terminal remains on the scalar response route.
The original network owner checks the complete Hermitian part. Exact frequency,
complete unique labels and an explicit source identity bind the input. Matrix
label permutations preserve physics and observations retain prepared order.

Original decaying bore/chimney blocks and homogeneous sealed-stub coordinates
remain authoritative. Consecutive bore spans are reduced before aperture
composition, so the dense closure has at most 33 unknowns (inlet plus 32 exterior
ports), independently of axial and diffusion resolution. Existing block and
condition limits and bounded cancellation apply. Component scattering retains
reciprocity; closed-system reciprocity also depends on the supplied exterior
matrix. BEM collocation reciprocity error is preserved rather than repaired.
Physical vent flow carries sigma once; recovery of a legacy full-radius scalar
mouth load Z requires Z/sigma on the corresponding physical matrix diagonal.
This retains the original compact vent-admittance mixture.

The solution reports all mouth pressures/flows, total exterior work and raw
input-minus-exterior dissipation, including bore/chimney molecular and wall
heat. Individual mouths can receive work under mutual coupling; only summed
exterior work must be passive. Focused tests cover independent finite-line
pressure/flow closure, scalar/vent recovery, reciprocal lossless power balance,
sealed-stub poles, opaque chimneys, rank-deficient loads and admission limits.
The `molecular_exterior` example consumes explicit gas/relaxation declarations
and a physical three-mouth impedance matrix file and reports solved pressures,
flows and powers. It adds no default exterior medium, BEM kernel, nonlinear
oscillation loop, radiation fit, resolved pads or time-domain realization.

### Molecular gas with source-owned compliant walls

`MolecularDuct::{new_with_compliant_wall,from_gas_field_with_compliant_wall}`
bind an `Arc<dyn WallLaw + Send + Sync>` beside the existing molecular gas and
optional radial heat/shear spectra. The shared `WallModel` constitutive map
adds `2*pi*r*sqrt(1+(dr/dx)^2)/Z_surface` to the physical gas volume admittance.
Molecular relaxation, thermal diffusion and displacement therefore act in one
mass/momentum operator; wall displacement is not another gas thermal shunt.
The original rigid constructors retain their wave arithmetic and cone route.
The explicit compliant route makes `ConeSlices` live even without radial
diffusion. Profiles and primitive gas fields use their original quadrature,
including the actual surface slopes. Radius/material/slope response caching
cannot alias different physical wall areas.

Every existing scalar, finite-chimney, flow/work and coupled-exterior response
uses that same immutable binding. Closed stubs retain wall loading, vent flows
retain the original single opening weight, and exterior self/mutual matrices
still act on physical outward volume flow. Passive finite nonzero impedance
and source applicability are admitted by the original wall-law boundary at
each queried frequency and radius; cancellation and composition caps remain.
Input work minus exterior work includes gas loss and work delivered to the
mechanical wall. A wall law may include radiation, so this balance is not
exclusively gas heat. Local wall reaction does not resolve axial shell modes,
nonlocal wall coupling, large displacement or thermoelastic heat exchange.

Focused tests compare a cylinder to independently assembled Debye plus radial
Bessel heat/momentum equations and a spatial work integral; refine mechanical
cone slices without thermal diffusion; compare a varying primitive field and
profile against independent physical-equation RK4; preserve uniform-field
bits; and compare finite chimney flows and scalar/mutual exterior closures.
Source-domain/passivity refusals, work caps, cancellation and repeated-radius
response caching remain observable.

## Continuing uniform molecular gas backgrounds

`DgDuct::rebind_uniform_molecular_gas_field` continues the original molecular/thermal coordinates through a prescribed change of uniform background gas. Source-backed field attachment retains its complete `RelaxationAbsorption` declaration, including the uniform specialization; `molecular_relaxation_law()` exposes that declaration. The existing `molecular_relaxation_field()` still identifies the nonuniform pointwise route. Evaluated-only attachments cannot invent a missing source law.

Both fields must remain uniform, cover the exact original geometry, and retain identical complete species fractions and evaluated reservoir support. The original law reevaluates every material coefficient. Native exact-mass circular diffusion, positive spatial wall quadrature on fixed variable geometry, and adiabatic molecular gas are supported. Every spatial point, original radius, radial section count, mass basis and angular admission band survives; new local Bessel models must meet the same complex-response and real-loss gates. Inactive species retain their original source declaration and the material owner's original omission semantics.

The intervention preserves weak acoustic compression, axial/viscous momentum, and each thermal/molecular mode's physical entropy perturbation. With `t_n=y_n+a_n P_n x_p`, compression is proportional to `x_p - sum a_n P_n^T y_n`, so pressure includes the history-dependent caloric correction. Thermal and reservoir entropy densities scale with `sqrt(rho cp_inf/T)` and `sqrt(rho C_j/T)`. This is an explicit prescribed intervention without injected acoustic entropy or compression, not a background heat, inventory or species transport solve. The external material owner owes the signed change in actual quadratic storage as parameter work.

Structural displacement, velocity, viscosity and Maxwell coordinates retain their existing owner and histories. Accepted sample count, initial storage, port work and dissipated energy survive. The new operator and state publish atomically after finite/work/cancellation checks; a changed operator invalidates its old propagator. Unchanged material preserves coordinates and operator bitwise; an empty molecular declaration delegates to the original nonmolecular transfer. The uniform entry point refuses nonuniform background refresh, species-fraction changes and changed reservoir support; spatial refresh uses `rebind_spatial_molecular_gas_field` below.

Focused native tests under `dg::molecular::update::tests` cover independent physical entropy/compression/momentum reconstruction, a conical spatial-wall weak equation-of-state check, nonzero hereditary wall continuation and energy balance, round trips, exact no-op/empty-law parity, and refusal/cancellation rollback.

### Live spatial molecular gas fields

`DgDuct::rebind_spatial_molecular_gas_field` continues the original spatial viscous, thermal and molecular histories through a prescribed nonuniform background-gas intervention. It retains the original geometry, DG basis, primitive station positions and species fractions, physical Gauss points, radial sections, reservoir identities and angular band. Composition may vary spatially but may not change during the intervention. Uniform/nonuniform transitions retain the spatial quadrature; the existing exact-mass uniform entry point retains its separate arithmetic.

For frozen pressure mass root `E` and inverse root `F`, weak compression is `E (x_p - sum a_n P_n^T y_n)`. The replacement preserves that complete quantity through the noncommuting map `F_new E_old`, not an inlet scalar or nodal approximation. The same original mass map preserves weak axial momentum. Each original Gauss-point thermal/molecular coordinate preserves local entropy density; each viscous arm preserves its physical momentum. All material coefficients are reevaluated by the original thermochemical/relaxation owners, and each replacement diffusion must satisfy the retained complex-response and real-loss admission.

Structural displacement, velocity and Kelvin/Maxwell histories survive unchanged. Reciprocal pressure coupling follows the new frozen mass while physical wall observation maps retain their original geometry. The exact quadratic storage change enters the existing signed parameter-work ledger once; original time, initial energy, prior port work and dissipation survive. Source, support, finite-value, work-budget and cancellation refusals are transactional. An empty molecular declaration delegates to the existing spatial viscothermal transfer. This is a prescribed instantaneous background intervention, not a heat/species/inventory transport solver, mean-flow model, condensation process or mean-pressure wall traction.

Focused regressions in `dg::molecular::update::spatial::tests` independently reconstruct the weak ideal-gas EOS and local entropies on a separate mass quadrature, preserve momentum through a live noncommuting mass map, exercise uniform/nonuniform round trips, keep nonzero structural Maxwell histories and continue the original dissipative propagator, preserve exact no-op/empty-law behavior, and check cancellation/composition/station/work-budget rollback.

### Molecular field wavefront travel

`MolecularDuct::field_travel_times_s` integrates gas-frozen slowness on the
same original field/geometry Gauss pairs that prepare the harmonic operator.
It returns terminal time and each open/vented mouth time, with the finite
chimney evaluated in its own local molecular state. It performs no additional
material evaluations and introduces no independent axial discretization.
Uniform fields preserve direct length/speed arithmetic. These are gas-wavefront
times, not frequency-dependent group delay or a claim about a general bound
mechanical wall's high-frequency asymptote.

Two new native tests pass: uniform parity and an independent Simpson integral
with live fourth-order 4/8/16-step refinement, local chimney timing and terminal
relative error below 2e-8. The same primitive state and retained molecular law
remain the single source of density, frozen calorics and relaxation.

## Original molecular source heat on a complete DG interval

`DgDuct::prepare_molecular_heat` creates `DgMolecularHeat` from the original molecular reservoir slip squares and the complete native generator. Each row retains its source pressure projection, radial histories, reservoir rate and storage scale. `integrated_heat_j` observes the accepted initial state and the native held ports without advancing state or decomposing the rounded generator. The cache pins operator identity, interval and port ordering. It reuses `fs-phs::linear_exact::PreparedSourceLoss`; it does not estimate heat from endpoint power or assign a fraction of total acoustic loss.

The source integral admits at most 128 complete native states and enforces explicit dimension, byte and work budgets. No pressure, velocity, gas, wall or memory coordinate is truncated. An absent molecular source returns exactly zero. Thermal wall conduction, viscous, structural and boundary losses are excluded from this channel. Source, identity, capacity and cancellation refusals preserve the original owners. `tests/molecular_heat.rs` adds independent physical-power quadrature with absent, uniform and spatial diffusion. Those new native regressions are pending execution: the authoring environment could not compile its unchanged pinned runtime dependency before shared memory and disk limits intervened.

## Physical compliant-wall heat on the original DG trajectory

`DgDuct::prepare_compliant_wall_heat` binds a read-only
`DgCompliantWallHeat` to the original complete operator and propagator interval.
It reuses `PreparedSourceLoss` to integrate the actual solid Kelvin and Maxwell
source squares under the same held ports. Kelvin rows use each original
element's resistance/surface-density ratio; Maxwell rows use each retained
arm's rate and original support. Regional coefficients remain distinct.

Every gas, wall, boundary and memory coordinate stays in the trajectory.
Gas viscothermal diffusion, molecular relaxation, terminal absorption and
numerical residuals are excluded from this solid source. The total acoustic
energy decrement is never used to infer or allocate heat. Elastic walls yield
an exactly zero source; a missing compliant-wall owner refuses.

Preparation requires the explicit dense-exponential dimension, byte and work
allowances and the original complete state of at most 128 coordinates. Warm
evaluation is the retained positive quadratic source contraction. Changed
operator identity or interval requires a new preparation; foreign states,
invalid ports, unresolved integration, exhausted budgets and cancellation
refuse without advancing the native trajectory. Integration failures retain
the shared numerical owner's typed reason.

The thermal consumer owns deposition and the matching reduction of exported
loss. This factory does not update temperature, material, geometry or phase.
Focused authored cases exercise independent physical-power integration,
source isolation, regional loss, zero loss and refusal. Parser/formatter and
source checks do not establish native execution or measured validation;
native compilation and runtime tests remain unverified.

## Shared-fluid porous termination

`fluid::input_impedance_boundary` connects the existing `NetworkLoad`
description to the native shared-fluid chain and stable composer. It evaluates
the original `ThermoviscousFluid` exactly once, then uses that same admitted
snapshot for duct propagation and the rigid-frame porous load. The original
JCA(L) material owner supplies inertia, permeability-based drag, the actual
adiabatic fluid stiffness and Cp/Cv thermal relaxation. Gas network and generic
fluid consumers share the same surface-to-volume-flow and phasor conversion.

Closed, pressure-release, explicit and tabulated boundaries retain their
existing semantics. All three radiating variants use the original material
snapshot in their existing unflanged low-`ka`, exact thin-wall LS, or
infinite-baffle modal radiation owner.
The porous skeleton is rigid and
fully saturated by one uniform fluid; partial saturation, frame motion and
transient deposition of absorbed acoustic heat are outside this entry point.

Focused G1/G3 regressions use original liquid source curves, an independent
permeability/diffusivity JCA(L) expression and an analytic loaded tube. They
check actual pressure/flow, material and pore substitutions, acoustic power,
separate wall diffusion, single-snapshot evaluation, source support and
cancellation. These regressions are authored; native Cargo execution remains
unverified in the resource-exhausted authoring environment.

### Shared-fluid flanged radiation

`flanged_pipe_impedance_from_material` and
`flanged_modal_impedance_from_material` admit one original `FluidAcoustics`
response, including liquids and real gases, and reuse the same spectral
quadrature, modal roots, normalization, Schur complement and exact-input cache
as the existing gas APIs. The scalar load includes the outgoing higher pipe
modes; the complete matrix preserves every retained modal cross term and the
peak-phasor power pairing `Re(U* P)/2`. Existing gas coherence and two-gas
static-pressure admission remain intact.

`fluid::input_impedance_boundary` resolves `FlangedOpen` from the same single
complete material snapshot as its duct and wall diffusion. The exterior is
the identical homogeneous fluid. Original source, phase, numerical-band and
mode-cap errors remain refusals. No transport coefficients, ideal-gas closure,
free surface, capillarity, bulk absorption, mean flow or phase motion are
inferred by the radiation model. The infinite-baffle and finite-mode limits of
the original owner remain in force.

`modal::PreparedModalDuct::{input_impedance_from_material,
mouth_response_from_material}` now admit that same original `FluidAcoustics`
response to the complete retained radial pressure/volume-flow basis. Their
`*_with_loss` counterparts use one `ThermoviscousFluid` snapshot, including its
actual Cp/Cv and transport coefficients, at every station radius. The original
material is evaluated once per query; propagation and the full same-fluid
flanged matrix reuse that immutable snapshot. No liquid or real gas is coerced
into `GasState`. The gas and material paths share one modal-wave expansion,
one radius-junction/reflection recurrence and one physical observation transform.

`modal::fluid::MouthBoundary` distinguishes zero-flow `Rigid`, zero-pressure
`PressureRelease`, and complete coupled `Flanged` radiation on EVERY retained
mode. `Flanged` retains every original modal cross term rather than condensing
to a scalar mouth load. Material sound speed sets both the axial wavenumbers
`k_n² = (omega/c)² - (gamma_n/r)²` and the reported throat cutoffs; density sets
the pressure/flow impedance scale. Exact lossless endpoint cutoffs retain their
finite pressure/constant-flow solution, while genuine input-impedance poles
still refuse. The original hole-free axisymmetric cylindrical/conical staircase,
mode/slice refinement axes, flanged `ka` admission and infinite-baffle exterior
remain unchanged. Bessel/wide-tube higher-mode wall loss retains the disclosed
plane-ZK approximation, not a new per-mode thermoviscous eigenproblem. These
methods supply neither azimuthal modes, continuous profiles, compliant walls,
bulk absorption, nor evolving phase boundaries.

Focused G1/G3 controls in `modal/fluid/tests.rs` compare liquid propagating and
evanescent modes with independent pressure/flow ODE solutions, compare cutoff
and stepped-bore responses with a global endpoint-equation solve, retain native
gas results, close full radiated power for source-EOS water, and check one-source
evaluation, material wall dissipation and original source/admission refusals.

`PreparedModalDuct::drive_sources_from_material_with_exterior` and its
`_and_loss` counterpart close physical pressure/volume-flow sources against an
independently declared receiving `FluidAcoustics` material. One interior
snapshot owns propagation, radial cutoffs and optional viscothermal wall loss;
one exterior snapshot owns the full coupled flanged radiation matrix and its
`ka` admission. The stationary interface preserves pressure and outward volume
flow without averaging material properties. Source resistance, coherent modal
cross terms, exact interior cutoffs and physical mouth flows all survive. The
caller owns background equilibrium; membrane, mean-flow, mass-transfer and
capillary dynamics are absent, and the exterior remains a homogeneous,
nondispersive infinite half-space behind a rigid baffle. G1/G3 regressions in
`modal/fluid/tests/sources.rs` compare distinct receiving liquids to the global
pressure/flow equations at exact interior cutoff, close source/radiated power,
separate interior wall dissipation, retain all same-fluid result bits, and
preserve the two material owners' sampling and refusal semantics.

G1/G3 regressions in `tests/fluid_acoustics/flanged.rs` check the independent
low-frequency piston asymptote, gas bit equivalence, source-water impedance
scaling, multimodal reciprocity and positive radiated power, an analytic loaded
liquid tube, separate wall loss, single-snapshot evaluation and original
source/cancellation/cap refusals.

`compact_radiation_impedance_from_material` extends that same admission to
every native scalar radiation model. The original unflanged asymptote retains
its `ka <= 1` domain; the exact thin-wall LS owner retains its first
axisymmetric-mode cutoff and explicit quadrature node budget. Gas and generic
entry points share the original numerical expressions and preserve valid gas
bits. `NetworkLoad::Radiation` routes all three models through this owner;
ordinary closed and pressure-release loads retain their separate semantics,
and neither can masquerade as a radiating termination. The same-fluid,
stationary, nondispersive assumptions apply to both unflanged models too.

Two additional G1/G3 groups compare liquid pressure/flow to the low-`ka`
expression and the retained independent LS reference, preserve all gas-model
bits, close loaded-pipe power for every radiation model, and retain source
sampling, cutoff, quadrature, geometry and nonradiating-boundary refusals.

## Distributed locally reacting porous lining

`wall::PorousLining` prepares the original `fs-material::porous::PorousFluidLaw`
once per frequency with an explicit coherent saturating-fluid state and physical
layer thickness. The source law retains its original support and characterization
viscosity. The original JCA(L) rigid-backed surface impedance is conjugated once
from `exp(+i omega t)` to the duct's `exp(-i omega t)` convention; the existing
wall operator alone applies actual perimeter and surface slope. A prepared value
refuses a different frequency. Local wall queries allocate nothing and do not
repeat a material solve.

`PorousLining::duct_chain` uses that same fluid in the original cylindrical,
conical and smooth-profile propagation owners, including their declared
resolution, composition budgets and cancellation. The core is inviscid; the
rigid-wall no-slip/isothermal diffusion law is not simultaneously imposed on the
permeable surface. Core radii are supplied after lining installation. This is
explicitly a planar, locally reacting, rigid-frame approximation, not an
extended-reacting porous domain, curved-layer solution, Biot-frame solver,
mean-flow model or angular-response qualification of a measured normal-incidence
spectrum. Applications must justify that reduction.

Focused tests in `wall/porous/tests.rs` verify source/fluid and phasor preservation
(G0), an independent cylindrical line equation and integrated wall-power balance
(G1), segmentation/constant-profile equivalence (G3), and original support and
cancellation refusals. These tests establish the stated local model, not material
qualification outside the source's domain.


## Finite porous layers and coherent absorption

`porous::PorousLayer` binds an original `PorousFluidLaw`, its coherent saturating
fluid, one admitted angular frequency, physical thickness and full exposed face
area. It conjugates the original JCA(L) characteristic response into the duct
phasor convention and delegates propagation to `compose::TwoPort::from_wave`.
The effective density/bulk modulus already include porosity; volume flow is
superficial velocity times the full face area, without another porosity factor.
The equivalent cylinder radius supplies only that plane-wave area; it introduces
no additional circular-pore or rigid-wall diffusion law.

The reusable block composes with other porous layers, native fluid gaps and
explicit loads through the existing scattering/budget/cancellation owners.
Only decaying exponentials are formed, including opaque layers. Preparation
has fixed work and field/power queries allocate nothing. The material source,
frequency support and original fluid snapshot remain available unchanged.

`power_for_incident_pressure` accepts coherent peak pressure waves on both
faces, returns outgoing waves, total pressure and inward volume flow, and reports
cycle-averaged incoming, outgoing and absorbed power. Outgoing amplitudes combine
before squaring, preserving interference; transmitted sound is not counted as
absorption. The signed balance retains floating-point roundoff without clipping.
It does not partition pore heat between fluid and skeleton or evolve temperature.
A physical normal-incidence plane-wave interpretation requires the surrounding
fluid's real rho*c/area as the common port reference.

`prepare_excitation` retains that same boundary solution and exposes interior
pressure, superficial velocity, axial volume flow and separately nonnegative
viscous/thermal dissipation per total specimen volume. For peak phasors in the
duct convention, the local rate is
`omega/2 * [Im(rho_eff)|v|^2 + Im(1/K_eff)|p|^2]` in W/m3. The density and
bulk modulus are the original JCA(L) response, conjugated once. There is no
second porosity factor, propagation-loss fit or repeated material query.

`PorousLayerExcitation::dissipation_between` supplies exact constant-work
integrals of both mechanisms for an arbitrary physical slab cell. It retains
the coherent interference term using positive quadratic forms and a small-cell
series near pressure/velocity nodes; it does not subtract nearly equal face
powers or introduce a spatial quadrature axis. Forward/backward waves are
anchored at opposite faces and only decay, including opaque layers. Prepared
field and cell queries allocate nothing. Equal endpoints and zero drive give
exact zero; outside/reversed/nonfinite depths or unrepresentable fields refuse.

Cell watts may be supplied to a thermal discretization under the declared
harmonic, frozen-background model. This mechanism split does not determine
the fluid/skeleton heat partition, thermal transport, temperature feedback,
transient acoustic storage or finite-amplitude response. The original source
frequency support remains binding; no DC material extension is inferred.
G1/G3 regressions compare fields and separate cell watts with independent
volume quadrature and surface work, preserve arbitrary cell partitions and
coherent node heating, and cover zero thermal coupling, exposed-area scaling,
opaque layers, zero drive and depth refusal.

The layer is homogeneous, rigid-frame and plane-wave, with open-pore pressure
and normal volume-flow continuity. The opt-in oblique equivalent-fluid mode is
specified below. Moving frames, finite-face diffraction, skins/interface
resistances, anisotropy and mean flow need their own
admitted owners. `porous/tests.rs` independently solves interface continuity,
checks coherent absorbed power against the original viscous/thermal volume-loss
integral, composes split layers and an actual fluid air gap, recovers the existing
rigid-backed material impedance, and exercises thin/opaque limits and refusal.

### Molecular dispersion in finite porous transmission and heating

`PorousLayer::try_new_relaxing` and `try_new_relaxing_oblique` retain the original
`RelaxationState` alongside the porous skeleton. The shared native preparation
consumes `PorousFluidLaw::effective_relaxing`: molecular calorics and pore-wall
heat diffusion enter one temperature/compression equation, with unchanged pore
viscous drag. No free-gas attenuation, additional tube-wall loss or fitted
complex sound speed is added. The source's complete gas snapshot supplies the
pore fluid, and the original porous frequency band remains binding. An empty
reservoir source is still accessible through `relaxation_state` and recovers
the equilibrium preparation, scattering, interior fields and heat exactly.

The original forward-decaying normal wave retains the authored conserved
tangential wavenumber, full specimen area and exp(-i omega t) pressure/flow
convention. These prepared layers work directly in the existing two-sided
`TwoPort`, coherent heterogeneous stacks, interior field and thermal-cell
integral owners, and passive rear-load closure. All reuse the same response
without another material query. The bulk-compliance heat includes the coupled
pore-thermal and molecular mechanisms; it is neither a separately fitted loss
nor a fluid/skeleton heat partition. Transmitted backing-load work remains
separate from the specimen's irreversible heat. Existing rigid-frame,
plane-wave, frozen-background and source-support limits apply.

Focused tests in `porous/tests.rs` compare oblique complex reflection and
transmission with independent interface equations, integrate both original
positive volume-work densities under coherent two-sided illumination, check
exact empty-source recovery and homogeneous subdivision, and close source,
rear-load and specimen heat against an independent loaded-slab impedance.
These tests are authored and syntax checked; native execution is pending the
dependency/resource blocker.

### Heterogeneous finite-stack interior fields and heating

`porous::PorousLayerStack` retains an ordered nonempty slice of original
`PorousLayer` objects, including each material and saturating-fluid response.
All layers must have exactly the same admitted angular frequency, full face
area, conserved tangential wavenumber and positive real pressure/flow wave reference. Native `ComposeOptions`
bound layer count and feedback conditioning before publication. Preparation is
O(layers) in time/storage and is cancellable during admission, composition and
local-drive reconstruction. Unrepresentable total depth refuses.

Native `TwoPort::star` prefix/suffix compositions solve both incoming waves at
every physical cut under arbitrary coherent exterior illumination. Each cut
uses the original `1-P22*Q11` feedback admission; no attenuated transmission,
inlet-flow node, global ABCD matrix or growing wave is inverted. The resulting
two-by-two exterior-to-local incident maps are reusable. One prepared
`PorousStackExcitation` applies both exterior amplitudes before squaring and
retains one original `PorousLayerExcitation` for every physical layer.

Exterior pressure/flow/power uses the same arithmetic as a single layer;
internal face exchanges are not counted as external acoustic input. The
compensated positive sum of original viscous/thermal layer work is checked
against the exterior power balance without rescaling heat. Local field/cell
queries retain the native allocation-free constant work. Global field queries
take O(log layers), and a global cell integral splits only at intersected
interfaces. At an exact internal face, a global field query reports the
right-hand material's local loss density; pressure and superficial volume flow
remain continuous. No extra interface heat, effective-medium replacement or
fluid/skeleton heat split is inferred.

Four focused groups in `porous/stack/tests.rs` compare against a simultaneous
independent interface-equation solve and volume quadrature, preserve one-layer
and homogeneous-split fields/power/cell integrals, test coherent two-sided
opaque stacks and physical reversal, and refuse inconsistent common domains,
exhausted work, cancellation and inadmissible depth queries. These are normal
incidence, rigid-frame, homogeneous-per-layer model checks; the original
constitutive/source support and thermal-feedback exclusions remain unchanged.

## Multilayer local wall reflection

`wall::PorousLayersLining` borrows the original `RigidBackedLayers` preparation
and caches its normal-incidence surface admittance. It retains every layer law,
source frequency and the one coherent saturating-fluid state. Normalized
material admittance is divided by the actual rho*c and conjugated once into
the duct phasor; the wall owner alone supplies perimeter and surface slope.

`WallLaw::specific_admittance` defaults to the existing checked impedance
reciprocal. Admittance-owning laws can expose an exact zero without inventing
a large finite impedance. `WallModel::Law` admits finite passive admittance
and preserves the exact rigid wave when it is zero. The legacy constant
`Pin` operation graph is unchanged; a requested infinite surface impedance
or unrepresentable pressure-node admittance refuses explicitly.

The layered helper uses the original inviscid fluid-chain owner, geometry
budgets and cancellation, with radii describing the remaining fluid core.
The same planar local-reaction approximation as `PorousLining` applies;
extended reaction, cylindrical layer curvature and duplicate rigid-wall
viscothermal losses are not supplied. Focused regressions cover original
single-layer equivalence, cavity-backed line propagation, exact rigid limits,
single fluid sampling, frequency/cancellation and legacy-law admission.

### Full-state lossless continuous modal time image

`modal::time_domain::assemble_lossless` assembles a finite-dimensional physical
image of the SAME continuous m=0 modal equations as the Riccati owner. It reuses
that owner's certified radial roots and signed coupling A without copying or
retuning them. With C=(R'/R)A, P=q_dot and U=-(S/rho)(q'-Cq), the equations give

```text
M q_ddot + K q = B U_in
M = integral S/(rho c^2) N^T N dx
K = integral S/rho [(N'-CN)^T(N'-CN)
                   + N^T diag(gamma^2/R^2) N] dx.
```

Continuous piecewise-linear axial functions and two positive Gauss nodes per
element evaluate the original radius and slope. M is the consistent mass;
K retains all cross-mode covariant-derivative terms. All axial/radial
coordinates remain in canonical state [q; M q_dot], with Q=diag(K,M^-1),
canonical J and physical R exactly zero. The mass inverse uses the existing
Cholesky owner as a Gram product, without eigenvalue repair. Original inlet
inputs are every modal volume flow INTO the region; outputs are their
conjugate modal pressures. H_dot=P_in^T U_in for this represented source.

The far end is explicitly rigid on every mode (natural zero flow, endpoint
retained) or pressure release on every mode (fixed endpoint potential). The
rigid plane-potential gauge remains represented. A complete state that exceeds
the caller's ceiling or the shared exact-flow condition
2*(states+original_ports+1)<=256 refuses before matrix allocation. No spatial
or eigenmode resolution is silently discarded. Gas coherence and the common
real inlet reference rho*c/S delegate to the original lossless wave owner;
original geometry, gas, modes, nodes, M, K and M^-1 remain inspectable.

This is a lossless, fixed-gas, axisymmetric spatial approximation with ideal
far ends. Positive structure establishes passivity for represented
states/inputs; it does not certify an acoustic frequency band. Axial h and
retained-mode N are separate convergence axes. There is no scalar replacement
for full exterior radiation, azimuthal modes, per-mode viscothermal losses or
nonlinear-interface acceptance.

`tests/modal_time_domain.rs` compares the actual canonical system through
the independent shared harmonic owner with analytic uniform-cylinder
propagating/evanescent formulas for both ideal ends. It checks the COMPLETE
reflection matrix against the continuous Riccati authority over h=4/8/16
elements and a separate N=1/2/4 taper rung, including live cross-mode
reflection and reciprocity. These are bounded witnesses, not a general band
certificate. Capacity/cancellation refuse explicitly.

`assemble_lossless_regional` uses one original coherent gas state per axial
element in that same assembly, with no averaged density or sound speed.
Local `S/rho` stiffness and `S/(rho c^2)` consistent mass retain interface
reflection, regional transverse cutoffs and physical resonance movement.
The continuous pressure potential and weak flux balance enforce pressure
and volume-flow continuity. Inlet and mouth references use their own gas;
the original states remain inspectable by element. Repeating a uniform gas
preserves the original matrices and port structure exactly.

All regions must have one common equilibrium pressure. Interfaces coincide
with element boundaries, so an axial refinement must retain those physical
locations. This is frozen, lossless stratified acoustics; it does not evolve
temperature, composition, convection, mixing or interface motion. Focused
G1/G3 tests compare two-medium transfer and a propagating/evanescent cutoff
transition against independent pressure/flow formulas, then refine the first
closed/open physical pole against the analytic two-section boundary root.
Original gas-coherence, capacity and cancellation refusals remain mandatory.

`assemble_lossless_field` binds the same complete weak operator to the original
`fs_material::gas_field::AxialGasField`. Each physical two-point Gauss node uses
the source-resolved temperature/composition state in `S/rho` and
`S/(rho*c^2)`. It retains the primitive field, material/thermochemical receipts,
and every resolved quadrature state. Density, speed and compressibility are not
interpolated independently. Uniform fields delegate to the original uniform
assembly bit for bit; aligned cellwise fields reproduce the regional operator.
Both face references use their own endpoint gas. A nonuniform field has no
single `gas_at_element` value: callers inspect the actual cached
`gas_at_quadrature` and its physical position, or the original `gas_field`.

The field must cover the exact profile length. Every nonuniform field station
must lie on an axial element boundary to representational roundoff, so neither
a primitive-slope break nor a material jump is hidden inside a quadrature
element. Misalignment asks for refinement; capacity never reduces resolution.
Original material/phase refusals and early/late cancellation publish no source.
Uniform molecular attachment still refuses a nonuniform field. This is frozen,
lossless, axisymmetric acoustics, with no new mean flow, background transport,
wall diffusion, nonuniform molecular law or measured instrument claim.

The G1/G3 regressions in `tests/modal_time_domain/gas_field.rs` retain source
identities and exact uniform/regional parity, compare weak storage and both
axial/transverse stiffness with analytic mixture integrals, and refine the
complete modal response against an independent pressure/flow ODE through a
temperature/composition-induced transverse cutoff. A flared two-face fixture
checks mutual response, reciprocity and physical port work. The existing
`fs-couple::mm_line::continuous::ContinuousModalLine` consumes this same owner
through `new_field` and `new_field_loaded`, including original mouth-load memory
and heat on the one prepared physical clock.


## Two-face continuous modal ports

`modal::time_domain::ModalEnd::Ports` retains every mouth coordinate and exposes all retained modes on both faces. Original port order is inlet modes followed by mouth modes; each input is volume flow into the region and each output is conjugate modal pressure. The right-face input therefore has the opposite sign to positive axial flow. No characteristic matching law is substituted for an evanescent mode. The two wave-coordinate references use the actual inlet and outlet areas separately.

The original smooth-profile mass/stiffness assembly, radial roots, coupling matrix, canonical state, cancellation and complete-state capacity remain the owners. No coordinate is removed to fit a budget. The new full two-face cylinder regression checks the complete impedance matrix for propagating and evanescent modes, its axial convergence on three rungs, and the corresponding bounded reflection matrix. The lossless, axisymmetric, fixed-gas spatial model retains its original limits; these ports do not supply higher-mode viscothermal loss, an exterior radiation law or a nonlinear interface certificate.

### Native internal network fields and interference

`network::field::PreparedNetworkFields` retains the original loaded graph's
source-to-internal-field transfers. One retained scattering inverse serves
every source column, with the original source impedances, mutual source bank,
external coupled loads, compact-hole corrections and regional edge gases.
It does not require an open-circuit network impedance to exist. The same
prepared result exposes its exterior `PreparedNetworkSources` work owner.

Probes select original segment inlet/outlet planes or arbitrary stations
inside an authored cylinder or cone. Conical stations split only the containing
original spherical-wave block, retaining its original midpoint constitutive
coefficients and gas or explicit material slice resolution. Adding probes does
not refine propagation or resample loss. Native slice boundaries and segment
endpoints reuse their exact cached cuts. Compact zero-length holes retain two
distinct states at one axial coordinate. Smooth profiles additionally expose
every original Magnus-panel boundary through `Profile { segment, boundary }`,
indexed from inlet 0 to outlet `steps.0`. These cuts reuse the original
two-node constitutive quadrature and backward integration grid, with the actual
profile radius at each location. Their resolution is the authored
`RiccatiSteps`; no within-panel interpolation or propagation refinement is
inferred. Radius-step sides retain their own areas. Returned volume flow is
positive along the edge's from-to orientation, while particle velocity is
the section mean U/A, not a radial viscothermal velocity profile.

A native segment-to-block index map leaves the original chain arithmetic
unchanged. Prefix/suffix scattering operators reconstruct each station from
both original incident endpoints, solving their local feedback relation.
Pressure and velocity nodes require no local impedance division. Only
forward-decaying wave factors are evaluated, including when the chain is
opaque. Source contractions use double-double products and accumulation
before coherent power or finite-window moments are formed.

`sample` returns actual p, U, mean axial velocity and signed cycle-mean work.
`observe_window` combines an optional deterministic source mean with explicit
unit, mutually uncorrelated proper-complex factors at this prepared frequency.
It reports real-field means, uncentered squares, signed power and intensity,
using the shared analytic window kernels. Factor phases are retained
within each entire network realization; distinct factors are not spuriously
interfered. Finite-window boundary work includes storage and is not local
dissipated heat. Nonuniform profiles report detector-weighted averages;
mean power times support duration is not unweighted physical work.
Cross-frequency statistics require a spectral observation
owner; this native spatial bank does not infer a clock alignment, spectrum,
Gaussian distribution or stationarity.

Preparation is bounded by the original 32-source, 256-edge and 800-unknown
graph limits, plus at most 1024 probes, caller-declared transfer entries and
at most 131072 selected-edge propagation blocks. Prefix/suffix preparation
is linear in retained blocks, plus per-probe/source contractions; there is
no source-by-source factorization. Queries have at most 256 factors and
perform no propagation rebuild or network solve. Cancellation polls bracket
the existing synchronous dense solve and occur between propagation blocks,
probes and source columns; that original factorization itself is not
internally interruptible. Failed/cancelled calls return no partially accepted
field bank or observation.

G1/G3/G4 regressions in `network/tests/field.rs` cover independent traveling
waves with complex viscothermal impedance, the loaded exact half-wave case,
complementary standing-wave pressure/flow nodes, finite-window real-signal
integration with four proper latent phases, opaque two-sided boundary layers,
compact-hole flow removal, graph/source reindexing, budgets and cancellation.
Conical regressions cover independent spherical-wave interference and pressure
nulls, widening/shrinking lossy tapers, explicit material slice counts, the
uniform-cylinder limit, adjacent slice-boundary probes and geometry refusals.
Profile regressions in `network/tests/field/profile.rs` cover exponential-horn
standing-wave refinement, original lossy material panels, coherent finite-window
observations, exact endpoint cuts, coordinate placement and admission limits.
They are synthetic numerical/model checks, not experimental duct validation.

### Positive cycle-mean heat in original network cylinders

`PreparedNetworkFields::prepare_cylinder_absorption` binds each cell to two
existing probes in the same authored cylinder, including its exact inlet/outlet
planes. It retains original local offsets, original gas or material diffusion
coefficients, and the same source coordinates, clock and solved graph. Probe
addition does not remesh propagation. Cells are bounded by both the caller's
maximum and the 1024-probe hard cap; constant-size per-cell operators and
per-probe material snapshots obey those bounds. Overlapping cells are permitted
but are not silently summed or deposited.

The original Bessel telegraph law supplies the positive series/shunt weights
before square roots. For peak phasors in exp(-i omega t),
`-P' = 0.5 [Re(Z_series)|U|² + Re(Y_shunt)|p|²]`.
Exact positive integrals retain both coherent waves and the cubic small-cell
loss at pressure/flow nodes. Waves are anchored at opposite cell faces; neither
growing reverse propagation nor subtraction of nearly equal face powers is
used. The shared positive wave-integral kernel also serves original porous
layers without changing their arithmetic. Prepared source and covariance-factor
queries contract complete fields before the loss square. The mean and factors
use the original source units; distinct factors have zero mean, unit covariance
and no mutual correlation. No Gaussian or proper-process assumption is needed
for this cycle mean. Separate viscous, thermal and total watts are returned.

Lossless cells and equal endpoints give exact zero; Cp=Cv gives an exact zero
thermal channel. WideTube's first-order wave correction does not supply this
independently sourced channel split and refuses. Cones, profiles, holes,
junctions, molecular attenuation and exterior radiation require their own
physical volume-loss laws. This owner supplies harmonic frozen-background
absorption, not finite-window reactive flux, transient storage, temperature
evolution or a wall/fluid heat partition.

Focused regressions compare separate watts against independent volume
quadrature and cycle-mean boundary work, retain cell partitions and destructive
coherence, resolve positive cubic node heat and a next-representable cell whose
loss is below surface-work precision, preserve original liquid transport with
Cp=Cv, and exercise geometry, source, budget and cancellation admissions.

### Native broadband interior-field interference

`network::field::PreparedNetworkFieldSpectrum` prepares strictly increasing
positive frequencies from ONE original network, gas/regional-media binding,
ordered probe list and common source clock. Each frequency keeps its native
source/load impedances and loss model, and all must share canonical source
labels and coordinate units. Indexed excitation lines can only address that
owner's retained frequency banks: matching labels cannot import fields from a
different geometry. No propagation, source impedance or bandwidth interpolation
is performed; frequency-specific native refusals still apply.

`prepare_observation` contracts authored mean and fluctuation source vectors
through those original p/U transfers once. Exactly equal frequencies are
field-summed in authored order with DD components retained. Distinct frequencies
remain distinct. Repeated `observe_window` queries retain carrier-sum and beat
terms in deterministic means and real zero-mean unit-variance factors. Explicit
proper-complex factors have E[z]=E[z²]=0, E[|z|²]=1, so only their difference
terms survive. Real factors have joint E[x_r*x_s]=delta_rs; proper factors have joint
E[z_r*conj(z_s)]=delta_rs and E[z_r*z_s]=0. Mixed real/proper second
moments vanish. Real factors can encode a PSD covariance of stacked source
real/imaginary coordinates. No Gaussian distribution, random phase, stationarity
or PSD/Hz normalization is inferred.

Outputs retain the original locations, source-coordinate identity and clock,
and report real pressure/flow/section-mean-velocity means, uncentered squares,
signed p*U power and p*u intensity. Whole coherent source fields are combined
before any power observation. Window profiles, including Triangular, use the
shared analytic temporal kernels. Weighted averages are not unweighted work
when multiplied by support duration; signed local energy transport includes
reversible storage and is not a local heat source.

At most 256 native frequency solves, 4096 supplied observation lines and 256
factors are admitted. Whole-spectrum frequency/retained-transfer budgets add
to the existing per-frequency graph, source, probe and propagation budgets.
Observation transfer products, probe/frequency-pair work and logical numerical
workspace are admitted before allocation. Exact-frequency grouping lowers
actual query work, O(probes * sum distinct-frequency-count²), without caching
a dense frequency covariance. Temporal kernels are reused across all probes;
queries perform no graph solve or propagation rebuild.

Preparation and observation cancellation publish no partial owner or result.
The original synchronous bounded graph factorization still does not poll
internally; cancellation brackets each frequency preparation and its native
polling boundaries. Original spatial resolution, scalar plane-wave, rigid-wall
and material/model limits remain unchanged. This is not a continuous-band
error or source-validation certificate.

Five G1/G3/G4/G5 regressions cover original two-frequency cylinder fields
against an independent eight-state real/proper time integral with uniform and
triangular windows; close-frequency beats; short-window phase-locked versus
proper noise; weak grouped residuals; clock translation; native source-coordinate
and frequency refusal; capacity, darkness, cancellation and replay.

Native rustfmt parsed both new files. Focused Rust 2024 no-codegen analysis
passed for the exact new spectral implementation and five new test definitions,
with real fs_math/shared temporal code and nominal native graph-constructor
boundaries; this is not full duct-crate compilation or Rust test execution.
An independent eight-case analytic cylinder/ensemble reconstruction agreed
with real-time Simpson integration to 3.95e-15 maximum scaled discrepancy.

<!-- porous-pressure-covariance:start -->
### Partially coherent stationary pressure on a porous stack

`porous::PressureCovariance` admits a row-major Hermitian positive-semidefinite
two-port pressure matrix with the RMS convention `C_ij = E[u_i conj(u_j)]`.
Its left/right entry is left pressure times conjugate right pressure; a known
coherent peak phasor has `C = p p*/2`. Arbitrary matrix inputs receive a strict
PSD test on their original encoded values, using bounded exact dyadic products
so tiny orthogonal components cannot disappear at the rank-one boundary.
Negative eigenvalues are not clipped. A scaled positive Schur factor retains
weak incoherent work and widely unequal port variances without overflow.

`from_peak_pressure` preserves the original coherent phasors as a positive
witness, avoiding spurious refusal from separately rounded outer products.
`from_angular_density` first admits a one-sided angular cross-spectral density
and then applies its positive quadrature weight to that witness. Mean-square
pressure is `integral S(omega) d omega`; bandwidth and the harmonic factor are
not added again. Matrix inspection returns rounded entries of the same source.

`PorousLayerStack::prepare_covariance` reuses one prepared stack's incident maps
for at most two original coherent excitations at the SAME frequency. Their
positive analytic viscous/thermal integrals and mean field moments add;
complex pressures must not be added across statistical components. Original
source domains, stable decaying propagation, field queries and cancellation
remain authoritative. Three focused groups cover strict PSD refusals, weak and
extreme-scale factors, an independent four-phase ensemble of original fields
and powers, angular weighting and exact coherent-witness parity.
<!-- porous-pressure-covariance:end -->

<!-- porous-oblique:start -->
### Conserved oblique modes in the original porous layers

`PorousLayer::try_new_oblique` adds one finite nonnegative tangential wavenumber
`k_t` [rad/m] to the original isotropic equivalent-fluid layer. In the native
`exp(-i omega t)` convention it uses the forward decaying normal wavenumber
`q = sqrt(k_bulk^2 - k_t^2)` and normal specific impedance
`Z_n = omega rho_eff / q`. The original stable scattering, interface maps and
analytic cell integrals retain normal thickness and full physical face area.
A common `k_t` is required at every parallel interface. The normal-wave owner
is shared with duct modes: its dimensional real-wavenumber difference is taken
before scaling, preserving grazing accuracy even in the weak-loss limit.
Internally evanescent modes are admitted, while exact
zero or unrepresentable normal wavenumber refuses. The zero-tangent branch
retains the original normal-incidence arithmetic exactly.

The fixed positive real port reference describes an exterior propagating mode's
pressure divided by NORMAL volume flow: for a lossless exterior it is
`rho_0 omega / (q_0 area) = rho_0 c_0 / (area cos(theta))`, with `q_0 > 0`.
The caller supplies that physical reference and conserved tangential wavenumber;
the abstract positive reference alone does not certify an exterior medium.
Exterior grazing/evanescent excitation is not inferred from real power waves.

Prepared fields expose normal and tangential superficial velocity. The latter
is `v_t = k_t p / (omega rho_eff)`, and positive viscous work contains BOTH
`|v_n|^2` and `|v_t|^2`; bulk relaxation remains proportional to `|p|^2`.
The original positive analytic pressure integral also supplies transverse
viscous work, without spatial quadrature, boundary-deficit heating or another
material query. Repeated field/cell queries allocate nothing. Coherent and
partially coherent stack excitation share this same owner and spatial mode.

`porous/tests/oblique.rs` checks independent interface-continuity reflection
and transmission, independently reconstructed vector-velocity volume loss,
normal flux closure, adjacent grazing modes against an expanded double-double
dispersion control, exact normal-limit parity, opaque and internally
evanescent layers, and mode-domain refusal. The derivation follows linear
isotropic momentum/continuity; the oblique equivalent-fluid setting is also
summarized by Sgard, Atalla and Robin (2024), section 2.2.1,
[doi:10.3389/facou.2024.1414356](https://doi.org/10.3389/facou.2024.1414356).
This is a laterally homogeneous rigid-frame slab mode. Moving-frame coupling,
anisotropy, finite-face diffraction and a diffuse-angle quadrature remain
outside this owner. Viscous versus relaxation work does not identify the
separate fluid and skeleton thermal stores.
<!-- porous-oblique:end -->

<!-- porous-passive-termination:start -->
### Passive rear loads on resolved porous volume fields

`PassivePorousTermination` admits an exact rigid cap or finite complex
pressure/volume-flow impedance `Z_L` [Pa s/m3] with nonnegative real part, in
`exp(-i omega t)`. The load is evaluated at the physical rear face for one
frequency and conserved tangential mode; its source support, backing/gap
geometry and mode dependence remain the caller's responsibility. Zero impedance
is pressure release. Finite-frequency passivity does not supply a causal
transient load realization. Existing material rigid-backed reflection owners
remain unchanged.

`PorousLayerStack::prepare_terminated_excitation` takes only the authored left
peak pressure. It solves the rear counter-wave
`a_R = Gamma*S21*a_L/(1-Gamma*S22)`, with
`Gamma=(Z_L-R)/(Z_L+R)` and rigid `Gamma=1`. The original composition feedback
condition guard applies, using the prepared stack's original maximum condition.
The result reuses all existing decaying-wave incident maps, per-layer fields,
and positive normal-plus-transverse viscous and thermal work. No inverse
transmission, material re-query, growing-wave propagation or boundary-deficit
heat is introduced. The matched finite load returns the original open-right
field and porous work. Covariance preparation admits only zero authored right
components and applies the same solve to the original positive source witness.

`PorousStackExcitation::boundary_power` retains the raw two-face diagnostic,
including returned rear pressure. `source_power` instead counts only authored
input and outgoing waves at source faces, and separately reports positive load
work, original porous work and their signed balance residual. Load absorption
uses `Re(Z_L)*|U_load|^2/2`, with `U_load=2*b_R/(Z_L+R)` evaluated in scaled
power coordinates. It does not subtract rounded reflectance from unity.
Weak positive real impedance remains a positive load loss; unrepresentable or
erased positive loss refuses. Rigid and reactive loads give exact zero load
heat. Terminal heat is never part of the porous volume dissipation.

Independent original-density/bulk-modulus transfer matrices and volume
quadrature check three heterogeneous thermal states, normal and near-grazing
modes, per-layer vector-velocity loss, terminal flux, and source/load closure.
Further focused checks cover rigid single-layer impedance parity, bit-identical
matched fields/work, weak terminal loss, opaque layers, zero drive, active-load
and ambiguous-source refusal, cancellation, and the original feedback bound.
These establish numerical composition within the rigid-frame plane-wave model,
not experimental qualification or finite-room/frame-wave behavior.
<!-- porous-passive-termination:end -->

## Free DG resonance and material decay

`DgDuct::resonance_pole` refines one finite free mode of the original complete
continuous DG generator through `fs-la::nonlinear_eig`. The pencil is `s I - L`,
with constant scalar equilibration and its exact derivative. Every pressure,
axial-flow, viscothermal, molecular and compliant-wall coordinate is retained;
all declared inflows are zero and original boundary conditions remain active.
The returned physical nodal fields and port pressure participation use the
original mass/observation maps. Internal modes are not removed when their port
participation is zero.

The complex pole reports oscillation frequency and signed amplitude decay;
positive growth is not clipped and a real relaxation mode receives no Q.
`stored_energy_j = x* x / 2` and the independently evaluated original wall,
molecular and matched-boundary losses expose the numerical envelope identity
defect `2 Re(s) H + D`. These Hermitian quantities are not finite-cycle
averages of a decaying real trajectory. The signed power defect is exposed,
not used to manufacture dissipation. The original source residual is
reported independently of the shared eigensolver's convergence status.

Observation payload/work are reserved before the shared solver's admission;
capacity never reduces states or mode order. Oscillatory seeds and results
must lie in any retained wall-law frequency band. Real internal relaxation
modes remain available with zero oscillation frequency. Real-axis wall-law
admission does not bound continuation error at complex poles. Local isolated
root convergence does not certify a full spectrum, continuum accuracy,
transfer-pole observability or nonlinear resonance. Source and numerical
refusals and cancellation leave all accepted simulation history unchanged.

`tests/dg_resonance_poles.rs` checks cylinder pole/standing-wave spatial
convergence, the independent gas-loaded compliant-wall oscillator and its
physical heat, scalar diffusive-telegraph pole convergence with all memories,
an analytic real thermal-relaxation mode, and band/capacity/cancellation/seed
refusals (G0/G1/G3/G4).


## Prepared full-state DG resonance spectra

`DgDuct::prepare_resonance_poles` borrows the original complete continuous
generator and caches a fixed scalar equilibration and coefficient norm. It
scans the original matrix once, allocates no generator copy, and changes no
material, spatial state, boundary, or accepted time history. The preparation
rate is a numerical reference [1/s]; the source scan has an explicit work cap.
`PreparedDgPoles` reuses that pencil for seeded `resonance_pole` and seed-free
`resonance_spectrum` queries. The corresponding `DgDuct` convenience methods
prepare the same owner and retain the original seeded-query semantics.

Spectrum discovery delegates to `fs-la::nonlinear_eig::beyn` on the entire
linear pencil `s I - L`, with its exact derivative and one fixed scaling for
all contour nodes. No acoustic or material-memory coordinates are eliminated.
Each returned mode passes the same independent original-row residual and
physical pressure/flow, port participation, Hermitian energy and separate
wall/molecular/matched-boundary loss observations as a seeded mode. Internal
zero-port-participation and real relaxation modes are retained.

The result exposes unrefined spectral values, refined physical modes, nested
argument-principle integrals, their numerical count, resolved moment rank,
quadrature change and sampled contour-conditioning margin. Insufficient
probes, unresolved counts/clusters, contour proximity, resource limits,
physical/source-band refusal and cancellation fail the whole query. Every
returned oscillatory pole passes the original wall-law frequency band; contour
points are analytic numerical probes, not physical-frequency predictions.
Near-real candidates are re-refined from their real states through the shared
Newton owner and must converge locally inside the same contour before they
receive zero oscillation frequency. No imaginary part is simply clipped.

Physical result payload, callback assembly, observations, and possible real
re-refinement work are reserved before the shared numerical allocation. All
dimensions retain the original shared dense cap. Source storage, allocator
overhead and process RSS are outside numerical payload bounds. Numerical
quadrature/count agreement is not rigorous spectrum completeness, a continuum
eigenvalue enclosure, experimental validation of analytic continuation, or a
claim of audible observability; repeated/defective modes can refuse.

`tests/dg_resonance_spectrum.rs` supplies G0/G1/G3/G4 checks: two independently
known cylinder resonances on a three-rung spatial ladder; the original uniform
thermal relaxation mode and heat; an independently derived gas-loaded
compliant-wall pole and work; live contour quadrature refinement; prepared,
one-shot and repeated-result parity; and probe, budget, band and cancellation
refusals without source changes.


### Excitation and observation of a simple DG resonance

`PreparedDgPoles::port_residue` evaluates the Laurent residue of the original
pressure/volume-flow transfer matrix at one supplied simple pole. It retains
every original acoustic and material-memory coordinate. One cancellable
`fs_la::pole_response::PreparedPole` bordered factorization supplies true
left/right forcing participation for every original port. The pencil
`(s I-L)/scale` and volume-flow forcing `B/scale` use identical conditioning;
pressure observations retain the original `B^T`. The coefficient is
`R_ij=(B_i^T x)(y^T B_j)/(y^T x)` [Pa/m3], so locally
`Z_ij(s)=R_ij/(s-s0)+regular(s)`. Complex phase and exact zero participation
survive; neither a modal-pressure square nor an observability cutoff replaces
the nonnormal excitation factor. The result retains the original port order,
an independently checked original DG pole residual, the shared numerical
pole residual/correction and each forcing column's original bordered-row
residual. These backward checks are not a transfer forward-error certificate.

The supplied pole's cached physical observations are not trusted. The current
generator, original material-frequency band, dimension, payload, work and
residual limits are checked before publication. `PoleResponseOptions` bounds
the complete query: physical evaluation/maps/results are reserved before the
shared numerical factor, and `max_vectors` must admit every original port.
The source must have at least one port. One factor serves all port pairs in
O(n^3+p*n^2+p^2) work; no second adjoint owner is introduced.
Repeated/defective modes can refuse; no simple residue is assigned by
regularizing the physical equations.
Cancellation or refusal changes no source history. This local principal part
does not certify a full spectrum, fit a reduced model, predict an audible
peak against its background, or prove continuum accuracy. Unit tests compare
complex residues to an independent damped-oscillator rational response and
check pencil-scale/mode-gauge invariance and a dark real relaxation mode.
`tests/dg_resonance_residues.rs` checks cylinder multiport residues, including a
pressure-node side port, against analytic standing-wave participation on three
spatial discretizations. A second three-rung ladder compares the complex
viscothermal residue to the differentiated original scalar telegraph law,
with every original material memory retained. Forged pole reports, capacity
limits and mid-computation cancellation are also refused (G0/G1/G3/G4).

### Physical axial-length sensitivity of a DG resonance

`PreparedDgPoles::log_length_sensitivity` differentiates one simple original
pole under uniform axial dilation `x -> exp(theta)*x`, at fixed cross-sections,
local material laws and end loads. Spatial material profiles and side ports
move with their original relative positions. The pressure/flow propagation
and physical end-boundary operators scale as `exp(-theta)`; local viscothermal,
molecular, porous and compliant-wall memories retain their own rates and
couplings. Their dispersive contribution therefore remains in the computed
complex `ds/dtheta`; it is not replaced by the lossless shortcut `-s`.

One shared `fs_la::pole_response::PreparedPole` factor and one derivative solve
return the pole/decay slope and every energy-coordinate mode tangent in an
explicit fixed-pivot gauge. Nodal pressure, volume flow and port-pressure
tangents include the `-1/2` logarithmic derivative of the native mass/port
maps. They apply at corresponding moving nodes/ports; a fixed spatial observer
requires an additional transport term. Existing original-mode residuals and
material bands are rechecked; physical/action payload and work are reserved
before allocation. Refusal/cancellation changes no source state. This local
simple-mode sensitivity is neither continuum accuracy nor finite-change mode
tracking, a forced-response peak derivative, or a physical time-varying stretch.

`tests/dg_resonance_sensitivities.rs` checks lossless frequency and physical
field scaling, a three-rung dispersive telegraph derivative and independently
rebuilt-geometry mode tangents, resistive-end decay, a length-independent local
gas-loaded wall resonance, mode-gauge invariance and refusal paths (G0/G1/G3/G4).

### Original molecular relaxation in the complete multimodal duct

`ModalGalerkin::with_molecular_relaxation` attaches an evaluated original `RelaxationState` to every retained axial/radial pressure coordinate. It preserves the full spatial stiffness, geometry, original gas state and physical face maps. The canonical acoustic prefix remains `[q; p]`, with `p=M_inf*P` using the original frozen bulk modulus; source mass and inverse-mass accessors report this actual map. One unit-storage thermal coordinate per spatial coordinate and every positive original reservoir follow the acoustic prefix. Equal relaxation times remain separate, zero-capacity processes remain identifiable in the borrowed-law metadata, and an empty law leaves all original matrices bitwise intact.

With `M_inf=L*L^T`, `x=L^T*P`, `a=sqrt(R/cv_inf)` and `b_j=sqrt(C_j/cp_inf)`, each original process dissipates `sum_i |z_ji-b_j*(y_i+a*x_i)|^2/tau_j`. The symmetric positive-semidefinite resistance is assembled from those original slips. This realizes the source's complete caloric compliance `1/K(s)=(1-R/cp(s))/(rho*R*T)`, including coupled dispersion and absorption, without fitting modal damping or merging reservoirs. Instantaneous and harmonic heat observers independently evaluate each original process; harmonic inputs are peak phasors and heat carries the cycle-mean factor one half.

Complete state/payload/work and existing exact-flow capacity are admitted before dense allocation; cancellation, finite constitutive coefficients and positive frozen pressure mass remain required. Repeated attachment, a different gas, or nonuniform regional material is refused. Uniform regional copies are accepted. This is frozen adiabatic molecular absorption; it does not model higher-mode viscothermal walls, Stokes--Kirchhoff losses, or evolving gas/species fields. Four regressions compare constant/flared two-mode weak equations to the original caloric source, independently verify heat, converge damped poles under spatial refinement, retain equal-rate reservoirs, and exercise original-source/resource/cancellation refusals.

`ModalGalerkin::with_field_molecular_relaxation(RelaxationAbsorption, ...)`
requires the retained original `AxialGasField` and evaluates the authored
molecular law on every cached physical Gauss-point gas state. Each active
point retains a thermal coordinate and every positive original reservoir
for each radial mode; equal rates stay distinct, zero capacities remain in
metadata, and points without active reservoirs add no states. The frozen
mass is assembled locally with `w=A*h/(2*rho*c_inf²)`; `x=sqrt(w)*N*P`,
`a=sqrt(R/cv_inf)` and `b_j=sqrt(C_j/cp_inf)` give loss squares
`(z_j-b_j*(y+a*x))²/tau_j`. Their exact elimination recovers the original
local `A*h/(2*K(s))` before spatial integration. Full stiffness, canonical J
and both physical face maps remain. Original source-row resistance witnesses
preserve local loss/nullspace information through exact-flow composition.
Empty laws leave numerical matrices bitwise unchanged. Local evaluations,
process/state/heat ranges, authored law and independent nonnegative
point/process heat remain observable. Complete-state/work/payload limits and
local material refusals/cancellation apply without truncation. Uniform and
spatial molecular attachment explicitly refuse a wall-memory attachment:
a combined shared thermal realization remains outside this slice. The
background is prescribed and frozen; this does not evolve heat/species or
add Stokes--Kirchhoff bulk attenuation. Focused native leaf checks execute
original material evaluation, coefficient/assembly/heat blocks and existing
spatial/LA kernels, agreeing with independently assembled complex compliance
over two flares, both open-port and pressure-release boundaries, and four
frequencies (worst pressure `2.4e-11`, local heat `4.7e-11` relative); full
pack ingress and full-workspace pHS/runtime tests remain unexecuted. Repository
integration tests add exact empty-law parity, local absent/equal/zero-reservoir
handling, complete capacity, material-range and cancellation cases.

### Physical modal viscothermal wall work

`ModalGalerkin::with_viscothermal` adds the existing positive `ZkDiffusive`
viscous and thermal spectra to the complete uniform-cylinder modal field.
The actual wall-normalized basis has `s_n=sgn(J0(gamma_n))`: pressure is
`sum s_n*P_n`, and tangential velocity is `-sum s_n*q'_n/rho`. Their wall
work therefore contains signed mutual terms. Higher-mode shear depends on
its tangential velocity, including its decline toward transverse cutoff;
the plane-mode damping scalar is not copied to every radial mode.

The pressure and velocity channel Gramians are
`T^T*T=(A/(rho*c²))*int N^T*s*s^T*N dx` and
`V^T*V=(A/rho)*int N'^T*s*s^T*N' dx`. The pressure channels use the original
consistent axial mass factor. The shear channels use the original element
derivatives and a checked `K^+*V^T` effort lift. Only the analytically known
constant-plane-potential gauge is fixed in that solve; every original
coordinate remains and the physical trace residual is checked. Each positive
diffusion arm retains its unit-energy history and original resistor square;
the direct Poiseuille resistance remains. Original Q, J, G and face work
are preserved. Physical pressure remains `M^-1*p`; with shear, `q` is the
velocity potential and its time derivative alone is no longer pressure.
Source-square resistance witnesses and independent instantaneous/cycle-mean
viscous/thermal heat observers retain the actual loss mechanism.

For the plane mode this is the original cylindrical Bessel constitutive law
to its declared diffusion error. For higher modes it is a thin-boundary-layer
wall closure, with shear/thermal work as in Berggren, Bernland and Noreland,
JCP 371 (2018), DOI `10.1016/j.jcp.2018.06.005`. The positive velocity-port
realization avoids directly stamping the unstable time-domain viscous
Wentzell truncation identified by Hägg and Berggren, `arXiv:2207.03152`.
`ModalViscothermalResolution` admits the original sampled complex/loss errors,
and bounds `max(delta_v,delta_t)*(1+gamma_max)/R` and
`max(delta_v,delta_t)*omega/c` over the authored band by a declared value
at most 0.1. Those are asymptotic domain controls, not rigorous continuum
error bounds. The exact shape coefficients must be cylindrical and the
original gas uniform. Tapers, evolving backgrounds, general radial LNS,
bulk Stokes--Kirchhoff loss, moving/compliant walls and combined molecular
thermal physics are outside this slice. Repeated or mixed attachments,
capacity exhaustion, unresolved lifts and cancellation refuse transactionally.

`modal/time_domain/viscothermal/tests.rs` checks independent Bessel wall power,
the half-space shear/Fourier asymptotic ladder, modal wall interference,
diffusion-pole and full-response spatial ladders, physical source heat,
two-face reciprocity, the known gauge and original refusal boundaries.
`ContinuousModalLine::new_viscothermal` and `new_viscothermal_loaded` retain
all acoustic/wall/load histories on the existing exact flow. The loaded and
unloaded clock-subdivision regression also checks the actual duct-state
boundary used by independent wall heat observation. Declared wall bands
remain available in the source; a generic linear solve or time history does
not establish physical accuracy outside them.

## Finite-expansion Landau first and second sound

The opt-in `superfluid` feature exposes `superfluid::TwoFluidChannel`, a
constant-reference, uniform-area channel driven by the original immutable
`fs_material::superfluid::TwoFluidState`. Pressure, temperature and the two
component velocities remain distinct accepted observables. Finite thermal
expansion couples density and entropy modes; mass current is barycentric,
entropy travels with the normal component and relative heat flux is
`rho_s*s*T0*(v_n-v_s)`.

The symmetric physical equations use thermodynamic storage
`A=[[kappa_T,-alpha],[-alpha,rho*cp/T0]]`, kinetic masses
`K=diag(rho,rho*f_s*f_n)` and coupling `D=diag(1,rho*f_s*s)`.
A two-by-two energy normalization and singular-mode transform preserve this
whole coupled system. Staggered incidence and implicit midpoint reduce to
two scalar solves using the existing `fs-la::tridiagonal` owner. Work and
memory are O(cells); successful steps reuse buffers and same-timestep factors.
The original linear residual, caller perturbation bounds and quadratic energy
balance must pass before publication. A wave Courant limit of one is an
explicit resolution policy, not a time-error estimate.

The two end ports prescribe both component velocities, positive along +x.
First-order mass/entropy transfers, physical counterflow heat, and quadratic
wave work are reported separately. Boundary wave power is
`area*(p'*v + T'*q/T0)`. Reported storage is small-signal wave availability,
not absolute thermal energy.

Positive linear mutual friction (including the frozen isotropic-vortex
projection) without an active normal-wall or configured transverse-profile
operator shares the exponentially fitted wave/source solve. It damps the
relative energy coordinate while preserving barycentric momentum. Exact
held-gradient face evolution supplies both endpoint and interval-mean currents,
so strong drag retains driven equilibrium, wave transport and force work
without resolving the friction relaxation time. A positive two-square integral
exports the dissipated heat once. The two original scalar tridiagonal factors
and endpoint columns are keyed by duration AND operator coefficient, so changing
friction at unchanged dt cannot reuse another source's response.

Gorter-Mellink/evolving-Vinen friction and mutual friction combined with
normal-wall/profile dynamics retain exact frozen-state source updates in a
symmetric split. That split still requires timestep refinement when competing
sources are stiff; no uniformly accurate mixed-source limit is claimed.
Equal/opposite component impulses remove only relative kinetic energy. One
per-cell heat array and its cumulative account export that loss to an external
thermal owner. The linear temperature perturbation does not receive the same
heat again. Bounded cancellation checkpoints and all numerical/physical refusals
preserve accepted fields, time and heat accounts. Focused regressions include
driven equilibrium, independent forced transients and heat, damped second-sound
temporal refinement, and source-switch/endpoint-response cache consistency.

The `superfluid_second_sound` example uses the source-backed 1.8 K SVP helium
reference; its domain, commands and limits are in
`examples/SUPERFLUID_CHANNEL.md`. G0/G1/G3/G4 regressions cover both wave
speeds and refinement, finite-expansion polarization, mass/entropy/work ports,
both friction laws and atomic retry. This does not establish experimental
validation of the complete channel. Normal viscous boundary layers and
longitudinal/second viscosities, nonlinear heating/phase feedback, vortex
nucleation/reconnections, critical velocities, thin-film/porous modes and
Kapitza resistance are outside this owner.

`counterflow_boundary_velocities` maps explicit total outward heat flows in W
to the two component velocities at zero total mass current, preserving signed
entropy flow `Q/T0` and physical heat `Q` separately from wave-availability
power `T'*Q/T0`. `counterflow_ends_response` returns the exact discrete affine
midpoint temperature response of both ends, including their reciprocal cross
response, finite thermal expansion, original body forces and mutual friction.
Its 2x2 K/W response reuses the same cached endpoint columns as the mechanical
port. No additional wave solve implementation or warm-step allocation is added.
It provides absolute `T0+T'` and perturbation temperatures for thermal owners.
The nonpublishing algebraic reference bypasses only amplitude limits; the actual
heat-driven step still enforces every physical limit and atomic publication.
`superfluid_ports` checks signed mass/entropy/heat/work accounting, independent
two-cell caloric equations, forced reciprocal response and refusal/retry.
Thermal reservoirs and interface laws remain responsibilities of the coupled
owner; the channel does not infer Kapitza conductance from a material name.

### Stationary normal-fluid walls and fourth sound

`try_new_with_normal_wall` retains an explicit `NormalViscousWall` permeability
and the original material's normal viscosity. Its stationary-wall force is
`F_n=-eta_n*v_n/k`; the superfluid slips and the external wall reaction is
separate from mutual friction. The quasisteady laminar closure requires its
authored geometry and low-Womersley regime; transverse startup, oscillatory
boundary layers, turbulence, longitudinal/second viscosity and porous
tortuosity are not inferred.

Normal drag, midpoint thermodynamic gradients and authored body forces share
one exact face evolution. Cell equations use its interval-mean velocities.
An orthonormal two-by-two rotation reduces the resulting passive operator to
the same two native tridiagonal solves and reusable endpoint columns, with
O(cells) work/storage and no step allocation. Strong drag approaches the
clamped-normal fourth-sound equations without a viscous step restriction;
the original wave Courant accuracy policy remains. Body-force equilibrium
is retained in this stiff limit. Zero viscosity preserves the original path.

`normal_viscous_heat_j` and `interior_wall_impulse_n_s` report the separate
loss and support impulse. Heat uses a positive exact integral, not subtraction
of nearly equal kinetic stores. Mutual-only accessors retain their meaning;
combined heat callbacks deliver both cell losses once to the original thermal
owner. All fields, clocks and both cumulative/last-step heat ledgers publish
together or remain unchanged. The native piston accounts include the external
interior wall impulse. Endpoint half-volume inertia and wall forces belong
to their explicit boundary composition; this distributed source acts only on
resolved interior dual volumes.

`superfluid_viscosity` tests independent exponential decay, stiff force
balance, zero-viscosity identity, fourth-sound speed/refinement with and without
thermal expansion, entropy polarization, reciprocal mechanical/thermal ports,
nonnegative loss and refusal/cancellation. Native coupled heat and piston
regressions reconstruct both heat stores and the external wall impulse.

### Explicit in-phase superfluid first sound

`fs_material::superfluid::FirstSoundProjection` reaches the original
`fluid::segment_wave`, scattering-chain impedance and `DgDuct::from_material`
owners through `FluidAcoustics`. The full original two-fluid state remains on
the retained projection. This scalar approximation requires explicitly zero
thermal expansion and in-phase component motion; it cannot supply second sound
or classical thermoviscous wall losses. `tests/superfluid_projection.rs` checks
matched-load propagation, an independently known standing wave and native DG
energy storage, original-state retention, and refusal of nonzero expansion.

### Prepared coherent network reflection and transmission

`network::scattering::PreparedNetworkScattering` prepares a frequency-specific
wave matrix through the original source/network/load boundary solve, including
its retained-wave fallback at open-circuit impedance poles. Each declared
`WavePort` supplies a positive real reference R in Pa s/m³. For peak pressure
waves, p=a+b and U=(a-b)/R with U into the graph, so the existing source law
p+R U=2a directly supplies every reflection/transmission column. One prepared
factorization serves all columns. Undeclared external ports must have explicit
scalar or coupled loads; an unexcited wave port retains its reference load.

The cached pressure and power-normalized matrices use canonical label order.
Power normalization uses a/sqrt(R), giving cycle-mean power |a/sqrt(R)|²/2;
unequal reference impedances therefore do not turn pressure transmission above
one into a false power-gain claim. Allocation-free coherent application retains
cross-port phases and compensated sums and publishes no partial output on a
refusal. Original gas/regional material laws, propagation, loads, source work,
32-port limit and solve-conditioning bounds remain authoritative. No complex
reference impedance, time-varying connection, passivity projection or inferred
experimental validation is supplied.

G1/G3 tests in `src/network/scattering/tests.rs` compare exact lossless pipe
transmission at impedance poles, unequal-reference reciprocal unitary matrices,
regional three-way junction amplitudes, coherent power with viscothermal and
exterior losses, canonical reordering, and transactional input refusal.

## Authored superfluid body forces and closed-end momentum

`TwoFluidChannel::step_forced_closed` drives the original two-fluid propagator
with a common acceleration, uniform component force densities, or N+1 authored
face values. Component force densities are per total physical mixture volume.
Common acceleration acts on both components equally and preserves counterflow.
General component forces evolve barycentric and relative motion through the
original material densities; no force or friction coefficient is inferred.

Exact finite force kicks surround the original implicit-midpoint wave update;
exact friction half steps surround that forced-wave block. Source work includes
the quadratic finite-impulse term and remains separate from frictional heat.
This ordering preserves discrete hydrostatic and thermomechanical force balance.
All fields, heat, clock and accounts remain private until physical, energy,
momentum and cancellation checks succeed. The corresponding `with_heat` method
prepares an original thermal candidate before the same joint publication.

Both accepted endpoints must already be stationary. Their half dual volumes
contribute to the full body impulse although their velocity and work are zero.
The pressure-perturbation wall impulses include those half-cell source reactions:
J_left=A integral(p_first_cell)−V_half integral(f_left), and
J_right=−A integral(p_last_cell)−V_half integral(f_right).
Their negatives are the wall reactions. Full-domain trapezoidal momentum then
changes by body impulse plus both wall impulses. Roundoff scales retain the
uncancelled component momenta and impulses, including pure counterflow cases.
The resolved audit also retains the uncancelled modal pressure terms in every
interior midpoint pressure gradient, with each cell weighted by its incident
interior faces. This admits sourced helium thermal states whose modal pressure
terms cancel to zero physical pressure. The physical defect and relative
roundoff multiplier are unchanged; there is no absolute tolerance floor.

`ChannelStep::boundary_pressure_impulse_n_s` separately exposes the adjacent-cell
numerical port efforts for mechanical composition. They are not absolute wall
loads: baseline pressure, endpoint inertia and endpoint body-force corrections
must be supplied by the corresponding boundary owner. The new closed-force
report provides the latter correction for stationary ends. The frozen-reference
linear model does not include advective momentum flux, density-dependent
buoyancy, moving geometry, or arbitrary absolute-pressure loads.


## Reciprocal impermeable-end response

`TwoFluidChannel::impermeable_end_response` evaluates the current state's
exact discrete relation p_mid=p_blocked−R*U_outward for either end, with the
other end closed and both components sharing the moving velocity. It reuses
the original midpoint/friction proposal and tridiagonal operators, caching
the two endpoint inverse diagonals for each step size. Original linear
residuals and finite positive response are checked before exposing the result.
This query publishes no fields, clock or heat; both the blocked proposal and
the eventual moving-boundary step retain the original physical admission.

The response also returns the actual endpoint half-cell fluid mass rho*A*dx/2.
That mass is absent from the channel's resolved interior kinetic storage and
must participate in a native moving termination's momentum and energy. The
`fs-couple::superfluid::piston` consumer does so explicitly while preserving
native body mass. Pressure response is a perturbation about a balanced
reference pressure, not an absolute load or a moving-mesh equation of state.



## Coupled moving superfluid endpoints and resolved momentum

The `superfluid` feature exposes `step_forced` and
`step_forced_with_heat` for authored component body forces with prescribed
flows at both ends. Every original `ChannelStep` reports actual before/after
interior momentum, its authored body impulse, and a checked momentum residual
against the two adjacent-cell pressure impulses. Interior dual volumes are
counted once; endpoint half-cell inertia remains with the mechanical boundary
composition. Closed forcing reuses this audit and adds the physical stationary
wall half-cell reactions without another field scan.

`impermeable_ends_response` returns the reciprocal 2-by-2 pressure response
about caller-supplied outward midpoint velocities. The cross impedance comes
from the original two-mode tridiagonal operators, retaining pressure feedback
between both ends. Endpoint columns are cached per duration using existing
factors and buffers; work/storage remain O(cells), with no step allocation.
`boundary_half_mass_kg` and `boundary_body_force_outward_n` supply the exact
half-cell inertia and authored force needed by a mechanical composition.

The response query never publishes wave fields, clocks, or friction heat.
An algebraic reference may exceed physical amplitude bounds, while retaining
finite-value, Courant, original residual, momentum, and work checks. The actual
forced step independently enforces every original physical bound. Anchoring
the response at the force-only midpoint avoids artificial blocked-pressure
loads during uniform translation or common acceleration. No nonlinear
advection, moving mesh, or temperature-dependent reference update is implied.

Focused validation: `superfluid_ports` checks reciprocal pressures against
actual forced steps (both sound modes, linear and Gorter-Mellink friction),
independent component momentum integration, duration-cache invalidation,
common acceleration under tight pressure bounds, and nonpublication on
physical refusal or late cancellation. Existing channel and forced-momentum
suites remain applicable.

## Native acoustic viscous heat returned to finite gas

`DgDuct::prepare_viscous_heat` observes the original fluid-viscosity source
along the complete native DG trajectory under its actual held ports. Uniform
and spatial circular diffusion retain their Poiseuille drag, positive series
slip squares, mass basis and material quadrature. Molecular replacement retains
the original viscous memory offsets. Thermal shunts, molecular relaxation,
Kelvin/Maxwell wall loss and boundary absorption contribute no viscous rows.
No total-loss fraction or thermal-wall heat partition is inferred.

The existing source-positive integration owner admits at most 128 complete
states and at most one source row per complete-state coordinate, under explicit
dimension, byte and work allowances. Missing viscosity gives exactly zero;
foreign state/operator, resource refusal or cancellation publishes nothing.
Changed material or duration requires preparation against the new propagator.

The uniform and regional material-wall owners' finite-gas viscous-heat methods
deposit this integral once using the original NASA-9/EOS energy inversion and
reciprocal parameter-work solve. `viscous_heat_j` is separate from molecular
heat and is subtracted once from exported acoustic dissipation. The refreshed
gas temperature and viscosity feed the continuing original diffusion operator.
The existing fixed-volume, well-mixed, first-order partition, finite-temperature
increment and wall-fit band admissions remain in force. No other loss channel
is returned to the gas by this viscous-only method.

Focused regressions cover dimensional Poiseuille loss, split-interval heat,
spatial material quadrature under held input, inactive and unrelated sources,
regional finite-gas heating, molecular coexistence, unchanged zero-source
behavior, and complete rollback on refusal or late cancellation.

## Physical sources and reflected fields in continuous multimodal profiles

`modal::ModalGasFieldProfile` binds this same continuous axisymmetric operator
to an original prescribed `AxialGasField`. Original local material states and
geometry are cached at the two fourth-order Magnus quadrature points, with
exact span boundaries at primitive material stations and spline knots.
Prepared source and reflection responses retain all radial coordinates, the
complete source-backed field, and distinct inlet and outlet gas states.
Uniform fields preserve the original propagation operation order. Analytic,
full flanged and explicit modal matrix mouth loads use the actual outlet gas;
inlet normalization uses the inlet gas. No independently interpolated density,
sound speed or transport coefficient replaces the material owner.

This extension remains frozen, no-mean-flow acoustics with the existing
finite-mode and locally cylindrical higher-mode loss approximation. It does
not supply transverse thermal gradients, full three-dimensional thermoviscous
flow, gas transport or nonlinear acoustic qualification. G1/G3 tests compare
the one-mode result against the independent gas-field Webster operator,
verify higher-mode lossless power and fourth-order refinement, and check
uniform-field bitwise parity, original interface coordinates and cancellation.

`modal::PreparedModalProfile` retains the original continuous Gauss–Magnus
pressure/flow charts and backward station maps at one material, geometry,
frequency and mouth load. Scalar/ideal/tabulated/matched, complete flanged,
and full physical matrix loads use their existing owners and admission rules.
Preparation no longer forms an input impedance that the source has not asked
for. Existing impedance queries still perform their original final inversion
and retain genuine impedance poles; their arithmetic is unchanged.

`drive_sources` applies the existing `network::PortExcitation` in original
radial order: prescribed complex volume flow, or `P + Zs U = p_open` with a
finite passive source impedance. It solves directly against the retained
`P/Zref = X a`, `U = Y a` maps, then reconstructs the complete pressure, flow
and axis pressure from the same solution. Zero pressure retains its source
impedance; zero prescribed flow closes the mode. Only exactly disconnected
unforced components take zero forced amplitude. Every nonzero coupling is
kept, and singular driven components refuse. Bare transverse cutoffs and
finite pressure-driven states at inlet flow nodes need no native infinite
characteristic impedance, pressure division or flow division.

`at_references` computes the full reflected-pressure matrix at positive real
modal references with one boundary factorization. Row scaling retains disparate
port units; signed acoustic work uses the original inverse-reference metric.
Source work, source-resistance dissipation and actual inlet power reuse the
same accounting as the staircase source owner. Coherent source phases remain
in the field and its power; individual-source powers are not added.

Stored maps cost O(steps N²). Each subsequent drive uses one O(N³) source
solve and O(steps N²) reconstruction, with no repeated propagation exponentials.
Mode and step caps/refinement axes, material losses and evanescent-step refusal
are unchanged. Preparation and field observation poll cancellation at each
station and return no partial owner/field. This is the existing frozen,
axisymmetric, single-frequency model; no causal source fit or certified modal
truncation bound is added.

Six focused G1/G3 regressions compare independent outgoing propagating and
evanescent cylindrical waves for lossless, wide-tube and full Bessel losses;
an exact cutoff with undefined input impedance but finite driven pressure;
internal half-wave motion at an inlet flow node; the original tapered field
and an independent impedance-to-wave conversion; a mutually coupled physical
mouth with coherent source work; and cancellation/refusal behavior. These six
and the existing fifteen native source/reflection tests passed in the focused
actual-source Rust lane. That lane uses the original Magnus, profile, Bessel,
LU, Jacobi, gas/coherence and source kernels; unused flanged, tabulated and
Levine–Schwinger entry adapters refuse and are not validated by it. DSR/RCH and
the seven required sibling Git checkouts remain unavailable, so this does not
claim a full Cargo/workspace or flanged-source integration pass.

### Measured coherence in loaded duct networks and interior fields

`PreparedNetworkSources::observe_welch_bin_into` and
`PreparedNetworkFields::observe_welch_bin` consume borrowed measured factors
through the original prepared physical operators. Source labels, pressure/flow
SI quantity identities, canonical order and physical frequency must match
exactly. The shared checked `WelchPeakBin` conversion supplies sqrt(2 df) once,
followed by the original peak-amplitude half once. Outputs are bin-integrated
moments and work, not densities per hertz. DC and Nyquist refuse.

The source owner retains complete complex cross-port p/p, U/U and p/U moments,
plus signed generator, source-interface, internal-source-loss, exterior-load
and network work. The interior owner retains DD pressure/flow interference,
complex reactive quadrature and directed power/intensity, including standing
wave pressure antinodes with zero real transported flux. Its particle velocity
is the original cross-section mean axial velocity, not a resolved radial field.

Factors stream through fixed 32-source scratch. The source application is
allocation-free; local observations retain only four DD sums and one result
per original probe. At most 4096 recorded segments are admitted under the
original 262144-product ceiling and caller budget, while authored factors keep
their existing rank cap. No new graph solve, material interpolation, dense
covariance, independent-realization/confidence assumption or cross-frequency
coherence is introduced. Cancellation invalidates source statistics or returns
no interior result; a previous successful output cannot remain falsely valid.

Six focused native tests pass using the exact retained source/work and interior
contractions and actual FFT/Welch/math implementations. Independent analytical
resistor and wave fixtures cover full work/moment matrices, source heating at
a pressure null, traveling/standing/reversed waves, partial coherence, Hann
normalization, forty recorded segments, identity/budget refusal and cancellation.
They do not execute graph/material assembly. One additional original lossy and
lossless graph integration test is authored but unrun; full Cargo/DSR remains
unavailable without the sibling constellation checkouts.

## Coherent incident-wave reflection from the original DG operator

`DgDuct::scattering_factor` prepares one full-state complex LU at an admitted
positive frequency, with explicit positive real pressure/volume-flow reference
impedances on selected original `PortId`s. Under peak-phasor
`exp(-i omega t)`, the source relation is `Q=(2a-p)/Z` into the duct and
the reflected wave is `b=p-a`. Loading `B Z^-1 B^T` enters the original
generator BEFORE factorization; no isolated duct impedance is formed.
The prepared factor is reused for coherent incident vectors and preserves the
declared reference order. Missing selected incident amplitudes are zero with
their loads still connected. Every unselected native port has zero flow.

All original gas, viscothermal, molecular and compliant/Maxwell coordinates
remain. Recovered physical flows go through `DgContinuous::observe_harmonic`,
which checks the original equations and independently observes material and
native boundary losses. Net input is `Re(p conj(Q))/2`, not the subtraction
of nearly equal incident/reflected powers. Both squared wave powers and their
consistency residuals remain visible; reference loading is not relabeled as
material heat. `physical.power_residual_w` retains the original loss/work
account, while `wave_power_residual_w` is an additional wave diagnostic.

Preparation admits `n^2*(n+original_ports+selected_ports+16)` work before
allocation; responses use that same per-call allowance and the existing
complete-state cap. Original constitutive bands and bounded cancellation
remain. Nonfinite loaded coefficients and genuinely singular systems refuse;
source loading does not promise to control every mode. Backward residuals
are not forward-error, conditioning or spatial-convergence certificates.
The reference impedance is real and constant for each prepared query, not
an inferred causal termination or a new approximation of the duct material.

`tests/dg_scattering_reflection.rs` defines analytic two-port gas/liquid mesh
convergence, finite reflection at an actual discrete impedance pole, coherent
signed multiport work and factor reuse, zero-flow unselected ports, original
viscothermal/Maxwell absorption, and malformed-input/resource/cancellation
regressions. Native execution of these new full DG tests is pending.

### Native transient porous specimens and intrinsic heat

`DgDuct::from_porous_material` binds an admitted porous realization and its original fluid source to the existing constant-area DG owner. Full specimen area carries superficial volume flow; porosity is included once in effective storage. The shared uniform positive-arm stamp advances pressure, flow and every material memory in one native DenseSeries exponential. No circular-wall loss is added. Complete harmonic/scattering/pole consumers retain the same operator and admitted material band. `porous_dissipated_power_w` reports separate viscous and thermal source powers; the legacy aggregate loss also includes them.

`prepare_porous_heat` independently integrates static drag and each original positive source square on that complete trajectory. It reports viscous and thermal joules without advancing state or allocating total energy deficit to heat. Caller-owned scratch permits allocation-free warm observation. Both caches share the declared byte/work budget; the existing positive-integral owner requires at most 128 complete state coordinates and never truncates arms to fit. Thermal deposition and live temperature/source refresh remain receiving-owner transactions. Circular-wall model getters do not imply losslessness when absent; intrinsic porous memory has its own source/model view.

`prepare_porous_element_heat` restricts those same source squares to one full original DG element before integrating time. Element-local mass coordinates integrate its full specimen volume while the complete unchanged generator retains interelement transport, every memory, boundary and held port. Its `DgPorousElementHeat` carries the original element index, physical interval and full area. A complete partition adds to the whole-specimen viscous and thermal heat. Each optional local cache retains the existing state cap and budget; consumers partition their total byte/work allowance across requested elements. Ordinary aggregate queries allocate no extra per-element caches. Focused native regressions cover physical-volume partition, localized relaxation, held-port transport and split-interval additivity, plus identity, budget and cancellation refusal.

Six production-source material tests and five native stamp/propagation/source-integral tests passed. The latter use the actual DenseSeries and positive heat kernels with a prescribed skew acoustic image; full DG geometry/scattering integration regressions are authored but remain unrun because sibling Cargo dependencies are unavailable.

### Finite-rate water density in the original pressure/flow chain

fluid::relaxation::RelaxingWaterDuct borrows one original
RelaxingRegionalWater and evaluates its response once at a positive angular
frequency. Every segment and complete chain retains that same material,
frequency, density and complex wavenumber. The existing native dispersive
fluid entry points supply cylinders, cones, profiles, compliant walls,
momentum impedance rho*omega/k, stable composition and cancellation. The
frozen endpoint supplies the original density and positive real port reference;
the propagated response remains the finite-rate constitutive response.

The adapter does not infer a gas EOS, a separate attenuation fit, wall loss
or a different phase inventory. Original small-signal, homogenization,
kinetic-validity, geometry and conditioning requirements remain in force.
Rebinding after an accepted thermal step changes propagation through the new
original density and source moduli, without silently evolving heat inside
the acoustic pipe.

The native fs-duct library compiled with the exact new consumer and current
fluid entry points against genuine dependencies. Four focused consumer
tests passed: low/high-pressure matched impedance, phase and absorbed power
under both composition rules; 32-piece subdivision and a 900-attenuation-length
line; actual heating-driven density/response change; and native geometry,
frequency, work-budget and cancellation refusal. Rustfmt passed. Together
with the material/history source tests this gives 25 focused native passes;
it does not assert a whole-workspace Cargo/DSR result.

## Open-hole interaction: two openings at one axial station (a doubled hole)

`GasFieldDuct::with_open_hole_interaction` couples every pair of openings through the monopole mutual radiation impedance at the axial distance of their stations, an upper bound because the azimuths of the holes are not known. Two openings cannot overlap, so a pair is now coupled at `max(axial distance, r_i + r_j)`, the sum of the two mouth radii (`CoupledPort::radius_m`: the hole's radius, zero for the open end of the bore). For every pair of separate holes on a real bore the axial distance is the larger and the arithmetic is the original, bit for bit; a static check of 338 cards that carry the row (11,301 open-hole pairs) found the floor binding on four, the doubled-hole Bb4 ladder cards that refused before, and a smallest slack of 2.15 mm on every other. Two holes at one station, as on the oboe Bb4 card (two holes of radius 2.1 mm), are coupled at the touching distance, the strongest coupling their geometry allows and an upper bound of the same kind; no spacing is invented. `mutual_radiation_impedance` and its refusal at a zero or nonfinite distance are unchanged, so two zero-radius openings at one station still refuse ("needs distinct finite opening stations").

Tests: the pair distance (the original axial distance bit for bit for separate holes, the radii sum when the mouths would overlap, the touching distance at one station); two holes at one station against two holes a touching distance apart, with the hand-solved admittance matrix `Y = [[z, -zm], [-zm, z]] / (z^2 - zm^2)`; and a `solve` of a doubled hole on an ideal-through bore with the closed-form input impedance `(z + zm) / 2`, half of the unit flow through each mouth, and the uncoupled limit `z / 2`.

## Open-hole interaction: the baffled-piston mutual impedance (`with_piston`)

`OpenHoleInteraction::with_piston()` (EPSILON must be 2, else it refuses; `is_piston()`) replaces the point-monopole mutual impedance of every pair of openings by its large-distance baffled-piston form: the monopole term of TMMI Eq. 16 times the piston directivity `D(x) = 2 J1(x)/x` at `x = k a` of both mouths (`mutual_piston_impedance`; `a` is `CoupledPort::mouth_radius_m`, a hole's own radius and the bell's true radius set in `coupled_setup`; the distance rule keeps `radius_m`, zero for the bell). D is the grazing value (`kappa = k`) of the exact uniform-piston pair integral `Z_nm = (rho c k / 2 pi) Int (kappa / k_z) D_n D_m J0(kappa d) d kappa` (the Rayleigh integral and the plane-wave spectrum, e^{-jkR}/R = (-j / 2 pi) Int e^{-j kappa.rho} / k_z), so the form is the large-distance limit and is not exact near touching; a mouth with `ka` up to 200 is evaluated. Why: the monopole mutual impedance makes the radiation load non-passive once the mouths are not small. With the engine's own Zorumski self load on the diagonal (`flanged_pipe_impedance`, 16 modes) the resistance matrix of the open mouths and the bell of the five WIAT alto fingerings (C4, E3, F3, Ab4, E5) has a negative eigenvalue at 575, 551, 435, 512 and 622 of 941 frequencies (500 to 24000 Hz in 25 Hz steps), the piston form at none; the near-critical coupled modes and the active windows of bead `frankensim-1xe5t` (a pole of width 1.15 Hz at 19.947 kHz on the C4 fingering, an 8.2 Hz active window at 19.945 to 19.953 kHz on E5's) vanish when the mutual term is scaled (tested: to two thirds on the C4 and E5 fingerings, to half and to a tenth on D flat 1), and on the five lattice cards with the piston form no frequency falls back to the independent holes. Measured against the exact pair resistance (600-node Gauss-Legendre in the propagating half) on the C4 geometry, 16956 pair and frequency points, the coupling-coefficient error `|R_form - R_exact| / sqrt(R_nn R_mm)` has mean 1.6e-3 and maximum 4.5e-2 (the monopole form's maximum is 1.7). Without the call the mutual impedance is the monopole bit for bit (`without_the_token_the_mouth_radius_changes_no_bit`). The reactance of the exact pair integral (the evanescent half) is not computed: the form is the product, analytic in `k`.

Tests (`interaction/piston_tests.rs`, 8): the token needs EPSILON 2; small mouths give the monopole to 1e-12 and the form is symmetric; the exact pair integral reproduces the Rayleigh piston (`d = 0`) and the monopole (`a -> 0`); the form is the far limit of the exact pair resistance at 3 m; passivity of the resistance matrix on the five geometries (941 frequencies each); the measured coupling error bound 0.06; the mouth radius changes no bit without the token; a missing mouth radius refuses.

## Sparse Krylov propagator above the dense cap (opt-in)

This section amends three statements above: "There is no Krylov path: more than `MAX_DG_PROPAGATOR_DOFS = 2048` DOFs refuse in `new` and `propagator`", "the same 2048-DOF cap applies" (memory states), and "Propagators are dense, `O(N³)` to build, and capped at 2048 DOFs; there is no Krylov path". They still hold for every duct that has not opted in. `MAX_DG_PROPAGATOR_DOFS` stays 2048: it is the budget argument of the DG load constructors, and a duct at or under it takes the dense propagator exactly as before (a render of the shipped dense `paired-dg` card is byte-identical with and without this change).

- `DgDuct::with_dof_cap(cap)` (`MAX_DG_PROPAGATOR_DOFS <= cap <= MAX_DG_SPARSE_DOFS = 16384`, call it before attaching memory) raises the cap that spatial wall-memory attachment and `DgDuct::propagator` enforce. Above 2048 DOFs `propagator` builds a Krylov kernel. The acoustic-mesh check in `new`, the uniform-tube, molecular and compliant-wall attachments, and the frequency-domain `continuous` paths keep the dense cap. The assembled generator is still held dense (`8 N²` bytes), so 16384 DOFs is about 2.1 GB at assembly.
- A `dg_bore` card opts in by declaring `MAX_DOFS` above 2048 (up to 16384); only the main bore is opted in. Chimney and side-branch ducts are separate `DgDuct`s with their own propagators and stay dense.
- The kernel keeps the full state and the energy ledger; it is not a reduced model. For the current state `x` it builds an Arnoldi basis of `K_m(τ L, x)` (modified Gram-Schmidt, a second pass when the norm falls by more than 30 %) and reads `e^{τL}x`, `φ1(τL)x` and `φ2(τL)x` from one exponential of the augmented Hessenberg `[[H, e1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]` (Sidje 1998). The step is the dense step's: `next = e^{dt L}x + Σ u c1`, `int = dt φ1 x + Σ u c2`, with the held-input columns `c1 = dt φ1(dt L) b`, `c2 = dt² φ2(dt L) b` formed once per port at build. The port outputs and the ledger are the dense kernel's own arithmetic (`finish_series_step`).
- Certificate, an estimate and not an enclosure (as the dense halving check is): each run is stopped when the Saad a-posteriori estimate `h_{m+1,m} |e_m^T φ_{j+1}(H_m) e_1|` of the highest φ-action used, times a safety factor 2, is under 0.25 of the certificate ceiling `tol` (relative to `|x|`, in the energy norm in which the semigroup is contractive, so errors add at most linearly over steps). At build the same estimate, and the change between `s` and `2s` equal substeps, are bounded on the port vectors and three fixed pseudo-random probe states; `s` is the smallest power of two (at most 64) at which every probe converges within 80 vectors. A run that does not converge refuses with `PropagatorCertificate`.
- `DgState` carries a one-entry cache of the last solve, keyed on `dt` and every bit of the state and shared by clones, so `multiport_response`, `port_response` and `step` of one state cost one solve, and a trial step on a state clone reuses the response solve. The cache is not part of state equality.
- `DgPropagator::krylov_report()` returns the measured use (DOFs, nonzeros, substeps, solves, mean and largest Arnoldi dimension, the build estimate).

Measured. Against the dense propagator of the same duct, step by step over 240 to 300 steps at 96 kHz (180 to 264 DOFs, a 1 mm and a stiff 0.2 mm bore, debug build): the energy-coordinate state agrees to 5e-12 to 2e-11 relative, the port mean pressure to 6e-10 to 2e-9, and the response to 1e-11. At 2184 DOFs (above the dense cap) the mean Arnoldi dimension is 15 (largest 19) with 9.2 nonzeros per DOF. For a bore of the oboe's size (reed tube, long cone and bell; 39 elements, order 1, 2 wall points, 40 poles; 6396 DOFs, 32128 nonzeros) the build chooses 2 substeps and the mean Arnoldi dimension per run is 55 (largest 66); the render of the oboe DG card at 96 kHz mechanics costs about 108 ms of user CPU per mechanical step on ts2 (524 s for 4800 steps, 61 s for 512; release build), so a 2.65 s page is about 7.6 CPU-hours.

What sets that cost. The dimension follows the stiffest wall pole, and the wall-pole count is global per bore: the 19 mm bell needs 40 poles to resolve 50 to 4800 Hz, and 40 poles at the 0.87 mm reed end put a pole at a decay rate of about 1.2e8 per second (`|L|₁ dt` about 1300). At a fixed 0.87 mm radius the largest decay rate times `dt` and the Arnoldi dimension at `τ = dt` measured 5.8 and 12 (10 poles), 21 and 16 (14), 84 and 22 (20), 313 and 30 (28), 1276 and 46 (40); at 19 mm with 40 poles, 2.7 and 12. A pole count per quadrature point (the smallest that resolves the band at that point's radius) is not implemented: `DgWallResolution.poles_per_field` is still one count per bore.

Tests: dense and Krylov agree step by step on a 1 mm and on a stiff 0.2 mm bore (state, port mean pressure, multiport response, ledger); a 2184-DOF duct above the cap takes the Krylov kernel, its response promises the pressure the step delivers, one sample is one solve, a trial step on a clone reuses it, and unforced energy only decays; a 6396-DOF oboe-sized bore certifies and steps likewise; a duct at or under the dense cap keeps the dense kernel even when opted in; a duct that did not opt in refuses above 2048 as before; the cap setter refuses out-of-range caps; an unconverged run is reported and a solve refuses; a zero state solves to zero and a non-finite state refuses.

## Per-point wall poles (opt-in `min_poles`)

This section amends one statement in "Sparse Krylov propagator above the dense cap (opt-in)": "A pole count per quadrature point (the smallest that resolves the band at that point's radius) is not implemented: `DgWallResolution.poles_per_field` is still one count per bore." That still holds for every bore that has not opted in; the bore that opts in below takes a count per point.

- `DgDuct::with_spatial_viscothermal_min_poles(resolution)` attaches the same Zwikker-Kosten wall memory as `with_spatial_viscothermal`, but `resolution.poles_per_field` is a ceiling, not the count. At each quadrature point the law is built with the smallest pole count that resolves the band at that point's radius and gas to `maximum_relative_error` (`ZkDiffusive::new` accepts it). The search starts at the previous point's count (half the ceiling, at least 1, at the first point), goes up until a count builds, then goes down while one fewer still builds. If even the ceiling does not build, the error is the ceiling's own (`WallDiffusionUnresolved`, as for the fixed count). It assumes the fit's success is monotone in the count near the answer; the uniform-bore test checks it against an independent scan from 1. The memory DOFs follow the counts chosen, so a thin reed end carries few poles and a wide bell the ceiling.
- A `dg_bore` card opts in with the keyword `min_poles` after the wall-quadrature field (only when a wall quadrature is given): `dg_bore ... POLES ... Q min_poles`, and POLES is then the ceiling. `min_poles` does not combine with a molecular relaxation law (refused). Chimney and side-branch ducts keep their fixed count.
- Nothing changes without the keyword: `with_spatial_viscothermal` and the regional and fluid attachments run the same code with the fixed count, and a render of the oboe DG card without `min_poles` is byte-identical to the render before this change (md5 `5d210024a15024ebc105a97be6cb1355`, 523 s on ts2).

Measured (ts2, the K tree: origin 15fd46d9c, the Krylov files of 09a48935a, and these three files). The generator's largest entry times `dt` ("stiffness") sets the Arnoldi dimension.

- A 0.87 mm to 19 mm cone (4 elements, order 1, 2 wall points, ceiling 40): fixed 656 DOFs, stiffness 289.2; `min_poles` 456 DOFs, stiffness 2.8. The adaptive operator matches the dense propagator step by step (the same check as for the fixed-count bores).
- An oboe-sized bore (reed tube, two cones and the bell; 39 elements, order 1, 2 wall points, ceiling 40): fixed 6396 DOFs, 32128 nonzeros, 2 substeps, mean Arnoldi dimension 54.5 (largest 66), stiffness 1276; `min_poles` 3324 DOFs, 16768 nonzeros, 1 substep, mean dimension 16.8 (largest 18), stiffness 2.8.
- Against the fixed ceiling on a short test bore, the port mean pressure over 200 steps differs by 1.5e-6 relative (rms). This shows the two operators agree to their fit error; each pole count is a 1 % fit to the exact Bessel law in the band, so it is a consistency check and not a proof that the adaptive operator is closer to the exact law.
- Render, oboe DG card, 96 kHz mechanics, release build, user CPU per mechanical step from the 4800- and 512-sample runs: fixed count 108 ms; `min_poles` **30.4 ms** ((150.07 s - 19.63 s) / 4288), so a 2.65 s page (about 254 000 steps) is about 2.1 CPU-hours against 7.6. The same `min_poles` card with its 20 chimney branches and their terminal channels removed costs **2.91 ms** per step ((15.36 s - 2.90 s) / 4288), about what the flop count of the main bore predicts. So about 27.5 of the 30.4 ms per step belong to the 20 side branches (the chimney ducts, separate dense DG ducts at the fixed 40 poles, the 21-port coupling of the bore, the terminal channels and the computed radiation); that cost has not been split further, and per-point poles for the chimney ducts are not implemented.

Tests: the smallest resolving count on a uniform bore equals an independent scan from 1, the memory DOFs follow it, and a ceiling below the need refuses; on a cone the DOFs fall by at least a fifth and the stiffness by at least a factor of 5, and the operator matches the dense propagator; adaptive and fixed-ceiling bores agree in the time domain to 1e-2 (measured 1.5e-6); an oboe-sized `min_poles` bore has at most 4800 DOFs, certifies with one substep and an Arnoldi dimension of at most 30 and stiffness of at most 60, its response promises the pressure the step delivers, and unforced energy only decays.

## Response caches of the dense and sparse kernels

`DgPropagator::multiport_response`, `port_response` and `step` used to redo, on every call, work that does not change within a step. A nonlinear valve iterating on one step asks for the same state's response several times, and a coupled step asks for it again through each branch, terminal and port load. Two things are now formed once; the arithmetic is the old arithmetic, summed in the same order, so every result keeps its bits.

- **The port-pair impedance** `sum_i b_row[i] port_cols_phi2[col][i] / dt` does not depend on the state. It is formed once at build (`DenseSeries.impedance`, `KrylovKernel.impedance`, row-major, `ports.len()^2` entries) with the loops and the order the responses ran per call. `multiport_response` returns it; `port_response` returns the diagonal entry of the port's row. For the sparse kernel this removed a `ports^2 x n` re-formation per call (about 1.6 million multiply-adds for the oboe bore's 22 or so ports on 3324 DOFs; about 45 % of the stepping samples of a gdb profile).
- **The dense kernel's `dt_phi1 x`** is cached per exact state. `DgState` carries one entry keyed on the dt bits and every bit of the state, shared by clones, never part of equality, and separate from the Krylov kernel's cache so that neither kernel can read the other's entry. `multiport_response`, `port_response` and `step` take the product from it (the step adds its held-input terms to the cached sum exactly as the fused loop did), so one product is formed per distinct state however many times it is asked for. The matrix is a deterministic function of the operator identity (checked by `validate_state`) and the dt. `DgPropagator::dense_response_report()` returns `DgDenseResponseReport { calls, products }`.

Measured on the oboe DG card (21 propagators: the Krylov main bore and 20 dense chimneys; ts2, release, user CPU per mechanical step from the 4800- and 512-sample runs): before, `multiport_response` was called 43 070 times in 512 steps (4.0 per propagator per step, the scalar `port_response` never) and cost 30.4 ms per step; after, 9.61 ms (3.2 times; the same card without its chimneys is 2.91 ms). The fixed-count card goes from 522.8 s to 369.4 s for 4800 steps. The printed 17-digit peak and rms of three oboe cards and of the shipped dense paired-dg card are unchanged (the oboe goal wav is nearly silent, so its md5 is no control; the floats are).

What is left is the 20 chimneys' one n x n product and one step each plus the branch coupling. Those sums keep a naive order because their bits are fixed; summing several rows in one `j` loop would keep every row's order and hide the add latency, and is not done.

Tests: the dense responses, the scalar responses and the step (state and port work) equal the old arithmetic written out in the test, bit for bit, over 24 states, with the responses asked for 3 + 2 + 1 times before half the steps and not at all before the others (96 calls, 24 products); a state last used at another dt is recomputed and the other propagator's own bits are delivered; a fresh sparse propagator's response equals the per-call formation bit for bit, matrix and scalar, with the dense cache of the same state filled beforehand. A sparse propagator's first solve starts its convergence check from the build's dimension, a later one from the previous solve's, so only first solves of separate propagators are bit-comparable (existing behaviour).

### Sparse accuracy settings are part of the cache key

The Krylov state cache additionally binds the requested tolerance and accepted substep count. Different propagators for the same spatial operator and timestep cannot reuse a solve accepted under different accuracy settings. Repeated responses and trial steps with unchanged settings still share the accepted solve. During admission, a failed independent coarse/fine certificate causes further substep refinement even when the individual Arnoldi runs have converged; the existing 64-substep ceiling still bounds the work. The certificate remains an estimate, not an enclosure.

## Uniform subsonic flow: exact plane characteristics and physical disturbance power

`convected::UniformFlowCylinder` adds an explicitly selected inviscid, rigid, straight-cylinder owner. Its original `FluidAcoustics` source is retained and evaluated once, so a gas, sourced real gas or other admitted acoustic fluid uses its own coherent density and adiabatic sound speed. A mutated incoherent `GasState` refuses through the original material admission. No ideal-gas properties are substituted.

With signed uniform mean velocity `U0` along +x and the crate's peak-phasor `exp(-i omega t)` convention, the exact plane characteristics are `k+ = omega/(c+U0)` and `k- = -omega/(c-U0)`. Independent left-to-right and right-to-left delays are `L/(c+U0)` and `L/(c-U0)`. `prepare_excitation([p+ at 0, p- at L])` supplies the coherent outgoing waves and allocation-free interior pressure, particle velocity, volume-flow, mass-flow and stagnation-enthalpy observations. Forward and backward refer to the coordinate direction even for negative mean flow.

The physical boundary pairing is mass-flow perturbation `m' = A*(rho*u' + U0*p'/c²)` with stagnation-enthalpy perturbation `H' = p'/rho + U0*u'`. Myers disturbance power is `Re(H' conj(m'))/2`. Its two characteristic weights are `+A*(1+M)²/(2*rho*c)` and `-A*(1-M)²/(2*rho*c)`, multiplying squared pressure amplitude. The cycle-mean disturbance energy density includes the mean-flow cross term `U0*Re(p' conj(u'))/(2*c²)`. The reported stationary pressure-work power `Re(p' conj(Q'))/2` is separate. Neither stationary p/Q work nor the simpler uniform-linearized-Euler energy-norm flux is silently labeled as physical disturbance power. No stationary `TwoPort` conversion is supplied. Source: Rienstra, [Fundamentals of Duct Acoustics](https://sjoerdr.win.tue.nl/papers/VKI_Rienstra.pdf), sections 5.1 and A.3; [Rienstra (2022)](https://doi.org/10.1177/1475472X221107363), equation (3).

Admission requires finite positive geometry/frequency, strictly subsonic `|U0| < c`, representable propagation/power coefficients and `omega < j'11*c*sqrt(1-M²)/radius`, with `j'11 = 1.8411837813406593`. This first transverse cut-on includes nonaxisymmetric modes. The caller must justify small perturbations, homogeneous irrotational mean flow and negligible evanescent transverse fields at the source/observation sections. Cones, profiles and holes refuse. Nonuniform flow, shear, swirl, entropy waves, viscosity, wall/bulk absorption, compliant walls, exit radiation and vortex shedding are outside this owner. Boundary waves do not imply a sealed end can sustain nonzero mean through-flow. The signed incoming-minus-outgoing power residual is a numerical conservation diagnostic, never an absorbed-heat source.

Physics regressions cover zero-flow agreement with the original cylinder basis and scattering owner; both directions' `(1±M)²` power and transit times; finite-difference linearized Euler residuals; direct physical mass-flow/enthalpy and energy identities under coherent counter-propagating excitation; flow reversal; source retention and one-time material evaluation; and sonic, transverse-cut-on, geometry, nonfinite and out-of-domain refusals. No speedup or extension to unmodeled flow classes is claimed.

### Driven conjugate end loads in maintained mean flow

`convected::termination` supplies finite passive harmonic end impedances and
the complete two-ended reflected solution on the original cylinder. The typed
`FlowImpedance` is stagnation enthalpy divided by OUTWARD perturbation mass flow,
`Z_Hm` [J s/kg²], with `Re(Z_Hm) >= 0`. Each end obeys
`H' = Z_Hm m_out' + H_drive'`. This is not a pressure/volume-flow load: only at
zero mean flow is `Z_Hm = Z_pQ/rho²`. No automatic conversion of stationary
radiation, sealed-cap, or jet/vortex-shedding laws is provided.

The characteristic reference is `R_Hm = c/(rho A)`. Incoming/outgoing enthalpy
characteristics obey `H'=a+b` and `m_out'=(b-a)/R_Hm`, giving
`a=(Z_Hm-R_Hm)/(Z_Hm+R_Hm) b + R_Hm/(Z_Hm+R_Hm) H_drive'` at either end.
`prepare_terminations` resolves both directions' actual propagation phases and
all multiple reflections in a fixed 2x2 solve. Its declared condition ceiling
bounds the local cancellation estimate in `1-r_left*r_right*t_plus*t_minus`;
an undamped resonance or excessive cancellation refuses with `DuctError::Singular`.
No damping floor, growing propagation exponential or truncated reflection series
is introduced. Scaled impedance arithmetic avoids overflowing `Z_Hm+R_Hm`.

Warm coherent drives reuse four complex source-to-pressure coefficients without
allocation, iteration or material re-query. Original pressure/velocity fields
provide the independently reported terminal law residuals, physical outward
flux, absorbed disturbance power `Re(Z_Hm)|m_out'|²/2`, and signed source work
`-Re(H_drive' conj(m_out'))/2`. Absorption is evaluated by scaling before squaring,
so a small mass perturbation through a large finite resistance is not silently
zeroed by squaring first. Source work minus load absorption and the sum of the
two physical end fluxes remain separate residuals; neither residual is heat.

Seven focused regressions cover the original stationary ABCD limit with coherent
drives; independent physical end laws and energy for both flow directions;
pressure reflection above unity with passive disturbance-power reflection;
source interference; flow/end reversal; the shifted round-trip resonance and
condition refusal; and original material retention plus invalid sources/loads.
The original cylinder's plane-wave, homogeneous, inviscid and small-signal scope
still applies. These are declared perturbation loads in an externally maintained
mean flow; no steady supply model, nonuniform nozzle closure, causal broadband
load realization, or experimental validation is inferred.

### Finite-length isentropic mean-flow profiles

`convected::profile::IsentropicMeanFlow` retains the original coherent
`GasState` and complete `RadiusProfile`. This explicitly selected
calorically-perfect closure holds the original gamma, gas constant and
composition fixed; it is not a generic-fluid or variable-Cp EOS adapter.
The state at x=0 and signed velocity determine constant steady mass flow,
entropy and stagnation enthalpy. The subsonic area/Mach relation is resolved
by bounded safeguarded Newton iteration, including negative through-flow.
Compensated logarithms retain the finite gamma-to-one limit. Original gas
source support, phase validity and the frozen-Cp approximation over the
computed temperature/pressure range remain the caller's responsibility.

Whole-profile radius bounds include every cubic span's Bernstein control
hull. Choking and the conservative first transverse cut-on are checked
before acoustic discretization; a coarse integration grid cannot skip an
interior throat or bulge. The bounds may conservatively refuse geometry
which tighter extrema admit and are not outward-rounded interval certificates.
`MINIMUM_SUBSONIC_MARGIN = 64 sqrt(f64::EPSILON)` bounds `1-M²` away from the
ill-conditioned sonic inversion; it is a numerical refusal, not an invented
flow correction. The existing exact uniform cylinder's admission is unchanged.

For peak phasors with `exp(-i omega t)`, linearized continuity and Bernoulli
give `d[H',m']/dx = i omega/(c²-U²) [[-U,c²/(A rho)],[A rho,-U]] [H',m']`.
The commuting scalar convective phase is separated from the existing
fourth-order two-node Magnus exponential in scaled conjugate variables.
`prepare` uses the declared `RiccatiSteps` on EACH original spline span,
with the existing total-step cap and a cancellation poll before every panel.
It retains both ends, every spline knot and every integration-panel boundary.
This finite-length model retains shape/frequency effects omitted by compact
area-jump laws. Sources: [Duran & Moreau (2013)](https://doi.org/10.1017/jfm.2013.118)
and the zero-heat, zero-entropy specialization of equations 2.3–2.11 in
[Yeddula et al. (2022)](https://doi.org/10.1017/jfm.2022.101), with their time
convention reversed.

The prepared 2x2 scattering matrix acts on physical sqrt(W) characteristics
using EACH end's actual `c/(rho A)`. Pressure-wave excitation and original
`FlowImpedance` loads are supported; the complete driven feedback matrix
has an explicit infinity-norm condition ceiling and refuses undamped
resonances. Coherent drives and retained-node fields reuse cached responses
with constant work, no allocation, no integration and no material re-query.
Pressure work, Myers energy, mass-flow/enthalpy flux, source work and passive
load absorption are observed from physical fields. Source/load and interior
flux residuals remain distinct; a small flux residual is not an integration
error estimate. Callers must refine the integration axis for their actual
frequency and geometry. Finite transfer arithmetic is checked, but arbitrary
length/area contrast is not claimed to be uniformly well-conditioned.

Eight regressions cover exact uniform-flow fields and driven-load parity;
original stationary Webster parity; mass/entropy/stagnation-enthalpy closure;
fourth-order convergence against independently integrated primitive-variable
linearized Euler equations for both flow signs; physical work and coherent
source interference; mirrored geometry with reversed flow; full-profile
admission, source retention, caps, cancellation and malformed-input refusal;
and undamped resonance refusal. This is a smooth slender, inviscid,
quasi-one-dimensional acoustic model. Shocks, separation, entropy/composition
or vorticity waves, wall/bulk loss, radiation, a mean supply system and
three-dimensional or experimental qualification are not inferred.

## Sparse DOF cap 32768 (the oboe's 9.6 and 20 kHz design bands)

This section amends the sparse Krylov section above, which states `MAX_DG_SPARSE_DOFS = 16384` and a `dg_bore` `MAX_DOFS` "up to 16384": both are now **32768**.

- Why: the `dg_bore` card's DOF pre-check counts the pole CEILING, `2 K (P + 1) + 2 K Q c + 4 (1 + c)` per chimney, whatever `min_poles` then takes. The wall-loss fit of the oboe bore needs a ceiling of 45 to 48 poles at a 9.6 kHz band and 49 to 56 at 20 kHz (the fit refuses 44 and 48 respectively; measured on the 19 mm bell with `K = 51`, `P = 1`), so degree 2 at 9.6 kHz counts 386 x 49 = 18 914 and degree 3 at 20 kHz counts about 27 800. The former cap refused both before the fit.
- The cap gates admission and enters no arithmetic. `dof_cap` is read by `DgDuct::with_dof_cap`, by `DgDuct::propagator` and by the spatial wall-memory attachment, each only to refuse; the Krylov kernel, its tolerances, its substeps and its cached solves are sized by the operator, not by the cap. A duct admitted under a smaller cap steps to the same bits under the raised one (test `the_sparse_cap_gates_admission_only_and_no_bit_below_the_old_cap_depends_on_it`: the 2184-DOF bore under caps 4096, 16384 and 32768, 96 steps, responses, port outputs, energy ledger and final state bit for bit).
- Memory is the cost of an operator that really reaches the new size: the assembled generator is held dense while the propagator is built, 8 N^2 bytes, 8.6 GB at 32768 actual DOFs. `min_poles` ducts carry far fewer actual states than the ceiling count (the oboe's all-in card, ceiling count 11 644, ran in 59 MB).

## Exterior-load admission before source closure

`network::CoupledTermination::validate` exposes the original complete Hermitian passivity check for an externally prepared load, with positive frequency and unique nonempty port labels. It adds no alternate matrix criterion, reciprocity repair or resistance floor. `fs-couple::compact_wall_radiation` uses this entry for native unflanged self impedance plus original free-field mutual radiation and spherical impedance-wall returns, then feeds the complete matrix into the existing source solver. A signed reflected correction is not admitted as a standalone passive load; the physical source closure uses the complete exterior impedance. Original generator/source dissipation and full coupled-load work remain authoritative.

## Advected entropy and noncompact nozzle sound

`PreparedIsentropicProfile::prepare_entropy` borrows the original acoustic
cache and adds the third linearized-Euler characteristic `sigma = s'/cp`.
It retains the same gas, mean flow, every geometry span and observation node.
With `B = p'/rho + U u'` and `j = A (rho u' + U p'/c^2)`, the original
no-heat Euler equations give `sigma_x = i omega sigma/U`,
`B_x = i omega u' + U U_x sigma` and `j_x = i omega A p'/c^2`.
The original analytic radius slope supplies `U_x`; there is no differenced
mean gradient or compact area-jump law. Total mass perturbation is
`j - m_bar sigma` and total stagnation enthalpy is `B + cp T sigma`.
Density, temperature and entropy observations retain those thermodynamic terms.

A bounded fixed-size upper-block fourth-order Magnus exponential prepares
the entropy forcing response on every original integration panel. It reuses
the original homogeneous acoustic scattering to impose both acoustic incoming
conditions, and normalizes entropy at the physical upstream end for either
flow sign. Uniform flow transports entropy without generating sound. Warm
coherent source, termination and node queries allocate nothing and perform
no integration or mean-state queries. Additional preparation and storage are
O(original panels), under the original step cap; cancellation publishes no
partial cache.

The prepared source/termination closure reuses the original two-ended acoustic
feedback solve and its condition ceiling. Boundary laws use full `H'` and
outward `m'`, including entropy-dependent forcing. Pressure work, acoustic
`Re(B conj(j))/2`, signed `U U_x Re(sigma conj(j))/2` conversion, and the
full `H'/m'` boundary pairing are separate observations. The mixed three-channel
scattering matrix is not called unitary or passive, and boundary pair products
are not promoted to complete entropy-wave power or heat.

This remains a calorically perfect, inviscid, slender quasi-one-dimensional
model. Zero through-flow refuses the finite-frequency advected entropy problem;
the original acoustic owner retains its zero-flow behavior. Entropy phase and
conversion require their own integration refinement, since entropy wavelengths
can be much shorter than acoustic wavelengths. No mean heat transfer, entropy
generation, shocks, separation, viscosity, vorticity/composition waves, or
three-dimensional accuracy is inferred. Primary derivation:
[Yeddula et al. (2022)](https://doi.org/10.1017/jfm.2022.101), equations 2.1-2.8,
with zero heat and reversed time convention.

Eight G1/G3/G4 regression groups specify uniform transport, original acoustic
parity and coherence, independent primitive-Euler refinement, compact total-H/m
invariants, geometry/flow reversal, conversion-work balance, full-H/m driven
loads, and refusal/cancellation. Selective formatting and diff checks and a
separate developer numerical fixture check passed; native Rust compilation
and tests remain unexecuted in this environment.


## Reciprocal serial superfluid connections and ideal superleaks

Under the existing `superfluid` feature, `ThermomechanicalEndsResponse`
provides the full reciprocal two-end relation between outward volume flows
`(A*v,A*(v_n-v_s))` and efforts `(p',rho_s*s*T')`. Its fixed end-major 4-by-4
matrix is extracted from the same cached native tridiagonal endpoint columns
and the active wave rotation. Queries do not publish fields, time, profile or
vortex memory, cumulative heat, or the last accepted heat field. Only the
algebraic reference bypasses amplitude limits; actual steps retain every
original admission and balance check.

`TwoFluidConnection` composes the right end of the first channel and left end
of the second. Reference material and accepted clocks must match exactly;
areas, lengths and cell counts may differ. Its immutable binding includes
geometry and verifies that joined accepted endpoint means have not been
modified independently. The connection owns the previously external endpoint
half-volume inertia, with `D=dx_L/(2*A_L)+dx_R/(2*A_R)` and kinetic metric
`diag(rho*D,rho*f_s*f_n*D)`. Authored endpoint body forces act on those half
volumes and their work appears once. An inertia-normalized 2-by-2 solve uses the
sum of both native endpoint impedances; no new channel-sized allocation,
factorization family, or finite-difference response probing is introduced.

An open connection shares both component volume currents. An ideal superleak
restricts `(U,W)=(f_s,-1)*Q_s`, giving inertia `rho_s*D`, zero normal entropy
current, and stationary fountain relation `delta p=rho*s*delta T`. Constructing
a superleak on existing normal flow is refused. Reference, midpoint and final
flows are reconstructed on the constraint. The instantaneous endpoint
component velocities are admitted against both channels' authored speed and
slow-wave limits before publication; admitting only midpoint speeds is
insufficient for a finite-inertia connection.

The original accepted channel endpoint faces store interval means; connection
`flow_m3_s()` stores instantaneous accepted flow. Native wave work on the two
inner ports is exchanged with connection kinetic energy. The joint report
retains both original channel reports, connection body and pressure/thermal
work, outer wave work, combined energy residual, and conservative first-order
mass/entropy residuals. Distinct wave availability, physical heat and entropy
units remain explicit. Every finite, original domain, energy and cancellation
gate precedes joint publication. `step_with_heat` exposes both actual pending
per-cell dissipative heat slices; a rejected callback or final cancellation
publishes none of the two channels or connection.

The junction half volumes are inviscid plug flow. Channel-interior friction,
normal-wall/profile memory and vortex models remain owned by their native
modules, without an inferred junction drag, entrance loss or vortex drift.
The lossless equal-grid split is compared against the unsplit native channel.
No such segmentation equivalence is claimed for omitted junction dissipation,
nor is whole-system axial momentum claimed across area changes or superleak
support. No porous critical-velocity law, nonlinear finite-temperature EOS,
reference remapping, phase transition or geometric vortex resolution is
introduced.

Regression targets are `superfluid_thermomechanical` (full affine response,
reciprocity, power/current mapping and nonpublication) and
`superfluid_connection` (lossless segmentation, unequal areas, fountain
equilibrium/direction, half-volume forces, atomic refusals and instantaneous
speed limits). `superfluid_superleak` demonstrates the sourced 1.8 K helium
reference and prints the native conservation reports.


## Closed-channel Landau–Khalatnikov bulk transport

`TwoFluidChannel::configure_closed_transport` consumes the original
`fs_material::superfluid::transport::LongitudinalTransport` before stepping.
It retains the exact material identity, its normal shear viscosity, reciprocal
second viscosities and explicit Fourier conductivity. Two kinetic-energy
diffusion modes advance barycentric and counterflow motion; the conductive
mode uses `kappa/(rho Cv)`, including the pressure response required to leave
local density unchanged during an isolated conduction update.

The stationary impermeable ends impose zero velocity on both components and
zero conductive heat flux. Longitudinal traction impulses are reported
separately from pressure and sidewall drag and join the existing momentum
audit. The end supports do no work. Longitudinal viscous loss is integrated
as nonnegative gradient squares and joins the existing per-cell physical heat
route exactly once. Conductive availability destruction is a separate account:
dividing it by the frozen reference temperature gives generated entropy; it
is never added to caloric heat. The wave balance includes this availability
loss, including when a Vinen line-energy store is active.

A symmetric transport/wave/transport composition preserves second-order time
consistency for the frozen linear system. The uniform constitutive operator is
diagonalized once at configuration; transport half-steps reuse scalar
tridiagonal factors and buffers. Work is O(cells * accepted diffusion substeps),
storage is O(cells), and stepping allocates nothing. The caller's maximum
diffusive Courant number is in (0, 0.5], keeping midpoint diffusion modes
nonoscillatory; a finite substep budget refuses unresolved stiff requests.
The wave Courant policy remains separate. Source, solve, balance, heat-owner
or cancellation refusal publishes neither fields nor cumulative accounts.

Scalar normal-wall drag, authored body forces, mutual friction and configured
Vinen tangles remain composable. Moving or counterflow-driven endpoints,
endpoint-response queries and transverse normal-profile memory refuse this
configuration explicitly. The present boundary model does not supply their
missing viscous/thermal ports. It also does not establish a frequency-dependent
transport fit, nonlinear thermal feedback, phase transitions, critical velocity,
microscopic helium calibration or exact preservation of stiff driven equilibria.

G1/G3/G4 regressions in `tests/superfluid_transport.rs` compare the complete
four-field solution against an independent physical-coordinate ODE, verify
second-order time refinement, separate conduction from physical heat, close
forced momentum/heat with sidewall and mutual drag, retain the zero-transport
path, and verify transactional cancellation, heat refusal and budget limits.

## Condensed harmonic modal wall fields

`ModalGalerkin::into_viscothermal_harmonic` evaluates the SAME uniform-cylinder,
thin-boundary-layer modal wall law as `with_viscothermal`. It retains the
original signed pressure and tangential-velocity Gram channels, kinetic port
lift, positive Zwikker–Kosten poles, material source and every acoustic mode.
The independent wall histories are eliminated at `s=-i*omega` using their
exact scalar equations. Dense factorization covers only the original
`[q, canonical p]` coordinates; it does not cover an acoustic-plus-wall square
matrix. Every response reconstructs every wall-history phasor in the original
ordering and invokes the original independent viscous/thermal heat owner.

The public prepared model and frequency factor admit arbitrary coherent inward
modal flows on the source's physical ports. They expose nodal and port pressure,
the complete reconstructed state, cycle-mean storage, signed supplied work and
separate physical wall heat. One equilibrated cancellable complex LU serves all
drives at the same frequency. Componentwise condensed-equation and restored
memory residuals must meet the authored tolerance; no pole, signed mutual
coupling, mode, or negative coefficient is clipped to obtain an answer.

The `HarmonicBudget` dimension bounds the acoustic solve here. Its byte and
work bounds also account for pole preparation, retained channels and complete
response vectors. The original physical band and thin-layer admission are
shared with the explicit time-domain wall owner; frequencies outside that band
refuse. Harmonic memory count can exceed the explicit time propagator and
generic full-state harmonic caps because it is never represented by a dense
square. The base acoustic mesh retains its original spatial admission.

G1/G2/G3 tests in
`modal::time_domain::viscothermal::harmonic::tests` compare every state block,
port pressure, stored energy and dissipated power with the original complete
harmonic system; verify reciprocal coupled ports and independent heat/work
closure; refine spatial response against the exact Bessel cylinder and refine
the original pole axis; and retain 1,142 physical states through a 54-dimensional
factor. This is exact algebraic elimination of the admitted discretization,
not a continuum error certificate, new thermoviscous closure, transient engine,
azimuthal-mode extension, molecular-relaxation combination, or a performance
claim across machines.

## Positive short-window duct interference

Port-response observations and native interior-field spectrum observations share one bounded temporal factor for each admitted original source bank. The native rad/s clock is retained. Real waveforms retain their full carrier and sum-frequency terms; proper factors retain the physical peak normalization inside each product. The same projected pressure and volume-flow modes supply both nonnegative self moments and signed pressure-times-flow power. Only the deterministic bank contributes a mean, obtained from the real constant mode. Interior particle velocity and intensity retain the original local area conversions.

The factor admits 3–64 proper tones or 3–32 actual-real tones within the shared short uniform-window domain, with at most 17 modes. Other observations retain the original pair kernels. Existing supplied-line/squared-line caps remain structural source bounds, and the bounded temporal scratch adds no heap allocation to the query. Cancellation discards the local result and leaves the prepared owner reusable. This does not certify relative accuracy at arbitrary coherent nulls or change the original network, propagation, material, source or probe owners.

`tests/network_short_band.rs` covers real means and fourth/sixth-order nulls, native high-carrier proper factors, independent-source power, negative directed work, representable extreme proper power, cancellation and original source caps. An additional focused execution exercised the actual interior spectral preparation/contraction/observation path with explicit source-to-field fixtures, including DD source cancellation, three local areas, quadrature flow and mixed statistics; the full network/material solver suite was not executed for this change.

## Molecular refraction in the continuous multimodal frequency-domain field

`ModalGasFieldProfile::with_molecular_relaxation` binds the original
`RelaxationAbsorption` to the existing physical gas-field quadrature and
outlet, returning `MolecularModalGasFieldProfile`. Original primitive
temperature/composition sources, exact material stations, spline knots,
continuous geometry and radial basis remain with their existing owners.
Uniform backgrounds use the same original uniform mesh. Equal evaluated
states and exact state/radius pairs share preparation without quantization;
distinct reservoir identities remain distinct. One dimensionless circular
diffusion eigensystem is shared when wall heat/shear exchange is requested.

The existing molecular duct and this modal owner now share the same local
caloric/wall response. Each distinct original state evaluates its dynamic Cp
once per frequency; every local complex k and momentum impedance comes from
that same response. Molecular and wall thermal attenuation are not summed.
The native radial generator retains k_n squared = k_0 squared - (gamma_n/R)
squared, all signed geometric mode conversion, bounded Magnus propagation,
and the existing regular pressure/flow reflection chart. Every matched
terminal mode uses the actual outlet molecular/wall response. Explicit full
mouth matrices keep their signed mutual terms and original exterior source.
Analytic radiation retains the existing nondispersive outlet-gas exterior
assumption; interior molecular absorption is not extended into free space.

Physical source drives and all reconstructed modal pressure/volume-flow fields
reuse the same prepared maps. The prepared owner retains an Arc-shared original
molecular binding after the caller releases its initial handle. Empty reservoirs
without walls delegate the original lossless field and reflection operations
exactly; with walls they retain the original native equilibrium diffusion
response. Source-domain, wall-band/resolution, mode/step/evanescence and
cancellation refusals return no partially prepared field.

This is frozen-background, axisymmetric harmonic acoustics. The optional
higher-mode wall closure remains the original local plane-ZK approximation,
not a resolved radial thermoviscous solution. It adds no independent
Stokes--Kirchhoff attenuation, mean flow, evolving species/thermal state,
mechanical wall motion, continuum mode-truncation certificate or source fit.

Four G1/G3/G4 regression groups in `tests/modal_gas_field/molecular.rs`
specify independent reservoir-eliminated modal phase and positive volume heat,
two-medium coherent modal refraction, shared native molecular/wall plane
recovery and complete exterior-matrix fields, plus exact inactive recovery and
source/band/cancellation refusals. These native tests are authored but not
executed: the dependency build was previously killed before physics crates
compiled, and the executor became unavailable during this increment.
Final formatter/compiler execution is therefore unverified.

### Layered cylindrical thermal walls and finite interlayer contacts

`thermal_wall::conduction::layered::PreparedLayeredRadialThermalWall` retains
independent original `PreparedThermalTransport` sources on an ordered,
contiguous sequence of actual `AnnularSection` solid layers. Each source
supplies its own density, selected constrained heat capacity and radial
conductivity at the common background temperature. No effective material,
conductivity averaging, hidden contact law or matched-specimen authority
replaces these bindings. Interlayer resistances are explicit nonnegative
data in m² K/W at that state: zero is a perfect contact; a positive finite
resistance retains the two physical face temperatures and their jump.
Gas contact remains perfect at either terminal shell face. The other
terminal retains the original isothermal, insulated or finite-conductance
bath at the unchanged background temperature.

Each layer reuses BOTH Dirichlet face responses of the original radial
solid owner. Their heat-rate admittances assemble one ordered native
tridiagonal face chain; perfect contacts share a coordinate and finite
contacts contribute the actual `2*pi*r/R` conductance. This is exact
same-frequency elimination of the original radial P1 coordinates.
Both basis fields remain retained, so all local original fields are
reconstructed. No transfer matrix or division by a vanishing through-response
appears; a thermally opaque layer can have zero representable transmission
without introducing an overflow.

Local temperature and gradients are combined coherently BEFORE the same
shared positive radial mass/stiffness forms are evaluated. Thus all
interference terms enter each layer's conduction loss and thermal storage;
independent basis losses are never simply added. Interface loss is
`2*pi*r*|T_inner-T_outer|²/(2*T0*R)`, exactly zero at a perfect contact.
Bath exchange and each material layer's reversible storage remain separate.
Original weak reactions give each layer's inward face fluxes. Contact
continuity, layer/global complex heat balance and positive work are checked
independently. The total interface admittance comes from these positive
layer/contact/bath forms and original storage, preserving the existing
native peak `exp(-i*omega*t)` convention.

`AnnularConjugateWall::Layered` enters the SAME existing gas/molecular wall
solve. Its single-frequency condensed coefficients remain private. Existing
wave and `TwoPort` operations are unchanged. Wall and integrated acoustic
observations add the explicit `thermal_contact_w_m` channel; boundary-only
and homogeneous walls return exactly zero there. The existing wrapper now
also exposes layer-selected solid fields and actual thermal-contact
observations. The prepared layered owner exposes each original source,
geometry and sample, both material-face temperatures/fluxes, local
temperature/gradient/heat flux, per-layer conduction/storage, contact
temperature jumps and heat, total bath exchange, and the linear oscillatory
thermal-energy inventory. This inventory is distinct from cycle-mean
quadratic acoustic thermal storage and from mean caloric deposition.

Preparation is O(total radial cells + layers), with at most 64 layers,
4096 combined original radial elements and 128 face coordinates before
perfect-contact merging. The explicit payload cap must cover
`512*(total_cells+layers)+2048*layers+8192` bytes, including original geometry,
retained bases and radial/face solve scratch; source paths and allocator
metadata are excluded. Per-layer/contact/local and whole-wall queries are
O(1), allocation-free and require no source reevaluation. Each layer retains
the original cell-diffusion-phase ceiling and source admissions. Cancellation
is polled before source work, between original basis solves, every 64 radial
coordinates and around the bounded face-chain solve.

Contact continuity uses the uncancelled original endpoint-equation term
scale, so a nearly insulated interface does not normalize a weak-reaction
roundoff error by its vanishing net flux. Scaled algebraic rows, and
layer/contact balances normalized by their original unit-temperature
admittances, use a smallest-normal denominator floor at underflowed tails.
Physical temperatures, fluxes and positive work are unchanged and never
clipped by this safeguard. The total nonzero source heat/work checks retain
their actual unfloored physical scale. These are numerical residual
admissions, not bounds on mesh, source, phase, or model error.

The original homogeneous wall's arithmetic is shared through private
nodal-accessor helpers for positive radial forms and weak endpoint terms.
Its full field/wave/thermal behavior remains covered by the existing
homogeneous-wall regressions. Eight additional G1/G3 cases in
`tests/annular_layered_thermal_walls.rs` cover original-wall and perfect-split
recovery, independent logarithmic multilayer resistance and contact jumps,
a dimensional coupled molecular-gas/two-solid ODE mesh ladder, physical
coherent volume quadrature and heat/storage balances, full acoustic work
with separate contact heat on both gas walls, the opaque 4096-cell limit,
perfect/isolating contact limits, original source/state/refusal behavior and
early/late cancellation. Synthetic material data establish constitutive
and numerical checks; no experimental material qualification is inferred.

### Circular bores with regular-axis conjugate thermal walls

`fluid::circular::CircularSection` extends the original resolved radial
gas/solid wall calculation to an actual circular disk. It retains the axis
at `r=0` as a free gas coordinate, with the natural regularity condition
and zero physical boundary measure. There is one no-slip material boundary
at the authored outer radius. No artificial inner cylinder, small-hole
limit, hydraulic radius, replacement Bessel fit or independent radial
solver is introduced. The public `AnnularSection` constructor continues
to require two strictly positive ordered radii.

The disk uses a declared uniform radial P1 mesh and the original exact
radius-weighted stiffness, mass, load and gradient-work forms. The same
native O(N) tridiagonal diffusion solve includes the free axis coordinate;
high-frequency complementary variables retain weak gradients and the
actual axis contribution to the area mean. Its algebraic residual uses
the original row term scale with a smallest-normal denominator at
underflowed tails; physical fields and dissipation are unchanged by that
numerical safeguard. This is a finite-element approximation, so even
the first-cell derivative at the axis converges by radial refinement
rather than being overwritten with a fabricated exact value. The
diagnostic circular shear number uses the actual radius.

`prepare_thermal_wall_fields` and
`prepare_molecular_thermal_wall_fields` bind the original gas or
`RelaxationState` to one explicit isothermal, insulated, finite-capacity,
homogeneous-solid, or layered-solid outer wall. They reuse the same
conjugate gas/solid thermal equation and evaluate the original dynamic Cp
once. Actual solid sources, samples, shell meshes, interlayer resistances,
bath, frequency and background temperature remain with the existing
prepared owners. Material walls must contact the gas at their inner face
at precisely the same radius, temperature and frequency. Gas/solid
contact remains perfect; no gas accommodation or contact coefficient
is inferred.

`PreparedCircularThermalWalls` exposes the original source, section,
wave, stable native `TwoPort`, mean thermal response and residuals,
original local gas velocity/temperature/gradients, the one physical
wall observation, homogeneous or layer-selected solid fields, and
actual interlayer contact observations. Positive integrated gas shear,
gas conduction, molecular relaxation, solid conduction, interlayer
contact and bath-exchange loss remain separate scalar channels.
Solid storage retains its original reversible thermal meaning and is
not relabeled as absorption. Local, wall, contact and integrated queries
remain O(1), allocation-free and require no material reevaluation.

Geometry admits a finite positive radius and 2--4096 radial cells with
representable disk area. Preparation retains the original explicit
transverse-phase, cell-diffusion-phase, residual and byte admissions;
gas preparation requires `320*(elements+1)+4096` logical payload bytes
in addition to separately prepared solid owners. Geometry and numerical
preparation poll cancellation before allocation, at bounded radial
intervals and around the native solve. Admission is not a continuum
mesh-error or empirical material certificate. The owner remains linear,
fully developed, axisymmetric, plane-pressure, no-slip continuum
acoustics with a rigid mechanical wall and uniform background.
It adds no mean flow, axial heat diffusion, rarefaction, thermoelastic
motion, end correction or higher acoustic transverse modes.

Eight G1/G3 regression groups in `tests/circular_thermal_walls.rs`
cover Poiseuille center velocity, flow and viscous work; mesh convergence
to the original exact cylindrical Bessel owner; independent regular
cylindrical-series molecular thermal solutions; a regular-gas plus
two-material dimensional ODE/contact reference; direct physical disk
quadrature and complete independent acoustic power balance; regular-axis
gradient convergence; empty-reservoir and thermal-boundary limits; and
geometry, source, mesh, budget, contact-face and cancellation refusals.
The existing homogeneous and layered annular wall tests also exercise
the shared radial arithmetic. Solid data in these tests are explicitly
synthetic constitutive fixtures, not experimental material authority.

## Profile-aware coherent network observation

The bounded coherent network field path now uses the actual Uniform or
Triangular normalized temporal factor before pressure/velocity/intensity
products. The actual-real constant mode supplies the weighted mean; proper
factor powers retain their physical one-half scaling. Existing source,
frequency-domain, interval and fallback semantics remain unchanged.

Two focused actual-helper regressions pass with warnings denied, including
triangular cancellation and retained-clock/fallback behavior. Numerical
projection uses the actual shared temporal implementation with narrow outer
duct metadata carriers. The full network solver/workspace suite was not run.

## Two-tone network field projections

The bounded Uniform/Triangular network observation path now admits two real or
proper source tones. Original single-tone fallback and physical statistics
remain unchanged. A new physical two-tone null check joins the existing profile
tests; the combined duct/aeroac actual-helper execution passes eight checks with
warnings denied against the shared two-tone core. Full network integration
remains unrun.

## Independent rectangular thermal walls and resolved two-dimensional fields

`fluid::rectangular::thermal_wall` adds source-bound preparation for the
original `GasState` or `RelaxationState`, with a separately authored thermal
condition on each physical rectangular face. The face order is short-axis
zero/end, then long-axis zero/end, independently of constructor width/height
order. Each face is isothermal, insulated, or has nonnegative conductance G to
the fixed background bath and areal heat capacity C. The existing annular
G/C declaration is reused without changing its arithmetic. These parameters
describe a local wall that is uniform through its thickness and in perfect
thermal contact with the gas. They carry caller authority; this API does not
resolve a planar material layer or infer conductivity, heat capacity,
thickness, contact resistance, thermal accommodation or an exterior bath.

The actual two-dimensional gas temperature obeys
`rho Cp(s) s T - k Laplacian(T) = s p`. Under physical peak
`exp(-i omega t)` phasors, a finite face has
`q_out = (G - i omega C) T_wall`. The original molecular caloric response
enters once, including both relaxation loss and dispersion. A declared Q1
mesh assembles the physical gas stiffness, consistent mass, independent face
forms and strong isothermal values. Unequal face conditions retain their
two-dimensional corner and gradient fields. The original rectangular Fourier
owner supplies the no-slip shear field and its existing tail admission.

The complex symmetric thermal equation lowers exactly to the real symmetric
block `[Re A, -Im A; -Im A, -Re A]`; the existing bounded `fs-sparse`
LDLT supplies ordering, symbolic analysis and numerical factorization.
Diagonal congruence preserves symmetry. The returned field is checked in the
original unscaled equations, and the independent positive heat forms must
close the acoustic shunt work. Opaque layers retain a temperature complement
to avoid subtracting the constant mode from small gradients; fully insulated
walls retain the exact constant mode. The solver introduces no dense fallback
or replacement molecular/transport law.

Prepared observations expose local gas velocity, temperature and both
transverse gradients; separate shear, gas conduction and molecular losses;
each face's temperature, gas-to-wall and wall-to-bath heat fluxes; separate
bath-exchange losses and reversible wall storage; the original wave and
stable native `TwoPort`; and residual, payload and factor diagnostics.
Integrated positive losses are formed directly from physical field forms,
not an acoustic power difference. They close
`Re(Z') |U|^2 / 2 + Re(Y') |p|^2 / 2`. These are acoustic availability
losses; they do not by themselves assign mean caloric heating to gas or wall.
Finite/insulated face flux uses its original Robin law. Isothermal flux is
the explicitly reported one-sided Q1 gradient estimate, converging with mesh
refinement; no arbitrary corner reaction is redistributed into face flux.

Preparation admits at least two cells in each direction, at most 16384 gas
nodes, an explicit cell diffusion-phase ceiling, an original residual/work
tolerance, a conservative numerical payload ceiling, and native sparse
symbolic/work/front limits. It polls cancellation during staging, assembly,
factorization and postprocessing. Numerical staging, sparse analysis/factor
storage, field arrays and retained Fourier shear have separate admitted
allowances; allocator/runtime overhead and caller sources are excluded.
The declared mesh is a refinement choice, not a continuum error certificate.
After preparation, thermal point queries and integrated work queries are
O(1); the original shear point query remains O(Fourier terms). Observations
allocate nothing and do not reevaluate the source.

The model remains linear, fully developed, uniform-pressure continuum gas
acoustics with rigid no-slip mechanical walls and a uniform background.
Axial heat diffusion, mean flow, moving/thermoelastic walls, rarefaction,
entrance effects and higher pressure modes are outside this owner.

Eleven G1/G3 regression groups execute in a focused native build: eight
thermal-owner groups cover the independent double sine-series Dirichlet
limit, unequal finite G/C walls against a dimensional Robin ODE, genuine
four-face two-dimensional molecular work balance, exact insulated behavior,
axis exchange and length rescaling, the large-G isothermal limit, opaque
gradients, and scope/budget/cancellation refusals. Three public integration
groups exercise the original gas and molecular constructors, source identity,
local fields and wall observations, original stable `TwoPort`, separate
physical port work, empty reservoirs, constructor-axis order, stale source
refusal and preparation limits. On 8/16/32 cells per direction, independent
all-isothermal mean errors are approximately 2.218%, 0.5584%, 0.1399%; unequal
Robin mean errors are 0.1359%, 0.03395%, 0.008484%.

All eleven checked-in tests passed using unchanged new production files,
the actual original rectangular field and uniform-port arithmetic, complete
native `fs-math`, `fs-sparse`, `fs-qty` and `fs-blake3`, and a narrow
material slice retaining the exact original gas/coherence, transport,
acoustic/thermoviscous, relaxation construction and caloric response owners.
The thermochemical native slice reexports its actual species-id owner.
This execution does not claim a full Cargo/workspace test, lint or dependency
closure. The test G/C values and molecular fixtures are explicitly synthetic
constitutive inputs, not measured material authority.

## Resolved source-backed rectangular solid jackets

`fluid::rectangular::thermal_wall::conduction` extends the original gas Q1
thermal field into one to eight nested rectangular material layers. Each
`RectangularSolidLayer` borrows an original
`PreparedOrthotropicThermalTransport<2>`, declares positive thickness and
element counts on all four faces, and retains its selected density, specific
heat, principal conductivities, material axes and source identity. Sources
are evaluated at the coherent gas background temperature without extrapolation.
Their specific-heat constraint remains caller-selected; scalar conductivity
is not used to infer isotropy. Coordinates and tensor components follow the
original [short, long] gas axes, independently of constructor argument order.

The domain is the actual gas rectangle plus complete nested rectangular
shells. A cell belongs to the outermost layer reached along either coordinate;
this explicitly defines the material occupying every corner. Gas and solids
share one conforming bilinear temperature field with perfect thermal contact.
The original full two-dimensional conductivity tensors retain off-diagonal,
lateral and corner transport. No local-normal reduction or independent wall
film is introduced. Each outer face independently admits zero perturbation
temperature, insulation, or a finite nonnegative conductance to the common
background bath.

Under peak `exp(-i omega t)` phasors the gas obeys
`-i omega rho Cp(-i omega) T - div(k grad(T)) = -i omega p`; each solid obeys
`-i omega C_vol T - div(K grad(T)) = 0`. Original molecular Cp enters once.
The original analytic rectangular no-slip shear, section area, plane-pressure
admission and stable uniform `TwoPort` remain the acoustic owners. A shared
native sparse LDLT helper preserves the preceding gas-only solver arithmetic,
complex-symmetric lowering, congruence scaling, inertia gate and original
equation residual. The opaque gas lift cancels its constant particular
solution analytically while retaining the interface forcing and original
solid temperatures and gradients.

Prepared observations expose actual gas and solid temperatures, both
transverse gradients, full tensor heat flux, separate gas conduction,
molecular exchange, solid conduction and bath availability losses, and each
layer's reversible quadratic storage `C_vol integral(|T|^2)/(4 T0)` and
oscillatory thermal energy `C_vol integral(T)`. Availability losses use the
original positive material forms and sum to the same physical acoustic port
work. They do not prescribe how mean heating is subsequently assigned.
Finite/insulated face flux uses its original `G T` law; the separately
reported one-sided Q1 tensor flux is a spatial approximation requiring
refinement. The total signed bath heat uses the original summed isothermal
weak reaction, without distributing corner reactions among face points.
Original complex heat balance and acoustic availability balance are checked
separately against the declared tolerance.

Gas and solids together admit at most 16384 physical nodes. Every solid cell
must satisfy the caller's diffusion-phase ceiling using its actual volumetric
capacity and smallest conductivity eigenvalue, including tangential cell
widths. Explicit payload and native sparse symbolic/work/front ceilings are
never raised automatically. Node and staging extents are checked before
mesh allocation. Preparation polls cancellation through assembly, native
factorization and physical integration. Pointwise thermal queries use two
axis binary searches and one Q1 cell; integrated observations are O(1),
allocate nothing and perform no source reevaluation. The mesh and algebraic
checks are not continuum-error certificates. This owner remains a frozen
linear, fully developed, rigid no-slip, uniform-pressure gas model without
axial heat transport, contact resistance, thermoelastic motion, background
evolution, mean flow, rarefaction or inferred phase changes.

Eleven new G1/G3 test groups execute alongside all eleven preceding
rectangular-wall groups. An independent continuous double-sine solution with
forcing only on the original gas subrectangle gives mean errors of 0.7403%,
0.1858% and 0.04648% on 8/16/32 gas cells per direction. The resolved thin
jacket approaches the preceding local G/C owner with errors 0.2830%, 0.1454%
and 0.07376%. Further groups cover rotated-tensor corners, asymmetric baths,
reflection, physical length/conductivity scaling, exact homogeneous layer
splitting, opaque nonzero gradients, source validity/coherence, exact empty
reservoir behavior, cancellation and explicit resource refusals. A source-
backed two-layer case independently integrates the physical loss forms along
a finite segment and matches native TwoPort incident/outgoing power.

All 22 checked-in groups passed in a focused native source build retaining
the actual gas/coherence, molecular construction/caloric response, complete
thermal transport and orthotropic owners, original Fourier fields and stable
uniform-port arithmetic. Complete native `fs-math`, `fs-sparse`, `fs-qty`,
`fs-blake3`, `fs-obs`, `fs-evidence`, `fs-ivl` and `fs-matdb` were used. This
does not claim a full Cargo/workspace test, lint or dependency closure.
Material cards and reservoir parameters in these tests are explicitly
synthetic constitutive fixtures, not measured source authority.

## Closed-open column law, copied from bar_strike, and its Component

`closed_open` is the resonator-tube law of fs-couple's `bar_strike` example
(`examples/bar_strike/tube.rs`), copied operation for operation; the example
keeps its own copy (AGENTS.md rule 5). The example's test
`the_fs_duct_copy_of_the_tube_law_gives_the_same_bits` compares the two on
every card under `data/instruments/descriptions` with a tube (each must
load), on La Favre's A3, on a two-cylinder bore and on the builder's C4 tube
with its joint ring: every field of every mode and every acoustic mass bit for
bit, equal cylinders, and the refusal words past the open-end law (the refused
`ka` as printed, to 3 decimals).

- `ClosedOpenColumn::new(radius_m, air_length_m, modes, bore)`: closed at the
  floor face, open at the mouth; refuses what the card parser refuses (radius
  not positive, column not longer than its diameter, no mode asked for, a
  drawn bore of fewer than 2 points or that does not run from height 0 to the
  mouth at the mouth's radius, heights that fall, radii not positive) and
  values that are not finite.
- `isolated_modes(column, gas)`: Doutaut, Matignon and Chaigne, JASA 104
  (1998), Eq. 7 for the viscothermal wall and Eq. 12 (Levine and Schwinger,
  unflanged) for the open end; each mode's frequency is a fixed point. A drawn
  bore is walked cylinder by cylinder with pressure and volume velocity
  continuous at each change of radius; the mode's mass, wall loss and open-end
  loss come from its energy along the bore. Refuses a gas that cannot carry the
  law, a mode at or above `ka` 1.5, and a drawn-bore mode with no fixed point in
  64 iterations.
- `acoustic_mass`: `rho L / (2 S)` per unit mouth volume velocity, with the
  mode's own acoustic length.
- `TubeResonator::new(column, gas)` holds the modes and their masses, the data
  a joint modal basis takes, and refuses a mode whose total decay rate is not
  positive and below its angular frequency, or whose acoustic mass is not
  positive and finite. `structure(sample_rate_hz,
  budget)` is the column alone as fs-nlmodal's `ModalStructure`: one
  mass-normalized mode per plane-wave mode, damping ratio (wall plus open end)
  over angular frequency; mode `k`'s coordinate is its volume displacement
  into the column times `sqrt(M_k)`. Ports: `mouth`
  (`FluidPressureFlux`, width 1: the pressure at the mouth pushing into the
  column in, the step's mean volume flux into the column out, weights
  `1 / sqrt(M_k)`) and `heat`. The column already carries its own free,
  unflanged open end (Eq. 12's end correction and loss), so a load on `mouth`
  must be the part scattered back by what stands near the mouth only (as
  bar_strike's bar reflection is), or the open end is counted twice.

Invariants: the copy gives the law copied bit for bit (tested in the example);
a drawn bore of one cylinder gives the uniform law bit for bit; the structure
carries the law's frequencies, damping ratios and masses unchanged. All
functions are pure and deterministic.

Conformance tests (`closed_open::tests`): one cylinder drawn against the
uniform law; La Favre's A3 against the printed laws summed by hand (Eq. 12's
low-ka limit, the odd-mode ratios from Eq. 7 and Eq. 12, mode 3's ratio worked
apart from the code); a two-cylinder bore against its own condition (root and
mass length solved apart from the walk); ascending modes and the open-end
refusal, with the refused mode pinned; geometry and gas refusals; the
structure's modes, damping ratios, masses (against `rho L / (2 pi a^2)` by
hand) and ports; one step under a held mouth pressure against the damped
oscillator's closed form through `1 / sqrt(M_k)`.

No claim: at a change of radius only the plane wave is carried (the step's
evanescent inertance and annular-face loss are left out) and sloped pieces are
cylinders 0.01 mm long; the uniform law keeps its last iterate after 64
passes, as the law copied does; the column alone books its open end's radiated
power as heat through `heat` and computes no radiated field.
