# CONTRACT: fs-control

## Purpose and layer

`fs-control` owns sampled control policy at L3. Plant dynamics, material
laws and scheduling remain in their respective owners.

## Public types and semantics

`SynchronousCurrentController` proposes three inverter duties and a new
integrator state. `SpeedController` proposes signed torque, and
`ThermalDeratingPolicy` proposes a bounded capability and trip-latch state.
The caller accepts the proposal with the corresponding plant interval.

## Invariants

The d/q transform is power invariant. Applied duties lie in `[0,1]`.
The speed and thermal policies preserve authored directional limits.

## Error model

`ControlError` reports invalid authored parameters, invalid samples,
unrepresentable arithmetic or cancellation. A refused sample leaves the
accepted controller state available for retry.

## Determinism class

Retry from identical accepted state and inputs is bit-identical on the same
ISA. Plant scheduling and input histories are caller owned.

## Cancellation behavior

The policy polls before the sample arithmetic and proposal publication.
The caller publishes a proposal only with a successful plant interval.

## Unsafe boundary

Unsafe Rust is denied. The sampled policies use fixed-size state.

## Feature flags

The optional `component` feature exposes the composition-kernel adapters
described under "Sampled speed policy on the composition kernel" and "Sample
history, transport delay and multi-rate sampling"; it is off by default. The
`history` module itself needs no feature. `synchronous-drive` includes
`component` and adds the drive described under "Battery-fed synchronous drive
on the composition kernel"; it brings in fs-phs.

## Conformance tests

`tests/synchronous_current.rs`, `tests/speed.rs` and
`tests/thermal_derating.rs` exercise the policies. `tests/synchronous_drive.rs`
and `tests/battery_synchronous_speed.rs` compose them with the native plant.
`tests/history.rs` and `tests/delayed_signal.rs` cover the sample history.

## No-claim boundaries

The contract covers sampled commands and admitted proposals. Hardware
protection, gain synthesis, physical transient limits and stability
certification remain separate obligations.

## Sampled speed policy on the composition kernel

The optional `component` feature exposes `SampledSpeedController`, an adapter
over the original `SpeedController` rather than another PI implementation.
Its signal inputs are relative-speed reference, torque feedforward, and the
two absolute shaft speeds; its output commands an ideal torque source. The
existing directional torque/power envelope and tracking anti-windup are used
unchanged, with achieved command equal to the bounded torque request. This
adapter does not perform a real machine's torque/current allocation or promise
electrical, thermal, voltage, or transient power protection.

Measurements are accepted start-of-step values, such as a rotational
`fs_system::elements::Mass::publishing` velocity signal. Each sample is
committed with its first accepted plant substep. Subsequent substeps hold the
command and integral state; a proposed interval cannot cross the next sample.
The compensated phase and sample count are caller-owned Component state and
roll back with the plant. Refusal and cancellation leave candidate outputs
unchanged. A strict step cap that would strand a clock-rounding remainder is
shortened into two resolvable intervals, never exceeded to reach the event.

The adapter supplies no adaptive error chart or time-order claim. Generic kernel
callers must establish an appropriate metric and order for adaptive integration;
CLI speed-controller scenes use fixed `step_s`. Trial purity and restoration
remain obligations even when an adaptive estimate is refused.

The state codec retains integral torque, held command, both phase words and
sample count, and the identity binds all gains, period and capabilities.
Runtime proposals and tangents allocate no heap memory. `Class::NonSmooth`
declares saturation; JVP/VJP supply the active-branch derivative for the kernel,
with a limited-side Newton representative at clipping boundaries. No unique
derivative or closed-loop stability is claimed there.

`tests/component.rs` checks Component and tangent conformance, held intervals,
state codec and cancellation, and closes the real kernel loop through an ideal
source and inertia against an independent discrete PI/mechanics recurrence.
Saturation recovery, reversal, physical work, subdivisions and checkpoint replay
are exercised. The PI state contributes no physical stored energy.

## Fixed-period synchronous current regulation

`fs-control` is an L3 sampled policy runtime. Its first production owner,
`synchronous::SynchronousCurrentController`, executes authored d/q PI gains and
emits actual averaged three-phase high-leg duty fractions. Its only runtime
dependency is deterministic `fs-math`; `fs-phs` is a test-only plant dependency.

Every alpha/beta and d/q current, flux and voltage is power invariant. Positive
phase order is a,b,c; alpha is `sqrt(2/3)*(a-(b+c)/2)`, beta is `(b-c)/sqrt(2)`.
Positive q is counterclockwise from d. The sampled angle is relative MECHANICAL
rotor-to-stator angle, multiplied by the authored positive pole-pair count.
Electrical speed is `p*(omega_rotor-omega_stator)` using both absolute shaft
speeds. There is no hidden 3/2 factor or fixed-stator assumption. The authored
current bound is a power-invariant d/q vector magnitude, not a phase RMS rating.

The requested current vector is radially limited to that bound. Torque requests
must first pass through the machine's original constitutive torque/current
allocator, which owns current/torque authority and any saturation curves. The
controller does not substitute a second nominal torque or magnetic law. Actual
measured flux supplies speed voltage `[-omega_e*lambda_q,+omega_e*lambda_d]`;
`R_winding*i_reference` supplies resistive feedforward. Inverter channel drops
remain plant-owned and can be rejected by the PI feedback through actual current.

For each declared sample period Ts, the exact digital rule is:

- `e = i_reference-i_measured`;
- `z_predict = z + Ts*Ki*e`;
- `u_raw = R*i_reference + speed_voltage + Kp*e + z_predict`;
- physical modulation maps `u_raw` to `u_command`;
- `z_next = z_predict + gamma*(u_command-u_raw)`, where
  `gamma = Ts/(Taw+Ts)` per axis, and `Taw=0` means immediate tracking.

With error, feedforward and saturated commanded voltage held fixed, the tracking
pole is `1-gamma` in `[0,1)`, even when Ts is larger than Taw. This is a scalar
anti-windup recurrence property, not a certificate for a changing hexagon or
coupled closed-loop plant. Unsaturated operation retains the ordinary full
integral increment. Integrator coordinates remain d/q as the rotor moves.

Physical modulation uses the complete two-level bridge hexagon: balanced phase
voltages are feasible exactly when their maximum-minus-minimum span does not
exceed sampled DC voltage. A single radial voltage scale and centered common-mode
offset produce all three duties in `[0,1]`; individual phases are not clipped.
The returned ideal bridge voltage is reconstructed from those actual duties and
the measured bus. Zero bus emits `[0.5,0.5,0.5]` and zero differential voltage
with active tracking; negative bus refuses. Future bus evolution and device
voltage drops can change the actual held-interval terminal voltage. The caller
holds the returned duties for the full Ts, including any plant substeps.

`CurrentControllerState` is caller owned. A sample returns one
`CurrentControlProposal`, containing candidate state, physical duties, requested
and admitted currents, actual transformed measurements and voltage-limit reports.
The caller adopts `next_state` only after the corresponding plant interval is
accepted. Refusal, cancellation or a rejected plant interval therefore leaves
accepted controller state intact; retry from identical inputs is bit-identical
on the same ISA. Cancellation is polled before arithmetic and before publication.
The fixed-size, fixed-work runtime allocates no heap memory and contains no unsafe
code. Numerical overflows, invalid domains and unrepresentable sampled gains
return typed errors; there is no hidden repair or partial output publication.

Focused tests independently reconstruct phase/bus power and the physical voltage
hexagon, including headroom beyond the inscribed circle; verify actual-flux
feedforward and both-shaft speed invariance; check admitted current and visible
measured overcurrent; solve the saturated tracking recurrence analytically; and
exercise zero-bus, cancellation, refusal and deterministic retry. Native finite-
bus electromechanical integration supplies the closed-loop product fixture.

`tests/synchronous_drive.rs` closes the real controller around the original
bounded saturated d/q sources, finite 24 V / 0.3 F bus, asymmetric channel losses
and both finite shaft inertias. Authored 100 microsecond samples command +1.2,
-1.2 and zero N m for 50 ms each through the machine-owned torque allocator.
The fixture checks settled torque, exercised voltage saturation, net regeneration
with rising bus voltage, original-source magnetic/kinetic/capacitor energy,
positive physical heat and equal/opposite shaft impulses. A physical negative-bus
candidate refusal and an after-stamp cancellation leave accepted PI/plant state
and duties unchanged; the successful retry matches a fresh native solve exactly.

This slice does not implement gain synthesis, automatic MTPA or field weakening,
observers, multirate clocks, delay/quantization/fault models, PWM
events, switching losses or protection hardware. Current-reference limiting does
not guarantee that a transient physical current remains inside that bound. It
does not claim closed-loop stability, HIL timing, experimental motor validation
or completion of the broader control-runtime/E4 beads. No feature flags apply.


## Relative-shaft speed, power limits and thermal derating

`speed::SpeedController` regulates rotor-minus-stator speed into signed electromagnetic torque. Authored positive/negative torque caps and separate sampled motoring/regeneration power caps use torque times relative speed in all four quadrants. Exactly zero relative speed retains finite starting torque without a denominator floor. Demand predicts the fixed-period PI contribution; finish tracks the ORIGINAL machine allocator's achievable torque using `gamma=Ts/(Taw+Ts)`. Torque and power endpoints are checked independently with 32 machine-epsilon relative slack on each endpoint's own magnitude; zero capabilities remain exact. Both outer and inner PI proposals are accepted only with their successful native plant interval.

`thermal::ThermalDeratingPolicy` applies authored full-output/trip/reset temperatures to 1..=64 original measured components. The minimum linear component factor scales all four directional capabilities without averaging temperatures. Any trip latches zero requested torque until an explicit reset with every channel at or below its reset temperature. The policy has fixed bounded sample work, allocates nothing, preserves the original cap asymmetry and proposes its latch state transactionally. It changes command capability, never physical energy, current, motion or cooling.

Pure tests independently cover signed quadrants/common rotation, analytic PI/tracking, exact disabled capabilities, thermal bands, latch/reset/cancellation and the thermal-to-speed composition. The native battery-synchronous fixture connects the original torque allocator and FOC controller, checking load recovery, regenerative chemical recharge, independently reconstructed energy, both shaft impulses and refused/cancelled interval retry.

These are sampled command limits. They do not guarantee transient current, battery power or between-sample thermal bounds. Zero torque demand is not electrical isolation, commanded braking or hardware protection. Allocator anti-windup does not certify voltage feasibility; gain synthesis, automatic MTPA/field weakening, scheduling and closed-loop stability remain separate capabilities.

## Battery-fed synchronous drive on the composition kernel (`synchronous-drive`)

The optional `synchronous-drive` feature adds
`synchronous_drive::SynchronousBatteryDrive`, one Component around owners that
exist: fs-phs's `PreparedBatterySynchronousInverter` (battery, lead, averaged
three-phase inverter, magnetic field, both shafts), `SpeedController` and
`SynchronousCurrentController`. It adds no integration. Ports: `rotor` and
`stator` take torques and return absolute speeds; eleven heat ports take
temperatures and return each loss; `target_speed` is a signal.

At the start of a control period the accepted plant state is sampled, a torque
is asked for, turned into a current by the machine's own magnetic law and into
three duties, which hold until the next sample. A step may be a fraction of the
period; a step that would cross a sample is shortened. The state holds the
plant, both controllers, the held command, the sample clock, counts of the
samples a limit cut back, and running totals of each heat and of the work of
the external shaft torques. It is saved as 35 words, and a restored state is
refused if its owners would not accept it, if a total is not finite, or if a
heat total is negative.

Resistances do not depend on the port temperatures. The inverter has no ripple,
switching heat, dead time or device limit. No gain is certified as stable.

`tests/synchronous_battery_drive.rs` reproduces the hand-written loop of
`tests/battery_synchronous_speed.rs` bit for bit over 9,000 samples, holds one
duty over plant substeps, saves and resumes, runs the Component conformance
check and shows the refusals.

## Sample history, transport delay and multi-rate sampling

`history::HistoryBuffer` keeps the newest `capacity` time-stamped samples of a
`dim`-wide signal in one flat `Vec<f64>` allocated at construction. It follows
the MuJoCo 4.1.1 history buffers (`engine_util_misc.c:1769-1989`,
`engine_forward.c:1359-1423`, `engine_support.c:1003-1110`): a ring indexed from
its newest slot, circular binary search, same-instant overwrite, monotonic
append and out-of-order shift. Reads use zero-order hold (a zero-copy slice via
`held_at`), linear interpolation, or cubic Hermite with Catmull-Rom slopes and
zero slope at the retained ends; outside the window they return the end sample
and report `HistoryPosition`. `HistoryChannelSpec` admits `dim >= 1`,
`capacity >= 1`, finite `delay_s >= 0`, `interval_s >= 0` and `phase_s`, and at
most `MAX_HISTORY_WORDS` stored words.

Sampling ticks fall at `phase_s + k * interval_s`. `is_due` and `advance_tick`
advance a double-double phase by whole intervals in continuous time, never to
the plant clock, so a 30 Hz or 50 Hz channel under 1/480 s steps is taken at
exactly the first step at or after each tick for 100 000 steps, with phase
error asserted at or below 1e-13 s. One step spanning several ticks coalesces them into
one sample. One relative time resolution (`TIME_RESOLUTION_ULPS`) decides
same-instant overwrite, exact reads and due ticks; an interval below it at the
query time is refused. Differences from MuJoCo are deliberate and documented in
the module: a single authored start sample instead of synthetic zeros, refusal
of a sample older than a full buffer (MuJoCo drops a newer one), coalesced
ticks (MuJoCo lets the phase lag), and the compensated phase.

Insert, every read, `is_due`, `advance_tick`, readout weights and
`clone_from` between equal channels allocate nothing. A refused insert
(non-finite time or value, wrong width, stale sample) changes nothing.
`encode_words`/`decode_words` give an exact word image (phase, newest slot,
retained count, then every time and value bit); decoding refuses a wrong count,
an unnormalized phase, unordered or non-finite samples and nonzero unused
slots. `HistoryChannelSpec::identity_words` binds every authored parameter.
`weights_at` and `appended_weight` give each readout as exact weights on its
samples, which are its derivatives.

With `component`, `DelayedSignalComponent` places one channel on the kernel.
It takes the start-of-step input, inserts it when a tick is due and outputs
the readout at `start - delay_s`, held across the step. Steps are not shortened
to land on ticks. A delayed read older than a full history is refused, never
clamped; the caller authors the pre-history in `initial_state`. The class is
`Smooth` (affine in the input, with slopes set by the sample times); the tangent
is the exact readout weight of the inserted sample. The state codec carries the
compensated clock and every in-flight sample, and warm proposals and tangents
allocate nothing.

`tests/history.rs` checks exact zero-order-hold delays of step signals,
machine-precision affine reproduction (linear and interior cubic), quadratic
reproduction and measured third-order cubic convergence on sinusoids, the
100 000-step phase oracle with a `time_prev = time` control that loses 417 of
10 417 50 Hz ticks, clamping, capacity one, overwrite, reorder, refusal,
wraparound over ten capacities, weights, the codec and zero warm allocations.
`tests/delayed_signal.rs` adds Component and tangent conformance, the kernel
zero-allocation gate, a 3 ms bus delay on a real inertia against an independent
delayed recurrence with bit-exact checkpoint replay, sampled sensor holds,
capacity refusal and state-codec continuation.

No claim: the history neither models quantization, jitter, packet loss or
clock drift between devices, nor chooses a capacity for a delay. Interpolated
reads assume a continuous signal; zero-order hold is the sample-and-hold law.

## Electromechanical robotic drivetrains and gearboxes (`drivetrain`)

`drivetrain` provides `#![forbid(unsafe_code)]`, zero-FMA, zero-allocation
two-inertia electromechanical actuator models (`DrivetrainSpec`, `DrivetrainState`,
`DrivetrainCommand`, `DrivetrainStepReceipt`) integrated by an unconditionally
A-stable Gonzalez discrete-gradient implicit-midpoint scheme with exact nonlinear
Moreau stick-slip complementarity and zero-crossing event splitting (closing
per-step first-law electromechanical energy to `< 1e-11` across full realistic
presets including friction, Dahl hysteresis, KTE, backlash, and conservative
cogging potential `cogging_potential_j`), covering five real-world robotics
transmission architectures:

- `TransmissionKind::HarmonicDrive` (strain-wave gear): 3-stage catalog piecewise
  or cubic flexspline compliance, virtual-work-consistent Fourier kinematic
  transmission error (`g(theta_m) = 1/N + d(KTE)/d(theta_m)`), coupled
  exact-exponential Dahl structural hysteresis (closing first-law energy to
  `< 1e-11` with saturation-aware tangent), asymmetric forward/backdriving
  efficiency, Stribeck + temperature-dependent grease drag, and ratcheting
  overload clipping.
- `TransmissionKind::PlanetaryQdd`: low-ratio quasi-direct-drive planetary stage
  with backlash deadzone, singularity-free discrete-product-rule mesh-stiffness
  ripple (`r_bar * dU0/ddelta` + `-U0_bar * dr/dtheta_m`), and high bidirectional
  backdrivability.
- `TransmissionKind::RollerOrBallScrew`: first-principles screw-thread forward
  and signed backdriving efficiencies (`screw_thread_efficiencies`, exact Shigley
  self-locking and lowering threshold when `tan(alpha) <= mu`), nut preload drag,
  axial compliance, and direct or exact triangle-law crank-slider linkage
  kinematics (`LinkageKinematics::TriangleCrank`).
- `TransmissionKind::CycloidalDrive`: Hertzian cubic pin-roller compliance,
  eccentric-cam ripple, tight backlash, and shock-torque clipping.
- `TransmissionKind::SeriesElasticTendon`: pre-stage reduction, drum pulley,
  series compliance, optional unilateral pull-only cable slack, exact Capstan
  wrap attenuation `exp(-mu * theta_wrap)`, and `LinkageKinematics::Pulley`
  supporting antagonistic flexor/extensor dual-tendon pairs on revolute joints.

Each stage pairs with an exact `dq`-axis voltage-ellipse PMSM/IPM model
(`PmsmMotorParams`) featuring optional soft magnetic core saturation, interior
permanent-magnet saliency (`d_inductance_h`, `L_d != L_q`, power-invariant
reluctance torque `p (L_d - L_q) i_d i_q`, exact closed-form/polished MTPA peak
inversion, and exact tilted `dq` voltage-ellipse `torque_bounds`), reversible
permanent-magnet thermal flux derating (`magnet_alpha_per_k`, `NDFEB_MAGNET_ALPHA_PER_K`,
`magnet_flux_scale`, `torque_constant_at`, `back_emf_at`, `em_torque_from_dq_at`),
dynamic voltage-limited FOC `q`-axis RL current dynamics (`motor_current_a`,
inductor magnetic energy), optional closed-form `d`-axis FOC field weakening
(`max_field_weakening_current_a`, `with_field_weakening_current_a`,
`field_weakening_current_a`, exact voltage/current disk/ellipse intersection,
and exact `(i_d² + i_q²) R(T)` copper heat), BMS motoring throttling with
cancellation-free zero-vector/body-diode dead-battery freewheeling
(`step_with_bus_sink_and_throttle`), overspeed body-diode regenerative braking,
power-off spring-applied mechanical holding brakes (`holding_brake_torque_nm`,
`DrivetrainCommand::BrakeHold`), active dual-encoder joint torque-feedback
impedance control (`DrivetrainCommand::TorqueFeedbackPd`), cogging harmonics,
iron/eddy core losses, cancellation-free lumped winding self-heating, and finite
motor/output encoder quantization (`with_encoder_bits`) with dual-encoder
virtual joint torque estimation (`dual_encoder_estimated_torque_nm`), and `C¹`
energy-conserving overload/ratcheting plateaus (`ComplianceLaw::eval_capped`,
fiber-frozen Dahl hysteresis during flexspline tooth slip, and realized damping
clamping on unilateral tendon unloading). Fifteen
public-literature humanoid and cobot presets (`harmonic_drive_csf_20_100`,
`kuka_iiwa_harmonic_j1_class`, `optimus_rotary_shoulder_class`,
`optimus_linear_knee_roller_screw_class`,
`optimus_linear_ankle_roller_screw_class`, `unitree_g1_7520_22_class` (G1 knee
and hip roll), `unitree_g1_7520_14_class` (hip pitch, hip yaw, waist yaw),
`unitree_g1_5020_class` (shoulders, elbows, wrist roll, waist roll/pitch, ankles),
and `unitree_g1_4010_class` (wrist pitch/yaw) at
Unitree's published ratios, armatures, efforts and speeds (plus
`for_unitree_g1_joint`), the generic
120 N·m `unitree_g1_qdd_knee_class`,
`unitree_go2_qdd_hip_class`, `unitree_h1_m107_ipm_knee_class`,
`cycloidal_hip_class`, `optimus_hand_tendon_class`,
`optimus_hand_tendon_extensor_class`, plus `from_preset_name`) plus canonical
friction/stiffness/saliency/brake/magnet builders (`with_scaled_friction`,
`with_scaled_stiffness`, `with_d_inductance_h`, `with_holding_brake_torque_nm`,
`with_magnet_temp_coeff`), each preset's continuous current holding a stalled
joint at or below its derating start in still air (`steady_winding_temp_k`), and a
shared DC battery pack / regenerative power bus
(`SharedDcBusSpec`, `SharedDcBusState`, `SharedDcBusReceipt`, presets
`optimus_52v_pack` / `unitree_g1_48v_pack`, exact Citardauq Thevenin sag, BMS
current ceilings, brake-chopper overvoltage clamp, and exact first-law pack
energy closure) are provided under honest `Estimate` authority. Coupled 2-DoF
parallel/differential actuator pairs (`DifferentialKinematics::LinearCoupling`
and exact 3D universal-joint `DifferentialKinematics::UniversalPushrodPair`
with Gonzalez discrete-gradient secant Jacobian `J_dg * dq == dx`,
`DifferentialDrivetrainPair`, `DifferentialDrivetrainCommand`,
`DifferentialDrivetrainState`, `DifferentialDrivetrainReceipt`, presets
`optimus_linear_ankle_pair`, `optimus_linear_wrist_pair`,
`unitree_g1_parallel_ankle_pair`, `unitree_g1_parallel_waist_pair`) compose two
direct `DrivetrainSpec`s to model real diamond torque envelopes, off-diagonal
configuration-dependent reflected inertia `J^T diag(J_ref) J`, and asymmetric
single-motor faults with exact First-Law energy closure. Under
`feature = "component"`, `DrivetrainComponent` (`electrical`, `shaft` —
`MechanicalForceVelocity` for direct linear roller/ball screws and
`RotationalTorqueAngularVelocity` for rotary/linkage actuators —
`heat`, `command`, with one-sided boundary `PortTangent` safety),
`DifferentialDrivetrainComponent` (`electrical`, `joint_a`, `joint_b`, `heat`,
`command`), and `SharedDcBusComponent` (`electrical` `FlowIn`, `heat`,
including depleted-pack one-sided `PortTangent` safety)
implement frozen `Component` v1 and `PortTangent` for direct single- and
multi-joint `fs-system` bond-graph composition (including live cross-joint
regenerative power sharing). Verified by `tests/drivetrain.rs`.

## Sampled-data control runtime, convention battery, observers, and PO-23 stability honesty (`frankensim-ext-control-runtime-0a1k`, `e4.control_runtime`)

`fs_control::runtime` (`#![deny(unsafe_code)]`) adds the sampled-data runtime
control layer behind `e4.control_runtime`:

- **Typed Clarke/Park convention battery (`ClarkeParkConvention`, `AbcSignal`,
  `AlphaBetaSignal`, `DqSignal`, `TaggedAngle`):** every signal explicitly
  declares `TransformNormalization` (`PowerInvariant` vs `AmplitudeInvariant`),
  `PhaseOrder` (`AbcPositive` vs `AcbNegative`), `AngleDomain`
  (`MechanicalRad { pole_pairs }` vs `ElectricalRad`), and `QuadratureSign`
  (`QLeadsD` vs `QLagsD`). `clarke_forward`/`clarke_inverse`,
  `park_forward`/`park_inverse`, and `three_phase_dq_power_w` preserve exact
  3-phase invertibility and instantaneous electrical power across all 16
  convention combinations and strictly refuse any normalization, phase-order,
  quadrature-sign, or angle-domain mismatch (`ConventionMismatch` /
  `AngleDomainMismatch`).
- **Superdense multirate scheduling, quantization, and fixed-point replay:**
  `MultirateClock` executes deterministic `(time_ns, micro_step)` ordering over
  concurrent periodic tasks; `UniformQuantizer` enforces ties-to-even rail
  quantization; `FixedPointPiQ16` executes bit-exact Q16.16 integer PI control
  with back-calculation anti-windup for embedded-target replay parity.
- **MTPA + field-weakening allocation (`IpmsmParameters`,
  `allocate_mtpa_field_weakening`):** cancellation-free exact interior/surface
  PM MTPA curve coupled with voltage-ellipse field weakening inside the current
  circle `||i|| <= I_max` and stator voltage limit `||v_ss|| <= V_max`.
- **Observers & fault isolation:** `verify_observability_rank` refuses
  unobservable discrete pairs (`UnobservableSystem`); `AnglePllObserver` and
  Joseph-form `KalmanObserver2` emit structured `FaultIsolationReceipt` on
  persistent phase-slip or Mahalanobis chi-squared innovation breaches without
  poisoning the state estimate.
- **PO-23 stability honesty (`StabilityClaimScope`, `analyze_lti_discrete_2x2`,
  `audit_saturated_closed_loop`, `certify_saturated_closed_loop`,
  `audit_poincare_floquet_2d`):** local LTI Schur margins explicitly stamp
  `certifies_saturated_loop = false` and never certify saturated, delayed,
  quantized, or periodic/hybrid loops; `certify_saturated_closed_loop` refuses
  any operating box where local LTI margins pass yet nonlinear trajectories
  escape (`StabilityRefused`). Verified by `tests/control_runtime_e4.rs` and
  `tests/e2e/new_domains/contributions/0a1k/e4.toml`.

## Predictive (MPC), Robust ($H_\infty$), and Composable Torque-Drive Components (`frankensim-rc-1109-root-3gc12.29.47`)

- `linearize`, `mpc`, and `hinf` (`#![forbid(unsafe_code)]`, `fs_math::det`):
  operating-point linearization (including `PortTangent::jvp`), exact ZOH/Tustin
  discretization, DARE/CARE Riccati solvers, constrained finite-horizon MPC with
  fixed `max_qp_iterations` dual active-set QP solver, certified `optimizer_error_bound`,
  Farkas infeasibility reporting, exact active-set KKT sensitivity (`jacobian_u0`),
  and two-Riccati DGKF $H_\infty$ synthesis with independent frequency-domain
  `||T_zw||_inf < gamma` verification, classical SISO `GM`/`PM`, and plain-English
  Small-Gain model-error translation.
- With feature `component`: `SampledMpcController` and `SampledHinfController`
  implement `Component` v1 and `PortTangent` (JVP + VJP) with zero physical
  stored energy, double-double sample-phase holding across plant substeps, full
  state codecs (`StateIdentityCharterV2`), and atomic retry/cancellation semantics.
- With feature `synchronous-drive`: `SynchronousTorqueDrive` exposes the
  9-state battery + averaged inverter + PMSM + inner d/q current loop as a
  torque-commanded `Component` whose published start-of-step signals
  (`relative_speed`, `electromagnetic_torque`, `winding_current_mag`,
  `outer_state`) declare `output_input_mask == 0`, allowing any outer speed
  controller (`SampledSpeedController`, `SampledMpcController`,
  `SampledHinfController`) to compose directly in `fs_system::System` with zero
  pairing modules. `SynchronousDriveParameters::linearize_outer_speed_plant`
  and `torque_constant_nm_per_a` derive the outer linear model from authored
  motor/load parameters.
- No-claim boundaries: linear MPC and $H_\infty$ certificates hold for the
  linearized outer model and declared perturbation box; nonlinear closed-loop
  performance (saturation, current transients, bus sag) is checked by running
  against the full nonlinear drive in `tests/predictive_and_robust_control.rs`
  and `tests/synchronous_drive_controllers.rs` rather than extrapolated from
  the linear surrogate.
