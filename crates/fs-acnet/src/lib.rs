//! `fs-acnet`: phase-frame multi-conductor AC phasor network solver (FS-K1).
//!
//! The network is a set of named nodes, one of which is the reference
//! (0 V), and a list of elements. Every element is one configuration of a
//! single terminal law (compose, don't enumerate):
//!
//! ```text
//! I_into = Y_term * V_terminals - J
//! ```
//!
//! `Y_term` is the element's terminal admittance matrix, and `J` its
//! fixed source injection. Impedances, multi-conductor series branches with
//! mutual coupling and shunt admittance, Thevenin sources and fixed-phasor
//! current sources are all of this form. Ideal connections (and closed
//! switches) are **exact**: union-find merges their terminals into one
//! node group before assembly; they are never modelled as tiny
//! resistances. An ideal voltage source referenced to the reference node is
//! a Dirichlet constraint on its group. The currents of these ideal
//! constraints come from KCL over their graph: a constraint that is a bridge
//! carries what the far side draws, and one on a loop is reported
//! indeterminate. [`solve_constraint_stamped`] solves the same network with
//! each constraint stamped as a row of the modified nodal system instead.
//!
//! [`factor`] keeps the factorization: a [`FactoredNetwork`] gives the
//! steady state and, with [`FactoredNetwork::thevenin`], the open-circuit
//! voltages and driving-point and transfer impedances at named nodes, one
//! unit-injection solve per terminal with the stored factor. With
//! [`FactoredNetwork::fault`] it applies a fault (bolted and impedance
//! branches between any nodes) by compensation in incidence form, after
//! canonicalizing the bolted branches; many faults reuse one factor.
//!
//! The steady state solves KCL at every unknown node group with one dense
//! complex LU (`fs_la::eigen_complex`). The report gives node voltages,
//! per-terminal element currents, per-element complex power, the KCL
//! residual and power-balance closure, the assembled-matrix symmetry, the
//! result domain and an `Estimated` evidence colour (never `Verified`).
//!
//! **Conventions.** RMS phasors with `exp(+j w t)` time dependence
//! ([`PhasorConvention::ACNET`]). A request declaring any other convention
//! is refused with [`AcNetError::ConventionMismatch`]; producers in other
//! conventions convert through `fs_qty::semantic::PhasorQty` first.
//!
//! This is the linear steady state (B-W0-ACNET-01), with the currents of
//! ideal constraints and the constraint-stamped formulation (B-W1-ACNET-02
//! slice 1), Thevenin equivalents (slice 2) and fault solves on the network
//! as declared, taken as fixed and linear (slice 3).
//!
//! [`solve_nonlinear`] computes the nonlinear steady state with ZIP loads
//! (B-W1-ACNET-04A slices 1 and 2). It runs fixed-point current injection
//! (OpenDSS style, with Anderson acceleration) on one stored factor. Each
//! ZIP load's admittance at its reference voltage is stamped into the
//! matrix, and each iteration injects the difference between the load's
//! current and that admittance's current. When that stage meets its
//! tolerances at no iterate, or settles on its floored extension below a
//! load's `v_min_v`, Newton with an Armijo line search continues from its
//! last iterate on the load's own law, in real form. The result carries
//! the stage that converged, both iteration counts, the achieved
//! voltage-update and power-mismatch values, and the labels
//! `equilibrium_found`, `branch_id: undetermined` and
//! `dynamic_stability: not_assessed`. A Newton run that fails from the
//! fixed point's last iterate is run once more from the linear solve. One
//! that meets its tolerances at no iterate, or only where rounding hides
//! the loads, is the refusal [`AcNetError::NonConvergence`], never a
//! physical finding.
//!
//! [`trace_load_family`] (B-W1-ACNET-04B) decides existence by
//! continuation. It traces the load family, every ZIP load scaled from no
//! load to the stated level with every other element held, by
//! pseudo-arclength continuation on the same law. The result is the stated
//! network's steady state on the family's upper-voltage branch
//! (`branch_id: upper_voltage_continuation`), or the family's nose
//! (`fold_indicated`) when that comes first. Neither is a stability claim.
//!
//! [`sequence_components`] and [`voltage_unbalance`] (B-W1-ACNET-06) are
//! pure functions on phasors: the symmetrical components of any three-phase
//! set under a stated rotation, and the voltage unbalance of three line
//! voltages from their line-to-line set, by the maximum-deviation and
//! negative-sequence definitions together. [`x_over_r`] gives X/R at a
//! driving point both ways: the complex Thevenin `X_th / R_th`, and the
//! separate-R/separate-X reduction `X_sep / R_sep`, or why it does not
//! exist ([`SeparateRxUndefined`]). [`peak_equivalent_xr`] gives the
//! first-peak factor of a single R–L branch with each of those X/R, times
//! `√2·I_sym` of a bolted fault there, labelled `exact(single_rl)` only for
//! a network that is one R–L model from zero prefault current and
//! `estimate(single_rl_equivalent)` otherwise ([`PeakLabel`]).
//!
//! [`ElementKind::CoupledUnit`] (B-W1-ACNET-03) is the general multi-winding
//! coupled unit: one core's windings with every pair's leakage `%Z` on its
//! test base and an optional magnetizing branch, stamped as
//! `S C^T Y_w C` ([`CoupledUnit`]). A pairwise set whose reduced leakage
//! matrix is not positive semidefinite is admitted by the linear entry
//! points (a fault at one pair is exact on it) and reported by
//! [`CoupledUnit::passivity`]; the nonlinear steady state and continuation
//! refuse it ([`AcNetError::NonPassiveLeakage`]). [`ThreePhaseBank`] builds
//! a three-phase unit at any clock number from three such cores, refusing a
//! clock whose parity the connections cannot give and a three-limb core
//! without its zero-sequence data ([`AcNetError::MissingInput`]). [`CentreTappedUnit`] builds a
//! single-phase centre-tapped unit from declared half-winding pairs or
//! per-half factors on its nameplate, and refuses one with neither
//! (`half_winding_impedance`). [`CoupledUnit::stamped_pairs`] echoes each
//! pair's test base, and every report of a network with a coupled unit
//! names [`COUPLED_UNIT_PREDICATE`]: resistance at the stated reference
//! temperature, never corrected.
//!
//! Windings couple magnetically, which fixes no common-mode voltage. A node
//! set that only windings link to the energized network (an ungrounded
//! delta or wye) is solved with its first node by name held at 0 V
//! ([`GaugeIsland`]): its row of KCL is the sum of its others', so every
//! difference of its voltages and every current is exact, and its voltages
//! are relative to that node. A quantity against the reference or across
//! two such sets at one of its nodes is refused
//! ([`AcNetError::IslandCommonMode`]). A node set linked to nothing
//! energized, even magnetically, is solved the same way, as an island
//! whose link is [`IslandLink::Isolated`] (the plan's `floating_gauge`
//! diagnosis), and the same refusals guard it. With an island of either
//! link the report names [`FLOATING_GAUGE_PREDICATE`] in place of
//! `topology.no_floating_island`.
//!
//! A matrix still singular after all that, exactly or to working precision
//! (a 1-norm condition estimate above [`CONDITION_LIMIT`]), is refused as
//! [`AcNetError::NumericalRankLoss`] (the nodal matrix) or
//! [`AcNetError::FaultRankLoss`] (`Z_F + A^T Z_bus A`), carrying a
//! [`RankLoss`]: the estimate and its [`ConditionMethod`], the terminals of
//! the near-null vector, and whether that mode is lossless (a suspected
//! resonance).
//!
//! [`island_report`] (B-W1-ACNET-05) says what a network's switching leaves
//! behind. An open conductor is an open switch or an absent element, and the
//! solve needs nothing more. The report names each node set no source
//! reaches ([`DeEnergizedIsland`]), what its zero voltages do and do not
//! cover, and the energy its capacitors held before the switching
//! ([`StoredEnergy`]); and each energized island with no path to the
//! reference, with the likely cause ([`UngroundedSubnetwork`]).
//!
//! [`search_steady_states`] (FE fe-o2mj) runs Newton from several stated
//! starts and returns every distinct steady state they reach: three
//! constant-power loads on one floating point have two, and one solve finds
//! one of them. It never claims to have found them all.
//!
//! [`inject_harmonics`] (FE B-W1-HARM-01) solves the harmonic currents that
//! nonlinear loads draw, as prescribed current sources on the linear network
//! at each order (tier H0): triplen currents on a shared neutral, each
//! element's RMS current and a series branch's heat over every order, and,
//! where an angle is unknown, the largest current over all angles.

mod anderson;
mod assessment;
mod bank;
mod centre_tap;
mod constraint;
mod continuation;
mod coupled;
mod droop;
mod dynamics;
mod fault;
mod generator;
mod generator_fault;
mod harmonic;
mod inverter;
mod islands;
pub mod line;
mod motor;
mod motor_start;
mod multimode;
mod nonlinear;
mod peak;
mod prepare;
mod rank;
mod regulator;
mod sequence;
mod sequence_source;
mod shaft;
mod solve;
mod sparse;
mod stall;
mod states;
mod thevenin;
mod xr;
mod zip;

use core::fmt;
use fs_math::c64::C64;
use fs_qty::semantic::{PhasorAmplitude, PhasorTimeSign};

pub use assessment::{
    InitialState, STALLED, StabilityAssessment, StabilityControls, StabilityOutcome,
    assess_stability,
};
pub use bank::{
    BankElements, BankMagnetizing, BankSide, Connection, CoreType, FIVE_LIMB_NOTE, SHELL_NOTE,
    Side, ThreePhaseBank, ZERO_SEQUENCE_NOTE, ZeroSequenceMagnetizing,
};
pub use centre_tap::{CentreTappedUnit, HalfFactors, HalfPair, HalfWinding};
pub use continuation::{
    ContinuationControls, ContinuationOutcome, ContinuationReport, FoldIndicated, LoadFamily,
    MAX_CONTINUATION_STEPS, TraceStats, trace_load_family,
};
pub use coupled::{
    CoupledUnit, LEAKAGE_PSD_REL_TOL, LeakagePair, LeakagePassivity, MAX_WINDINGS, Magnetizing,
    NegativePair, PartCheck, StampedPair, TestBase, Winding,
};
pub use droop::{
    Droop, GeneratorShare, LOAD_SHARE_NO_CLAIM, LoadShareControls, LoadShareReport,
    MAX_LOAD_SHARE_ITERATIONS, MAX_PARALLEL_GENERATORS, PARALLEL_WITHOUT_DROOP, ParallelGenerator,
    share_load,
};
pub use dynamics::{
    Change, DYNAMICS_MODEL, DYNAMICS_NO_CLAIM, DelayedRegulator, DynamicEvent, DynamicGenerator,
    DynamicsControls, DynamicsEnd, DynamicsReport, DynamicsSample, GeneratorDip, GeneratorSample,
    MAX_DYNAMIC_MACHINES, MAX_DYNAMIC_SAMPLES, MotorSample, MotorShaft, RmsDynamics, TapChange,
    WatchedDip, run_dynamics,
};
pub use fault::{
    FaultBranch, FaultReport, FaultTerminal, RedundantConstraint, RedundantKind, TerminalCurrent,
};
pub use generator::{
    GeneratorCapability, GeneratorLoad, MAX_VOLTAGE_HOLD_SOLVES, RegulatedGenerator,
    VOLTAGE_HOLD_NO_CLAIM, VoltageHoldControls, VoltageHoldReport, hold_voltage,
};
pub use generator_fault::{
    FaultField, GENERATOR_FAULT_NO_CLAIM, GeneratorDecrement, GeneratorFaultReport,
    GeneratorFaultState, GeneratorFaultStudy, SustainedBasis, generator_fault,
};
pub use harmonic::{
    AngleReference, BackgroundVoltage, ElementAt, ElementRms, HARMONIC_NO_CLAIM, HARMONIC_TIER,
    HarmonicDomain, HarmonicDomainCause, HarmonicInjection, HarmonicQuantity, HarmonicReport,
    HarmonicSpectrum, HarmonicStudy, LoadVoltage, LossAt, MAX_BAND_SAMPLES, MAX_HARMONIC_ORDER,
    MAX_HARMONIC_ORDERS, MagnitudeNormalization, OrderCurrents, OrderReport, PassiveLoad,
    PassiveModel, SpectrumLine, TerminalRms, element_at_order, inject_harmonics,
    inject_harmonics_with_losses,
};
pub use inverter::{
    CurrentLimit, DcSupply, FollowingState, GridFollowingInverter, GridFormingInverter,
    ISLAND_NO_CLAIM, InverterLine, InverterSystem, IslandControls, IslandSolution,
    MAX_SURGE_FIGURES, SurgeFigure, solve_island,
};
pub use islands::{
    COUPLING_EXCLUDED, COUPLING_INCLUDED, DeEnergizedIsland, IslandReport, LikelyCause,
    StoredEnergy, UngroundedSubnetwork, island_report,
};
pub use motor::{InductionMotor, MotorOperation};
pub use motor_start::{
    ElementDip, MOTOR_START_NO_CLAIM, MotorStartReport, MotorStartStudy, StartBasis,
    StartReactance, start_motors,
};
pub use multimode::{
    CurrentPeak, ElementPeaks, MIN_MULTIMODE_GAP, MULTIMODE_STEADY_TOLERANCE, MultimodeCause,
    MultimodeControls, MultimodeOutOfRange, MultimodeOutcome, MultimodePeak, PEAK_MULTIMODE_DOMAIN,
    PEAK_MULTIMODE_METHOD, PeakCurrent, TerminalPeak, peak_multimode,
};
pub use nonlinear::{
    BranchId, DynamicStability, MAX_ANDERSON_DEPTH, MAX_FIXED_POINT_ITERATIONS,
    MAX_NEWTON_ITERATIONS, NonConvergenceCause, NonlinearControls, NonlinearReport, NonlinearStage,
    solve_nonlinear,
};
pub use peak::{
    EstimateReason, PEAK_EQUIVALENT_XR_DOMAIN, PeakEquivalentXr, PeakFactor, PeakFactorUndefined,
    PeakLabel, SINGLE_RL_PREFAULT_TOLERANCE, SINGLE_RL_RATIO_TOLERANCE, peak_equivalent_xr,
    single_rl_peak_factor,
};
pub use prepare::{
    ControlFaultModel, ControlState, FaultPreparation, FaultRegime, FaultRepresentation,
    LimitState, LoadFaultModel, LoadRepresentation, MotorFaultModel, NONLINEAR_FAULT_METHOD,
    NONLINEAR_FAULT_NO_CLAIM, NonlinearFaultReport, Prefault, PreparedElement, PreparedFault,
    prepare_fault,
};
pub use rank::{CONDITION_LIMIT, ConditionMethod, RankLoss};
pub use regulator::{
    MAX_TAP_CHANGES, REGULATION_NO_CLAIM, RegulatedState, RegulationControls, RegulationReport,
    RegulatorCause, RegulatorControl, RegulatorState, StepRegulator, TapPosition, TapRange,
    settle_regulators,
};
pub use sequence::{
    Rotation, SequenceComponents, SequenceError, VoltageUnbalance, sequence_components,
    voltage_unbalance,
};
pub use sequence_source::{SequenceSource, SequenceSourceElements};
pub use shaft::{
    MAX_SHAFT_LOAD_SOLVES, SHAFT_LOAD_NO_CLAIM, ShaftLoad, ShaftLoadCause, ShaftLoadControls,
    ShaftLoadReport, ShaftLoadState, carry_shaft_loads,
};
pub use solve::{
    AssembledNetwork, COUPLED_UNIT_PREDICATE, FLOATING_GAUGE_PREDICATE, FactoredNetwork, assemble,
    factor, factor_with_backend, solve, solve_constraint_stamped,
};
pub use sparse::{SPARSE_FACTOR_BYTES_MAX, SparseFactorStats, SparseMatrix};
pub use stall::{
    BracketRefusal, CascadeMotor, MAX_STALL_ENUMERATION, MAX_STALL_MOTORS, MotorState,
    STALL_NO_CLAIM, StallControls, StallModel, StallPath, StallReport, StallState, UnsolvedState,
    solve_stall_states,
};
pub use states::{
    FoundState, MAX_STATE_SEARCH_LOADS, START_SCALE, STATE_SEARCH_NO_CLAIM, StateSearch,
    StateSearchReport, StateStart, UnsolvedStart, same_state, search_steady_states,
};
pub use thevenin::TheveninAtBus;
pub use xr::{
    COMPLEX_THEVENIN_DOMAIN, ComplexXrUndefined, DrivingPoint, DrivingPointXr, SEPARATE_RX_DOMAIN,
    SeparateRx, SeparateRxUndefined, SplitCause, SplitCulprit, SplitPart, x_over_r,
};

/// Crate version, for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The threads a dense factor inside the closure may use, one if undeclared. No
/// result depends on it.
pub use fs_la::eigen_complex::with_lu_workers;

/// Largest dense system (unknown node groups) the `DenseLu` backend admits.
/// A factor of 2,000 unknowns took a median 1.3 s on four workers and 4.1 s on
/// one; 4,000 took 9.1 s and 33 s (`tests/dense_bench.rs`, one shared host).
/// Above it a network is factored by `SparseLdlt`, and what needs a dense
/// matrix of its own (the constraint-stamped solve, Newton's Jacobian, a
/// traced load family) is refused with [`AcNetError::TooLarge`].
pub const DENSE_N_MAX: usize = 2048;
/// Largest number of declared nodes in one request.
pub const MAX_NODES: usize = 100_000;
/// Largest number of elements in one request.
pub const MAX_ELEMENTS: usize = 200_000;
/// Largest conductor count `k` of one series branch.
pub const MAX_CONDUCTORS: usize = 16;

/// Phasor convention a request declares (FS-K2 markers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhasorConvention {
    /// Time-dependence convention.
    pub time_sign: PhasorTimeSign,
    /// Peak or RMS amplitude.
    pub amplitude: PhasorAmplitude,
}

impl PhasorConvention {
    /// The only convention fs-acnet computes in: RMS, `exp(+j w t)`.
    pub const ACNET: Self = Self {
        time_sign: PhasorTimeSign::PlusJOmegaT,
        amplitude: PhasorAmplitude::Rms,
    };
}

/// A complete network request.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkSpec {
    /// Solve frequency [Hz]. Element impedances are given at this frequency.
    pub frequency_hz: f64,
    /// Declared phasor convention; must equal [`PhasorConvention::ACNET`].
    pub convention: PhasorConvention,
    /// Name of the reference node (0 V). Must be one of `nodes`.
    pub reference: String,
    /// Every node name, including the reference. Order is irrelevant.
    pub nodes: Vec<String>,
    /// Network elements. Order is irrelevant.
    pub elements: Vec<Element>,
}

/// One named network element.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// Unique element identifier.
    pub id: String,
    /// What the element is.
    pub kind: ElementKind,
}

/// Element kinds. Terminal order (used for reported currents) is given per
/// variant. Values are RMS phasors in coherent SI units (V, A, ohm, S).
#[derive(Debug, Clone, PartialEq)]
pub enum ElementKind {
    /// Two-terminal impedance `z` between `a` and `b` (a load, fault, bond
    /// or electrode resistance). Terminals: `[a, b]`. `z` must be nonzero;
    /// a zero-impedance tie is an [`ElementKind::IdealConnection`].
    Impedance {
        /// First terminal.
        a: String,
        /// Second terminal.
        b: String,
        /// Complex impedance [ohm].
        z: C64,
    },
    /// Multi-conductor series branch: `k` conductors from `from[i]` to
    /// `to[i]` with a `k x k` series impedance matrix (row-major, mutual
    /// coupling off the diagonal) and an optional `k x k` shunt admittance
    /// `Y/2` from each end's conductors to the reference. Terminals:
    /// `from[0..k]` then `to[0..k]`.
    Series {
        /// Sending-end node of each conductor.
        from: Vec<String>,
        /// Receiving-end node of each conductor.
        to: Vec<String>,
        /// Series impedance matrix [ohm], `k*k`, row-major.
        z: Vec<C64>,
        /// Shunt admittance at each end [S], `k*k`, row-major, if any.
        shunt_half: Option<Vec<C64>>,
    },
    /// Ideal EMF `emf` behind series impedance `z`, driving current out of
    /// `pos` into the network: `V_pos - V_neg = emf - z * I_out`.
    /// Terminals: `[pos, neg]`.
    TheveninSource {
        /// Positive terminal.
        pos: String,
        /// Negative terminal.
        neg: String,
        /// Open-circuit EMF [V].
        emf: C64,
        /// Source impedance [ohm]; nonzero.
        z: C64,
    },
    /// Ideal voltage source `V_pos - V_neg = emf`. In this landing `neg`
    /// must be (merged with) the reference node. Terminals: `[pos, neg]`.
    IdealSource {
        /// Positive terminal.
        pos: String,
        /// Negative terminal (the reference group).
        neg: String,
        /// EMF [V].
        emf: C64,
    },
    /// Fixed complex current phasor (linear): draws `current` from `from`
    /// and delivers it into `to`. Not a constant-current-magnitude load.
    /// Terminals: `[from, to]`.
    CurrentSource {
        /// Node the current is drawn from.
        from: String,
        /// Node the current is delivered into.
        to: String,
        /// Current phasor [A].
        current: C64,
    },
    /// Exact zero-impedance tie (bond, busbar link, bolted connection).
    /// Its terminals are merged; its own current is not computed by node
    /// merging. Terminals: `[a, b]`.
    IdealConnection {
        /// First terminal.
        a: String,
        /// Second terminal.
        b: String,
    },
    /// A switch: closed is an ideal connection, open is absent.
    /// Terminals: `[a, b]`.
    Switch {
        /// First terminal.
        a: String,
        /// Second terminal.
        b: String,
        /// Whether the switch is closed.
        closed: bool,
    },
    /// A ZIP load between `a` and `b` (line to neutral, or line to line).
    /// With `V = V_a - V_b` and `u = |V| / v_ref_v`, it absorbs
    ///
    /// ```text
    /// S(V) = P0 (z_p[0] u^2 + z_p[1] u + z_p[2]) + j Q0 (z_q[0] u^2 + z_q[1] u + z_q[2])
    /// ```
    ///
    /// where `s_ref_va = P0 + j Q0` is its power at `v_ref_v`. Each triple
    /// (constant impedance, current, power) sums to 1. The current term is a
    /// constant current **magnitude** at a fixed displacement angle, whose
    /// angle follows the terminal voltage; it is never a fixed phasor
    /// ([`ElementKind::CurrentSource`]). The load is nonlinear: only
    /// [`solve_nonlinear`] computes it, and the linear entry points refuse it
    /// ([`AcNetError::NonlinearElement`]).
    ///
    /// The fixed-point stage evaluates the constant-current and
    /// constant-power shares of an iterate below `v_min_v` as the constant
    /// impedance they draw at `v_min_v` (continuous there, and defined at
    /// 0 V). Newton evaluates the law itself, and a reported equilibrium
    /// never uses that extension: one that lands below `v_min_v` is
    /// refused. Terminals: `[a, b]`.
    ZipLoad {
        /// First terminal (the current enters the load here).
        a: String,
        /// Second terminal.
        b: String,
        /// Reference voltage magnitude, in volts; finite and positive.
        v_ref_v: f64,
        /// Complex power at `v_ref_v`, `P0 + j Q0`, in volt-amperes (Q > 0
        /// inductive).
        s_ref_va: C64,
        /// Constant-impedance, constant-current and constant-power shares of P0.
        zip_p: [f64; 3],
        /// The same shares of Q0.
        zip_q: [f64; 3],
        /// Minimum voltage magnitude, in volts, of the constant-current and
        /// constant-power shares; finite, positive and below `v_ref_v`. An
        /// equilibrium that puts this load below it, with either share
        /// nonzero, is refused
        /// ([`AcNetError::ConstantPowerBelowMinimumVoltage`]).
        v_min_v: f64,
    },
    /// A current-limited constant-PQ source from `pos` to `neg` (FE
    /// B-W1-ACNET-13 slice 3). With `V = V_pos - V_neg` it delivers `s_va`
    /// out of `pos`, a current `conj(s_va / V)`, until that current's
    /// magnitude would exceed `i_limit_a`; past the knee
    /// `|V| = |s_va| / i_limit_a` it delivers `i_limit_a` at the same
    /// angle from `V` (`-arg s_va`: proportional limiting, no reactive
    /// priority). Nonlinear like a ZIP load: only [`solve_nonlinear`]
    /// computes it. A steady state at which its voltage is 0 V (below
    /// `1e-9` of its knee), where the limited current's angle is
    /// undefined, is refused
    /// ([`AcNetError::CurrentLimitedSourceAngleUndefined`]). It is not an
    /// inverter response envelope (B-W2-INV-ENV), and its current is never
    /// the current available to operate a protective device. Terminals:
    /// `[pos, neg]`.
    CurrentLimitedSource {
        /// Terminal the delivered current leaves the source from.
        pos: String,
        /// Return terminal.
        neg: String,
        /// Power delivered out of `pos`, `P + j Q`, in volt-amperes
        /// (Q > 0 delivers lagging vars); finite and nonzero.
        s_va: C64,
        /// The limit on the current's magnitude, in amperes; finite and
        /// positive.
        i_limit_a: f64,
    },
    /// The general multi-winding coupled unit (one core; every transformer
    /// form is a configuration of it). Terminals: each winding's
    /// `[pos, neg]`, in winding order. Linear; see [`CoupledUnit`].
    CoupledUnit(CoupledUnit),
    /// A three-phase induction motor at a stated slip, with its
    /// negative-sequence impedance at slip `2 - s`. Terminals: its three
    /// lines, in its own rotation. Linear; a fault study refuses it. See
    /// [`InductionMotor`].
    InductionMotor(InductionMotor),
    /// A step voltage regulator at its stated tap. Terminals: `[source,
    /// load, common]`. Linear; [`settle_regulators`] finds the tap of one
    /// with a control. See [`StepRegulator`].
    StepRegulator(StepRegulator),
}

impl ElementKind {
    /// Whether the element's current depends on its voltage (a ZIP load or
    /// a current-limited source), so that only [`solve_nonlinear`]
    /// computes it.
    #[must_use]
    pub fn is_nonlinear(&self) -> bool {
        matches!(
            self,
            Self::ZipLoad { .. } | Self::CurrentLimitedSource { .. }
        )
    }

    /// Terminal node names in the documented order.
    #[must_use]
    pub fn terminals(&self) -> Vec<&str> {
        match self {
            Self::Impedance { a, b, .. }
            | Self::IdealConnection { a, b }
            | Self::Switch { a, b, .. }
            | Self::ZipLoad { a, b, .. } => vec![a.as_str(), b.as_str()],
            Self::TheveninSource { pos, neg, .. }
            | Self::IdealSource { pos, neg, .. }
            | Self::CurrentLimitedSource { pos, neg, .. } => vec![pos.as_str(), neg.as_str()],
            Self::CurrentSource { from, to, .. } => vec![from.as_str(), to.as_str()],
            Self::Series { from, to, .. } => {
                from.iter().chain(to.iter()).map(String::as_str).collect()
            }
            Self::CoupledUnit(unit) => unit.terminals(),
            Self::InductionMotor(motor) => motor.lines.iter().map(String::as_str).collect(),
            Self::StepRegulator(regulator) => regulator.terminals().to_vec(),
        }
    }
}

/// Node voltage phasor.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeVoltage {
    /// Node name.
    pub node: String,
    /// RMS voltage phasor relative to the reference [V], or, for a node of
    /// a [`GaugeIsland`], relative to the island's gauge node.
    pub voltage: C64,
}

/// A galvanic node set with no admittance path to the reference or to an
/// ideal source (the plan's `floating_gauge{island}`): its common-mode
/// voltage is not determined. It is solved with its gauge node held at
/// 0 V, which is exact for every voltage difference inside it and every
/// current; its voltages are reported relative to that node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaugeIsland {
    /// The island's first node by name.
    pub gauge: String,
    /// Every node of the island, sorted.
    pub nodes: Vec<String>,
    /// What links it to the energized network.
    pub link: IslandLink,
}

/// The first difference between the values a factor was computed from and
/// a presented network's ([`AcNetError::FactoredValuesMismatch`]).
#[derive(Debug, Clone, PartialEq)]
pub enum ValueChange {
    /// The declared frequency.
    Frequency {
        /// The factor's, in hertz.
        factored_hz: f64,
        /// The presented network's, in hertz.
        presented_hz: f64,
    },
    /// The structure: the nodes, the reference, the ties and closed
    /// switches, the gauge islands, or the element ids (their declaration
    /// order is not a change: assembly takes them in id order).
    Structure,
    /// One element's stamped values: an impedance, a resistance at another
    /// temperature, a tap, a source's EMF or impedance.
    Element {
        /// Its id, the first in declaration order.
        id: String,
    },
}

impl fmt::Display for ValueChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frequency {
                factored_hz,
                presented_hz,
            } => write!(
                f,
                "frequency {factored_hz} Hz factored, {presented_hz} Hz presented"
            ),
            Self::Structure => write!(
                f,
                "the network's structure: its nodes, ties, closed switches, islands or element ids"
            ),
            Self::Element { id } => write!(f, "the stamped values of element {id:?}"),
        }
    }
}

/// What links a [`GaugeIsland`] to the energized network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandLink {
    /// Windings, directly or through other islands: an ungrounded delta or
    /// wye is energized through them.
    Windings,
    /// Nothing: no winding links it to a node set that holds a known
    /// voltage. Only a source inside it (a current source with both
    /// terminals in it) drives it; with none, every voltage and current in
    /// it is zero.
    Isolated,
}

impl IslandLink {
    /// The link's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Windings => "windings",
            Self::Isolated => "isolated",
        }
    }
}

/// Why an element's terminal currents are not reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndeterminateReason {
    /// The ideal connection (or closed switch) lies on a loop of ideal
    /// connections. The loop's total is fixed, but how current circulates
    /// around it is physically undetermined.
    IdealLoop,
    /// The ideal constraint lies on a loop that holds an ideal source: two
    /// ideal sources on one node group, or an ideal source across the
    /// reference group. Their split is physically undetermined.
    ParallelIdealSources,
    /// The constraint lies on a loop that holds a bolted fault branch (a
    /// fault authored pairwise around a loop, a repeated branch, or one
    /// joining two held voltages that agree). The fault's terminal currents
    /// are reported; the split among the loop's members is undetermined.
    BoltedLoop,
    /// A bolted fault branch whose terminals the network already joins by
    /// ideal connections: it changes nothing, so it carries no determined
    /// current and no duty.
    FaultAcrossIdealConnection,
}

/// Terminal currents of one element.
#[derive(Debug, Clone, PartialEq)]
pub enum ElementCurrents {
    /// Current flowing INTO the element at each terminal, in terminal order
    /// [A]. An open switch reports zeros.
    Computed(Vec<C64>),
    /// Not determined by this solve.
    Indeterminate(IndeterminateReason),
}

/// Result for one element.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementResult {
    /// Element identifier.
    pub id: String,
    /// Terminal currents.
    pub currents: ElementCurrents,
    /// Complex power absorbed by the element, `sum_t V_t conj(I_t)` [VA]
    /// (P + jQ, Q > 0 inductive). Negative P means the element delivers
    /// power. Exactly zero for an ideal connection or closed switch (no
    /// voltage across it, whatever its current) and an open switch; `None`
    /// for an ideal source whose current is indeterminate.
    pub power_absorbed: Option<C64>,
}

/// Integrity residuals. Small residuals say the linear algebra closed; they
/// are never evidence that the inputs or the model are right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Residuals {
    /// Largest KCL mismatch [A]: over unknown node groups for [`solve`],
    /// and over every node but the reference, constraint currents
    /// included, for [`solve_constraint_stamped`].
    pub kcl_max_abs: f64,
    /// `kcl_max_abs` relative to the largest element terminal current.
    pub kcl_relative: f64,
    /// `|sum of absorbed complex power|` over all elements [VA], `None`
    /// when an indeterminate current prevents closure.
    pub power_balance_abs: Option<f64>,
    /// `power_balance_abs` relative to `sum |S|`.
    pub power_balance_relative: Option<f64>,
}

/// Checked symmetry of the assembled admittance matrix (selects backends;
/// never inferred from element labels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Symmetry {
    /// `max |Y_ij - Y_ji| <= tol * max |Y|`.
    ComplexSymmetric {
        /// Largest relative asymmetry.
        max_asym_rel: f64,
    },
    /// The assembly is numerically nonsymmetric.
    Nonsymmetric {
        /// Largest relative asymmetry.
        max_asym_rel: f64,
        /// Row and column (unknown indices) of the worst entry.
        worst: (usize, usize),
    },
}

/// Factorization backend used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Dense complex LU over `fs_la::eigen_complex`.
    DenseLu,
    /// Sparse `LDLᵀ` over `fs_sparse::direct`, on the real embedding of a
    /// complex symmetric matrix.
    SparseLdlt,
}

/// State of one uncertainty component (plan §5.11.2). Never a non-finite
/// number: "no spread claim" is [`UncertaintyState::Unknown`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UncertaintyState {
    /// Not known; no claim is made.
    Unknown,
    /// Does not apply to this result.
    NotApplicable,
    /// The request stated no budget for it.
    NotStated,
    /// A relative a-posteriori estimate.
    RelativeEstimate(f64),
}

/// Uncertainty components, kept separate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyComponents {
    /// Residual-based numerical estimate.
    pub numerical: UncertaintyState,
    /// Input parameter variability (no budget is accepted in this landing).
    pub parameter_variability: UncertaintyState,
    /// Measurement uncertainty (no measured inputs in this landing).
    pub measurement: UncertaintyState,
    /// Model discrepancy: unknown until measured data admit a regime.
    pub model_discrepancy: UncertaintyState,
}

/// Domain every result carries (L-16): model, validity predicates checked.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultDomain {
    /// Model name.
    pub model: &'static str,
    /// Validity predicates the solver checked for this result.
    pub predicates: Vec<&'static str>,
    /// Uncertainty components.
    pub uncertainty: UncertaintyComponents,
}

/// Solved network.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkReport {
    /// Every node's voltage, sorted by node name.
    pub node_voltages: Vec<NodeVoltage>,
    /// Every element's result, sorted by element id.
    pub elements: Vec<ElementResult>,
    /// Integrity residuals.
    pub residuals: Residuals,
    /// Checked symmetry of the factored matrix.
    pub symmetry: Symmetry,
    /// The elements whose own admittance matrix is not symmetric, by id. The
    /// backend follows `symmetry`, never this list.
    pub nonreciprocal_elements: Vec<String>,
    /// Node groups joined by ideal connections (only groups of two or
    /// more nodes), each sorted, sorted by first member.
    pub merged_groups: Vec<Vec<String>>,
    /// Islands solved with a gauge node, sorted by gauge node; empty when
    /// every node's voltage is against the reference.
    pub gauge_islands: Vec<GaugeIsland>,
    /// Number of unknowns solved for: node groups for [`solve`]; node
    /// voltages and constraint currents for [`solve_constraint_stamped`].
    pub unknowns: usize,
    /// Backend used.
    pub backend: BackendKind,
    /// The sparse factorization's fill and pivots; `None` on the dense
    /// backend.
    pub sparse_factor: Option<SparseFactorStats>,
    /// Evidence colour: always `Estimated`, dispersion infinite (no spread
    /// claim; serialized as `uncertainty_state: "unknown"`).
    pub evidence: fs_evidence::Color,
    /// Result domain.
    pub domain: ResultDomain,
}

/// Typed refusal. Every variant names what was wrong; none is a guess.
#[derive(Debug, Clone, PartialEq)]
pub enum AcNetError {
    /// Frequency not finite and positive.
    InvalidFrequency {
        /// Rejected value.
        value: f64,
    },
    /// Declared convention is not [`PhasorConvention::ACNET`].
    ConventionMismatch {
        /// Convention fs-acnet computes in.
        expected: PhasorConvention,
        /// Convention the request declared.
        actual: PhasorConvention,
    },
    /// An empty node name or element id.
    EmptyName {
        /// `"node"` or `"element"`.
        what: &'static str,
        /// Position in its list.
        index: usize,
    },
    /// A node name declared twice.
    DuplicateNode {
        /// Node name.
        node: String,
    },
    /// An element id declared twice.
    DuplicateElement {
        /// Element id.
        id: String,
    },
    /// The reference node is not among the nodes.
    UnknownReference {
        /// Reference name.
        reference: String,
    },
    /// An element names a node that is not declared.
    UnknownNode {
        /// Element id.
        element: String,
        /// Undeclared node.
        node: String,
    },
    /// A non-finite numeric input.
    NonFinite {
        /// Element id.
        element: String,
        /// Field name.
        field: &'static str,
    },
    /// A zero impedance where a finite one is required (use an ideal
    /// connection or ideal source instead).
    ZeroImpedance {
        /// Element id.
        element: String,
    },
    /// An element whose terminals coincide.
    DegenerateElement {
        /// Element id.
        element: String,
        /// Reason.
        reason: &'static str,
    },
    /// A series branch whose vectors do not have the declared shape.
    BadSeriesShape {
        /// Element id.
        element: String,
        /// Reason.
        reason: &'static str,
    },
    /// A series impedance matrix that cannot be inverted.
    SingularSeriesImpedance {
        /// Element id.
        element: String,
    },
    /// A declared node (not the reference) that no element touches.
    FloatingNode {
        /// Node name.
        node: String,
    },
    /// Ideal constraints contradict each other (a shorted ideal source, or
    /// two ideal sources of different EMF holding one node group).
    InconsistentIdealSource {
        /// Element id of the contradicting source.
        element: String,
        /// Magnitude of the EMF contradiction [V].
        emf_residual: f64,
    },
    /// A configuration this landing does not compute (a later landing
    /// does). Refused, never approximated.
    Unsupported {
        /// Element id, when one element is the cause.
        element: Option<String>,
        /// What is unsupported.
        what: &'static str,
    },
    /// The request exceeds a declared cap.
    TooLarge {
        /// What was counted.
        what: &'static str,
        /// Count found.
        count: usize,
        /// Cap.
        limit: usize,
    },
    /// The sparse backend was asked for, or is the only one that takes this
    /// many unknowns, and the assembled matrix is not complex symmetric. It
    /// is never symmetrized.
    SparseNonsymmetric {
        /// Unknown node groups.
        unknowns: usize,
        /// Largest relative asymmetry.
        max_asym_rel: f64,
        /// First node of the worst entry's row.
        row: String,
        /// First node of the worst entry's column.
        column: String,
        /// The elements whose own admittance matrix is not symmetric, by id.
        elements: Vec<String>,
    },
    /// The nodal matrix is singular, exactly or to working precision, after
    /// structural checks and gauge fixing (for example a lossless path
    /// resonant at the solve frequency).
    NumericalRankLoss(RankLoss),
    /// The solve produced a non-finite voltage (overflow from extreme
    /// admittance ratios).
    NonFiniteSolution,
    /// A Thevenin terminal that is not a declared node.
    UnknownTerminal {
        /// The terminal as asked.
        node: String,
    },
    /// The fault compensation matrix `Z_F + A^T Z_bus A` is singular,
    /// exactly or to working precision, after canonicalization (never read
    /// as a short).
    FaultRankLoss(RankLoss),
    /// A ZIP load whose model is invalid.
    BadZipLoad {
        /// Element id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A current-limited source whose model is invalid.
    BadCurrentLimitedSource {
        /// Element id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A steady state that puts a current-limited source at 0 V (below
    /// `1e-9` of its knee voltage), where the angle of its limited current
    /// is undefined: a bolted fault at its terminals, for example.
    CurrentLimitedSourceAngleUndefined {
        /// Element id.
        element: String,
        /// Its voltage magnitude there, in volts.
        voltage_v: f64,
    },
    /// A voltage-dependent element given to a linear entry point
    /// ([`solve`], [`factor`], [`solve_constraint_stamped`]); only
    /// [`solve_nonlinear`] computes it.
    NonlinearElement {
        /// Element id.
        element: String,
    },
    /// Invalid controls of the nonlinear steady state.
    BadNonlinearControls {
        /// What is wrong.
        reason: &'static str,
    },
    /// The nonlinear steady state met its tolerances at no iterate: Newton,
    /// which runs after the fixed point does not end at a point of the
    /// load's law, stopped without them; or a continuation trace failed
    /// without a fold. A numerical failure, never a physical finding.
    NonConvergence {
        /// The stage that failed ([`NonlinearStage::Newton`], or
        /// [`NonlinearStage::Continuation`] from [`trace_load_family`]: the
        /// fixed point alone never ends in this refusal).
        stage: NonlinearStage,
        /// Why it stopped.
        cause: NonConvergenceCause,
        /// Fixed-point map evaluations run before Newton.
        fixed_point_iterations: usize,
        /// Newton iterations run (for a trace, every corrector iteration).
        newton_iterations: usize,
        /// The node with the largest power mismatch at the last Newton
        /// iterate.
        worst_node: String,
        /// That mismatch, in volt-amperes.
        mismatch: f64,
    },
    /// Newton met its tolerances at a point of the load's law that puts a
    /// ZIP load with a nonzero constant-current or constant-power share
    /// below its `v_min_v`, where that law is not declared to hold; or
    /// Newton would start with such a load at 0 V (`voltage_v` 0), where
    /// the law is undefined. Nothing is reported. A fixed-point settle on
    /// the floored extension below `v_min_v` is never this refusal by
    /// itself: Newton continues from it.
    ConstantPowerBelowMinimumVoltage {
        /// Element id.
        element: String,
        /// The load's voltage magnitude at that point, in volts.
        voltage_v: f64,
        /// Its declared minimum, in volts.
        v_min_v: f64,
    },
    /// An induction motor ([`InductionMotor`]) whose values are out of range.
    BadInductionMotor {
        /// Element id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A motor's load ([`ShaftLoad`]) that cannot be applied as declared.
    BadShaftLoad {
        /// The element it names.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A tolerance or solve limit of [`ShaftLoadControls`] out of range.
    BadShaftLoadControls {
        /// What is wrong.
        reason: &'static str,
    },
    /// The motors do not carry their loads ([`carry_shaft_loads`]). No slip
    /// is reported as the answer.
    ShaftLoadNotCarried {
        /// Why.
        cause: ShaftLoadCause,
    },
    /// A step regulator ([`StepRegulator`]) whose values are out of range.
    BadStepRegulator {
        /// Element id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A regulator control ([`RegulatorControl`]) that cannot be applied as
    /// declared.
    BadRegulatorControl {
        /// The element it names.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// [`RegulationControls::max_tap_changes`] outside
    /// `1..=`[`MAX_TAP_CHANGES`].
    BadTapChangeLimit {
        /// The value given.
        max_tap_changes: usize,
    },
    /// The regulators' taps did not settle ([`settle_regulators`]). No tap
    /// is reported as the answer.
    RegulatorNonConvergence {
        /// Why.
        cause: RegulatorCause,
    },
    /// A stall model ([`StallModel`]) that cannot be applied as declared.
    BadStallModel {
        /// The element it names.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// The loads followed up from no load met a fold before their stated
    /// demand ([`solve_stall_states`] with a trace). It does not say that no
    /// other steady state serves them.
    FoldBeforeDemand {
        /// The load factor of the nose, below 1.
        nose_load_factor: f64,
        /// The node group whose voltage moves most there.
        critical_node: String,
    },
    /// A state search ([`StateSearch`]) that cannot be run as declared.
    BadStateSearch {
        /// The load it names; empty when the search itself is at fault.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A [`SequenceSource`] that cannot be built as stated.
    BadSequenceSource {
        /// The source's id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A [`RegulatedGenerator`] with a value out of range, or a network it
    /// cannot be held in.
    BadRegulatedGenerator {
        /// The generator's id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A tolerance or solve limit of [`VoltageHoldControls`] out of range.
    BadVoltageHoldControls {
        /// What is wrong.
        reason: &'static str,
    },
    /// The terminal voltage was not within the tolerance after the solves
    /// allowed ([`hold_voltage`]). No voltage is reported.
    GeneratorVoltageNotHeld {
        /// The generator's id.
        element: String,
        /// The solves allowed.
        max_solves: usize,
    },
    /// At its set voltage, or on its droop, a generator would give more than its
    /// derated capability ([`hold_voltage`], [`share_load`]), so the voltage is
    /// not held and none is reported.
    GeneratorLimitActive {
        /// The generator's id.
        element: String,
        /// What the network takes there.
        load: GeneratorLoad,
        /// What the machine has.
        capability: GeneratorLoad,
    },
    /// A [`GridFormingInverter`] or [`GridFollowingInverter`] with a value out
    /// of range, or a network it cannot be solved in.
    BadInverter {
        /// The inverter's id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// At its held voltage a grid-forming inverter would give more current than
    /// it supports for as long as the demand lasts ([`solve_island`]). The
    /// voltage is not held there, and none is reported.
    SourceCurrentLimitExceeded {
        /// The inverter's id.
        element: String,
        /// The largest line current of the demand, in amperes.
        demand_a: f64,
        /// The limit.
        limit: CurrentLimit,
        /// How long the demand lasts, in seconds; `None` for ever.
        duration_s: Option<f64>,
    },
    /// An island takes more active power than the inverter's DC side has
    /// ([`solve_island`]). No voltage is reported.
    SourcePowerExceeded {
        /// The inverter's id.
        element: String,
        /// Active power of the demand at the terminals, in watts.
        demand_w: f64,
        /// What the DC side has at the terminals, in watts.
        available_w: f64,
    },
    /// Sources in an arrangement that has no steady state of its own, in FE's
    /// vocabulary `unsupported_configuration(what)`: generators in parallel
    /// without a droop ([`PARALLEL_WITHOUT_DROOP`]).
    UnsupportedConfiguration {
        /// The arrangement.
        what: &'static str,
        /// The elements that make it one.
        elements: Vec<String>,
    },
    /// A start that [`start_motors`] does not describe.
    BadMotorStart {
        /// The motor's, the watched element's or the generator's id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// The datasheet's curve of dip against step ends below the step
    /// ([`start_motors`]), so whether it is the deeper dip is not known.
    StepBeyondDipCurve {
        /// The generator's id.
        element: String,
        /// What the starting motors take at the rated voltage, in VA.
        step_va: f64,
    },
    /// The EMF behind the reactance was not met within the tolerance after the
    /// solves allowed ([`start_motors`]). No voltage is reported.
    MotorStartNotSolved {
        /// The generator's id.
        element: String,
        /// The solves allowed.
        max_solves: usize,
    },
    /// A study [`run_dynamics`] cannot take.
    BadDynamics {
        /// The element's id, or the study's own field.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// The network has no solution at a time of a run ([`run_dynamics`]). This is
    /// the solver's failure and says nothing about the system's stability.
    DynamicsStopped {
        /// The last time with a solution, in seconds.
        time_s: f64,
        /// The solver's error.
        cause: Box<AcNetError>,
    },
    /// No equilibrium to start from ([`assess_stability`]).
    EquilibriumNotFound {
        /// The motor.
        element: String,
        /// Why.
        reason: &'static str,
    },
    /// A run needs more network solves than it was allowed ([`run_dynamics`]).
    DynamicsOutOfSolves {
        /// The solves allowed.
        max_solves: usize,
    },
    /// No EMF gave the network the current of the generator's rotor within the
    /// solves of one moment ([`run_dynamics`]).
    MachineNotMatched {
        /// The generator's id.
        element: String,
        /// Those solves.
        max_solves: usize,
    },
    /// Generators or controls that [`share_load`] cannot take.
    BadLoadShare {
        /// The generator's id, or `load_share` for the controls.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// [`share_load`] found no common steady state: no step came closer, or the
    /// steps ran out. No voltage is reported.
    LoadShareNotSettled {
        /// The steps allowed.
        max_iterations: usize,
        /// The largest difference from a voltage droop, in V.
        voltage_off_v: f64,
        /// The largest difference from a frequency droop, in Hz.
        frequency_off_hz: f64,
    },
    /// A generator whose fault current [`generator_fault`] does not describe:
    /// another rating, another source, or a prefault state that is not held.
    BadGeneratorFault {
        /// The generator's id.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A coupled unit whose description is malformed.
    BadCoupledUnit {
        /// Element id.
        element: String,
        /// What is wrong.
        reason: &'static str,
        /// The windings concerned, by id (empty when none is).
        windings: Vec<String>,
    },
    /// A winding pair's `%Z` was measured at other taps than the unit
    /// operates at. No tap conversion rule is declared, so it is not
    /// applied (a `%Z` measured at the operating taps is missing).
    LeakageOffTestTap {
        /// Element id.
        element: String,
        /// The pair, by winding id.
        windings: [String; 2],
        /// The two windings' operating taps.
        operating: [f64; 2],
        /// The taps the pair's `%Z` was measured at.
        test: [f64; 2],
    },
    /// A coupled unit's reduced leakage matrix cannot be inverted (for
    /// example a pair with zero leakage).
    SingularLeakage {
        /// Element id.
        element: String,
    },
    /// A coupled unit whose leakage is not passive, given to a solve that
    /// loads every winding at once (the nonlinear steady state, or
    /// continuation).
    NonPassiveLeakage {
        /// Element id.
        element: String,
        /// The first part of the reduced leakage matrix that is not
        /// positive semidefinite.
        part: SplitPart,
        /// That part's smallest eigenvalue, per unit.
        min_eigenvalue: f64,
        /// The pairs with a negative stamped part, by winding id.
        negative_pairs: Vec<[String; 2]>,
    },
    /// A model input that the element's configuration needs was not
    /// declared, so the configuration is not computed.
    MissingInput {
        /// Element id.
        element: String,
        /// The missing input, for example `zero_sequence_magnetizing`.
        input: &'static str,
    },
    /// A fault preparation ([`FaultPreparation`]) that cannot be applied
    /// as declared.
    BadFaultPreparation {
        /// The element the declaration names.
        element: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A one-shot compensation fault on a prepared network with elements
    /// whose law depends on the fault state (a load kept as its law, a
    /// current-limited source): compensation is exact only on a fixed
    /// linear network, so these need the nonlinear fault solve.
    OutsideCompensationDomain {
        /// Those elements.
        elements: Vec<String>,
    },
    /// A factor presented with a network whose assembled values differ
    /// from those it factored ([`FactoredNetwork::reuse_for`]; FE
    /// B-W1-ACNET-13 GO (f)): it is refactored, never reused.
    FactoredValuesMismatch {
        /// The first difference.
        change: ValueChange,
    },
    /// A quantity at a node of a [`GaugeIsland`] (either link) that depends
    /// on the island's undetermined common-mode voltage: one against the
    /// reference, or across the island's boundary (to the reference, to
    /// the rest of the network or to another island). Also a current
    /// source across that boundary, whose current nothing returns.
    IslandCommonMode {
        /// The node.
        node: String,
        /// Its island's gauge node.
        gauge: String,
    },
    /// Invalid controls of [`peak_multimode`].
    BadMultimodeControls {
        /// What is wrong.
        reason: &'static str,
    },
    /// The multimode network's steady state and the compensation solve's
    /// differ by more than [`MULTIMODE_STEADY_TOLERANCE`]. A numerical
    /// failure, never a physical finding.
    MultimodeInconsistent {
        /// The largest difference, relative to the largest current.
        relative: f64,
    },
    /// A harmonic study ([`HarmonicStudy`]) that cannot be applied as declared.
    BadHarmonicStudy {
        /// The element concerned, when one is.
        element: Option<String>,
        /// What is wrong.
        reason: &'static str,
    },
    /// The harmonic network is outside the domain in which a prescribed
    /// current stands for a load ([`HarmonicDomain`]). Nothing is reported.
    HarmonicInjectionDomain {
        /// The load.
        element: String,
        /// Why.
        cause: HarmonicDomainCause,
    },
    /// Cancelled through the execution context.
    Cancelled,
}

impl fmt::Display for AcNetError {
    // One arm per variant: the length is the error set's.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFrequency { value } => {
                write!(f, "frequency_hz must be finite and positive, got {value}")
            }
            Self::ConventionMismatch { expected, actual } => write!(
                f,
                "phasor convention mismatch: fs-acnet computes in {expected:?}, request declares {actual:?}"
            ),
            Self::EmptyName { what, index } => write!(f, "{what} #{index} has an empty name"),
            Self::DuplicateNode { node } => write!(f, "node {node:?} is declared twice"),
            Self::DuplicateElement { id } => write!(f, "element {id:?} is declared twice"),
            Self::UnknownReference { reference } => {
                write!(f, "reference node {reference:?} is not declared")
            }
            Self::UnknownNode { element, node } => {
                write!(f, "element {element:?} names undeclared node {node:?}")
            }
            Self::NonFinite { element, field } => {
                write!(f, "element {element:?} has a non-finite {field}")
            }
            Self::ZeroImpedance { element } => write!(
                f,
                "element {element:?} has zero impedance; use an ideal connection or ideal source"
            ),
            Self::DegenerateElement { element, reason } => {
                write!(f, "element {element:?} is degenerate: {reason}")
            }
            Self::BadSeriesShape { element, reason } => {
                write!(f, "series branch {element:?}: {reason}")
            }
            Self::SingularSeriesImpedance { element } => {
                write!(
                    f,
                    "series branch {element:?} has a singular impedance matrix"
                )
            }
            Self::FloatingNode { node } => write!(f, "node {node:?} has no element"),
            Self::InconsistentIdealSource {
                element,
                emf_residual,
            } => write!(
                f,
                "ideal source {element:?} contradicts another ideal constraint (EMF residual {emf_residual} V)"
            ),
            Self::Unsupported { element, what } => match element {
                Some(e) => write!(f, "element {e:?}: {what} is not supported in this landing"),
                None => write!(f, "{what} is not supported in this landing"),
            },
            Self::TooLarge { what, count, limit } => {
                write!(f, "{count} {what} exceeds the cap of {limit}")
            }
            Self::SparseNonsymmetric {
                unknowns,
                max_asym_rel,
                row,
                column,
                elements,
            } => write!(
                f,
                "the nodal matrix of {unknowns} unknown node groups is not symmetric (relative asymmetry {max_asym_rel:e}, worst between {row:?} and {column:?}, from elements {elements:?}): the sparse backend factors symmetric matrices only, and the dense one at most {DENSE_N_MAX} groups"
            ),
            Self::NumericalRankLoss(r) => {
                write!(f, "the nodal matrix is numerically singular ({r})")
            }
            Self::NonFiniteSolution => f.write_str("the solve produced a non-finite voltage"),
            Self::UnknownTerminal { node } => {
                write!(f, "Thevenin terminal {node:?} is not a declared node")
            }
            Self::FaultRankLoss(r) => write!(
                f,
                "the fault compensation matrix is numerically singular ({r})"
            ),
            Self::BadZipLoad { element, reason } => write!(f, "ZIP load {element:?}: {reason}"),
            Self::NonlinearElement { element } => write!(
                f,
                "element {element:?} is a ZIP load or a current-limited source, whose current depends on its voltage; only the nonlinear steady state computes it"
            ),
            Self::BadCurrentLimitedSource { element, reason } => {
                write!(f, "current-limited source {element:?}: {reason}")
            }
            Self::CurrentLimitedSourceAngleUndefined { element, voltage_v } => write!(
                f,
                "the steady state puts current-limited source {element:?} at {voltage_v} V, where the angle of its limited current is undefined; nothing is reported (a bolted fault at its terminals needs a fault impedance or its response envelope, B-W2-INV-ENV)"
            ),
            Self::BadShaftLoad { element, reason } => {
                write!(f, "shaft load of {element:?}: {reason}")
            }
            Self::BadShaftLoadControls { reason } => write!(f, "shaft load controls: {reason}"),
            Self::ShaftLoadNotCarried { cause } => match cause {
                ShaftLoadCause::BeyondLargestPower {
                    element,
                    load_w,
                    largest_w,
                } => write!(
                    f,
                    "induction motor {element:?} converts at most {largest_w} W at the voltage its load leaves it, below the {load_w} W it is to carry; no slip is reported"
                ),
                ShaftLoadCause::SolveLimit(limit) => write!(
                    f,
                    "the motors do not carry their loads within the tolerance after {limit} solves; no slip is reported"
                ),
            },
            Self::BadStepRegulator { element, reason } => {
                write!(f, "step regulator {element:?}: {reason}")
            }
            Self::BadRegulatorControl { element, reason } => {
                write!(f, "regulator control of {element:?}: {reason}")
            }
            Self::BadTapChangeLimit { max_tap_changes } => write!(
                f,
                "max_tap_changes is {max_tap_changes}; it must be from 1 to {MAX_TAP_CHANGES}"
            ),
            Self::RegulatorNonConvergence { cause } => match cause {
                RegulatorCause::Hunting(taps) => {
                    write!(f, "the taps do not settle; they repeat:")?;
                    for t in taps {
                        write!(
                            f,
                            " {:?} moves between taps {} and {};",
                            t.element, t.low, t.high
                        )?;
                    }
                    write!(
                        f,
                        " a band narrower than the voltage of one tap does this; nothing is reported"
                    )
                }
                RegulatorCause::TapChangeLimit(limit) => write!(
                    f,
                    "the taps did not settle within {limit} tap changes; nothing is reported"
                ),
            },
            Self::BadStallModel { element, reason } => {
                write!(f, "stall model of {element:?}: {reason}")
            }
            Self::FoldBeforeDemand {
                nose_load_factor,
                critical_node,
            } => write!(
                f,
                "the loads followed up from no load met a fold at load factor {nose_load_factor}, at node {critical_node:?}, before their stated demand"
            ),
            Self::BadStateSearch { element, reason } if element.is_empty() => {
                write!(f, "steady-state search: {reason}")
            }
            Self::BadStateSearch { element, reason } => {
                write!(f, "steady-state search: load {element:?} {reason}")
            }
            Self::BadSequenceSource { element, reason } => {
                write!(f, "sequence source {element:?}: {reason}")
            }
            Self::BadRegulatedGenerator { element, reason } => {
                write!(f, "regulated generator {element:?}: {reason}")
            }
            Self::BadVoltageHoldControls { reason } => write!(f, "voltage hold controls: {reason}"),
            Self::GeneratorVoltageNotHeld {
                element,
                max_solves,
            } => write!(
                f,
                "the terminals of generator {element:?} are not at the set voltage within the tolerance after {max_solves} solves; no voltage is reported"
            ),
            Self::GeneratorLimitActive {
                element,
                load,
                capability,
            } => write!(
                f,
                "with its voltage held, generator {element:?} would give {} A in its most loaded line and {} W, and it has {} A and {} W; its limit is active and no voltage is reported",
                load.line_current_a, load.power_w, capability.line_current_a, capability.power_w
            ),
            Self::UnsupportedConfiguration { what, elements } => {
                write!(f, "unsupported_configuration({what}): {elements:?}")
            }
            Self::BadMotorStart { element, reason } => {
                write!(f, "motor start, {element:?}: {reason}")
            }
            Self::StepBeyondDipCurve { element, step_va } => write!(
                f,
                "the dip curve of generator {element:?} ends below the {step_va} VA the starting motors take at its rated voltage"
            ),
            Self::MotorStartNotSolved {
                element,
                max_solves,
            } => write!(
                f,
                "the EMF of generator {element:?} during the start is not met within the tolerance after {max_solves} solves; no voltage is reported"
            ),
            Self::BadDynamics { element, reason } => {
                write!(f, "dynamics, {element:?}: {reason}")
            }
            Self::DynamicsStopped { time_s, cause } => {
                write!(f, "the network has no solution after {time_s} s: {cause}")
            }
            Self::EquilibriumNotFound { element, reason } => {
                write!(f, "equilibrium of motor {element:?}: {reason}")
            }
            Self::DynamicsOutOfSolves { max_solves } => write!(
                f,
                "the run is not at its end after {max_solves} network solves; no course is reported"
            ),
            Self::MachineNotMatched {
                element,
                max_solves,
            } => write!(
                f,
                "the current of generator {element:?} and its rotor's still differ after {max_solves} solves"
            ),
            Self::BadLoadShare { element, reason } => {
                write!(f, "load share, {element:?}: {reason}")
            }
            Self::LoadShareNotSettled {
                max_iterations,
                voltage_off_v,
                frequency_off_hz,
            } => write!(
                f,
                "the generators are still {voltage_off_v} V and {frequency_off_hz} Hz from their droops, with {max_iterations} steps allowed; no voltage is reported"
            ),
            Self::BadGeneratorFault { element, reason } => {
                write!(f, "fault of generator {element:?}: {reason}")
            }
            Self::BadInverter { element, reason } => write!(f, "inverter {element:?}: {reason}"),
            Self::SourceCurrentLimitExceeded {
                element,
                demand_a,
                limit,
                duration_s,
            } => {
                write!(
                    f,
                    "the network takes {demand_a} A from its most loaded line of inverter {element:?}"
                )?;
                match duration_s {
                    Some(s) => write!(f, " for {s} s")?,
                    None => write!(f, " for ever")?,
                }
                write!(f, ", which supports {} A", limit.current_a)?;
                match limit.duration_s {
                    Some(s) => write!(f, " for {s} s")?,
                    None => write!(f, " for ever")?,
                }
                write!(f, "; its voltage is not held and none is reported")
            }
            Self::SourcePowerExceeded {
                element,
                demand_w,
                available_w,
            } => write!(
                f,
                "the network takes {demand_w} W from inverter {element:?}, whose DC side has {available_w} W at its terminals; no voltage is reported"
            ),
            Self::BadMultimodeControls { reason } => write!(f, "peak_multimode controls: {reason}"),
            Self::MultimodeInconsistent { relative } => write!(
                f,
                "peak_multimode's steady state differs from the fault solve's by {relative:e} of the largest current"
            ),
            Self::BadNonlinearControls { reason } => {
                write!(f, "nonlinear steady-state controls: {reason}")
            }
            Self::NonConvergence {
                stage,
                cause,
                fixed_point_iterations,
                newton_iterations,
                worst_node,
                mismatch,
            } => write!(
                f,
                "the nonlinear steady state met its tolerances at no iterate: stage {stage:?} stopped by {cause:?} after {fixed_point_iterations} fixed-point and {newton_iterations} Newton iterations (worst node {worst_node:?}, power mismatch {mismatch} VA); this is a numerical failure, not a physical finding"
            ),
            Self::ConstantPowerBelowMinimumVoltage {
                element,
                voltage_v,
                v_min_v,
            } => write!(
                f,
                "the steady state puts ZIP load {element:?} at {voltage_v} V, below its v_min_v of {v_min_v} V, where its constant-current and constant-power law does not apply; nothing is reported"
            ),
            Self::BadInductionMotor { element, reason } => {
                write!(f, "induction motor {element:?}: {reason}")
            }
            Self::BadCoupledUnit {
                element,
                reason,
                windings,
            } => {
                if windings.is_empty() {
                    write!(f, "coupled unit {element:?}: {reason}")
                } else {
                    write!(f, "coupled unit {element:?}: {reason} ({windings:?})")
                }
            }
            Self::LeakageOffTestTap {
                element,
                windings,
                operating,
                test,
            } => write!(
                f,
                "coupled unit {element:?}: the %Z of pair {windings:?} was measured at taps {test:?}, and the unit operates at {operating:?}; no tap conversion rule is declared, so a %Z measured at the operating taps is needed"
            ),
            Self::SingularLeakage { element } => write!(
                f,
                "coupled unit {element:?} has a singular reduced leakage matrix"
            ),
            Self::NonPassiveLeakage {
                element,
                part,
                min_eigenvalue,
                negative_pairs,
            } => write!(
                f,
                "coupled unit {element:?} has a leakage set that is not passive ({part:?} part, smallest eigenvalue {min_eigenvalue} per unit, negative pairs {negative_pairs:?}); a fault at one pair is exact on it, but a steady state that loads every winding at once is not computed"
            ),
            Self::MissingInput { element, input } => write!(
                f,
                "element {element:?}: its configuration needs {input}, which is not declared, so it is not computed"
            ),
            Self::BadFaultPreparation { element, reason } => {
                write!(f, "fault preparation of {element:?}: {reason}")
            }
            Self::OutsideCompensationDomain { elements } => write!(
                f,
                "one-shot compensation is exact only on a fixed linear network, and the laws of {elements:?} depend on the fault state: the nonlinear fault solve computes that fault"
            ),
            Self::FactoredValuesMismatch { change } => write!(
                f,
                "the factor's values differ from the presented network's ({change}): a factor is reused only on unchanged values, so this network needs a new factor"
            ),
            Self::IslandCommonMode { node, gauge } => write!(
                f,
                "node {node:?} is in an island with no admittance path to the reference or an ideal source, solved relative to its gauge node {gauge:?}; a quantity against the reference or across the island's boundary there depends on its undetermined common-mode voltage and is not computed"
            ),
            Self::BadHarmonicStudy { element, reason } => match element {
                Some(e) => write!(f, "harmonic study, element {e:?}: {reason}"),
                None => write!(f, "harmonic study: {reason}"),
            },
            Self::HarmonicInjectionDomain { element, cause } => {
                write!(
                    f,
                    "a prescribed harmonic current does not stand for load {element:?} here: "
                )?;
                match cause {
                    HarmonicDomainCause::DrivingPointPeak {
                        order,
                        peak_order,
                        z_ohm,
                    } => write!(
                        f,
                        "the impedance it sees peaks at {z_ohm} ohm at order {peak_order}, within the band of order {order}"
                    ),
                    HarmonicDomainCause::IndividualVoltage {
                        order,
                        ratio,
                        limit,
                    } => write!(
                        f,
                        "the voltage of order {order} across it is {ratio} of its fundamental, above {limit}"
                    ),
                    HarmonicDomainCause::TotalDistortion { ratio, limit } => write!(
                        f,
                        "the voltage across it has a total harmonic distortion of {ratio}, above {limit}"
                    ),
                }
            }
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl core::error::Error for AcNetError {}
