//! A linear structure in mass-normalized damped modes as one composition-kernel Component.
//!
//! [`ModalStructure`] wraps the exact held-force step of
//! [`fs_modal::time::ModalAcousticTimeModel`]: every mode advances exactly under its held
//! generalized force, the work is that force times the displacement increment the owner added, and
//! the viscous heat is the owner's own integral of `c v(t)^2` along the exact trajectory. Nothing is
//! integrated here. It is the linear case of this crate's modal structures: no quartic term.
//!
//! Ports, in this order:
//!
//! - one power port per [`ModalAttachment`], receiving effort. Row `r` of an attachment carries
//!   weights `s_rk`, one per mode, that turn the row's effort `e_r` into a generalized force on
//!   mode `k` (`f_k = sum_r s_rk e_r`, [N/sqrt(kg)]) and mode `k`'s velocity into the row's flow. The
//!   port returns `sum_k s_rk (q1_k - q0_k) / dt`: the mean flow of the step, which is the
//!   displacement the owner pairs with a held force. A point force on a bar is a row of mode shapes
//!   at the point [1/sqrt(kg)]; a mouth's pressure on an air column is a row of `1/sqrt(M_k)`, with
//!   `M_k` mode `k`'s acoustic mass per unit volume flow [kg/m^4]; an attachment whose weights are the
//!   identity is the modal port itself.
//! - `heat`, a heat port receiving effort: the temperature [K] at which the modal damping releases
//!   its heat. It returns minus the mean heat rate of the step, `-D / dt` [W].
//! - With [`ModalStructure::publishing_ends`], one signal output per attachment after `heat`,
//!   `<id>.end`, of the attachment's width: row `r` returns `sum_k s_rk v1_k`, the flow at the end
//!   of the step.
//!
//! The end of a step. The owner's step is exact for a held force, not the midpoint rule, so the
//! flow does not end its step at twice the mean less its start. An attachment's port says so
//! ([`Component::end_of_step`]): it answers [`EndOfStep::Told`] with its end output when the ends
//! are published, and [`EndOfStep::Untold`] otherwise, so that a system joins the structure to a
//! load line only where the line is told the end.
//!
//! The port map's tangent ([`PortTangent`]). Each mode's step is affine in its held force `f_k`:
//! a unit force adds the owner's unit-force response to its displacement and velocity
//! ([`ModalAcousticTimeModel::unit_force_response_into`], the mobility the owner's held-force
//! solve inverts). The mean flows' rows are `sum_k s_rk s_ck G_q,k / dt` and the ends' rows
//! `sum_k s_rk s_ck G_v,k`, the same at every state. The heat row is minus the derivative of the
//! step's heat over `dt`: per mode, `d(W - dE)/df_k = dq_k + f_k G_q,k - v1_k G_v,k - w_k^2 q1_k
//! G_q,k`, from the step at the iterate (0 for a mode with no damping). That row is a difference
//! of terms the size of the work, and its relative error grows as the damping shrinks: it is
//! measured in `tests/modal_structure.rs`, and nothing beyond that measurement is claimed. The
//! temperature's column is zero. `vjp` is the transpose of the same pieces.
//!
//! Receipt: the stored change is the modal mechanical energy `sum 1/2 (v^2 + w^2 q^2)` measured at
//! both ends by the owner's law ([`ModalAcousticTimeModel::energy_j`]); the dissipation is the
//! owner's viscous heat; the owner's work-heat residual `W - D - (E1 - E0)` is booked as numerical
//! loss (the owner refuses a step whose residual exceeds its own allowance); the entropy generated
//! is `D / T`.
//!
//! No claim: the narrow-band observer transfers of the owner are not used (an observer is a probe of
//! its own), so a model carrying one is refused; the heat row is quadratic in the efforts, so the
//! class is [`Class::Smooth`]; a propose and a tangent call share one scratch: a copy of the
//! owner's model (each propose overwrites its states with the step's start), its workspace, and the
//! force and gain banks, all made with the structure, so a step allocates nothing here (a call made
//! while another holds the scratch, which a system does not do, takes fresh ones); one tangent call
//! takes each damped mode's step once more; the owner's statements (exact for a held force, the Nyquist
//! admission of its nominal clock, its budgets) are unchanged by the wrapping. The port flows are
//! endpoint differences `q1 - q0`, while the owner books its work on the increment it added (which
//! it keeps because a subtraction of endpoints can erase a small work); the owner does not publish
//! that increment, so the energy tolerance carries `|f| (|q0| + |q1|)` per mode. Where the
//! displacement is far larger than its change in a step (a statically held load, a free coordinate
//! drifting under a constant force), that tolerance is wide against the step's work, and a wrapper
//! leak below it would show in the ledger's accepted-defect account, not in the audit.

use core::cell::RefCell;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_modal::time::{ModalAcousticTimeError, ModalAcousticWorkspace};
use fs_ports::component::{
    Class, Component, ContractViolation, EndOfStep, PortRole, PortSpec, PortTangent, Proposal,
    Receipt,
};
use fs_ports::{PortKind, StableId};

pub use fs_modal::time::{
    ModalAcousticMode, ModalAcousticState, ModalAcousticTimeBudget, ModalAcousticTimeModel,
    ModalStepPrecision,
};

/// One group of rows through which other components act on the modes.
#[derive(Debug, Clone, PartialEq)]
pub struct ModalAttachment {
    /// Port identifier, unique within the structure; `heat` is taken.
    pub id: StableId,
    /// What the port carries.
    pub kind: PortKind,
    /// Number of rows.
    pub width: NonZeroUsize,
    /// Row-major weights, `width` rows of one entry per mode.
    pub weights: Vec<f64>,
}

/// Why a [`ModalStructure`] could not be built or refused a call.
#[derive(Debug, Clone, PartialEq)]
pub enum ModalStructureRefusal {
    /// The owner refused; its error is unchanged.
    Owner(ModalAcousticTimeError),
    /// The model carries an observer transfer on this mode.
    ObserverTransfer {
        /// Index of the mode.
        mode: usize,
    },
    /// An attachment's weights do not hold `width` rows of one entry per mode.
    Weights {
        /// Index of the attachment in the supplied order.
        attachment: usize,
        /// Entries expected.
        expected: usize,
        /// Entries supplied.
        found: usize,
    },
    /// An attachment carries a weight that is not finite.
    NonFiniteWeight {
        /// Index of the attachment in the supplied order.
        attachment: usize,
    },
    /// A port identifier was refused.
    Identifier(fs_ports::CoupleError),
    /// A port specification or the port list was refused.
    Port(ContractViolation),
    /// The state does not hold one entry per mode.
    States {
        /// Modes of the structure.
        expected: usize,
        /// Entries in the state.
        found: usize,
    },
    /// The heat port received a temperature that is not positive and finite.
    Temperature {
        /// The value received [K].
        kelvin: f64,
    },
    /// A loaded basis was asked for no mode.
    NoModes,
    /// An unloaded angular frequency, or the square of a loaded one, that is not positive and
    /// finite.
    Frequency {
        /// Index of the mode (in the loaded order for a loaded one).
        mode: usize,
        /// The value refused [rad/s, or rad^2/s^2 for a loaded square].
        value: f64,
    },
    /// A solved pencil's mode whose square is positive but not above the floor the solve can tell
    /// from zero (its residual, or the dense solve's resolution): the stiffness does not hold
    /// every coordinate.
    Unresolved {
        /// Index of the mode, in the ascending order.
        mode: usize,
        /// Its square [rad^2/s^2].
        square: f64,
        /// The floor it did not clear [rad^2/s^2].
        floor: f64,
    },
    /// A matrix does not hold one entry per pair of modes.
    MatrixShape {
        /// Entries expected.
        expected: usize,
        /// Entries supplied.
        found: usize,
    },
    /// A matrix entry is not finite.
    NonFiniteEntry {
        /// Row of the entry.
        row: usize,
        /// Its column.
        column: usize,
    },
    /// A matrix entry differs from its mirror entry (a signed zero equals its mirror).
    Asymmetric {
        /// Row of the entry below the diagonal.
        row: usize,
        /// Its column.
        column: usize,
    },
    /// fs-modal refused the loaded mass `M + M_a`: it is not positive definite.
    LoadedMass(fs_modal::ModalError),
    /// fs-la refused the dense symmetric eigenproblem of this many modes: beyond its work cap.
    LoadedSize(fs_la::eigen::JacobiEighAdmissionError),
    /// Cancellation was requested.
    Cancelled,
}

impl core::fmt::Display for ModalStructureRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Owner(error) => write!(f, "{error}"),
            Self::ObserverTransfer { mode } => write!(
                f,
                "mode {mode} carries an observer transfer; an observer is a probe of its own"
            ),
            Self::Weights {
                attachment,
                expected,
                found,
            } => write!(
                f,
                "attachment {attachment} needs {expected} weights (rows times modes) and has {found}"
            ),
            Self::NonFiniteWeight { attachment } => {
                write!(
                    f,
                    "attachment {attachment} carries a weight that is not finite"
                )
            }
            Self::Identifier(error) => write!(f, "port identifier refused: {error:?}"),
            Self::Port(violation) => write!(f, "port refused: {violation}"),
            Self::States { expected, found } => write!(
                f,
                "the structure has {expected} modes and the state holds {found}"
            ),
            Self::Temperature { kelvin } => write!(
                f,
                "the modal damping releases heat at {kelvin} K, which is not a temperature"
            ),
            Self::NoModes => write!(f, "a loaded basis needs at least one mode"),
            Self::Frequency { mode, value } => write!(
                f,
                "mode {mode} has the frequency value {value}, which is not positive and finite"
            ),
            Self::Unresolved {
                mode,
                square,
                floor,
            } => write!(
                f,
                "mode {mode} has the squared frequency {square}, not above {floor}, what the \
                 solve tells from zero: the stiffness does not hold every coordinate"
            ),
            Self::MatrixShape { expected, found } => write!(
                f,
                "the matrix needs {expected} entries (modes squared) and has {found}"
            ),
            Self::NonFiniteEntry { row, column } => {
                write!(f, "matrix entry ({row}, {column}) is not finite")
            }
            Self::Asymmetric { row, column } => {
                write!(f, "matrix entry ({row}, {column}) differs from its mirror")
            }
            Self::LoadedMass(error) => write!(f, "the loaded mass was refused: {error}"),
            Self::LoadedSize(error) => write!(f, "the loaded basis was refused: {error}"),
            Self::Cancelled => write!(f, "cancelled during the modal step"),
        }
    }
}

impl std::error::Error for ModalStructureRefusal {}

impl From<ModalAcousticTimeError> for ModalStructureRefusal {
    fn from(error: ModalAcousticTimeError) -> Self {
        Self::Owner(error)
    }
}

/// A linear structure in mass-normalized damped modes, stepped by its owner.
#[derive(Debug, Clone)]
pub struct ModalStructure {
    model: ModalAcousticTimeModel,
    /// All attachments' rows, stacked in port order, row-major over modes.
    weights: Vec<f64>,
    /// Single-precision mirror of `weights`, populated when `precision != F64`.
    weights_f32: Vec<f32>,
    rows: usize,
    ports: Vec<PortSpec>,
    /// Each attachment's width, in port order: ports `0..widths.len()` are theirs.
    widths: Vec<NonZeroUsize>,
    /// Whether each attachment's end flow is returned on a signal output after `heat`.
    tells_ends: bool,
    /// Declared arithmetic precision for exact-linear modal stepping.
    precision: ModalStepPrecision,
    /// The buffers one call works in. Nothing in them outlives the call.
    scratch: RefCell<Scratch>,
}

/// The buffers of one propose or tangent call, made once with the structure.
#[derive(Debug, Clone)]
struct Scratch {
    /// A copy of the owner's model; each propose overwrites its states with the step's start.
    model: ModalAcousticTimeModel,
    workspace: ModalAcousticWorkspace,
    /// Per mode: the held generalized force of the iterate.
    force: Vec<f64>,
    /// Per mode: single-precision generalized force buffer for `F32`/`Mixed`.
    force_f32: Vec<f32>,
    /// Per mode: displacement increment buffer for SIMD port contractions.
    moved_f64: Vec<f64>,
    /// Per mode: end-of-step velocity buffer for SIMD port contractions.
    vel_f64: Vec<f64>,
    /// Per mode: single-precision displacement increment buffer for `F32` SIMD.
    moved_f32: Vec<f32>,
    /// Per mode: single-precision velocity buffer for `F32`/`Mixed` SIMD.
    vel_f32: Vec<f32>,
    /// Per mode: the force of a tangent's direction, or the adjoint of the force in `vjp`.
    d_force: Vec<f64>,
    /// Per mode: the displacement and velocity a unit held force adds to the step.
    unit: Vec<ModalAcousticState>,
    /// Per mode: the derivative of the step's heat in its held force [J sqrt(kg)/N].
    heat: Vec<f64>,
}

impl Scratch {
    fn new(model: &ModalAcousticTimeModel) -> Self {
        let modes = model.modes().len();
        Self {
            model: model.clone(),
            workspace: ModalAcousticWorkspace::new(model),
            force: vec![0.0; modes],
            force_f32: vec![0.0; modes],
            moved_f64: vec![0.0; modes],
            vel_f64: vec![0.0; modes],
            moved_f32: vec![0.0; modes],
            vel_f32: vec![0.0; modes],
            d_force: vec![0.0; modes],
            unit: vec![ModalAcousticState::default(); modes],
            heat: vec![0.0; modes],
        }
    }
}

impl ModalStructure {
    /// Wrap an admitted owner model with the given attachments. The model's own state is not used:
    /// the system owns the state.
    ///
    /// # Errors
    /// An observer transfer on any mode, weights of the wrong count or not finite, or a refused
    /// port list (repeated identifiers, including `heat`).
    pub fn new(
        model: ModalAcousticTimeModel,
        attachments: Vec<ModalAttachment>,
    ) -> Result<Self, ModalStructureRefusal> {
        let modes = model.modes().len();
        if let Some(mode) = model
            .modes()
            .iter()
            .position(|mode| mode.pressure_per_modal_velocity != fs_math::c64::C64::ZERO)
        {
            return Err(ModalStructureRefusal::ObserverTransfer { mode });
        }
        let mut weights = Vec::new();
        let mut ports = Vec::with_capacity(attachments.len() + 1);
        let mut widths = Vec::with_capacity(attachments.len());
        let mut rows = 0_usize;
        for (index, attachment) in attachments.into_iter().enumerate() {
            let expected = attachment.width.get() * modes;
            if attachment.weights.len() != expected {
                return Err(ModalStructureRefusal::Weights {
                    attachment: index,
                    expected,
                    found: attachment.weights.len(),
                });
            }
            if attachment.weights.iter().any(|w| !w.is_finite()) {
                return Err(ModalStructureRefusal::NonFiniteWeight { attachment: index });
            }
            weights.extend_from_slice(&attachment.weights);
            rows += attachment.width.get();
            widths.push(attachment.width);
            ports.push(
                PortSpec::power(
                    attachment.id,
                    attachment.kind,
                    PortRole::EffortIn,
                    attachment.width,
                )
                .map_err(ModalStructureRefusal::Port)?,
            );
        }
        let heat = StableId::new("heat").map_err(ModalStructureRefusal::Identifier)?;
        ports.push(PortSpec::heat(heat, PortRole::EffortIn).map_err(ModalStructureRefusal::Port)?);
        fs_ports::component::PortLayout::new(&ports).map_err(ModalStructureRefusal::Port)?;
        let scratch = RefCell::new(Scratch::new(&model));
        Ok(Self {
            model,
            weights,
            weights_f32: Vec::new(),
            rows,
            ports,
            widths,
            tells_ends: false,
            precision: ModalStepPrecision::F64,
            scratch,
        })
    }

    /// Declare the arithmetic precision used for modal time stepping and SIMD
    /// port projections (`F64`, `F32`, or `MixedF32WithF64Accounts`).
    #[must_use]
    pub fn with_precision(mut self, precision: ModalStepPrecision) -> Self {
        self.precision = precision;
        if precision == ModalStepPrecision::F64 {
            self.weights_f32.clear();
        } else if self.weights_f32.len() != self.weights.len() {
            self.weights_f32 = self.weights.iter().map(|&w| w as f32).collect();
        }
        self
    }

    /// Declared arithmetic precision of this modal component.
    #[must_use]
    pub const fn precision(&self) -> ModalStepPrecision {
        self.precision
    }

    /// The same structure telling the end of each attachment's flow: one signal output per
    /// attachment after `heat`, `<id>.end`, of the attachment's width, whose row `r` returns
    /// `sum_k s_rk v1_k`. An attachment's port then answers [`EndOfStep::Told`] with that output.
    /// Asking twice adds them once.
    ///
    /// # Errors
    /// [`ModalStructureRefusal::Port`] when an end's name repeats a port of the structure (an
    /// attachment named `a.end` beside one named `a`).
    pub fn publishing_ends(mut self) -> Result<Self, ModalStructureRefusal> {
        if self.tells_ends {
            return Ok(self);
        }
        for (attachment, &width) in self.widths.iter().enumerate() {
            let id = StableId::new(format!("{}.end", self.ports[attachment].id().as_str()))
                .map_err(ModalStructureRefusal::Identifier)?;
            self.ports.push(PortSpec::signal_out(id, width));
        }
        fs_ports::component::PortLayout::new(&self.ports).map_err(ModalStructureRefusal::Port)?;
        self.tells_ends = true;
        Ok(self)
    }

    /// Admit the owner's model for `modes`, each `(angular frequency [rad/s], viscous damping
    /// ratio)`, with no observer transfer, all at rest, and wrap it. `sample_rate_hz` is the owner's
    /// nominal clock: it admits only modes below its Nyquist guard and caches the full- and
    /// half-sample steps; a step of any other duration is exact as well.
    ///
    /// # Errors
    /// The owner's admission refusals, and every refusal of [`Self::new`].
    pub fn from_modes(
        sample_rate_hz: u32,
        modes: &[(f64, f64)],
        budget: ModalAcousticTimeBudget,
        attachments: Vec<ModalAttachment>,
    ) -> Result<Self, ModalStructureRefusal> {
        let modes = modes
            .iter()
            .map(
                |&(angular_frequency_rad_s, damping_ratio)| ModalAcousticMode {
                    angular_frequency_rad_s,
                    damping_ratio,
                    pressure_per_modal_velocity: fs_math::c64::C64::ZERO,
                },
            )
            .collect();
        Self::new(
            ModalAcousticTimeModel::try_new(sample_rate_hz, modes, budget)?,
            attachments,
        )
    }

    /// Number of modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.model.modes().len()
    }

    /// Every mode at rest: the state of a structure nobody has touched.
    #[must_use]
    pub fn at_rest(&self) -> Vec<ModalAcousticState> {
        vec![ModalAcousticState::default(); self.modes()]
    }

    /// The owner's model this structure steps.
    #[must_use]
    pub fn model(&self) -> &ModalAcousticTimeModel {
        &self.model
    }

    /// Whether the owner restores `states`: their count is the modes', and
    /// every value is finite and within the budget. Asked of a copy of the
    /// model, so nothing this structure holds changes.
    fn restores(&self, states: &[ModalAcousticState]) -> bool {
        self.model.clone().restore_states(states).is_ok()
    }

    fn check_states(&self, states: &[ModalAcousticState]) -> Result<(), ModalStructureRefusal> {
        if states.len() == self.modes() {
            Ok(())
        } else {
            Err(ModalStructureRefusal::States {
                expected: self.modes(),
                found: states.len(),
            })
        }
    }

    /// Run `call` in the structure's scratch, or in fresh buffers while another call holds it.
    fn with_scratch<R>(&self, call: impl FnOnce(&mut Scratch) -> R) -> R {
        match self.scratch.try_borrow_mut() {
            Ok(mut scratch) => call(&mut scratch),
            Err(_) => call(&mut Scratch::new(&self.model)),
        }
    }

    /// Each mode's generalized force under the rows' efforts: `f_k = sum_r s_rk e_r`
    /// via `fs-simd` (`axpy` in `F64`, `axpy_f32` in `F32`/`Mixed`).
    fn forces_into(&self, efforts: &[f64], force: &mut [f64], force_f32: &mut [f32]) {
        let ops = fs_simd::ops();
        let modes = self.modes();
        if self.precision == ModalStepPrecision::F64 {
            force.fill(0.0);
            for (row, &effort) in efforts[..self.rows].iter().enumerate() {
                let weights = &self.weights[row * modes..(row + 1) * modes];
                (ops.axpy)(effort, weights, force);
            }
        } else {
            force_f32.fill(0.0_f32);
            for (row, &effort) in efforts[..self.rows].iter().enumerate() {
                let weights = &self.weights_f32[row * modes..(row + 1) * modes];
                (ops.axpy_f32)(effort as f32, weights, force_f32);
            }
            for (dst, &src) in force.iter_mut().zip(force_f32.iter()) {
                *dst = f64::from(src);
            }
        }
    }

    /// The step's gains at the iterate `inputs` from `old` over `dt_s`, into the scratch's `unit`
    /// and `heat` (and the iterate's forces into its `force`).
    fn gains(
        &self,
        scratch: &mut Scratch,
        old: &[ModalAcousticState],
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<(), ModalStructureRefusal> {
        cx.checkpoint()
            .map_err(|_| ModalStructureRefusal::Cancelled)?;
        self.check_states(old)?;
        let kelvin = inputs[self.rows];
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(ModalStructureRefusal::Temperature { kelvin });
        }
        let modes = self.modes();
        let Scratch {
            force,
            force_f32,
            unit,
            heat,
            ..
        } = scratch;
        self.model.unit_force_response_into(dt_s, unit)?;
        self.forces_into(inputs, force, force_f32);
        heat.fill(0.0);
        for k in 0..modes {
            if self.model.damping_rate_per_s(k) == 0.0 {
                continue;
            }
            // The step itself, without the owner's budgets: those are the proposal's to apply.
            let end = self
                .model
                .advance_exact_zoh_duration_step(k, old[k], force[k], dt_s)?;
            let omega = self.model.modes()[k].angular_frequency_rad_s;
            let (q1, v1) = (end.displacement_m_sqrt_kg, end.velocity_m_sqrt_kg_per_s);
            let (gq, gv) = (
                unit[k].displacement_m_sqrt_kg,
                unit[k].velocity_m_sqrt_kg_per_s,
            );
            // `W = f (q1 - q0)` and `dE = (v1^2 + w^2 q1^2) / 2 - E0`; the exact step's heat is
            // `W - dE`, and each of `q1` and `v1` moves by its gain per unit force.
            let moved = q1 - old[k].displacement_m_sqrt_kg;
            heat[k] = moved + force[k] * gq - v1 * gv - omega * omega * q1 * gq;
        }
        Ok(())
    }
}

impl Component for ModalStructure {
    type State = Vec<ModalAcousticState>;
    type Error = ModalStructureRefusal;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(
        &self,
        state: &Vec<ModalAcousticState>,
    ) -> Result<f64, ModalStructureRefusal> {
        self.check_states(state)?;
        Ok(self.model.energy_j(state)?)
    }

    fn end_of_step(&self, port: usize) -> EndOfStep {
        if self.tells_ends && port < self.widths.len() {
            EndOfStep::Told(self.widths.len() + 1 + port)
        } else {
            EndOfStep::Untold
        }
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        if self.ports.len() <= 64 {
            // Attachment mean flows, viscous heat rate, and optional end-of-step
            // flows depend only on the attachment effort ports `0..widths.len()`;
            // the `heat` port temperature enters entropy accounting only.
            (1_u64 << self.widths.len()) - 1
        } else {
            u64::MAX
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        if self.ports.len() > 64 {
            return u64::MAX;
        }
        // Attachment mean flows (`0..widths.len()`) and end-of-step flows
        // (`widths.len() + 1..`) have constant mobility derivatives at fixed
        // `dt_s` (independent of operating point and state); only `heat`
        // (`output_port == widths.len()`) is quadratic in the attachment efforts.
        if output_port == self.widths.len() {
            (1_u64 << self.widths.len()) - 1
        } else {
            0
        }
    }

    fn propose(
        &self,
        old: &Vec<ModalAcousticState>,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Vec<ModalAcousticState>,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ModalStructureRefusal> {
        cx.checkpoint()
            .map_err(|_| ModalStructureRefusal::Cancelled)?;
        self.check_states(old)?;
        let (modes, rows) = (self.modes(), self.rows);
        let kelvin = inputs[rows];
        if !(kelvin.is_finite() && kelvin > 0.0) {
            return Err(ModalStructureRefusal::Temperature { kelvin });
        }
        // The owner's step from `old` under the held forces, and the endpoints' share of the
        // tolerance below, `sum_k |f_k| (|q0_k| + |q1_k|)`.
        let ops = fs_simd::ops();
        let (work_j, heat_j, endpoints_j, paired_j) = self.with_scratch(|scratch| {
            let Scratch {
                model,
                workspace,
                force,
                force_f32,
                moved_f64,
                vel_f64,
                moved_f32,
                vel_f32,
                ..
            } = scratch;
            self.forces_into(inputs, force, force_f32);
            model.restore_states(old)?;
            let frame =
                model.step_duration_into_with_precision(force, dt_s, self.precision, workspace)?;
            // The owner's heat allowance is not part of the tolerance below: the same `D` enters
            // the audit through the heat port and through the numerical loss, so its error cancels.
            let (work_j, heat_j) = (frame.input_work_j, frame.viscous_dissipation_j);
            new.clear();
            new.extend_from_slice(model.states());
            let mut endpoints_j = 0.0_f64;
            for k in 0..modes {
                let moved = new[k].displacement_m_sqrt_kg - old[k].displacement_m_sqrt_kg;
                moved_f64[k] = moved;
                vel_f64[k] = new[k].velocity_m_sqrt_kg_per_s;
                if self.precision != ModalStepPrecision::F64 {
                    moved_f32[k] = moved as f32;
                    vel_f32[k] = new[k].velocity_m_sqrt_kg_per_s as f32;
                }
                endpoints_j += force[k].abs()
                    * (old[k].displacement_m_sqrt_kg.abs() + new[k].displacement_m_sqrt_kg.abs());
            }
            let mut paired_j = 0.0_f64;
            for row in 0..rows {
                let weights = &self.weights[row * modes..(row + 1) * modes];
                let flow = if self.precision == ModalStepPrecision::F32 {
                    let w32 = &self.weights_f32[row * modes..(row + 1) * modes];
                    f64::from((ops.dot_f32)(w32, moved_f32))
                } else {
                    (ops.dot)(weights, moved_f64)
                };
                let mut size = 0.0_f64;
                for k in 0..modes {
                    size += (weights[k] * moved_f64[k]).abs();
                }
                outputs[row] = flow / dt_s;
                paired_j += inputs[row].abs() * size;
            }
            outputs[rows] = -heat_j / dt_s;
            if self.tells_ends {
                for row in 0..rows {
                    let end = if self.precision == ModalStepPrecision::F64 {
                        let weights = &self.weights[row * modes..(row + 1) * modes];
                        (ops.dot)(weights, vel_f64)
                    } else {
                        let w32 = &self.weights_f32[row * modes..(row + 1) * modes];
                        f64::from((ops.dot_f32)(w32, vel_f32))
                    };
                    outputs[rows + 1 + row] = end;
                }
            }
            Ok::<_, ModalStructureRefusal>((work_j, heat_j, endpoints_j, paired_j))
        })?;

        let before_j = self.model.energy_j(old)?;
        let after_j = self.model.energy_j(new)?;
        let stored_change_j = after_j - before_j;
        let scale_j = paired_j + endpoints_j + work_j.abs() + heat_j + stored_change_j.abs();
        // A dot product of n terms rounds by up to about n units in the last place of the sum of
        // the terms' sizes; every sum here has at most `rows + modes` terms.
        let terms = (rows + modes) as f64;
        let tol_mult = if self.precision == ModalStepPrecision::F64 {
            4.0
        } else {
            16.0
        };
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: heat_j,
            // `W - D - (E1 - E0)`: positive is energy the step lost that no law accounts for.
            numerical_loss_j: work_j - heat_j - stored_change_j,
            entropy_generated_j_per_k: heat_j / kelvin,
            energy_tolerance_j: tol_mult
                * (terms + 16.0)
                * self.precision.state_epsilon()
                * scale_j
                + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-nlmodal::component::ModalStructure",
        state_family: "modal-coordinates",
        schema_grammar: "per mode: displacement_m_sqrt_kg f64, velocity_m_sqrt_kg_per_s f64",
        codec_grammar: "the mode count, then per mode the bits of the displacement and of the \
            velocity",
        codec_version: 1,
    });

    /// Refuses, writing nothing, for a state the owner does not restore:
    /// another count, a value that is not finite, one beyond the budget.
    fn encode_state(&self, state: &Vec<ModalAcousticState>, words: &mut Vec<u64>) -> bool {
        if !self.restores(state) {
            return false;
        }
        words.push(state.len() as u64);
        for mode in state {
            words.extend([
                mode.displacement_m_sqrt_kg.to_bits(),
                mode.velocity_m_sqrt_kg_per_s.to_bits(),
            ]);
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Vec<ModalAcousticState>> {
        let (&count, coordinates) = words.split_first()?;
        let (pairs, rest) = coordinates.as_chunks::<2>();
        if count != self.modes() as u64 || pairs.len() != self.modes() || !rest.is_empty() {
            return None;
        }
        let state: Vec<_> = pairs
            .iter()
            .map(|&[displacement, velocity]| ModalAcousticState {
                displacement_m_sqrt_kg: f64::from_bits(displacement),
                velocity_m_sqrt_kg_per_s: f64::from_bits(velocity),
            })
            .collect();
        self.restores(&state).then_some(state)
    }

    /// The owner's own identity ([`ModalAcousticTimeModel::identity_words`]:
    /// its clock, its budget, every mode and its damping rates), then the
    /// attachments: the row count, whether ends are told, every width and
    /// every weight. The ports are in a system's own description, and the
    /// scratch holds nothing that outlives a call.
    fn identity_words(&self, words: &mut Vec<u64>) {
        let Self {
            model,
            weights,
            weights_f32: _,
            rows,
            ports: _,
            widths,
            tells_ends,
            precision,
            scratch: _,
        } = self;
        model.identity_words(words);
        words.extend([*rows as u64, u64::from(*tells_ends), widths.len() as u64]);
        words.extend(widths.iter().map(|width| width.get() as u64));
        words.push(weights.len() as u64);
        words.extend(weights.iter().map(|weight| weight.to_bits()));
        match precision {
            ModalStepPrecision::F64 => {}
            ModalStepPrecision::F32 => words.push(0xF320_0001),
            ModalStepPrecision::MixedF32WithF64Accounts => words.push(0xF320_0002),
        }
    }
}

impl PortTangent for ModalStructure {
    fn jvp(
        &self,
        old: &Vec<ModalAcousticState>,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ModalStructureRefusal> {
        self.with_scratch(|scratch| {
            self.gains(scratch, old, dt_s, inputs, cx)?;
            let (modes, rows) = (self.modes(), self.rows);
            let Scratch {
                force_f32,
                d_force,
                unit: gains_unit,
                heat: gains_heat,
                ..
            } = scratch;
            self.forces_into(d_inputs, d_force, force_f32);
            let mut heat = 0.0_f64;
            for (slope, d) in gains_heat.iter().zip(d_force.iter()) {
                heat += slope * d;
            }
            for row in 0..rows {
                let weights = &self.weights[row * modes..(row + 1) * modes];
                let (mut mean, mut end) = (0.0_f64, 0.0_f64);
                for ((w, unit), d) in weights.iter().zip(gains_unit.iter()).zip(d_force.iter()) {
                    mean += w * (unit.displacement_m_sqrt_kg * d);
                    end += w * (unit.velocity_m_sqrt_kg_per_s * d);
                }
                d_outputs[row] = mean / dt_s;
                if self.tells_ends {
                    d_outputs[rows + 1 + row] = end;
                }
            }
            d_outputs[rows] = -heat / dt_s;
            Ok(())
        })
    }

    fn vjp(
        &self,
        old: &Vec<ModalAcousticState>,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ModalStructureRefusal> {
        self.with_scratch(|scratch| {
            self.gains(scratch, old, dt_s, inputs, cx)?;
            let (modes, rows) = (self.modes(), self.rows);
            let Scratch {
                d_force: bar_force,
                unit,
                heat,
                ..
            } = scratch;
            for (k, bar) in bar_force.iter_mut().enumerate() {
                let (mut mean, mut end) = (0.0_f64, 0.0_f64);
                for row in 0..rows {
                    let weight = self.weights[row * modes + k];
                    mean += weight * bar_outputs[row];
                    if self.tells_ends {
                        end += weight * bar_outputs[rows + 1 + row];
                    }
                }
                *bar = unit[k].displacement_m_sqrt_kg * mean / dt_s
                    - heat[k] * bar_outputs[rows] / dt_s
                    + unit[k].velocity_m_sqrt_kg_per_s * end;
            }
            for (row, bar_input) in bar_inputs[..rows].iter_mut().enumerate() {
                let weights = &self.weights[row * modes..(row + 1) * modes];
                let mut sum = 0.0_f64;
                for (w, b) in weights.iter().zip(bar_force.iter()) {
                    sum += w * b;
                }
                *bar_input = sum;
            }
            bar_inputs[rows] = 0.0;
            Ok(())
        })
    }
}
