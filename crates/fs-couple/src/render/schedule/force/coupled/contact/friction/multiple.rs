//! Simultaneous prescribed- or contact-loaded friction on ONE mechanical network.
//!
//! Plain, contact-loaded and material-layer ports can use the end slip speed,
//! e_i = u_i - b_i^T v_end = e_free_i - sum_j Y_ij F_j, with Y_ij = b_i^T v(b_j)
//! the end mobility (MagentaBadger 8060). The line belongs to the bank: a series
//! drive, Mindlin contact or bound bow residual keeps every port on the
//! displacement line d_i = u_i dt - b_i^T delta_q = d_free_i - sum_j S_ij F_j.
//! Both maps include the coupled reactions. Port work uses F_i d_i, with
//! the endpoint film's difference F_i (d_i - dt e_i) declared separately
//! from constitutive dissipation.
//! An endpoint port's interior stuck step targets end slip -D_i, the actual
//! slip its stuck run has accumulated since the entry step, as the single port
//! does (MagentaBadger 8297).
//! Bounded nonlinear
//! coordinate sweeps reuse the original scalar stick/slip solver, then check
//! ALL laws on the same endpoint before publishing a single mechanical step.
//! No sequential voice advancement, averaged material law or delayed reaction.
//! Bound geometric storage wraps these same trials in the shared DG iteration;
//! normal and tangential laws, material reaction and total work must all agree.
//!
//! Normal loads are prescribed by default. Explicit contact bindings instead
//! use the simultaneously solved compliant reaction, including automatic release
//! on separation. Surface speeds remain prescribed; no bow-hair model is inferred.
//! Nonmonotone laws can have several
//! roots or fail to converge; order-independent/global convergence, continuous
//! no-slip and alias-free or experimentally validated sound are not claimed.

use super::*;
use super::super::{network_response, network_velocity_response};
use crate::modal_acoustic_time::ModalAcousticState;

/// Compliant obstacles in the same joint solve as prescribed or contact-loaded friction.
pub mod obstacles;

/// One normal-contact reaction driving the corresponding tangential law.
pub mod normal_load;

/// Reciprocal moving-surface attachments in the original mechanical network.
pub mod surfaces;

mod stretching;

/// A declared compliant drive: a massless series spring-dashpot between a
/// prescribed surface and the contact (Pitteroff & Woodhouse bow hair, M4.4).
pub mod compliant_drive;

/// Quasi-static response of modes omitted from fixed friction attachments.
mod residual;

/// Active-set rescue for a joint solve the Gauss-Seidel sweep cannot converge.
mod active_set;

/// Stateful material shear in the same mechanical and acoustic transaction.
pub mod layer;

/// Original source-bound Hertz--Mindlin microslip at fixed normal preload.
pub mod mindlin;

/// Smith & Woodhouse (2000) thermal rosin: a per-port temperature history and
/// a step-start Coulomb coefficient, advanced only on an accepted step.
pub mod rosin_thermal;

/// Bounded joint setup and nonlinear work, in addition to each port's limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiFrictionConfig {
    /// Total ports including the original port, in 1..=64.
    pub max_ports: usize,
    /// Complete nonlinear coordinate sweeps per physical sample, in 1..=128.
    pub max_sweeps: usize,
    /// Setup operations bounded by p*(n*(k+2)+(k+1)^2)+n*p^2, with n modes,
    /// k bilateral connections and p friction ports. Checked before allocation.
    pub max_setup_terms: usize,
}

/// A port's actual work, loss and law residual on the jointly accepted sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionPortFrame {
    /// Normal load used by this law [N]: prescribed or the SAME held contact
    /// reaction from this accepted step. Not the previous step's normal force.
    pub normal_force_n: f64,
    /// Applied signed traction [N].
    pub traction_n: f64,
    /// Actual surface-minus-attachment displacement over the step [m].
    pub slip_distance_m: f64,
    /// Actual end slip speed u - b^T v_end [m/s] when the bank uses the
    /// endpoint line. Displacement-line banks report `None`.
    pub end_slip_speed_m_s: Option<f64>,
    /// Work supplied by this prescribed moving surface, F*u*dt [J].
    pub drive_work_j: f64,
    /// Nonnegative dissipation [J]: dry sliding work or physical layer plastic loss.
    pub dissipation_j: f64,
    /// Signed work outside the constitutive balance [J]. An endpoint layer
    /// reports F*(d - dt*e); positive absorbs, negative injects.
    pub declared_slip_work_j: f64,
    /// Physical loss in this port's series-drive dashpot [J], separately from
    /// interface loss. Already included in `friction_dissipation_j`.
    pub series_drive_dissipation_j: f64,
    /// Actual signed kinetic force residual [N], zero on other branches.
    pub constitutive_residual_n: f64,
    /// Dry contact branch, or explicitly resolved elastic/plastic material shear.
    pub regime: ModalFrictionRegime,
    /// Root disclosure for an active dry port; `None` for a released contact
    /// or a stateful layer/microslip law with its own constitutive response.
    pub roots: Option<FrictionRoots>,
    /// Independent material-layer storage/loss, absent for unchanged dry ports.
    pub shear_layer: Option<layer::ShearLayerFrame>,
    /// Source-bound elastic microslip storage/history and irreversible heat.
    pub mindlin: Option<mindlin::MindlinFrame>,
}
impl Default for FrictionPortFrame {
    fn default() -> Self {
        Self { normal_force_n: 0.0, traction_n: 0.0, slip_distance_m: 0.0, end_slip_speed_m_s: None,
            drive_work_j: 0.0, dissipation_j: 0.0, declared_slip_work_j: 0.0, series_drive_dissipation_j: 0.0,
            constitutive_residual_n: 0.0, regime: ModalFrictionRegime::Released,
            roots: None, shear_layer: None, mindlin: None }
    }
}

/// One port's slip work over the accepted samples so far [J]: the stick
/// constraint's numerical dissipation as a render receipt declares it
/// (MagentaBadger 8297, 8306). A stuck step is an entry step when the port's
/// previous accepted step did not stick, and interior otherwise. Passivity is
/// the interior sum; positions 2 and 3 of a stuck run are kept beside it
/// because they precede the creep correction and may inject on their own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StickConstraintWork {
    /// Work supplied by the moving surface, F*u*dt [J].
    pub drive_j: f64,
    /// Declared slip work on stuck entry steps [J]; positive absorbs.
    pub entry_j: f64,
    /// Declared slip work on interior stuck steps [J]; positive absorbs.
    pub interior_j: f64,
    /// The part of `interior_j` on each stuck run's second step [J].
    pub pos2_j: f64,
    /// The part of `interior_j` on each stuck run's third step [J].
    pub pos3_j: f64,
    /// Declared slip work on sliding steps, F*d < 0 [J].
    pub sliding_j: f64,
}

/// One accepted clock and energy balance, not a sum of separately stepped voices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiFrictionFrame {
    /// Original network's one-based physical clock, including prior motion.
    pub sample: u64,
    /// Original modal or acceleration pressure observation [Pa].
    pub observer_pressure_pa: f64,
    /// Modal, bilateral-spring, material-memory and any bound nonlinear storage [J].
    pub network_energy_j: f64,
    /// Work of the supplied external modal forces [J].
    pub external_work_j: f64,
    /// Sum of the separately reported surface supplies [J].
    pub drive_work_j: f64,
    /// Original modal, bilateral-dashpot and material-relaxation loss [J].
    pub network_dissipation_j: f64,
    /// Sum of physical dry/layer losses and any series-drive dashpot loss [J].
    pub friction_dissipation_j: f64,
    /// Sum of the ports' signed declared slip work [J]; positive absorbs.
    pub declared_slip_work_j: f64,
    /// Reversible material shear-layer storage, separate from network storage [J].
    pub shear_layer_energy_j: f64,
    /// Reversible Hertz--Mindlin tangential storage, separate from layer/network [J].
    pub mindlin_energy_j: f64,
    /// Stored unilateral-contact potential, separate from network storage [J].
    pub obstacle_energy_j: f64,
    /// Nonadhesive loss at the optional compliant obstacles [J].
    pub obstacle_dissipation_j: f64,
    /// Work supplied by prescribed support translation and attachment motion [J]. This is
    /// separate from bow/surface work and is not counted as contact loss.
    pub obstacle_work_j: f64,
    /// Static storage of modes the network omits, under the obstacles' reactions,
    /// R G R / 2 [J]. Zero unless an obstacle residual compliance is bound. Beside
    /// a friction residual it includes the joint form's cross part -R G_sb F, so the
    /// omitted storage is this plus `friction_residual_energy_j`.
    pub obstacle_residual_energy_j: f64,
    /// Declared NUMERICAL loss of that quasi-static residual under step-held
    /// reactions, dR G dR / 2 >= 0 [J]; not a physical dissipation. Beside a
    /// friction residual it includes -dR G_sb dF; only the sum with
    /// `friction_residual_loss_j` is a nonnegative form.
    pub obstacle_residual_loss_j: f64,
    /// Static storage of omitted modes under the friction tractions, F G F / 2 [J].
    pub friction_residual_energy_j: f64,
    /// NUMERICAL loss of their step-held response, dF G dF / 2 [J]. This is
    /// separate from physical friction and material dissipation.
    pub friction_residual_loss_j: f64,
    /// Change of ALL storage + all losses + declared slip work - external and surface work [J].
    pub energy_residual_j: f64,
    /// Original network's energy allowance, scaled by absolute surface work.
    pub energy_tolerance_j: f64,
    /// Joint sweeps used; one for the exact original single-port path.
    pub sweeps: usize,
    /// Times the active-set rescue resolved a step the Gauss-Seidel sweep could
    /// not converge (frankensim-o7qbp). Zero on every step the sweep converges.
    pub active_set_rescues: usize,
    /// One when a stop's actual endpoint missed its unchanged tolerance and the
    /// step was solved again with headroom; zero on every step that passed first.
    pub obstacle_resolves: usize,
    /// One when a friction port's actual endpoint missed its unchanged tolerance
    /// and the step was solved again with headroom; zero on every step that passed first.
    pub port_resolves: usize,
    /// Jointly accepted nonlinear storage and reaction convergence, when bound.
    /// Refused trials leave this report and every port report unchanged.
    pub nonlinear: Option<super::nonlinear::NonlinearFrictionDiagnostics>,
    /// Original port first, then additional ports in their declared order.
    pub ports: Vec<FrictionPortFrame>,
}

struct Point {
    port: ModalFrictionPort,
    config: ModalFrictionConfig,
    column: Vec<f64>,
}

/// Original network and observer plus several jointly solved tangential ports.
/// A refused step retains the accepted state, observations and clock. Scratch
/// is discarded on retry; no warm-start history depends on rejected trials.
pub struct MultiFrictionModalSystem {
    core: FrictionModalSystem,
    points: Vec<Point>,
    config: MultiFrictionConfig,
    // Port maps, row-major: held displacement S_ij = b_i^T dq(b_j), and the
    // endpoint line Y_ij dt = b_i^T v(b_j) dt that plain ports stick on.
    compliance: Vec<f64>,
    endpoint: Vec<f64>,
    free_delta: Vec<f64>,
    free_slip: Vec<f64>,
    tractions: Vec<f64>,
    regimes: Vec<ModalFrictionRegime>,
    iterations: Vec<usize>,
    // McIntyre-Schumacher-Woodhouse branch per port: committed, staged by a
    // trial, and the per-port load line and disclosed roots scratch.
    branches: Vec<ContactBranch>,
    staged_branches: Vec<ContactBranch>,
    // The joint stick/slip partition the reaction iteration's held pass carries
    // from one trial to the next, for the rescue to try first. None otherwise.
    held_partition: Option<Vec<active_set::Branch>>,
    load_lines: Vec<Option<StribeckLoadLine>>,
    port_roots: Vec<Option<FrictionRoots>>,
    // Each endpoint port's actual slip since its stuck run's entry step [m],
    // committed and staged like the branches.
    creeps: Vec<f64>,
    staged_creeps: Vec<f64>,
    // The bank's line for this step, set at each step entry from what is bound.
    endpoint_line: bool,
    staged_ports: Vec<FrictionPortFrame>,
    frame: MultiFrictionFrame,
    accepted: bool,
    interfaces: Vec<Option<interface::DryFrictionBinding>>,
    // Per-call applicability maps only. The original held map still owns
    // integration/work; these true endpoint maps never become physical history.
    endpoint_controls: Option<Vec<surfaces::geometry::EndpointControls>>,
    obstacles: Option<obstacles::ObstacleSet>,
    contact_loads: Vec<Option<usize>>,
    // Optional massless series spring-dashpot drive per port (bow-hair
    // compliance, M4.4) and its staged stretch for the current trial.
    series_drives: Vec<Option<compliant_drive::SeriesCompliantDrive>>,
    staged_stretch: Vec<f64>,
    friction_residual: Option<residual::FrictionResidual>,
    // Constitutive candidates never replace accepted history until the complete
    // coupled network, all contacts and the energy ledger accept the step.
    shear_layers: Vec<Option<layer::MaterialShearLayer>>,
    mindlin_contacts: Vec<Option<mindlin::MaterialMindlinContact>>,
    // Pivot budget for the active-set rescue (frankensim-o7qbp). Set at
    // construction; a test may lower it to plant a budget-exhaustion negative.
    active_set_budget: usize,
    // Accepted steps solved again after a stop's actual-endpoint miss.
    obstacle_resolves: usize,
    // The same for a friction port: whether the last staging refused at a port's
    // actual endpoint (reading clears it), whether this trial is the re-solve with
    // headroom, and the accepted steps that needed it.
    port_endpoint_missed: bool,
    port_headroom: bool,
    port_resolves: usize,
    // Set only during the reaction iteration's last pass (`stage_trial`): the sweep
    // then runs past its first passing sweep until a sweep changes no traction.
    sweep_to_rest: bool,
    // Test only: slip offsets [m] added to the next staged ports' constitutive slip
    // (one per port checked, popped from the back), to plant an endpoint miss.
    #[cfg(test)]
    staging_slip_nudges: Vec<f64>,
    // Each port's accepted slip work by its step's place in a stuck run, and
    // the length of the run its last accepted step belongs to (0: not stuck).
    stick_work: Vec<StickConstraintWork>,
    stuck_runs: Vec<usize>,
}
impl FrictionModalSystem {
    /// Add prescribed friction contacts without resetting the original network.
    /// Existing body/cavity vibration, clock, pressure weights, nonlinear storage
    /// and material bindings stay intact. New ports start with dry laws and no
    /// storage; material shear layers can be explicitly bound before playback.
    /// Empty additions use the original single-port step exactly.
    ///
    /// # Errors
    /// Invalid ports/laws, unrepresentable response, setup limits or cancellation.
    pub fn with_additional_ports(self, additional: Vec<(ModalFrictionPort, ModalFrictionConfig)>,
        config: MultiFrictionConfig, gate: &CancelGate) -> Result<MultiFrictionModalSystem, ModalFrictionError>
    {
        MultiFrictionModalSystem::from_single(self, additional, config, gate)
    }
}
impl MultiFrictionModalSystem {
    /// Same original linear network with all dry bows released. Bound normal
    /// contacts, material shear layers and compliant-drive storage refuse;
    /// this read-only AC solve does not invent their operating-point tangent.
    pub fn released_harmonic_response(
        &self, omega_rad_s: f64, force: &[fs_math::c64::C64],
        maximum_work: usize, gate: &CancelGate,
    ) -> Result<super::harmonic::ReleasedHarmonicResponse, ModalFrictionError> {
        self.admit_released_harmonic(gate)?;
        self.core.released_harmonic_response(omega_rad_s, force, maximum_work, gate)
    }

    /// Independent load cases on the same admitted released-contact network,
    /// sharing its original harmonic factorization and preserving RHS order.
    pub fn released_harmonic_responses(
        &self, omega_rad_s: f64, forces: &[&[fs_math::c64::C64]],
        maximum_work: usize, gate: &CancelGate,
    ) -> Result<Vec<super::harmonic::ReleasedHarmonicResponse>, ModalFrictionError> {
        self.admit_released_harmonic(gate)?;
        self.core.released_harmonic_responses(omega_rad_s, forces, maximum_work, gate)
    }

    fn admit_released_harmonic(&self, gate: &CancelGate) -> Result<(), ModalFrictionError> {
        poll(Some(gate))?;
        if self.obstacles.is_some()
            || self.contact_loads.iter().any(Option::is_some)
            || self.series_drives.iter().any(Option::is_some)
            || self.shear_layers.iter().any(Option::is_some)
            || self.mindlin_contacts.iter().any(Option::is_some)
        {
            return Err(invalid(
                "released harmonic response requires no bound normal contact, shear layer or compliant drive",
            ).into());
        }
        Ok(())
    }

    fn from_single(core: FrictionModalSystem, additional: Vec<(ModalFrictionPort, ModalFrictionConfig)>,
        config: MultiFrictionConfig, gate: &CancelGate) -> Result<Self, ModalFrictionError>
    {
        poll(Some(gate))?;
        if core.adhesive.is_some() {
            return Err(invalid("simultaneous dry ports cannot discard a retained adhesive patch").into());
        }
        let p = additional.len().checked_add(1).ok_or_else(|| invalid("friction port count overflow"))?;
        if !(1..=64).contains(&config.max_ports) || p > config.max_ports
            || !(1..=128).contains(&config.max_sweeps) {
            return Err(invalid("simultaneous friction needs bounded nonempty port and sweep counts").into());
        }
        let n = core.mode_count();
        let k = core.network.columns.len();
        let terms = k.checked_add(1).and_then(|v| v.checked_mul(v))
            .and_then(|square| k.checked_add(2).and_then(|v| n.checked_mul(v))
                .and_then(|v| v.checked_add(square)))
            .and_then(|v| v.checked_mul(p))
            .and_then(|v| n.checked_mul(p*p).and_then(|w| v.checked_add(w)))
            .ok_or_else(|| invalid("simultaneous friction setup count overflow"))?;
        if terms > config.max_setup_terms {
            return Err(invalid("simultaneous friction exceeds max_setup_terms").into());
        }
        let mut points = Vec::with_capacity(p);
        points.push(Point { port: core.port.clone(), config: core.config, column: core.column.clone() });
        for (port, config) in additional {
            poll(Some(gate))?;
            let column = scalar::admit_port(&core.network, &port, config)?;
            points.push(Point { port, config, column });
        }
        let columns: Vec<&[f64]> = points.iter().map(|point| point.column.as_slice()).collect();
        // Analysis keeps its ports but never consumes either held-step map.
        let (compliance, endpoint) = if core.network.is_harmonic_only() {
            (vec![0.0; p*p], vec![0.0; p*p])
        } else {
            port_maps(&core.network, &columns, gate,
                "each friction port needs positive network compliance and endpoint mobility")?
        };
        poll(Some(gate))?;
        let mut branches = vec![ContactBranch::Fresh; p];
        branches[0] = core.branch;
        Ok(Self { core, points, config, compliance, endpoint, free_delta: vec![0.0; n],
            free_slip: vec![0.0; p], tractions: vec![0.0; p],
            regimes: vec![ModalFrictionRegime::Released; p], iterations: vec![0; p],
            staged_branches: branches.clone(), branches, held_partition: None,
            load_lines: vec![None; p], port_roots: vec![None; p],
            creeps: vec![0.0; p], staged_creeps: vec![0.0; p],
            staged_ports: vec![FrictionPortFrame::default(); p],
            frame: MultiFrictionFrame { ports: vec![FrictionPortFrame::default(); p], ..MultiFrictionFrame::default() },
            accepted: false, interfaces: vec![None; p-1], endpoint_controls: None,
            obstacles: None, contact_loads: vec![None; p],
            series_drives: vec![None; p], staged_stretch: vec![0.0; p],
            friction_residual: None, endpoint_line: true,
            shear_layers: vec![None; p], mindlin_contacts: vec![None; p],
            active_set_budget: 4 * p + 16, obstacle_resolves: 0,
            port_endpoint_missed: false, port_headroom: false, port_resolves: 0,
            sweep_to_rest: false,
            #[cfg(test)] staging_slip_nudges: Vec::new(),
            stick_work: vec![StickConstraintWork::default(); p], stuck_runs: vec![0; p] })
    }
    /// Accepted steps whose stop missed at its actual endpoint and was solved
    /// again with headroom, then passed the unchanged tolerance.
    #[must_use] pub fn obstacle_resolves(&self) -> usize { self.obstacle_resolves }
    /// Accepted steps whose friction port missed at its actual endpoint and was
    /// solved again with headroom, then passed the unchanged tolerance.
    #[must_use] pub fn port_resolves(&self) -> usize { self.port_resolves }
    /// Each port's slip work over the accepted samples, in port order.
    #[must_use] pub fn stick_constraint_work(&self) -> &[StickConstraintWork] { &self.stick_work }
    /// Accepted components in their original basis and order.
    #[must_use] pub fn components(&self) -> &[ModalAcousticTimeModel] { self.core.components() }
    /// Original constitutive parameters, retained through the joint friction solve.
    #[must_use]
    pub fn material_relaxation_branches(&self) -> &[fs_phs::RelaxationBranch] {
        self.core.material_relaxation_branches()
    }
    /// Accepted first-order material history, with no mutable admission bypass.
    #[must_use]
    pub fn material_memory(&self) -> &[f64] { self.core.material_memory() }
    /// Accepted nonlinear constitutive histories, in original binding order.
    pub fn nonlinear_material_memory(&self) -> Vec<&[f64]> {self.core.nonlinear_material_memory()}
    /// Retain the common constitutive state after contact/static preparation.
    /// Contact maps and their response matrices are unchanged by this binding.
    pub fn with_mapped_material_histories(mut self,
        bindings:Vec<super::nonlinear::history::MappedModalHistoryBinding>,
        maximum_states:usize,gate:&CancelGate) -> Result<Self,ModalFrictionError> {
        if self.friction_residual.is_some() && !bindings.is_empty() {
            return Err(invalid("friction residual compliance does not include nonlinear material storage").into());
        }
        self.core=self.core.with_mapped_material_histories(bindings,maximum_states,gate)?;
        Ok(self)
    }
    /// Source admission reads the unchanged original mechanical basis.
    pub(crate) fn original_core(&self) -> &FrictionModalSystem {&self.core}
    /// Work required to observe an original range of accepted material arms.
    pub fn material_relaxation_observation_work(&self, branches: core::ops::Range<usize>)
        -> Result<usize, ModalCouplingError>
    {
        self.core.material_relaxation_observation_work(branches)
    }
    /// Accepted arm storage and instantaneous power after the joint solve.
    pub fn material_relaxation_observation(&self, branches: core::ops::Range<usize>,
        maximum_work: usize, gate: &CancelGate)
        -> Result<MaterialRelaxationObservation, ModalCouplingError>
    {
        self.core.material_relaxation_observation(branches, maximum_work, gate)
    }
    /// Last accepted linear account, including independent material storage/loss.
    #[must_use]
    pub fn coupled_frame(&self) -> Option<&super::super::super::CoupledModalFrame> {
        self.core.coupled_frame()
    }
    /// External modal-force dimension.
    #[must_use] pub fn mode_count(&self) -> usize { self.core.mode_count() }
    /// The shared linear network's admitted stiffness bound [rad/s]; contacts are not in it.
    #[must_use] pub fn linear_frequency_upper_bound_rad_s(&self) -> f64 { self.core.linear_frequency_upper_bound_rad_s() }
    /// Whether the shared network's loss sweep and storage run by rows.
    #[must_use]
    pub const fn sums_by_rows(&self) -> bool {
        self.core.sums_by_rows()
    }
    /// The rows the shared network's prepared product computes.
    #[must_use]
    pub fn prepared_product_rows(&self) -> Option<usize> {
        self.core.prepared_product_rows()
    }
    /// Original shared mechanical period [s].
    #[must_use] pub fn sample_period_s(&self) -> f64 { self.core.sample_period_s() }
    /// Preserved original accepted sample clock.
    #[must_use] pub fn samples_rendered(&self) -> u64 { self.core.samples_rendered() }
    /// All prescribed-load friction ports, including released contacts.
    #[must_use] pub fn port_count(&self) -> usize { self.points.len() }
    /// Original geometry and dry construction law, with no mutable admission bypass.
    /// An explicit material_shear_layer replaces that port's active dry mechanism.
    #[must_use] pub fn port(&self, index: usize) -> Option<&ModalFrictionPort> { self.points.get(index).map(|p| &p.port) }
    /// Complete retained map of one port, `b_left - b_right + b_correction`: the
    /// displacement and force map the joint solve uses. `port` keeps the participants.
    #[must_use] pub fn friction_port_column(&self, index: usize) -> Option<&[f64]> { self.points.get(index).map(|p| p.column.as_slice()) }
    /// Actual modal, bilateral, material, series-drive and obstacle stored energy [J].
    pub fn total_energy_j(&self) -> Result<f64, ModalCouplingError> {
        let network = self.core.total_energy_j()?;
        let network = if self.shear_layers.iter().any(Option::is_some) {
            finite(network + self.shear_layers.iter().flatten().map(layer::MaterialShearLayer::energy_j).sum::<f64>())?
        } else { network };
        let network = if self.mindlin_contacts.iter().any(Option::is_some) {
            finite(network + self.mindlin_contacts.iter().flatten().map(mindlin::MaterialMindlinContact::energy_j).sum::<f64>())?
        } else { network };
        let hair: f64 = self.series_drives.iter().flatten()
            .map(|drive| drive.spring_energy_j(drive.stretch_m())).sum();
        let network = match &self.friction_residual {
            Some(residual) => finite(network + residual.energy_j()?)?,
            None => network,
        };
        match &self.obstacles {
            Some(obstacles) => finite(network + obstacles.energy(self.components())? + hair),
            None => finite(network + hair),
        }
    }
    /// Attach a massless series spring-dashpot drive to one or more ports: the
    /// declared compliant drive of M4.4 (bow hair). Each binding is `(port,
    /// stiffness_n_m, damping_kg_s)`; the drive begins relaxed. Bind the
    /// complete set once before playback. Other ports keep the rigid prescribed
    /// drive. The series element enters the same joint load line, free slip and
    /// energy ledger as every other reaction.
    ///
    /// # Errors
    /// A sample already rendered, a rebind, an unknown port, or non-physical
    /// stiffness/damping.
    pub fn with_series_compliant_drives(mut self, drives: Vec<(usize, f64, f64)>, gate: &CancelGate)
        -> Result<Self, ModalFrictionError>
    {
        poll(Some(gate))?;
        if drives.is_empty() { return Ok(self); }
        if self.samples_rendered() != 0 || self.series_drives.iter().any(Option::is_some) {
            return Err(invalid("series compliant drives need one complete binding before playback").into());
        }
        for (port, stiffness_n_m, damping_kg_s) in drives {
            poll(Some(gate))?;
            if port >= self.series_drives.len() || self.series_drives[port].is_some() {
                return Err(invalid("one series compliant drive per actual friction port").into());
            }
            self.series_drives[port] = Some(compliant_drive::SeriesCompliantDrive::new(stiffness_n_m, damping_kg_s)?);
        }
        Ok(self)
    }

    /// Replace one component's modal state before playback, for example to
    /// begin a string from a known Helmholtz motion. The component's model and
    /// its staging candidate are both set through the modal model's own restart
    /// seam, which checks the basis and the displacement/velocity/energy
    /// budgets; `prepare_prediction` re-derives the network's cached positions
    /// from the models on the next step, so no other cache needs touching. The
    /// shared clock is unchanged and any later contact history starts fresh.
    /// Bound material and nonlinear domains admit the complete staged state,
    /// including actual velocities, before the replacement becomes accepted.
    ///
    /// # Errors
    /// A sample already rendered, an unknown component, or a state that the
    /// modal basis, budgets or bound constitutive domains reject.
    pub fn restore_component_states(&mut self, component: usize, states: &[ModalAcousticState])
        -> Result<(), ModalFrictionError>
    {
        if self.samples_rendered() != 0 {
            return Err(invalid("restore component states before any sample is rendered").into());
        }
        let network = &mut self.core.network;
        let nonlinear = &mut self.core.nonlinear;
        if component >= network.models.len() {
            return Err(invalid("restore names a component outside the coupled network").into());
        }
        if !network.plane_stress_material_points.is_empty() || nonlinear.is_some() {
            // A cold restart is still a physical source-domain change. Stage
            // the complete accepted prefix before exposing this replacement.
            network.candidates.clone_from(&network.models);
            network.candidate_material_memory.clone_from(&network.material_memory);
            network.candidates[component].restore_states(states)
                .map_err(|source|ModalCouplingError::Component {component,source})?;
            network.validate_staged_material_points(None)?;
            if let Some(state) = nonlinear {
                state.validate_restored_states(&network.candidates, &network.material_memory)?;
            }
            // Publication copies the already admitted model, with no fallible
            // restart or constitutive query after accepted state changes.
            network.models[component].clone_from(&network.candidates[component]);
            return Ok(());
        }
        network.models[component].restore_states(states)
            .map_err(|source| ModalCouplingError::Component { component, source })?;
        network.candidates[component].restore_states(states)
            .map_err(|source| ModalCouplingError::Component { component, source })?;
        Ok(())
    }

    /// Settle the complete network with every driven friction port released.
    /// Independent normal obstacles remain present: their activity and reactions
    /// are solved by the original contact-equilibrium owner, not the dynamic
    /// compliance matrix. Original per-obstacle limits, joint sweep count and
    /// obstacle setup budget apply. Dashpots carry no static load.
    ///
    /// Bound nonlinear storage and normal contacts share one conservative
    /// equilibrium objective and the original nonlinear force/iteration limits.
    /// Stationary contact gradients carry no dynamic dashpot force. Original
    /// normal source domains and force/penetration limits apply to the result.
    /// Refuses after any sample or nonzero initial vibration; all sources,
    /// observers and clocks survive. No fallible work follows state publication.
    /// Returns initial storage INCLUDING obstacles, not prior actuator work.
    pub fn initialize_released_equilibrium(&mut self, external: &[f64], gate: &CancelGate)
        -> Result<f64, ModalFrictionError>
    {
        if self.shear_layers.iter().any(Option::is_some) || self.mindlin_contacts.iter().any(Option::is_some) {
            return Err(invalid("released static preload cannot discard retained material-layer shear").into());
        }
        if let Some(state) = &mut self.core.nonlinear {
            let (report, settled) = state.initialize_equilibrium(&mut self.core.network, external,
                self.obstacles.as_ref().map(|obstacles| (obstacles, self.config.max_sweeps)), gate)?;
            let energy = report.total_energy_j;
            state.preload = Some(report);
            // The omitted modes hold the settled reactions' deflection into the first step.
            if let Some(obstacles) = &mut self.obstacles { obstacles.hold_static_reactions(&settled); }
            return Ok(energy);
        }
        if let Some(obstacles) = &mut self.obstacles {
            return obstacles.initialize_equilibrium(&mut self.core.network, external,
                self.config.max_sweeps, gate).map_err(Into::into);
        }
        self.core.initialize_released_equilibrium(external, gate)
    }
    /// Accepted nonlinear initialization on this same mechanical owner. The
    /// initial storage is not a reconstructed pre-window actuator work.
    pub fn nonlinear_preload_diagnostics(&self) -> Option<&super::nonlinear::NonlinearPreloadDiagnostics> {
        self.core.nonlinear_preload_diagnostics()
    }
    /// Last joint report; absent until this wrapper accepts a sample.
    #[must_use] pub fn last_frame(&self) -> Option<&MultiFrictionFrame> { self.accepted.then_some(&self.frame) }
    /// Existing acceleration-to-pressure coefficients, if any, unchanged.
    #[must_use] pub fn acceleration_pressure_weights(&self) -> Option<&[f64]> { self.core.acceleration_pressure_weights() }
    /// Advance every contact and body on the same physical sample.
    pub fn step(&mut self, external: &[f64], drives: &[FrictionDrive]) -> Result<&MultiFrictionFrame, ModalFrictionError> {
        self.step_inner(external, drives, None, None, None)
    }
    /// Same transaction, with polls during prediction, sweeps and publication.
    pub fn step_under_gate(&mut self, external: &[f64], drives: &[FrictionDrive], gate: &CancelGate)
        -> Result<&MultiFrictionFrame, ModalFrictionError> { self.step_inner(external, drives, None, None, Some(gate)) }

    fn step_inner(&mut self, external: &[f64], drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, obstacle_geometry: Option<&[obstacles::geometry::ObstacleGeometry]>,
        gate: Option<&CancelGate>)
        -> Result<&MultiFrictionFrame, ModalFrictionError>
    {
        self.step_with_patch_geometry_inner(external, drives, obstacle_offsets, obstacle_geometry, false, gate)
    }

    // Only the complete normal/tangent geometry entry point may transport a
    // contact-loaded patch. Ordinary normal motion must not detach its tangent.
    fn step_with_patch_geometry_inner(&mut self, external: &[f64], drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, obstacle_geometry: Option<&[obstacles::geometry::ObstacleGeometry]>,
        contact_patch_motion: bool, gate: Option<&CancelGate>)
        -> Result<&MultiFrictionFrame, ModalFrictionError>
    {
        if (0..self.port_count()).any(|port|
            self.interface(port).is_some_and(|source| source.temperature_source().is_some())) {
            return Err(invalid("temperature-dependent friction requires its finite-heat transaction").into());
        }
        self.prepare_step(drives, obstacle_offsets, obstacle_geometry, contact_patch_motion, gate)?;
        let p = self.points.len();
        if p == 1 && self.obstacles.is_none() && self.series_drives.iter().all(Option::is_none)
            && self.shear_layers.iter().all(Option::is_none) && self.endpoint_controls.is_none()
            && self.mindlin_contacts.iter().all(Option::is_none)
            && self.friction_residual.is_none() {
            let f = *self.core.step_inner(external, drives[0], gate)?;
            // A later endpoint-bound step uses the joint owner. Preserve the
            // same accepted nonmonotone contact branch, and the stuck run's
            // slip since entry, across both routes.
            self.branches[0] = self.core.branch;
            self.creeps[0] = self.core.creep_m;
            let port = FrictionPortFrame { normal_force_n: drives[0].normal_force_n, traction_n: f.traction_n, slip_distance_m: f.slip_distance_m,
                end_slip_speed_m_s: Some(f.end_slip_speed_m_s),
                drive_work_j: f.drive_work_j, dissipation_j: f.friction_dissipation_j,
                declared_slip_work_j: f.declared_slip_work_j, series_drive_dissipation_j: 0.0,
                constitutive_residual_n: f.constitutive_residual_n, regime: f.regime, roots: f.roots,
                shear_layer: None, mindlin: None };
            book_stick_work(&mut self.stick_work, &mut self.stuck_runs, std::slice::from_ref(&port));
            self.frame.ports[0] = port;
            self.frame.sample = f.sample; self.frame.observer_pressure_pa = f.observer_pressure_pa;
            self.frame.network_energy_j = f.network_energy_j; self.frame.external_work_j = f.external_work_j;
            self.frame.drive_work_j = f.drive_work_j; self.frame.network_dissipation_j = f.network_dissipation_j;
            self.frame.friction_dissipation_j = f.friction_dissipation_j;
            self.frame.declared_slip_work_j = f.declared_slip_work_j;
            self.frame.energy_residual_j = f.energy_residual_j; self.frame.energy_tolerance_j = f.energy_tolerance_j;
            self.frame.nonlinear = self.core.nonlinear_frame().copied().map(|f| f.diagnostics());
            self.frame.sweeps = 1; self.accepted = true;
            return Ok(&self.frame);
        }
        let accepted = self.stage_constitutive(external, drives, obstacle_offsets, gate)?;
        self.validate_obstacle_sources(gate)?;
        poll(gate)?;
        Ok(self.publish_step(accepted))
    }

    // Both ordinary playback and thermal coefficient trials stage the same
    // complete constitutive owner. Neither caller may bypass its exclusions or
    // replace nonlinear string storage with a linear-only mechanical trial.
    fn stage_constitutive(&mut self, external: &[f64], drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, gate: Option<&CancelGate>)
        -> Result<MultiFrictionFrame, ModalFrictionError> {
        self.core.network.require_time_domain()?;
        if self.core.has_nonlinear_potentials() {
            self.stage_with_nonlinear(external, drives, obstacle_offsets, gate)
        } else { self.stage_multiple(external, drives, obstacle_offsets, gate) }
    }

    // Shared by the ordinary step and the closed layer/enthalpy transaction.
    // Preparation changes only scratch, never accepted physical history.
    fn prepare_step(&mut self, drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, obstacle_geometry: Option<&[obstacles::geometry::ObstacleGeometry]>,
        contact_patch_motion: bool, gate: Option<&CancelGate>) -> Result<(), ModalFrictionError> {
        if let Some(state) = &mut self.core.nonlinear { state.discard_staged_history_heat(); }
        poll(gate)?;
        self.endpoint_line = self.series_drives.iter().all(Option::is_none)
            && self.mindlin_contacts.iter().all(Option::is_none) && self.friction_residual.is_none();
        if self.friction_residual.is_some() { self.admit_friction_residual()?; }
        if let Some(offsets) = obstacle_offsets {
            let obstacles = self.obstacles.as_ref()
                .ok_or_else(|| invalid("normal motion requires attached obstacles"))?;
            obstacles.check_motion(offsets, self.sample_period_s())?;
        }
        let p = self.points.len();
        if drives.len() != p || drives.iter().any(|d| !d.speed_m_s.is_finite()
            || !d.normal_force_n.is_finite() || d.normal_force_n < 0.0) {
            return Err(invalid("simultaneous friction requires one finite speed and nonnegative load per port").into());
        }
        self.validate_contact_normal_drives(drives)?;
        if obstacle_geometry.is_some() && self.obstacles.is_none() {
            return Err(invalid("attachment motion requires attached obstacles").into());
        }
        if let Some(obstacles) = &mut self.obstacles {
            // Geometry is fixed for every inner friction/contact and outer DG
            // trial of THIS sample. Accepted columns remain unchanged until
            // the complete mechanical transaction publishes.
            obstacles.prepare_geometry(&self.core.network, &self.points,
                &self.contact_loads, obstacle_geometry, contact_patch_motion, gate)?;
        }
        Ok(())
    }

    // Source admission follows all numerical trials, before any publication.
    // The thermal transaction calls this only at its final accepted endpoint.
    fn validate_obstacle_sources(&self, gate: Option<&CancelGate>) -> Result<(), ModalFrictionError> {
        self.core.network.validate_staged_material_points(gate)?;
        if let Some(obstacles) = &self.obstacles {
            obstacles.validate_sources(&self.core.network.candidates, self.sample_period_s(), gate)?;
        }
        Ok(())
    }

    // No fallible work may follow this common physical publication boundary.
    fn publish_step(&mut self, mut accepted: MultiFrictionFrame) -> &MultiFrictionFrame {
        self.core.network.staged_frame.observer_pressure_pa = accepted.observer_pressure_pa;
        self.core.network.publish_staged();
        if accepted.nonlinear.is_some() {
            if let Some(state)=&mut self.core.nonlinear {state.publish_histories();}
        }
        self.branches.copy_from_slice(&self.staged_branches);
        self.creeps.copy_from_slice(&self.staged_creeps);
        self.core.branch = self.branches[0];
        // The single-port route continues this stuck run, or starts a new one, from here.
        self.core.creep_m = self.creeps[0];
        self.core.stuck = self.staged_ports[0].regime == ModalFrictionRegime::Sticking;
        for (drive, &stretch) in self.series_drives.iter_mut().zip(&self.staged_stretch) {
            if let Some(drive) = drive { drive.commit(stretch); }
        }
        if let Some(residual) = &mut self.friction_residual { residual.publish(&self.tractions); }
        for layer in self.shear_layers.iter_mut().flatten() { layer.publish(); }
        for contact in self.mindlin_contacts.iter_mut().flatten() { contact.publish(); }
        if let Some(obstacles) = &mut self.obstacles { obstacles.publish(); }
        self.obstacle_resolves += accepted.obstacle_resolves;
        self.port_resolves += accepted.port_resolves;
        book_stick_work(&mut self.stick_work, &mut self.stuck_runs, &self.staged_ports);
        // Reuse the accepted port allocation through repeated constitutive
        // trials. No fallible work follows mechanical publication.
        std::mem::swap(&mut accepted.ports, &mut self.frame.ports);
        accepted.ports.copy_from_slice(&self.staged_ports);
        self.frame = accepted;
        self.accepted = true;
        &self.frame
    }

    // Port i's row of the bank's line: how every port's held force moves its slip.
    fn line(&self, i: usize) -> &[f64] {
        let p = self.points.len();
        if self.endpoint_line { &self.endpoint[i*p..(i+1)*p] } else { &self.compliance[i*p..(i+1)*p] }
    }
    // Port i's line is measured from its target: end slip -D_i on an interior
    // stuck step of an endpoint bank (the accepted step before it stuck), zero
    // otherwise. Sliding sees the same line.
    fn creep(&self, i: usize) -> f64 {
        let held = self.accepted && self.frame.ports[i].regime == ModalFrictionRegime::Sticking;
        if held && self.endpoint_line { self.creeps[i] } else { 0.0 }
    }

    // Every dry port takes the branch-continuation owner on its own held-force
    // load line, keeping the branch it occupies across the joint sweep. The
    // branch commits only when the step publishes. Released ports keep their
    // original zero-force path; stateful shear and microslip have their own laws.
    fn solve_point(&mut self, i: usize, free: f64, normal: f64, gate: Option<&CancelGate>)
        -> Result<(f64, ModalFrictionRegime, usize, Option<FrictionRoots>), ModalFrictionError>
    {
        let law = self.points[i].port.law.clone();
        let config = self.points[i].config;
        let dt = self.sample_period_s();
        let mut compliance = self.friction_compliance(i, i)?;
        if let Some(drive) = self.series_drives[i] {
            compliance = finite(compliance + drive.series_compliance_m_n(dt))?;
        }
        if let Some(layer) = &self.shear_layers[i] {
            poll(gate)?;
            self.staged_branches[i] = ContactBranch::Fresh;
            return layer.solve(free, compliance, normal, dt, config);
        }
        if let Some(contact) = &self.mindlin_contacts[i] {
            poll(gate)?;
            self.staged_branches[i] = ContactBranch::Fresh;
            return contact.solve(free, compliance, normal, dt, config);
        }
        if normal == 0.0 {
            self.staged_branches[i] = ContactBranch::Fresh;
            let (force, regime, iterations) = scalar::solve(&law, config, compliance, dt, free, normal, gate)?;
            return Ok((force, regime, iterations, None));
        }
        poll(gate)?;
        let mobility = finite(compliance/dt)?;
        let refusal = |error: ImplicitFrictionError<TriboError>| -> ModalFrictionError { match error {
            ImplicitFrictionError::Constitutive(cause) => cause.into(),
            ImplicitFrictionError::InvalidInput(what) => invalid(what).into(),
            ImplicitFrictionError::NonDissipative => invalid("set-valued friction would drive relative slip").into(),
            ImplicitFrictionError::NoConvergence => invalid("set-valued friction root did not resolve within max_iterations").into(),
        }};
        if !self.load_lines[i].as_ref().is_some_and(|line| line.matches(normal, mobility)) {
            self.load_lines[i] = Some(StribeckLoadLine::new(&law, normal, mobility).map_err(refusal)?);
        }
        let line = self.load_lines[i].as_ref().ok_or_else(|| invalid("missing set-valued load line"))?;
        let (step, iterations) = line.step_within(finite(free/dt)?, self.branches[i], config.max_iterations)
            .map_err(refusal)?;
        self.staged_branches[i] = step.branch;
        let regime = if step.branch == ContactBranch::Stuck {
            ModalFrictionRegime::Sticking
        } else {
            ModalFrictionRegime::Sliding
        };
        Ok((step.traction_n, regime, iterations, Some(FrictionRoots { found: step.roots, selected: step.selected })))
    }

    /// Override the active-set pivot budget (frankensim-o7qbp). For tests that
    /// plant a budget-exhaustion negative; production uses the construction default.
    pub fn force_active_set_budget(&mut self, budget: usize) { self.active_set_budget = budget; }

    /// Active-set rescue for a step the Gauss-Seidel sweep cannot converge
    /// (frankensim-o7qbp). Builds the effective load line (the bank's line rows,
    /// plus each port's series/hair compliance on the diagonal; free slip plus each
    /// port's stored-stretch shift), solves a consistent stick/slip partition
    /// directly, and on success overwrites the held tractions and regimes with it.
    ///
    /// A material shear layer or a Mindlin contact on any port makes the rescue
    /// decline, and the caller refuses with the sweep's own last failure as the
    /// decline's cause. A stop bank with exactly no coupling to the ports (every
    /// `nt`, `tn` and `tn_end` entry zero) is rescued on the plain line; the stops'
    /// own check then runs on the rescued tractions before anything is adopted, and
    /// a refusal there is named as the stops'. A contact-loaded port on such a bank
    /// takes its stop's reaction as a constant normal load.
    ///
    /// A stop bank with any coupling (MagentaBadger 12431) takes the condensed
    /// line: `coupled_stop_rescue`.
    fn active_set_rescue(&mut self, drives: &[FrictionDrive], gate: Option<&CancelGate>,
        cause: ModalFrictionError) -> Result<(), ModalFrictionError>
    {
        let p = self.points.len();
        let coupled_stop = self.obstacles.as_ref().is_some_and(|stops| !stops.friction_decoupled());
        if self.shear_layers.iter().any(Option::is_some) || self.mindlin_contacts.iter().any(Option::is_some) {
            // Not attempted: the active-set model has no shear layer or Mindlin
            // law. Name it a decline that carries the Gauss-Seidel failure.
            return Err(ModalFrictionError::ActiveSetDeclined { cause: Box::new(cause) });
        }
        let dt = self.sample_period_s();
        let mut a = Vec::with_capacity(p*p);
        for i in 0..p { for j in 0..p { a.push(self.friction_compliance(i, j)?); } }
        let mut f = vec![0.0; p];
        let mut normal = vec![0.0; p];
        for i in 0..p {
            if let Some(series) = self.series_drives[i] {
                a[i*p+i] = finite(a[i*p+i] + series.series_compliance_m_n(dt))?;
                f[i] = finite(self.free_slip[i] + series.free_slip_shift_m(dt))?;
            } else {
                f[i] = self.free_slip[i];
            }
            normal[i] = self.contact_loaded_drive(i, drives[i])?.normal_force_n;
        }
        let laws: Vec<FrictionLaw> = (0..p).map(|i| self.points[i].port.law.clone()).collect();
        let lawrefs: Vec<&FrictionLaw> = laws.iter().collect();
        if coupled_stop {
            return self.coupled_stop_rescue(&a, &f, &normal, &lawrefs, drives, gate);
        }
        let seed = self.regimes.clone();
        // The previous accepted step's branches, for the hysteresis rule of the
        // rescue's last resort. A sliding port keeps its traction's direction.
        // Any other port, and every port before the first accepted step, counts
        // as stuck.
        let previous: Vec<active_set::Branch> = (0..p)
            .map(|i| match self.frame.ports.get(i) {
                Some(port) if self.accepted && port.regime == ModalFrictionRegime::Sliding && port.traction_n > 0.0 => {
                    active_set::Branch::SlidePos
                }
                Some(port) if self.accepted && port.regime == ModalFrictionRegime::Sliding && port.traction_n < 0.0 => {
                    active_set::Branch::SlideNeg
                }
                _ => active_set::Branch::Stuck,
            })
            .collect();
        // In the reaction iteration's held pass, the partition the previous
        // trial resolved goes first while it still holds a consistent state,
        // provided a nonzero active-set budget was granted.
        let held = match &self.held_partition {
            Some(held) if self.active_set_budget > 0 => {
                active_set::held_partition(&a, &f, &normal, &lawrefs, dt, held)?
            }
            _ => None,
        };
        let resolution = match held {
            Some((tractions, regimes)) => active_set::Resolution::Solved(tractions, regimes),
            None => active_set::solve_active_set_with_hysteresis(&a, &f, &normal, &lawrefs, dt, &seed, &previous,
                self.active_set_budget)?,
        };
        match resolution {
            active_set::Resolution::Solved(tractions, regimes) => {
                poll(gate)?;
                if let Some(stops) = &self.obstacles {
                    // Checked on the rescued tractions, not assumed from the sweep.
                    if let Err(error) = stops.check_prediction(&tractions, dt, None) {
                        return Err(ModalFrictionError::ActiveSetRefusedByStops { cause: Box::new(error.into()) });
                    }
                }
                self.tractions.copy_from_slice(&tractions);
                self.regimes.copy_from_slice(&regimes);
                for b in &mut self.staged_branches { *b = ContactBranch::Fresh; }
                Ok(())
            }
            active_set::Resolution::Exhausted { pivots, last_set, worst } => {
                Err(ModalFrictionError::ActiveSetExhausted {
                    pivots,
                    budget: self.active_set_budget,
                    last_active_set: last_set,
                    worst_port: worst.port,
                    worst_condition: worst.condition,
                    worst_size: worst.size,
                })
            }
        }
    }

    /// The rescue on a bank whose stops are coupled to its ports (MagentaBadger
    /// 12431, Proposal A). The stops are condensed out of the line
    /// (`ObstacleSet::condensed`): each traction trial solves the stops' own
    /// reactions at those tractions, so slips and contact-loaded normal loads
    /// move with the tractions, and the walk is the plain one on that line.
    ///
    /// On a consistent partition the step adopts the tractions, the regimes AND
    /// the stops' reactions at those tractions; the plain rescue keeps the sweep's
    /// reactions, which is why a coupled bank used to decline. The adopted state
    /// is then put to the sweep's own tests: the stops' check (a refusal is named
    /// `ActiveSetRefusedByStops`) and every port's check, whose refusal is its own.
    /// Nothing is published on a refusal.
    fn coupled_stop_rescue(&mut self, a: &[f64], f: &[f64], normal: &[f64], laws: &[&FrictionLaw],
        drives: &[FrictionDrive], gate: Option<&CancelGate>) -> Result<(), ModalFrictionError>
    {
        let p = self.points.len();
        let dt = self.sample_period_s();
        poll(gate)?;
        let stops = self.obstacles.as_ref().ok_or_else(|| invalid("coupled stop rescue lost its stops"))?;
        let line = CoupledStopLine { stops, a, f, normal, loads: &self.contact_loads,
            endpoint: self.endpoint_line, dt, max_sweeps: self.config.max_sweeps };
        // Mirror active_set_rescue: inside the reaction iteration's held pass,
        // try the partition the previous trial resolved first while it holds a
        // consistent state, provided a nonzero active-set budget was granted.
        let held = match &self.held_partition {
            Some(held) if self.active_set_budget > 0 => {
                active_set::held_partition_condensed(&line, p, laws, dt, held)?
            }
            _ => None,
        };
        let resolution = match held {
            Some((tractions, regimes)) => active_set::Resolution::Solved(tractions, regimes),
            None => active_set::solve_active_set_condensed(&line, p, laws, dt, self.active_set_budget)?,
        };
        let (tractions, regimes) = match resolution {
            active_set::Resolution::Solved(tractions, regimes) => (tractions, regimes),
            active_set::Resolution::Exhausted { pivots, last_set, worst } => {
                return Err(ModalFrictionError::ActiveSetExhausted {
                    pivots,
                    budget: self.active_set_budget,
                    last_active_set: last_set,
                    worst_port: worst.port,
                    worst_condition: worst.condition,
                    worst_size: worst.size,
                });
            }
        };
        poll(gate)?;
        // The walk evaluated these same reactions at these tractions: from zero,
        // they are a function of the tractions alone.
        let reactions = stops.condensed(&tractions, self.endpoint_line, dt, self.config.max_sweeps)
            .map_err(|error| ModalFrictionError::ActiveSetRefusedByStops { cause: Box::new(error.into()) })?
            .reactions;
        if let Some(stops) = &mut self.obstacles { stops.set_reactions(&reactions); }
        self.tractions.copy_from_slice(&tractions);
        self.regimes.copy_from_slice(&regimes);
        for b in &mut self.staged_branches { *b = ContactBranch::Fresh; }
        if let Some(stops) = &self.obstacles {
            if let Err(error) = stops.check_prediction(&self.tractions, dt, None) {
                return Err(ModalFrictionError::ActiveSetRefusedByStops { cause: Box::new(error.into()) });
            }
        }
        match self.first_port_failure(drives, gate)? {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // The sweep's per-port test of the held tractions and regimes: each port's
    // slip on its line, with the held stop shift and its series stretch, checked
    // by the port's own law. Returns the first refusal; an error while forming
    // a slip is returned at once, as in the sweep.
    fn first_port_failure(&self, drives: &[FrictionDrive], gate: Option<&CancelGate>)
        -> Result<Option<ModalFrictionError>, ModalFrictionError>
    {
        let mut failure = None;
        for i in 0..self.points.len() {
            poll(gate)?;
            let mut slip = finite(self.free_slip[i] - dot(self.line(i), &self.tractions)?)?;
            if let Some(residual) = &self.friction_residual {
                slip = finite(slip - residual.displacement(i, &self.tractions)?)?;
            }
            if let Some(obstacles) = &self.obstacles { slip = finite(slip + obstacles.slip_shift(i, self.endpoint_line)?)?; }
            if let Some(series) = self.series_drives[i] {
                let eta = series.staged_stretch_m(self.tractions[i], self.sample_period_s());
                slip = finite(slip - (eta - series.stretch_m()))?;
            }
            let drive = self.contact_loaded_drive(i, drives[i])?;
            let checked = if let Some(layer) = &self.shear_layers[i] {
                layer.check(slip, self.tractions[i], drive.normal_force_n, self.sample_period_s(),
                    self.points[i].config, self.iterations[i])
            } else if let Some(contact) = &self.mindlin_contacts[i] {
                contact.check(slip, self.tractions[i], drive.normal_force_n, self.sample_period_s(),
                    self.points[i].config, self.iterations[i])
            } else {
                // All of the tolerance on a first attempt; half of it when the step is being
                // solved again after an actual-endpoint miss, so the sweep keeps converging
                // until its prediction leaves room for the endpoint's different rounding.
                let share = if self.port_headroom { 0.5 } else { 1.0 };
                scalar::check_within(&self.points[i].port.law, self.points[i].config,
                    self.sample_period_s(), drive, self.tractions[i], slip, slip, self.regimes[i], self.iterations[i], share).map(|_| ())
            };
            if let Err(error) = checked {
                if failure.is_none() { failure = Some(error); }
            }
        }
        Ok(failure)
    }

    // Original simultaneous friction/obstacle solve with held modal forces.
    // Only candidates and scratch change. Nonlinear storage can repeat this
    // solve until every bow and the shared constitutive reaction agree.
    //
    // Each stop is checked again at its ACTUAL endpoint after staging, which is
    // rounded along a different path than its prediction. A prediction accepted
    // at the edge of the tolerance can then miss by parts per million. Only then
    // is the same step solved again from the accepted state with headroom and
    // checked with the UNCHANGED tolerance; it refuses if it misses again. A
    // step that passes the first time is unchanged.
    //
    // A friction port is the same. The sweep stops at the first sweep whose ports
    // all pass the per-port test, so an accepted prediction can sit at the edge of
    // the tolerance, and the actual endpoint's slip, rounded along another path,
    // can then miss by a few ulps times the law's slope (about 2e5 N/m for the
    // hyperbolic law). Only after such a staging miss is the step solved again from
    // the accepted state with the sweep's per-port test at half the tolerance, and
    // staged against the UNCHANGED tolerance; a second miss refuses.
    //
    // A stuck port is the same: the sweep accepts its predicted slip anywhere up to
    // the sticking bound, and the stepped state's slip can pass that bound by
    // round-off (MagentaBadger 4967: 1.3e-19 m past 1e-12 m). Its re-solve holds the
    // per-port slip test at half the bound.
    //
    // Because the sweep starts from zero tractions and stops at its first passing
    // sweep, its answer is a step function of the held forces: forces 1e-10 apart
    // can stop at different sweeps. The reaction iteration's last pass alone
    // (`stage_trial`) sets `sweep_to_rest`. The sweep then goes on past its first
    // passing sweep until a sweep changes no traction, or to its budget, so the
    // staged state is the sweep's own fixed point to rounding, with the same tests.
    fn stage_multiple(&mut self, external: &[f64], drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, gate: Option<&CancelGate>)
        -> Result<MultiFrictionFrame, ModalFrictionError>
    {
        let first = self.stage_multiple_once(external, drives, obstacle_offsets, gate);
        let port_miss = std::mem::take(&mut self.port_endpoint_missed);
        let stop_miss = self.obstacles.as_mut().is_some_and(obstacles::ObstacleSet::take_endpoint_miss);
        if !port_miss && !stop_miss { return first; }
        if let Some(obstacles) = &mut self.obstacles { obstacles.set_headroom(stop_miss); }
        self.port_headroom = port_miss;
        let second = self.stage_multiple_once(external, drives, obstacle_offsets, gate);
        if let Some(obstacles) = &mut self.obstacles {
            obstacles.set_headroom(false);
            obstacles.take_endpoint_miss();
        }
        self.port_headroom = false;
        self.port_endpoint_missed = false;
        let mut frame = second?;
        frame.obstacle_resolves = usize::from(stop_miss);
        frame.port_resolves = usize::from(port_miss);
        Ok(frame)
    }

    fn stage_multiple_once(&mut self, external: &[f64], drives: &[FrictionDrive],
        obstacle_offsets: Option<&[f64]>, gate: Option<&CancelGate>)
        -> Result<MultiFrictionFrame, ModalFrictionError>
    {
        let p = self.points.len();
        for i in 0..p {
            poll(gate)?;
            if self.contact_loads[i].is_none() {
                self.check_interface_endpoint(i, &self.core.network.models, drives[i], false)?;
            }
        }
        let before = self.total_energy_j()?;
        self.core.network.prepare_prediction(external, gate)?;
        self.free_delta.copy_from_slice(&self.core.network.free_delta);
        if let Some(obstacles) = &mut self.obstacles {
            obstacles.prepare(&self.core.network.old_q, &self.free_delta, obstacle_offsets, gate)?;
        }
        for i in 0..p {
            self.free_slip[i] = if self.endpoint_line {
                finite(finite(finite(drives[i].speed_m_s
                    - dot(&self.points[i].column, &self.core.network.free_velocity)?)?*self.sample_period_s())?
                    + self.creep(i))?
            } else {
                finite(finite(drives[i].speed_m_s*self.sample_period_s())?
                    - dot(&self.points[i].column, &self.free_delta)?)?
            };
            if let Some(residual) = &self.friction_residual {
                self.free_slip[i] = finite(self.free_slip[i] + residual.old_displacement(i)?)?;
                // Beside fixed stops, tn carries G_bs R: hold back the accepted reactions' part.
                if let Some(obstacles) = self.obstacles.as_ref().filter(|stops| stops.has_port_cross()) {
                    self.free_slip[i] = finite(self.free_slip[i] - obstacles.held_cross_slip(i)?)?;
                }
            }
        }
        self.tractions.fill(0.0); self.iterations.fill(0);
        for r in &mut self.port_roots { *r = None; }
        let mut sweeps = 0;
        let mut rescues = 0usize;
        let mut before_sweep = if self.sweep_to_rest {
            self.tractions.clone()
        } else {
            Vec::new()
        };
        for sweep in 1..=self.config.max_sweeps {
            if self.sweep_to_rest {
                before_sweep.copy_from_slice(&self.tractions);
            }
            if let Some(obstacles) = &mut self.obstacles {
                obstacles.sweep(&self.tractions, self.core.network.dt, gate)?;
            }
            for i in 0..p {
                poll(gate)?;
                let mut free = self.free_slip[i];
                for j in 0..p { if j != i { free = finite(free - self.friction_compliance(i,j)?*self.tractions[j])?; } }
                if let Some(obstacles) = &self.obstacles { free = finite(free + obstacles.slip_shift(i, self.endpoint_line)?)?; }
                if let Some(series) = self.series_drives[i] { free = finite(free + series.free_slip_shift_m(self.sample_period_s()))?; }
                let drive = self.contact_loaded_drive(i, drives[i])?;
                let (force, regime, iterations, roots) = self.solve_point(i, free, drive.normal_force_n, gate)?;
                self.tractions[i] = force; self.regimes[i] = regime;
                self.iterations[i] += iterations; self.port_roots[i] = roots;
            }
            // Joint convergence, not just small force updates or each coordinate's
            // last local root. Temporary physical-limit failures cannot publish.
            let mut failure = self.obstacles.as_ref().and_then(|obstacles|
                obstacles.check_prediction(&self.tractions, self.core.network.dt, gate).err())
                .map(ModalFrictionError::Network);
            let port_failure = self.first_port_failure(drives, gate)?;
            if failure.is_none() { failure = port_failure; }
            // At rest only once a passing sweep changes no traction.
            if failure.is_none()
                && self.sweep_to_rest
                && sweep < self.config.max_sweeps
                && self.tractions != before_sweep
            {
                continue;
            }
            match failure {
                None => { sweeps = sweep; break; },
                Some(cause) if sweep == self.config.max_sweeps => {
                    // The Gauss-Seidel sweep could not converge this step
                    // (frankensim-o7qbp). Solve a consistent stick/slip partition
                    // directly with the active-set rescue. If it finds and verifies
                    // one, adopt it and accept; otherwise refuse on budget as before.
                    // Adopts that partition and continues, or returns a
                    // NAMED active-set error (exhausted with payload, declined
                    // with the Gauss-Seidel error as its cause, or refused by the
                    // stops with their refusal as its cause).
                    self.active_set_rescue(drives, gate, cause)?;
                    rescues = 1;
                    sweeps = sweep;
                    break;
                },
                _ => {},
            }
        }
        self.core.forces.copy_from_slice(external);
        for (point, &traction) in self.points.iter().zip(&self.tractions) {
            // The continuation and active-set solvers select roots on the
            // physical line. Check the final joint solution, not provisional
            // sweep iterates, against each port's own force ceiling.
            limit("friction traction", finite(traction)?.abs(), point.config.maximum_force_n)?;
            if traction != 0.0 {
                for (force, &b) in self.core.forces.iter_mut().zip(&point.column) { *force = finite(*force+b*traction)?; }
            }
        }
        if let Some(obstacles) = &self.obstacles { obstacles.add_forces(&mut self.core.forces, gate)?; }
        self.core.network.stage_inner(&self.core.forces, gate)?;
        let (obstacle_energy, obstacle_loss, obstacle_work, absolute_obstacle_work) = match &mut self.obstacles {
            Some(obstacles) => obstacles.stage(&self.core.network.candidates, &self.tractions, self.core.network.dt, gate)?,
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let residual_bound = self.obstacles.as_ref().is_some_and(obstacles::ObstacleSet::has_residual);
        let (residual_energy, residual_loss) = match &self.obstacles {
            Some(obstacles) if residual_bound => obstacles.staged_residual_j()?,
            _ => (0.0, 0.0),
        };
        let (mut loss, mut work, mut absolute_work) = (0.0, 0.0, 0.0);
        let (mut declared, mut absolute_declared) = (0.0, 0.0);
        for i in 0..p {
            poll(gate)?;
            let distance = finite(drives[i].speed_m_s*self.sample_period_s())?;
            let mut slip = finite(distance-dot(&self.points[i].column, &self.core.network.free_delta)?)?;
            if let Some(residual) = &self.friction_residual {
                slip = finite(slip - residual.increment(i, &self.tractions)?)?;
                if let Some(obstacles) = self.obstacles.as_ref().filter(|stops| stops.has_port_cross()) {
                    slip = finite(slip + obstacles.cross_slip_increment(i)?)?;
                }
            }
            let mut hair_loss = 0.0;
            if let Some(series) = self.series_drives[i] {
                let eta = series.staged_stretch_m(self.tractions[i], self.sample_period_s());
                slip = finite(slip - (eta - series.stretch_m()))?;
                hair_loss = series.dashpot_loss_j(eta, self.sample_period_s());
                self.staged_stretch[i] = eta;
            }
            let drive = self.contact_loaded_drive(i, drives[i])?;
            let dt = self.sample_period_s();
            let end_slip = if self.endpoint_line {
                Some(scalar::endpoint_slip(&self.points[i].column, &self.core.network.candidates, drive, dt)?)
            } else { None };
            let creep = self.creep(i);
            let line_slip = match end_slip { Some(e) => finite(e+creep)?, None => slip };
            let (dissipation, port_declared, residual, shear_layer, mindlin) = if let Some(layer) = &mut self.shear_layers[i] {
                // The held reaction can stay positive while the contact opens
                // during the interval. A retained film cannot cross that event.
                if let Some(stop) = self.contact_loads[i] {
                    if !self.obstacles.as_ref().is_some_and(|stops| stops.has_staged_compression(stop)) {
                        return Err(invalid("material shear layer requires compression at both step endpoints").into());
                    }
                }
                let config = self.points[i].config;
                let declared = if end_slip.is_some() {
                    limit("material-layer slip speed", finite(slip / dt)?.abs(),
                        config.maximum_slip_speed_m_s)?;
                    finite(self.tractions[i] * finite(slip - line_slip)?)?
                } else {
                    0.0
                };
                let (frame, residual) = layer.stage(line_slip, self.tractions[i], drive.normal_force_n, dt,
                    config, self.iterations[i])?;
                self.regimes[i] = ModalFrictionRegime::Shearing { plastic_flow: frame.plastic_flow };
                (frame.dissipated_j, declared, residual, Some(frame), None)
            } else if let Some(contact) = &mut self.mindlin_contacts[i] {
                let (frame, residual) = contact.stage(slip, self.tractions[i], drive.normal_force_n, dt,
                    self.points[i].config, self.iterations[i])?;
                self.regimes[i] = ModalFrictionRegime::Microslip;
                (frame.dissipated_j, 0.0, residual, None, Some(frame))
            } else {
                #[cfg(test)]
                let line_slip = match self.staging_slip_nudges.pop() {
                    Some(nudge) => finite(line_slip + nudge)?,
                    None => line_slip,
                };
                let checked = scalar::check(&self.points[i].port.law, self.points[i].config,
                    dt, drive, self.tractions[i], line_slip, slip, self.regimes[i], self.iterations[i]);
                let (loss, port_declared, residual) = match checked {
                    Ok(checked) => checked,
                    Err(error) => {
                        // Named so that stage_multiple solves this step once more with
                        // headroom: a sliding port's force residual or a stuck port's slip.
                        self.port_endpoint_missed = matches!(error,
                            ModalFrictionError::Network(ModalCouplingError::ContactSolve { .. })
                            | ModalFrictionError::Sticking { .. });
                        return Err(error);
                    },
                };
                (loss, port_declared, residual, None, None)
            };
            // An entry step starts the run's account at zero: its own slip is
            // the slide's remainder, not creep.
            let held = self.accepted && self.frame.ports[i].regime == ModalFrictionRegime::Sticking;
            self.staged_creeps[i] = if end_slip.is_some() && held && self.regimes[i] == ModalFrictionRegime::Sticking {
                finite(creep+slip)?
            } else { 0.0 };
            // A contact-loaded law has no known load until the JOINT solve.
            // Validate all three slip rates with that same held reaction before
            // any candidate, observer, normal offset or clock is published.
            if self.contact_loads[i].is_some() {
                self.check_interface_endpoint(i, &self.core.network.models, drive, false)?;
            }
            interface::check_average(self.interface(i), drive, slip, self.sample_period_s())?;
            self.check_interface_endpoint(i, &self.core.network.candidates, drive, true)?;
            let supply = finite(self.tractions[i]*distance)?;
            loss = finite(loss+dissipation+hair_loss)?; work = finite(work+supply)?;
            absolute_work = finite(absolute_work+supply.abs())?;
            declared = finite(declared+port_declared)?;
            absolute_declared = finite(absolute_declared+port_declared.abs())?;
            self.staged_ports[i] = FrictionPortFrame { normal_force_n: drive.normal_force_n,
                traction_n: self.tractions[i], slip_distance_m: slip,
                end_slip_speed_m_s: end_slip.map(|e| finite(e/dt)).transpose()?,
                drive_work_j: supply, dissipation_j: dissipation, declared_slip_work_j: port_declared,
                series_drive_dissipation_j: hair_loss, constitutive_residual_n: residual,
                regime: self.regimes[i], roots: self.port_roots[i], shear_layer, mindlin };
        }
        let mut pressure = self.core.staged_observer_pressure(gate)?;
        if let (Some(obstacles), Some(weights)) = (&self.obstacles, self.core.acceleration_pressure_weights()) {
            pressure = obstacles.endpoint_pressure(pressure, weights, gate)?;
            limit("acceleration observer pressure", pressure.abs(), self.core.network.config.maximum_abs_pressure_pa)?;
        }
        let network_energy = finite(self.core.network.staged_frame.total_energy_j())?;
        let hair_energy: f64 = (0..p).filter_map(|i|
            self.series_drives[i].map(|drive| drive.spring_energy_j(self.staged_stretch[i]))).sum();
        let after = if residual_bound { finite(network_energy+obstacle_energy+residual_energy+hair_energy)? }
            else if self.obstacles.is_some() { finite(network_energy+obstacle_energy+hair_energy)? }
            else { finite(network_energy+hair_energy)? };
        let shear_layer_energy = finite(self.shear_layers.iter().flatten()
            .map(layer::MaterialShearLayer::staged_energy_j).sum())?;
        let after = if self.shear_layers.iter().any(Option::is_some) { finite(after+shear_layer_energy)? }
            else { after };
        let mindlin_energy = finite(self.mindlin_contacts.iter().flatten()
            .map(mindlin::MaterialMindlinContact::staged_energy_j).sum())?;
        let after = if self.mindlin_contacts.iter().any(Option::is_some) { finite(after+mindlin_energy)? }
            else { after };
        let (friction_residual_energy, friction_residual_loss) = match &self.friction_residual {
            Some(residual) => residual.staged_energy_loss_j(&self.tractions)?,
            None => (0.0, 0.0),
        };
        let after = if self.friction_residual.is_some() { finite(after+friction_residual_energy)? }
            else { after };
        let staged = &self.core.network.staged_frame;
        let network_loss = finite(staged.total_dissipation_j())?;
        let external_work = dot(external, &self.core.network.free_delta)?;
        let residual = if residual_bound {
            finite((after-before)+network_loss+loss+declared+obstacle_loss+residual_loss-external_work-work-obstacle_work)?
        } else if self.obstacles.is_some() {
            finite((after-before)+network_loss+loss+declared+obstacle_loss-external_work-work-obstacle_work)?
        } else { finite((after-before)+network_loss+loss+declared-external_work-work)? };
        let residual = if self.friction_residual.is_some() { finite(residual+friction_residual_loss)? }
            else { residual };
        let scale = before.max(after).max(network_loss).max(loss).max(absolute_declared).max(obstacle_loss)
            .max(external_work.abs()).max(absolute_work).max(absolute_obstacle_work);
        if self.obstacles.is_some() || self.shear_layers.iter().any(Option::is_some)
            || self.mindlin_contacts.iter().any(Option::is_some)
            || self.friction_residual.is_some() {
            limit("total energy including contact storage", after, self.core.network.config.maximum_total_energy_j)?;
        }
        let tolerance = finite(self.core.network.config.energy_absolute_tolerance_j
            +self.core.network.config.energy_relative_tolerance*scale)?;
        if loss < 0.0 || residual.abs() > tolerance {
            return Err(ModalCouplingError::EnergyBalance { residual_j: residual, tolerance_j: tolerance }.into());
        }
        poll(gate)?;
        Ok(MultiFrictionFrame {
            sample: staged.sample, observer_pressure_pa: pressure,
            network_energy_j: network_energy, external_work_j: external_work,
            drive_work_j: work, network_dissipation_j: network_loss,
            friction_dissipation_j: loss, declared_slip_work_j: declared,
            shear_layer_energy_j: shear_layer_energy, mindlin_energy_j: mindlin_energy, energy_residual_j: residual,
            obstacle_energy_j: obstacle_energy, obstacle_dissipation_j: obstacle_loss,
            obstacle_work_j: obstacle_work, obstacle_residual_energy_j: residual_energy,
            obstacle_residual_loss_j: residual_loss, energy_tolerance_j: tolerance, sweeps,
            friction_residual_energy_j: friction_residual_energy,
            friction_residual_loss_j: friction_residual_loss,
            active_set_rescues: rescues, obstacle_resolves: 0, port_resolves: 0,
            nonlinear: None, ports: Vec::new(),
        })
    }
}

// Both port maps over the SAME admitted network, every cross-term included:
// held displacement S_ij = b_i^T dq(b_j) and the endpoint line Y_ij dt.
fn port_maps(network: &CoupledModalSystem, columns: &[&[f64]], gate: &CancelGate, refusal: &'static str)
    -> Result<(Vec<f64>, Vec<f64>), ModalFrictionError>
{
    let p = columns.len();
    let (mut compliance, mut endpoint) = (vec![0.0; p*p], vec![0.0; p*p]);
    for j in 0..p {
        let response = network_response(network, columns[j], gate)?;
        let velocity = network_velocity_response(network, columns[j], gate)?;
        for i in 0..p {
            compliance[i*p+j] = dot(columns[i], &response)?;
            endpoint[i*p+j] = finite(dot(columns[i], &velocity)?*network.dt)?;
        }
        if compliance[j*p+j] <= 0.0 || endpoint[j*p+j] <= 0.0 { return Err(invalid(refusal).into()); }
    }
    Ok((compliance, endpoint))
}

// Book an accepted step's ports by their place in each port's stuck run: the
// first stuck step is the entry, every later one interior.
fn book_stick_work(work: &mut [StickConstraintWork], runs: &mut [usize], accepted: &[FrictionPortFrame]) {
    for ((work, run), port) in work.iter_mut().zip(runs).zip(accepted) {
        work.drive_j += port.drive_work_j;
        if port.shear_layer.is_some() {
            // Film work belongs to the frame balance. A film has no dry
            // stick or sliding branch to classify in this diagnostic.
            *run = 0;
            continue;
        }
        let declared = port.declared_slip_work_j;
        if port.regime != ModalFrictionRegime::Sticking {
            *run = 0;
            work.sliding_j += declared;
            continue;
        }
        *run += 1;
        match *run {
            1 => work.entry_j += declared,
            position => {
                work.interior_j += declared;
                if position == 2 { work.pos2_j += declared; }
                if position == 3 { work.pos3_j += declared; }
            },
        }
    }
}

impl MultiFrictionModalSystem {
    /// Attach an original interface to one unchanged physical port. Existing
    /// motion, observers, other interfaces and clocks are preserved. A source
    /// can be attached only once and must carry the identical retained law;
    /// previous unbound samples are not retroactively source-validated.
    pub fn with_interface(mut self, index: usize, binding: interface::DryFrictionBinding)
        -> Result<Self, ModalFrictionError>
    {
        if self.friction_residual.is_some() {
            return Err(invalid("friction residual compliance does not reconstruct source-bound endpoint velocities").into());
        }
        let point = self.points.get(index).ok_or_else(|| invalid("interface names an unknown friction port"))?;
        if self.interface(index).is_some() || self.shear_layers[index].is_some() || self.mindlin_contacts[index].is_some()
            || point.port.law != *binding.card().friction_law() {
            return Err(invalid("interface must match the unchanged physical port law and cannot replace a retained source").into());
        }
        if index == 0 {
            self.core = self.core.with_interface(binding)?;
        } else {
            self.interfaces[index-1] = Some(binding);
        }
        Ok(self)
    }
    /// The law [`Self::set_port_coulomb_coefficient`] would bind at `index`,
    /// or its refusal; changes nothing.
    pub(crate) fn admit_port_coulomb_coefficient(&self, index: usize, mu: f64)
        -> Result<FrictionLaw, ModalFrictionError>
    {
        let point = self.points.get(index).ok_or_else(|| invalid("coefficient names an unknown friction port"))?;
        if self.interface(index).is_some() || self.shear_layers[index].is_some() || self.mindlin_contacts[index].is_some()
            || !matches!(point.port.law, FrictionLaw::Coulomb { .. }) {
            return Err(invalid("a step Coulomb coefficient binds only to a plain Coulomb port").into());
        }
        if index == 0 { self.core.admit_coulomb_coefficient(mu)?; }
        let law = FrictionLaw::Coulomb { static_mu: mu, kinetic_mu: mu };
        law.regularized_traction_1d(0.0, 0.0, 1.0)?;
        Ok(law)
    }
    /// Set one plain Coulomb port's coefficient for the next step
    /// ([`FrictionModalSystem::set_coulomb_coefficient`]). Port 0 is held by the
    /// original single-port owner and by the joint points: both change, and
    /// that port's cached held-force line is dropped. Source-bound ports refuse.
    pub(crate) fn set_port_coulomb_coefficient(&mut self, index: usize, mu: f64)
        -> Result<(), ModalFrictionError>
    {
        let law = self.admit_port_coulomb_coefficient(index, mu)?;
        if index == 0 { self.core.set_coulomb_coefficient(mu)?; }
        self.points[index].port.law = law;
        self.load_lines[index] = None;
        Ok(())
    }
    /// Source belonging to this physical contact, in original drive order.
    /// The first binding remains in the original scalar owner, including its
    /// exact singleton execution path; it is not copied into a competing slot.
    #[must_use]
    pub fn interface(&self, index: usize) -> Option<&interface::DryFrictionBinding> {
        if index == 0 { self.core.interface() }
        else { self.interfaces.get(index-1).and_then(Option::as_ref) }
    }
}

/// The bank's line with its coupled stops condensed out (MagentaBadger 12431):
/// `slip(t) = f - a t + T R(t)`, and a contact-loaded port's normal load is
/// `R_c(t)`. `a` and `f` are the plain rescue's, series compliance and stretch
/// shift included; `normal` holds the prescribed loads.
struct CoupledStopLine<'a> {
    stops: &'a obstacles::ObstacleSet,
    a: &'a [f64],
    f: &'a [f64],
    normal: &'a [f64],
    loads: &'a [Option<usize>],
    endpoint: bool,
    dt: f64,
    max_sweeps: usize,
}

impl active_set::CondensedLine for CoupledStopLine<'_> {
    fn at(&self, t: &[f64]) -> Result<active_set::LinePoint, ModalFrictionError> {
        let p = self.f.len();
        let stops = self.stops.condensed(t, self.endpoint, self.dt, self.max_sweeps)?;
        let mut slip = vec![0.0; p];
        let mut normal = self.normal.to_vec();
        let mut dslip = vec![0.0; p*p];
        let mut dnormal = vec![0.0; p*p];
        for i in 0..p {
            let mut s = self.f[i];
            for j in 0..p {
                s -= self.a[i*p+j]*t[j];
                dslip[i*p+j] = finite(stops.dshift[i*p+j] - self.a[i*p+j])?;
            }
            slip[i] = finite(s + stops.shift[i])?;
            if let Some(k) = self.loads[i] {
                normal[i] = stops.reactions[k];
                dnormal[i*p..(i+1)*p].copy_from_slice(&stops.dreactions[k*p..(k+1)*p]);
            }
        }
        Ok(active_set::LinePoint { slip, normal, dslip, dnormal })
    }
}

#[cfg(test)]
mod continuation_tests;
