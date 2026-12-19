//! Block render API (music bead `frankensim-music-v8-root-3ez8g.2.1`).
//!
//! Every performance image eventually runs in a callback-shaped world:
//! AUDIO-RATE BLOCKS advance composed voices; CONTROL-RATE deltas apply
//! BETWEEN blocks (doctrine D17: state lifts at control boundaries so
//! charts move without clicks); no allocation inside a block on the
//! admitted no-alloc voices; cancellation is polled at block boundaries
//! (request -> complete the current block -> stop; blocks are
//! complete on success, so a cancelled render is always a whole number of
//! blocks and resumes bitwise-identically). A physics refusal may leave
//! partial state and permanently poisons the context; it cannot be resumed.
//!
//! This module HOSTS the existing steppers — the exact-FIR characteristic
//! line, the scalar reed islands, the exact-ZOH modal runtime — it never
//! adds a fourth integration scheme (consolidation ruling: exactly three
//! steppers exist by design). Determinism contract: same construction
//! inputs + same control schedule => bitwise-identical pascals regardless
//! of block-size choice, because a block boundary performs no arithmetic
//! (the per-sample operation sequence is invariant; only the loop
//! partition moves).
//!
//! Allocation honesty (measured, not aspirational): the massless-reed
//! voice with an empty plate bank is allocation-free per block and is
//! gated by the counting-allocator test. The massive-reed lay path calls
//! `fs_dcontact::Obstacle::dissipative_modal_forces`, which returns a
//! `Vec` per sample, and the pHS plate path allocates inside
//! `fs_phs::step` — both are DISCLOSED allocating voices (fusion
//! candidates for bead 3ez8g.15), not silently admitted to the no-alloc
//! set.

/// Sample-accurate, bounded control schedules over the existing voice steppers.
pub mod schedule;
/// Geometry-derived compact plate voices with physical force controls.
pub mod plate;
/// Realized resolution and explicit solver-tolerance study seams.
pub mod ladder;
mod scattering;
pub mod player_tract;

/// Bit semantics of the same-sample reed and acoustic scattering junction.
pub const REED_JUNCTION_BIT_SEMANTICS_VERSION: u32 = 1;

pub use fs_ports::voice::{
    Control, ControlDimension, ControlSpec, ControlTarget, GestureValue, Voice, VoiceEnergyLedger,
};
pub use plate::{CompactPlateVoice, PlateVoiceConfig};
use fs_qty::{Force, Pressure, Velocity};
use schedule::force::coupled::{ModalCouplingError, render::{CoupledModalVoice, contact::ContactModalVoice}};
use schedule::force::coupled::render::contact::multiple::MultiContactModalVoice;
use schedule::force::coupled::render::friction::FrictionModalVoice;
use schedule::force::coupled::contact::friction::{FrictionDrive, ModalFrictionError};

use crate::acoustic_realize::AcousticRealizeError;
#[cfg(feature = "resolved-spatial")]
use crate::bowed_string::runtime::schedule::{BowedScheduleError, ScheduledBowedRenderer};
use crate::modal_acoustic_time::{
    ModalAcousticTimeError, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
use crate::reed_bore::{
    FastSolveStats, ReedSolverMode, blowing_envelope, reed_structural, solve_reed_wave,
};
use crate::thin_plate::PlateBank;
use fs_aeroac::curle3d::CompactForceObserver;
use fs_dcontact::Obstacle;
use fs_duct::{Duct, MouthLoad, Termination};
use fs_exec::CancelGate;
use fs_material::fluid_acoustics::FluidAcoustics;
use fs_material::gas::GasState;
use fs_math::dd::Dd;
use fs_scenario::BeatingReed;

#[cfg(test)]
mod gas_field_tests;

#[cfg(test)]
mod inlet_geometry_tests {
    use super::*;
    use fs_duct::Segment;
    use fs_material::gas::GasSpec;

    /// G0: the source impedance uses the local inlet area, not the downstream
    /// area of a tapered segment. Cylinders preserve their previous value.
    #[test]
    fn reed_source_uses_the_upstream_cross_section() {
        let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
        for segment in [
            Segment::Cylinder {
                radius: 0.002,
                length: 0.5,
            },
            Segment::Cone {
                inlet_radius: 0.002,
                outlet_radius: 0.0015,
                length: 0.5,
            },
            Segment::Cone {
                inlet_radius: 0.002,
                outlet_radius: 0.0022,
                length: 0.5,
            },
        ] {
            assert_eq!(segment.inlet_radius(), 0.002);
            let mut voice = ReedBoreVoice::new(
                &Duct {
                    segments: vec![segment],
                },
                &gas,
                BeatingReed {
                    rest_opening_m: 4e-4,
                    width_m: 0.013,
                    closing_pressure_pa: 6000.0,
                    blowing_pressure_pa: 2800.0,
                    attack_s: 0.008,
                    mass_kg: 0.0,
                    stiffness_n_m: 0.0,
                    damping_ratio: 0.35,
                },
                Termination::UnflangedOpen,
                PlateBank::default(),
                1.0,
                48_000,
                4096,
                None,
            )
            .unwrap();
            let area = core::f64::consts::PI * 0.002 * 0.002;
            assert_eq!(voice.area_bore, area);
            assert_eq!(voice.zc, gas.density * gas.sound_speed / area);
            let mut pressure = [0.0; 256];
            voice.step_block(&mut pressure).unwrap();
            assert!(pressure.iter().all(|p| p.is_finite()));
            assert!(pressure.iter().any(|p| p.abs() > 0.0));
        }
    }

    /// G0: a one-edge network bore drives the reed like the same duct: the
    /// active port's area sets the source, and the network line sits on the
    /// duct line's ladder rung. The 2 mm mouth keeps the compact radiation
    /// load at ka <= 1 up to the 24 kHz Nyquist bin.
    #[test]
    fn reed_voice_on_a_one_edge_network_matches_the_duct_voice() {
        use crate::driving_point::LineLadder;
        use crate::driving_point::network::NetworkDrivingPoint;
        use fs_duct::network::{
            DuctNetwork, JunctionCorrections, NetworkEdge, NetworkLoad, NetworkNode, NodeBoundary,
        };
        use fs_ports::{CoordinateBinding, PortKind, PortOrientation, PortTimestamp, StableId};
        let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
        let duct = Duct {
            segments: vec![Segment::Cylinder {
                radius: 0.002,
                length: 0.40,
            }],
        };
        let id = |s: &str| StableId::new(s).unwrap();
        let schema = PortKind::FluidPressureFlux
            .scalar_seed_schema(
                id("reed-network-test"),
                CoordinateBinding::new(
                    id("pressure-volume-flow"),
                    id("mouthpiece-plane"),
                    PortOrientation::OutwardFromOwner,
                ),
                PortTimestamp::new(id("declared-frequency-sweep"), 0),
            )
            .unwrap();
        let network = DuctNetwork {
            nodes: vec![
                NetworkNode {
                    id: "in".into(),
                    boundary: NodeBoundary::Port { label: "in".into() },
                },
                NetworkNode {
                    id: "bell".into(),
                    boundary: NodeBoundary::Termination(NetworkLoad::Radiation {
                        radius: 0.002,
                        termination: Termination::UnflangedOpen,
                    }),
                },
            ],
            edges: vec![NetworkEdge {
                id: "bore".into(),
                from: 0,
                to: 1,
                duct: duct.clone(),
                corrections: JunctionCorrections::Disabled,
            }],
        };
        let point = NetworkDrivingPoint::new(network, "in".into(), Vec::new(), schema).unwrap();
        let reed = BeatingReed {
            rest_opening_m: 4e-4,
            width_m: 0.013,
            closing_pressure_pa: 6000.0,
            blowing_pressure_pa: 2800.0,
            attack_s: 0.008,
            mass_kg: 0.0,
            stiffness_n_m: 0.0,
            damping_ratio: 0.35,
        };
        let ladder = LineLadder::default();
        let mut by_duct = ReedBoreVoice::new_with_ladder(
            &duct,
            &gas,
            reed,
            Termination::UnflangedOpen,
            PlateBank::default(),
            1.0,
            48_000,
            65_536,
            None,
            Some(&ladder),
        )
        .unwrap();
        let mut by_network = ReedBoreVoice::new_with_network(
            &point,
            &gas,
            fs_duct::LossModel::Bessel,
            reed,
            PlateBank::default(),
            1.0,
            48_000,
            &ladder,
            None,
        )
        .unwrap();
        assert_eq!(by_network.zc.to_bits(), by_duct.zc.to_bits());
        assert_eq!(
            by_network.line_realization.n_fft,
            by_duct.line_realization.n_fft
        );
        let (mut a, mut b) = (vec![0.0; 4800], vec![0.0; 4800]);
        by_duct.step_block(&mut a).unwrap();
        by_network.step_block(&mut b).unwrap();
        let peak = a.iter().fold(0.0_f64, |m, p| m.max(p.abs()));
        let error = a
            .iter()
            .zip(&b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
            / peak;
        eprintln!(
            "{{\"suite\":\"fs-couple-render\",\"case\":\"reed-network-one-edge\",\"n_fft\":{},\"max_relative_difference\":{error:.3e}}}",
            by_duct.line_realization.n_fft
        );
        assert!(
            peak > 0.0 && error <= 1.0e-6,
            "network voice differs from the duct voice by {error:.3e}"
        );
    }
}

/// A reed-lay contact that replaces the default slit lay of a massive reed:
/// the power law `stiffness * p^alpha` [N] in the penetration `p = onset_m - y`
/// of the opening `y`, with Hunt-Crossley loss `loss_s_per_m` [s/m]. A real
/// mouthpiece lay is curved, so the reed meets it at the positive opening
/// `onset_m` and the contact force is already carrying load when the slit shuts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReedLay {
    /// Power-law stiffness [N/m^alpha].
    pub(crate) stiffness: f64,
    /// Power-law exponent, at least 1.
    pub(crate) alpha: f64,
    /// Opening [m] below which the reed touches the lay.
    pub(crate) onset_m: f64,
    /// Hunt-Crossley internal loss [s/m].
    pub(crate) loss_s_per_m: f64,
}

/// The two parts of one [`ReedBoreVoice`] observer sample. The voice writes
/// `internal_pa + plate + jet` as one number; an observer law must act on the
/// radiated part only, because the bore pressure travels no distance.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReedObserverParts {
    /// Bore pressure at the reed: an internal observation, never propagated.
    pub internal_pa: f64,
    /// Plate radiation plus the on-axis jet force dipole at `listener_m`.
    /// This legacy proxy is on the source clock; its consumer owns propagation.
    pub radiated_pa: f64,
}

pub(crate) struct ReedSourceSample {
    p_blow: f64,
    p_series: f64,
    p_m: f64,
}

pub(crate) struct BorePreview {
    boundary: fs_vfit::scattering::ScatteringResponse,
    shunt_incoming: f64,
}

pub(crate) struct ReedJunctionSample {
    p_plus: f64,
    p_m: f64,
    u_body: f64,
    tract_step: Option<player_tract::TractStep>,
    shunt_incoming: f64,
}

/// One reed-on-a-characteristic-line voice: the `realize_reed_bore`
/// physics, restructured so a caller can advance it block by block. The
/// one-shot realizer is now a thin wrapper over this type, so the two
/// paths cannot drift.
pub struct ReedBoreVoice {
    line: fs_vfit::discretize::DelayedFilter,
    graph: Option<Box<crate::port_graph::ReedBoreGraph>>,
    line_realization: crate::driving_point::LineRealization,
    molecular_driving_point: Option<Box<crate::driving_point::molecular::MolecularDrivingPoint>>,
    register_shunt: Option<crate::driving_point::regional::outlet::RegisterHoleShunt>,
    plates: PlateBank,
    reed: BeatingReed,
    lay: Option<Obstacle>,
    inlet_gas: GasState,
    viscous_slit: Option<crate::bernoulli_aperture::viscous::ViscousSlit>,
    /// Opt-in staple pressure recovery (`set_staple_recovery`): Almeida, Vergez and Caussé 2007's double-reed law, the blade
    /// driven by the constriction drop and the bore input pressure raised by the recovered head. `None` is the original
    /// voice, bit for bit.
    staple_recovery: Option<crate::bernoulli_aperture::viscous::StapleRecovery>,
    /// Opt-in vena contracta of the reed jet (`set_jet_contraction`): the coefficient `C_c` in `(0, 1]` on the flow area of the
    /// inviscid Bernoulli junction. `None` is the original voice, bit for bit (`C_c = 1` installs nothing).
    jet_contraction: Option<f64>,
    /// The reed step's rigid closure stop at zero opening (`reed_bore::contact`, commit a857c6f17), ON by default. `false`
    /// (`set_closure_stop`, the card row `closure_stop off`) takes the same implicit midpoint step without it.
    closure_stop: bool,
    /// Opt-in residual flow area of a reed that cannot be shut (`set_residual_flow_area`, the card row `residual_flow`): the
    /// effective JET area [m^2] (discharge coefficient 1) of the narrow channels between the blades that stay open when the reed lies on its lay (Almeida,
    /// Vergez and Causse 2007, Sec. III.1 and Fig. 9). `None` is the original voice, bit for bit.
    residual_flow_area_m2: Option<f64>,
    /// Opt-in tap of the reed blade's opening and velocity at the end of every solver sample (`record_reed_opening`, the CLI's `--aperture-flows FILE` on a reed
    /// file): one text line `y v` [m, m/s] per sample. It only reads the state; it changes no audio.
    opening_tap: Option<Box<dyn std::io::Write + Send>>,
    /// Opt-in duct-constriction noise on the reed channel (`set_constriction_noise`): a series pressure source on the
    /// mouth side, the brass lip's law carried to the reed slit. `None` is the original voice, bit for bit.
    constriction_noise: Option<crate::turbulence_noise::ConstrictionNoise>,
    /// Opt-in player's tract upstream of the reed (`set_player_tract`): a measured airway between the card's blowing
    /// pressure and the reed junction (`player_tract`). `None` is the original voice, bit for bit.
    player_tract: Option<player_tract::PlayerTract>,
    rho: f64,
    jet_observer: CompactForceObserver,
    zc: f64,
    area_bore: f64,
    listener_m: f64,
    dt: f64,
    reed_y: f64,
    reed_v: f64,
    closing_force_n: f64,
    p_plus_prev: f64,
    f_jet_prev: f64,
    last_parts: ReedObserverParts,
    sample_index: u64,
    /// Aperture-junction solver mode. `Strict` is the certification
    /// default; `FastNewton` is an explicit opt-in declared fast mode
    /// (bead frankensim-2s4i5).
    solver_mode: ReedSolverMode,
    /// Fast-mode fallback counters; idle while in Strict mode.
    fast_stats: FastSolveStats,
    junction_step_tolerance: f64,
    junction_residual_max: Option<f64>,
    ports: crate::port_adoption::ModulePorts,
}

impl ReedBoreVoice {
    /// Build the voice exactly as `realize_reed_bore` builds its state
    /// (same admission checks, same line realization, same lay matching,
    /// same `p_plus = 5.0` priming push), then hand stepping to the
    /// caller.
    ///
    /// # Errors
    /// Domain, TMM, or solver refusals — identical to the one-shot path.
    #[allow(clippy::too_many_arguments)] // mirrors the realizer signature
    pub fn new<'a>(
        physics: &Duct,
        gas: &GasState,
        reed: BeatingReed,
        termination: impl Into<fs_duct::MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: Option<&fs_phs::WallPin>,
    ) -> Result<Self, AcousticRealizeError> {
        Self::new_with_ladder(
            physics,
            gas,
            reed,
            termination,
            plates,
            listener_m,
            sample_rate_hz,
            line_samples,
            wall,
            None,
        )
    }

    /// Build a reed-bore voice with an explicit characteristic-line FFT ladder.
    ///
    /// # Errors
    /// Domain, TMM, ladder-convergence, or solver refusals.
    #[allow(clippy::too_many_arguments)] // mirrors the realizer signature
    pub fn new_with_ladder<'a>(
        physics: &Duct,
        gas: &GasState,
        reed: BeatingReed,
        termination: impl Into<fs_duct::MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: Option<&fs_phs::WallPin>,
        ladder: Option<&crate::driving_point::LineLadder>,
    ) -> Result<Self, AcousticRealizeError> {
        let termination = termination.into();
        Self::with_line(physics, gas, reed, plates, listener_m, sample_rate_hz, |zc| {
            crate::driving_point::characteristic_line_realized_with_ladder(
                physics,
                gas,
                termination,
                sample_rate_hz,
                line_samples,
                zc,
                wall,
                None,
                ladder,
            )
            .map_err(crate::acoustic_realize::map_drive)
        })
    }

    /// Build the same reed mechanics with one fixed gas for each duct record.
    ///
    /// The inlet medium supplies the Bernoulli law and existing compact-jet
    /// proxy; each downstream region supplies its own propagation and losses.
    /// This is not a calibrated exterior observer or an evolving composition.
    /// All mechanical initialization and per-sample stepping are shared with
    /// [`Self::new`]. No uniform trial duct is constructed to admit a regional one.
    ///
    /// # Errors
    /// Original reed/line refusals, incomplete or unequal-pressure gas binding,
    /// or unsupported cross-region mutual-hole interactions.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_segment_gases<'a>(
        physics: &Duct, gases: &[GasState], reed: BeatingReed,
        termination: impl Into<fs_duct::MouthLoad<'a>>, plates: PlateBank, listener_m: f64,
        sample_rate_hz: u32, line_samples: usize, wall: Option<&fs_phs::WallPin>,
    ) -> Result<Self, AcousticRealizeError> {
        let termination = termination.into();
        let regional = crate::driving_point::regional::RegionalDuct::new(physics, gases)
            .map_err(|e| crate::acoustic_realize::map_drive(crate::driving_point::DrivingPointError::Duct(e)))?;
        Self::new_with_regional(&regional, reed, termination, plates, listener_m,
            sample_rate_hz, line_samples, wall)
    }

    /// Bind the original reed to an already-admitted regional duct, including
    /// its independent exterior radiation load. Source area, source gas and
    /// propagation all come from that ONE geometry/material binding.
    ///
    /// A physical receiver consumes [`Self::outgoing_pressure_pa`] after each
    /// accepted sample. The voice's ordinary output remains its legacy proxy.
    /// This uses the regional owner's existing default convergence ladder.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_regional<'a>(
        regional: &crate::driving_point::regional::RegionalDuct,
        reed: BeatingReed,
        termination: impl Into<fs_duct::MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: Option<&fs_phs::WallPin>,
    ) -> Result<Self, AcousticRealizeError> {
        Self::new_with_regional_wall(regional, reed, termination, plates,
            listener_m, sample_rate_hz, line_samples, fs_duct::WallModel::from_pin(wall))
    }

    /// Bind a shared local wall law to the original regional reed feedback.
    ///
    /// A source-resolved material wall supplies the same geometry-dependent
    /// impedance used by the physical outlet observer. Elastic, viscous and
    /// hereditary material response remain with the wall owner; neither the
    /// reed nor this adapter copies coefficients into a second wall model.
    /// Every sampled radius and frequency must satisfy the original source
    /// domain. This frozen membrane image does not add exterior wall radiation.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_regional_wall<'a>(
        regional: &crate::driving_point::regional::RegionalDuct,
        reed: BeatingReed,
        termination: impl Into<fs_duct::MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: fs_duct::WallModel<'_>,
    ) -> Result<Self, AcousticRealizeError> {
        let termination = termination.into();
        Self::with_inlet_line(|| Ok(regional.inlet_radius_m()), regional.inlet_gas(),
            reed, plates, listener_m, sample_rate_hz, |_| {
                regional.characteristic_line_with_wall_realized(termination, sample_rate_hz,
                    line_samples, wall, None).map_err(crate::acoustic_realize::map_drive)
            })
    }

    /// Build a regional reed with the configured nonlinear tone-hole shunts.
    /// Their feedback and the primary bore use the same bell termination,
    /// inlet state, sampling grid, and priming wave.
    ///
    /// # Errors
    /// Refuses invalid regional line, material-wall or shunt realizations.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_regional_shunts(
        regional: &crate::driving_point::regional::RegionalDuct,
        reed: BeatingReed,
        termination: Termination,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: fs_duct::WallModel<'_>,
    ) -> Result<Self, AcousticRealizeError> {
        use crate::driving_point::regional::outlet::OutletError;

        regional.admit_register_hole_wall_band(wall, termination)
            .map_err(crate::acoustic_realize::map_drive)?;
        let mut voice = Self::new_with_regional_wall(
            regional, reed, termination, plates, listener_m, sample_rate_hz, line_samples, wall,
        )?;
        let grid = voice.line.history().len();
        let single = regional.register_hole_shunt_line_for(sample_rate_hz, grid, wall, termination)
            .map_err(AcousticRealizeError::DuctObserver)?;
        if let Some(mut shunt) = regional
            .select_register_hole_shunt_for(single, sample_rate_hz, grid, wall, termination)
            .map_err(AcousticRealizeError::DuctObserver)?
        {
            shunt.prime(voice.p_plus_prev)
                .map_err(|error| AcousticRealizeError::DuctObserver(OutletError::Transfer(error)))?;
            voice.set_register_shunt(shunt);
        }
        Ok(voice)
    }

    /// Render the same reed mechanics against a prescribed continuous
    /// temperature/composition field. Local NASA-9 and material transport
    /// evaluations feed the existing regional characteristic line; the exact
    /// inlet state supplies source density and characteristic impedance.
    /// `cells_per_segment` is the explicit midpoint field-refinement axis.
    ///
    /// This keeps the existing reed and compact-jet observer model. The field
    /// is fixed during rendering and does not simulate breath heat transfer,
    /// species advection, a player or a calibrated complete instrument.
    ///
    /// # Errors
    /// Existing field/source, geometry/subdivision, reed or line refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_gas_field<'a>(
        physics: &Duct,
        field: &fs_material::gas_field::AxialGasField,
        cells_per_segment: usize,
        reed: BeatingReed,
        termination: impl Into<MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: Option<&fs_phs::WallPin>,
    ) -> Result<Self, AcousticRealizeError> {
        use crate::driving_point::regional::{RegionalDuct, field::GasFieldDuctError};
        let termination = termination.into();
        let regional = RegionalDuct::from_gas_field(physics, field, cells_per_segment)
            .map_err(|error| match error {
                GasFieldDuctError::Material(error) => AcousticRealizeError::Ambient(error.to_string()),
                GasFieldDuctError::Duct(error) => AcousticRealizeError::Duct(error),
            })?;
        Self::with_line(physics, regional.inlet_gas(), reed, plates, listener_m, sample_rate_hz, |_| {
            regional.characteristic_line_realized(termination, sample_rate_hz, line_samples, wall, None)
                .map_err(crate::acoustic_realize::map_drive)
        })
    }

    /// Render against a continuous primitive gas field and smooth radius
    /// geometry using the same Magnus and stable two-port propagation owners.
    /// The exact inlet medium sets reed flow and the characteristic source
    /// port; local gas properties set propagation/loss and the exact outlet
    /// medium sets terminal loading. The supplied integration axis is refinable.
    ///
    /// This is the existing reed and compact-source observer with a frozen
    /// axial field, not a species/thermal transport or complete-player model.
    /// Tone-hole junctions use their local gas. Several active holes may lie in
    /// a gradient under the geometric mutual-hole law stated in
    /// `fs_duct::profile::gas_field::GasFieldDuct::new`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_continuous_gas_field<'a>(
        physics: &Duct,
        field: &fs_material::gas_field::AxialGasField,
        steps_per_span: fs_duct::RiccatiSteps,
        reed: BeatingReed,
        termination: impl Into<MouthLoad<'a>>,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        line_samples: usize,
        wall: Option<&fs_phs::WallPin>,
    ) -> Result<Self, AcousticRealizeError> {
        use crate::driving_point::regional::{RegionalDuct, field::GasFieldDuctError};
        let termination = termination.into();
        let regional = RegionalDuct::from_continuous_gas_field(physics, field, steps_per_span)
            .map_err(|error| match error {
                GasFieldDuctError::Material(error) => AcousticRealizeError::Ambient(error.to_string()),
                GasFieldDuctError::Duct(error) => AcousticRealizeError::Duct(error),
            })?;
        Self::with_line(physics, regional.inlet_gas(), reed, plates, listener_m,
            sample_rate_hz, |_| {
                regional.characteristic_line_realized(
                    termination, sample_rate_hz, line_samples, wall, None,
                ).map_err(crate::acoustic_realize::map_drive)
            })
    }

    /// Build the same reed mechanics on a duct network's driving point. The
    /// network line ([`crate::driving_point::network::NetworkDrivingPoint::realize_line`])
    /// replaces the single-duct line, and the source impedance uses the active
    /// port's cross-section. Coupled external ports, for example a
    /// multi-aperture radiation matrix, are supplied per sampled frequency by
    /// `coupled_at`. This is the existing reed and compact-jet observer.
    ///
    /// # Errors
    /// Reed or listener refusals, an active port without one incident edge,
    /// and network-line refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_network(
        driving_point: &crate::driving_point::network::NetworkDrivingPoint,
        gas: &GasState,
        loss: fs_duct::LossModel,
        reed: BeatingReed,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        ladder: &crate::driving_point::LineLadder,
        coupled_at: Option<crate::driving_point::network::CoupledSource<'_>>,
    ) -> Result<Self, AcousticRealizeError> {
        Self::with_inlet_line(
            || {
                driving_point
                    .active_port_radius()
                    .map_err(AcousticRealizeError::Duct)
            },
            gas,
            reed,
            plates,
            listener_m,
            sample_rate_hz,
            |zc| {
                driving_point
                    .realize_line(gas, loss, sample_rate_hz, zc, ladder, coupled_at)
                    .map_err(crate::acoustic_realize::map_drive)
            },
        )
    }

    /// Build the same pressure/structure junction with the original gas's
    /// molecular reservoirs participating in bore feedback. The prepared
    /// constitutive source and exterior load remain available on the voice;
    /// no observer attenuation is substituted for the interior material law.
    ///
    /// This retains the existing reed mechanics, contact and compact-jet
    /// observation, whose gas is the inlet state. A separately bound exterior
    /// belongs to terminal loading and the physical baffled outlet receiver.
    /// Source refinement and the FIR ladder remain independent
    /// requirements; it is not a new nonlinear-gas or bell-radiation model.
    pub fn new_with_molecular_driving_point(
        driving_point: crate::driving_point::molecular::MolecularDrivingPoint,
        termination: fs_duct::Termination,
        reed: BeatingReed,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        ladder: &crate::driving_point::LineLadder,
    ) -> Result<Self, AcousticRealizeError> {
        let mut voice = Self::with_inlet_line(
            || Ok(driving_point.inlet_radius_m()),
            driving_point.inlet_gas(), reed, plates, listener_m, sample_rate_hz,
            |zc| driving_point.realize_line(termination, sample_rate_hz, zc, ladder)
                .map_err(crate::acoustic_realize::map_drive),
        )?;
        voice.molecular_driving_point = Some(Box::new(driving_point));
        Ok(voice)
    }

    /// Source gas, molecular reservoirs, geometry and exterior retained by the
    /// material-backed characteristic path. Legacy paths retain their own laws.
    #[must_use]
    pub fn molecular_driving_point(
        &self,
    ) -> Option<&crate::driving_point::molecular::MolecularDrivingPoint> {
        self.molecular_driving_point.as_deref()
    }

    pub(crate) fn with_line(
        physics: &Duct,
        gas: &GasState,
        reed: BeatingReed,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        build_line: impl FnOnce(
            f64,
        ) -> Result<
            (fs_vfit::discretize::DelayedFilter, crate::driving_point::LineRealization),
            AcousticRealizeError,
        >,
    ) -> Result<Self, AcousticRealizeError> {
        let inlet_radius = || -> Result<f64, AcousticRealizeError> {
            Ok(physics
                .segments
                .first()
                .ok_or(AcousticRealizeError::InvalidDescription {
                    what: "duct has no segments",
                })?
                .inlet_radius())
        };
        Self::with_inlet_line(
            inlet_radius,
            gas,
            reed,
            plates,
            listener_m,
            sample_rate_hz,
            build_line,
        )
    }

    // One mechanical initial state, lay-contact admission and priming operation
    // for every physical line provider. No provider advances the voice.
    fn with_inlet_line(
        inlet_radius: impl FnOnce() -> Result<f64, AcousticRealizeError>,
        gas: &GasState,
        reed: BeatingReed,
        plates: PlateBank,
        listener_m: f64,
        sample_rate_hz: u32,
        build_line: impl FnOnce(
            f64,
        ) -> Result<
            (fs_vfit::discretize::DelayedFilter, crate::driving_point::LineRealization),
            AcousticRealizeError,
        >,
    ) -> Result<Self, AcousticRealizeError> {
        if !crate::reed_bore::reed_parameters_valid(reed) {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "reed parameters must be physical and finite",
            });
        }
        if !listener_m.is_finite() || listener_m <= 0.0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "listener distance must be positive and finite",
            });
        }
        let jet_observer = CompactForceObserver::new(
            gas.acoustic_state().map_err(|e| AcousticRealizeError::Ambient(e.to_string()))?,
            [listener_m, 0.0, 0.0],
            [0.0; 3],
        ).map_err(|_| AcousticRealizeError::InvalidDescription {
            what: "compact jet observer geometry must have finite propagation coefficients",
        })?;
        let inlet_r = inlet_radius()?;
        let area_bore = core::f64::consts::PI * inlet_r * inlet_r;
        let zc = gas.density * gas.sound_speed / area_bore;
        let (mut line, line_realization) = build_line(zc)?;
        let lay = if reed.mass_kg > 0.0 {
            let k_lay = 1.0e7 * reed.width_m;
            let (_k, r_damp) = reed_structural(reed);
            let chi = r_damp / (k_lay * reed.rest_opening_m * reed.rest_opening_m).max(1.0e-18);
            Some(
                crate::unilateral_contact::slit_lay(k_lay, 2.0)
                    .and_then(|o| o.with_internal_loss(chi))
                    .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?,
            )
        } else {
            None
        };
        let p_plus_prev = 5.0;
        let _ = line
            .push(p_plus_prev)
            .map_err(|_| AcousticRealizeError::Reed {
                what: "characteristic line left the finite set",
            })?;
        Ok(Self {
            line,
            graph: None,
            line_realization,
            molecular_driving_point: None,
            register_shunt: None,
            plates,
            reed,
            lay,
            inlet_gas: *gas,
            viscous_slit: None,
            staple_recovery: None,
            jet_contraction: None,
            closure_stop: true,
            residual_flow_area_m2: None,
            opening_tap: None,
            constriction_noise: None,
            player_tract: None,
            rho: gas.density,
            jet_observer,
            zc,
            area_bore,
            listener_m,
            dt: 1.0 / f64::from(sample_rate_hz),
            reed_y: reed.rest_opening_m,
            reed_v: 0.0,
            closing_force_n: 0.0,
            p_plus_prev,
            f_jet_prev: 0.0,
            last_parts: ReedObserverParts::default(),
            sample_index: 0,
            solver_mode: ReedSolverMode::Strict,
            fast_stats: FastSolveStats::default(),
            junction_step_tolerance: 1.0e-9,
            junction_residual_max: None,
            ports: crate::port_adoption::ModulePorts::new("reed-bore-line", vec![
                ("inlet", fs_ports::PortKind::FluidPressureFlux),
            ]),
        })
    }

    /// Total samples rendered since construction.
    #[must_use]
    pub const fn samples_rendered(&self) -> u64 {
        self.sample_index
    }

    /// Last accepted outgoing characteristic pressure [Pa] at the original
    /// inlet plane. Immediately after construction this is the existing priming
    /// sample; a downstream observer must consume it once before sample zero.
    #[must_use]
    pub const fn outgoing_pressure_pa(&self) -> f64 { self.p_plus_prev }

    /// Characteristic-line realization receipt (`n_fft`, rungs tried, tail energy,
    /// peak shift, and explicit pole states).
    #[must_use]
    pub const fn line_realization(&self) -> &crate::driving_point::LineRealization {
        &self.line_realization
    }

    /// Mutable access to the plate bank (the one-shot realizer swaps the
    /// caller's bank in and out through this seam so its error semantics
    /// stay byte-identical to the pre-render-API code).
    pub const fn plate_bank_mut(&mut self) -> &mut PlateBank {
        &mut self.plates
    }

    pub(crate) fn set_register_shunt(
        &mut self,
        shunt: crate::driving_point::regional::outlet::RegisterHoleShunt,
    ) {
        self.register_shunt = Some(shunt);
    }

    /// Select the reed channel's separated-jet law from the channel's physical streamwise length [m] and this voice's exact inlet
    /// gas. Density and viscosity therefore remain bound to the SAME regional or axial material state as the source impedance.
    /// This law enters every trial contact/flow junction.
    ///
    /// Omitting this selection preserves the inviscid source. The selected law is van Zon, Hirschberg, Gilbert and Wijnands 1990
    /// (J. Phys. Colloques 51 C2-821, eqs. 1-8: [`crate::bernoulli_aperture::viscous::ViscousSlit::separated_jet_from_gas`]): a
    /// separated entrance that reattaches at `S = 2 h`, a growing boundary layer, then Poiseuille flow, and below `L / h = 3` a
    /// jet that never reattaches (`phi / phi_B = 0.45`). It is quasisteady, laminar (`Re` up to about 4000 in the print) and 2-D,
    /// and it does not resolve unsteady channel inertia. Before this law the selection was the fully developed parallel-plate
    /// law, which has no entrance region. Admission is allowed only before the first rendered sample.
    ///
    /// # Errors
    /// An advanced voice, a jet contraction already selected, or an invalid length or gas.
    pub fn set_viscous_slit_length(&mut self, length_m: f64) -> Result<(), AcousticRealizeError> {
        self.select_viscous_slit(length_m, true)
    }

    /// The fully developed law (`dp = 12 mu L v / h^2 + rho v |v| / 2`) that `set_viscous_slit_length` selected before the
    /// separated-jet law: kept for the tests that pin its closed form and for A/B controls.
    #[cfg(test)]
    pub(crate) fn set_viscous_slit_length_fully_developed(&mut self, length_m: f64) -> Result<(), AcousticRealizeError> {
        self.select_viscous_slit(length_m, false)
    }

    fn select_viscous_slit(&mut self, length_m: f64, separated_jet: bool) -> Result<(), AcousticRealizeError> {
        if self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "viscous reed channel selection requires an unadvanced voice",
            });
        }
        if self.jet_contraction.is_some() {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "a jet contraction is defined on the inviscid reed law only, not with a viscous reed channel",
            });
        }
        let slit = if separated_jet {
            crate::bernoulli_aperture::viscous::ViscousSlit::separated_jet_from_gas(&self.inlet_gas, length_m)?
        } else {
            crate::bernoulli_aperture::viscous::ViscousSlit::from_gas(&self.inlet_gas, length_m)?
        };
        self.viscous_slit = Some(slit);
        Ok(())
    }

    /// Select the double-reed staple's pressure recovery ([`crate::bernoulli_aperture::viscous::StapleRecovery`], Almeida,
    /// Vergez and Caussé 2007 eqs. 14-17): the flow through the reed opening follows the slit law on the constriction
    /// drop `(dp)_c`, the blade is driven by `(dp)_c` and not by the total mouth-to-bore drop, and the bore input pressure is
    /// raised by `C_P (1/2) rho (q/S_c)^2`. The slit law is the viscous one if `set_viscous_slit_length` selected it (in either
    /// order), and otherwise the inviscid Bernoulli law the cards without `slit_length` use, where Almeida's own model
    /// neglects the viscous loss along the reed. It needs a massive reed and a voice that has not advanced, and the reed's
    /// rest opening area must be inside the law's domain. `C_P = 0` is the original law and installs nothing, so the voice
    /// stays bit for bit what it was.
    ///
    /// # Errors
    /// A massless reed, an advanced voice, or a rest opening area at or above `S_c / sqrt(C_P)` (the refusal text is
    /// [`crate::bernoulli_aperture::viscous::STAPLE_RECOVERY_DOMAIN`]).
    pub fn set_staple_recovery(
        &mut self,
        recovery: crate::bernoulli_aperture::viscous::StapleRecovery,
    ) -> Result<(), AcousticRealizeError> {
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "staple pressure recovery needs a massive reed and a voice that has not advanced",
            });
        }
        // The reed starts at its rest opening, so the law must be defined there, on the jet area if a contraction is set.
        recovery.forward_factor(self.jet_contraction.unwrap_or(1.0) * self.reed.width_m * self.reed.rest_opening_m)?;
        self.staple_recovery = if recovery.c_p() == 0.0 { None } else { Some(recovery) };
        Ok(())
    }

    /// Select the reed jet's vena contracta: the jet leaves the opening with the area `C_c w h`, so the flow through the
    /// opening is `q = C_c w h sqrt(2 (dp)_c / rho)` (the `rho U|U| / (2 (C_c w h)^2)` of `fs_phs::GapFlowLaw` without its channel
    /// terms), and the staple recovery, if selected, takes `C_P (S/S_c)^2` on that jet area. The moving blade's swept flow is
    /// geometric and keeps the full width. It is defined on the inviscid Bernoulli law the oboe cards use and refused with
    /// `set_viscous_slit_length`. It needs a massive reed and a voice that has not advanced. `C_c = 1` is the original law
    /// and installs nothing, so the voice stays bit for bit what it was. The unsteady inertance of the channel
    /// (`fs_phs::GapFlowLaw::inertance`) is NOT part of this selection: no printed value of the channel's effective length is
    /// held for any double reed.
    ///
    /// # Errors
    /// A coefficient outside `(0, 1]`, a massless reed, an advanced voice, a viscous reed channel, or (with a staple recovery
    /// set) nothing further: a smaller jet area cannot leave the staple law's domain.
    pub fn set_jet_contraction(&mut self, contraction: f64) -> Result<(), AcousticRealizeError> {
        if !(contraction > 0.0 && contraction <= 1.0) {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "jet contraction needs a coefficient in (0, 1]",
            });
        }
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "jet contraction needs a massive reed and a voice that has not advanced",
            });
        }
        if self.viscous_slit.is_some() {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "a jet contraction is defined on the inviscid reed law only, not with a viscous reed channel",
            });
        }
        self.jet_contraction = if contraction == 1.0 { None } else { Some(contraction) };
        Ok(())
    }

    /// The selected jet contraction coefficient, if any (`C_c = 1` selects none).
    #[must_use]
    pub const fn jet_contraction(&self) -> Option<f64> {
        self.jet_contraction
    }

    /// Switch the reed step's rigid closure stop (commit a857c6f17). It is ON by default: a reed that the free implicit
    /// midpoint solve would carry below zero opening ends the step at exactly zero with end velocity 0 (rigid, inelastic;
    /// no restitution is printed for a reed on its lay). `false` takes the same implicit midpoint step without it
    /// (`OpeningPropagator::MidpointFree`), so a reed that goes below zero keeps that opening and the lay contact alone
    /// does the closing. A step whose free solution stays at or above zero is the same step either way, bit for bit, so a
    /// voice that never closes renders the same bytes with the stop on or off. This is an A/B selection, not a physical
    /// claim: a reed passing through its mouthpiece is not a measured behaviour. It needs a massive reed and a voice that
    /// has not advanced. The default step is untouched, so every card without the row renders as before.
    ///
    /// # Errors
    /// A massless reed or an advanced voice.
    pub fn set_closure_stop(&mut self, on: bool) -> Result<(), AcousticRealizeError> {
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the closure stop needs a massive reed and a voice that has not advanced",
            });
        }
        self.closure_stop = on;
        Ok(())
    }

    /// Whether the reed step's rigid closure stop is on (the default).
    #[must_use]
    pub const fn closure_stop(&self) -> bool {
        self.closure_stop
    }

    /// Give the reed a residual flow area: the narrow channels between the two blades that stay open when the reed is pressed
    /// on its lay. Almeida, Vergez and Causse 2007 (JASA 121(1) 536-546), Sec. III.1 and Fig. 9, measure a natural cane oboe
    /// reed on an artificial mouth: the flow "first stabilises at a certain minimum value" instead of vanishing at the
    /// beating pressure, "indicating that it is very hard to completely close the reed", through "narrow channels remaining
    /// between the two blades ... behaving like rigid capillary ducts", and Fig. 10 shows a 1/2 power dependence of that
    /// residual flow (a Bernoulli law). The jet area becomes `C_c w max(h, 0) + S`, so the flow through the channel is
    /// `q = (C_c w max(h, 0) + S) sqrt(2 (dp)_c / rho)` and never falls to zero: the voice hands the junction the opening
    /// `max(h, 0) + S / (C_c w)` (`C_c` is the jet contraction when one is set, else 1). `S` is an effective JET area
    /// (discharge coefficient 1: a shut reed passes `S sqrt(2 dp / rho)`) as measured, and one reed's: read off Fig. 9 at 450 dpi it is 0.094 to 0.100 mm^2 (mean 0.097) for that reed, 22 to
    /// 27 ml/s at 32 to 47 kPa. The blade's own mechanics, its lay contact and its closure stop keep using the blade opening
    /// `h` alone: only the flow sees the floor. A voice with no residual flow is the original voice, bit for bit. A shut reed with no residual flow takes the junction's exact closed-valve branch (`a == 0`) and any positive `S` the
    /// general one, so a vanishing `S` agrees with it to rounding (about 1e-16 relative), not bit for bit. It is
    /// defined on the inviscid Bernoulli law the oboe cards use, with or without a jet contraction, and refused with a
    /// viscous reed channel (that law carries its own channel) and with a staple pressure recovery (not defined in this
    /// version). It needs a massive reed and a voice that has not advanced.
    ///
    /// # Errors
    /// An area that is not finite and positive or that reaches the reed's rest jet area, a massless reed, an advanced voice, a
    /// viscous reed channel, or a staple recovery.
    pub fn set_residual_flow_area(&mut self, area_m2: f64) -> Result<(), AcousticRealizeError> {
        if !(area_m2.is_finite() && area_m2 > 0.0) {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the residual flow area must be finite and positive",
            });
        }
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the residual flow needs a massive reed and a voice that has not advanced",
            });
        }
        if self.viscous_slit.is_some() {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "a residual flow is defined on the inviscid reed law only, not with a viscous reed channel",
            });
        }
        if self.staple_recovery.is_some() {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "a residual flow is not defined with a staple pressure recovery",
            });
        }
        let rest_jet_area = self.jet_contraction.unwrap_or(1.0) * self.reed.width_m * self.reed.rest_opening_m;
        if area_m2 >= rest_jet_area {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the residual flow area must be smaller than the reed's rest jet area",
            });
        }
        self.residual_flow_area_m2 = Some(area_m2);
        Ok(())
    }

    /// The residual flow area [m^2] of the reed's channels that never close, if one is set.
    #[must_use]
    pub const fn residual_flow_area_m2(&self) -> Option<f64> {
        self.residual_flow_area_m2
    }

    /// Write the blade's opening `y` [m] and velocity `v` [m/s] at the end of every solver sample, one text line `y v` each, to `tap` (opt-in; the CLI hands it
    /// the `--aperture-flows` file of a reed card). The tap reads the state after the step and changes no sample of the audio. `y` is the blade coordinate the
    /// closure stop and the lay act on: with the stop on it never goes below zero; with `closure_stop off` it can.
    ///
    /// # Errors
    /// A massless reed (it has no blade state) or a voice that has advanced.
    pub fn record_reed_opening(&mut self, tap: Box<dyn std::io::Write + Send>) -> Result<(), AcousticRealizeError> {
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the reed opening tap needs a massive reed and a voice that has not advanced",
            });
        }
        self.opening_tap = Some(tap);
        Ok(())
    }

    /// The selected staple pressure recovery, if any (`C_P = 0` selects none).
    #[must_use]
    pub const fn staple_recovery(&self) -> Option<&crate::bernoulli_aperture::viscous::StapleRecovery> {
        self.staple_recovery.as_ref()
    }

    /// Add the opt-in duct-constriction noise ([`crate::turbulence_noise::ConstrictionNoise`]) to the reed channel: Oldham
    /// and Ukpoho's printed law as a third-octave series source of rms K(St) times the blowing pressure, `St = f d / U_c`
    /// with `U_c = sqrt(2 P / rho)` the Bernoulli speed of the total drop and `d = pi r / 2` of the card's duct radius, the
    /// brass lip's reading carried unchanged to the reed slit. An extrapolation of the same size as the brass row's: the
    /// law was measured on dampers and plates in a 300 mm duct at 10 to 25 m/s, and the reed channel's own jet is slower
    /// and thinner. Admission is allowed only before the first rendered sample.
    ///
    /// # Errors
    /// An advanced voice, or the reason [`crate::turbulence_noise::ConstrictionNoiseCard::validate`] gives.
    pub fn set_constriction_noise(&mut self, card: crate::turbulence_noise::ConstrictionNoiseCard) -> Result<(), AcousticRealizeError> {
        if self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "constriction noise requires an unadvanced voice",
            });
        }
        self.constriction_noise = Some(
            crate::turbulence_noise::ConstrictionNoise::new(card, self.dt)
                .map_err(|what| AcousticRealizeError::InvalidDescription { what })?,
        );
        Ok(())
    }

    /// Selected material-gas channel and physical length, if explicitly supplied.
    #[must_use]
    pub const fn viscous_slit(&self) -> Option<&crate::bernoulli_aperture::viscous::ViscousSlit> {
        self.viscous_slit.as_ref()
    }

    /// Replace the default slit lay by a measured one ([`ReedLay`]). The voice
    /// must not have advanced, the reed must be massive, and the lay must start
    /// below the rest opening so the reed's initial state is out of contact.
    ///
    /// # Errors
    /// A massless reed, an advanced voice, an onset at or above the rest
    /// opening, or contact admission (negative stiffness or loss, exponent < 1).
    pub(crate) fn set_lay(&mut self, lay: ReedLay) -> Result<(), AcousticRealizeError> {
        if self.reed.mass_kg <= 0.0 || self.sample_index != 0 {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "a measured lay needs a massive reed and a voice that has not advanced",
            });
        }
        if lay.onset_m.is_nan() || lay.onset_m >= self.reed.rest_opening_m {
            return Err(AcousticRealizeError::InvalidDescription {
                what: "the lay onset must lie below the reed's rest opening",
            });
        }
        let obstacle =
            crate::unilateral_contact::slit_lay_with_onset(lay.stiffness, lay.alpha, lay.onset_m)
                .and_then(|o| o.with_internal_loss(lay.loss_s_per_m))
                .map_err(|e| AcousticRealizeError::Nonlinear(e.to_string()))?;
        self.lay = Some(obstacle);
        if self.closing_force_n > 0.0 {
            self.reed_y = self.static_equilibrium_opening();
            self.reed_v = 0.0;
        }
        Ok(())
    }

    fn static_equilibrium_opening(&self) -> f64 {
        let face = crate::reed_bore::reed_pressure_face(self.reed);
        let (stiffness, _damping) = reed_structural(self.reed);
        let downward_n = face * self.reed.blowing_pressure_pa + self.closing_force_n;
        if self.reed.mass_kg <= 0.0
            || !downward_n.is_finite()
            || downward_n <= 0.0
            || !stiffness.is_finite()
            || stiffness <= 0.0
        {
            return self.reed.rest_opening_m;
        }
        let y_free = self.reed.rest_opening_m - downward_n / stiffness;
        let Some(lay) = self.lay.as_ref() else {
            return y_free;
        };
        let contact_at = |y: f64| -> f64 {
            crate::unilateral_contact::distributed::ApertureContactStep::new(lay, y)
                .and_then(|step| step.response(y, 0.0))
                .map_or(0.0, |resp| resp.force)
        };
        if contact_at(y_free) <= 0.0 {
            return y_free;
        }
        let mut lo = y_free;
        let mut hi = self.reed.rest_opening_m;
        for _ in 0..64 {
            let mid = f64::midpoint(lo, hi);
            let residual = stiffness * (mid - self.reed.rest_opening_m) + downward_n - contact_at(mid);
            if residual < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f64::midpoint(lo, hi)
    }

    /// Replace the reed's held blowing pressure. Applied between blocks
    /// only (the render context enforces the boundary); the change is a
    /// pure input-parameter move — no stored state depends on it, so the
    /// D17 lift map is empty and the transition is click-bounded by the
    /// reed's own dynamics.
    pub fn set_blowing_pressure(&mut self, pressure_pa: f64) {
        self.reed.blowing_pressure_pa = pressure_pa;
        if self.sample_index == 0 && self.closing_force_n > 0.0 {
            self.reed_y = self.static_equilibrium_opening();
            self.reed_v = 0.0;
        }
    }

    /// Held generalized closing force [N] on the reed's opening coordinate.
    #[must_use]
    pub const fn closing_force_n(&self) -> f64 {
        self.closing_force_n
    }

    /// Replace the held generalized closing force [N] on a massive reed's
    /// opening coordinate (such as tongue-reed contact prior to and during a
    /// tongued release). At sample zero, a positive closing force initializes
    /// the reed at its static contact equilibrium so pre-existing tongue
    /// contact does not inject a synthetic slap transient.
    pub fn set_closing_force(&mut self, force_n: f64) {
        self.closing_force_n = force_n;
        if self.sample_index == 0 && self.closing_force_n > 0.0 {
            self.reed_y = self.static_equilibrium_opening();
            self.reed_v = 0.0;
        }
    }

    /// Opt in to the declared fast-mode aperture solver
    /// ([`ReedSolverMode::FastNewton`], bead frankensim-2s4i5). The
    /// strict bisection stays the certification default and the
    /// constructor's value; this is an explicit, per-voice upgrade.
    pub const fn set_solver_mode(&mut self, mode: ReedSolverMode) {
        self.solver_mode = mode;
    }

    /// Fast-mode fallback counters. Zero `newton + fallback` means no
    /// solver-work sample was seen (strict mode or closed-branch only).
    #[must_use]
    pub const fn fast_solver_stats(&self) -> FastSolveStats {
        self.fast_stats
    }

    /// The internal and radiated parts of the last sample `step_block` wrote.
    /// Their sum in the order `(internal + plate) + jet` is that sample's
    /// bits; `radiated_pa` is `plate + jet`, so a caller that recombines them
    /// rounds once more.
    #[must_use]
    pub const fn last_observer_parts(&self) -> ReedObserverParts {
        self.last_parts
    }

    /// Advance exactly `out.len()` samples, writing observer pascals.
    ///
    /// Source pressure, flow and reflected wave use the same sample of the
    /// original line, including instantaneous reflection. The one-shot path
    /// shares this loop; a block boundary performs no arithmetic.
    ///
    /// # Errors
    /// Solver or finite-set refusals; on refusal the voice must be
    /// discarded (mid-sample state is not rewound).
    pub fn step_block(&mut self, out: &mut [f64]) -> Result<(), AcousticRealizeError> {
        if let Some(schedule) = self.graph.as_ref().map(|graph| graph.schedule()) {
            for slot in out {
                schedule.advance(self, slot)?;
            }
        } else {
            for slot in out {
                let source = self.prepare_reed_source();
                let bore = self.preview_bore()?;
                let sample = self.solve_junction(source, bore)?;
                let incoming = self.advance_bore(&sample)?;
                self.accept_junction(sample, incoming, slot)?;
            }
        }
        Ok(())
    }

    /// Admit the existing reed and bore ports for graph-scheduled stepping.
    /// Construction, priming, and the legacy block entry point remain usable.
    ///
    /// # Errors
    /// A refused pressure-junction schema leaves the existing schedule intact.
    pub fn enable_port_graph(&mut self) -> Result<(), fs_ports::CoupleError> {
        let graph = crate::port_graph::ReedBoreGraph::new(&self.ports.schemas[0])?;
        self.graph = Some(Box::new(graph));
        Ok(())
    }

    /// Admitted topology when the graph schedule is enabled.
    #[must_use]
    pub fn port_graph(&self) -> Option<&crate::port_graph::PortGraph> {
        self.graph.as_ref().map(|graph| graph.topology())
    }

    pub(crate) fn prepare_reed_source(&mut self) -> ReedSourceSample {
        let t = self.sample_index as f64 * self.dt;
        let p_blow = blowing_envelope(self.reed, t);
        // The opt-in constriction noise is a series source on the mouth side, of rms K(St) x the held blowing pressure per
        // third octave (Oldham and Ukpoho's printed law, the brass row's), silent while the last sample's mouthpiece flow
        // was not forward; without it `p_m` is the blowing pressure itself.
        let p_series = match self.constriction_noise.as_mut() {
            Some(source) => source.pressure_pa(p_blow, self.rho),
            None => 0.0,
        };
        let p_m = p_blow + p_series;
        ReedSourceSample { p_blow, p_series, p_m }
    }

    pub(crate) fn preview_bore(&self) -> Result<BorePreview, AcousticRealizeError> {
        let mut boundary = self.line.boundary_response().map_err(|_|
            AcousticRealizeError::Reed { what: "characteristic boundary left the finite set" })?;
        let shunt_incoming = self
            .register_shunt
            .as_ref()
            .map_or(
                0.0,
                crate::driving_point::regional::outlet::RegisterHoleShunt::s12_history,
            );
        boundary.history += shunt_incoming;
        Ok(BorePreview { boundary, shunt_incoming })
    }

    pub(crate) fn solve_junction(
        &mut self,
        source: ReedSourceSample,
        bore: BorePreview,
    ) -> Result<ReedJunctionSample, AcousticRealizeError> {
        let ReedSourceSample { p_blow, p_series, p_m } = source;
        let BorePreview { boundary, shunt_incoming } = bore;
        let u_body = self.plates.volume_velocity();
        // The opt-in player's tract folds its same-sample impedance into the bore's boundary (`player_tract`): the reed
        // solves against `junction` and `p_junction`, and `tract_step` unfolds the outgoing wave. Without a tract both are
        // the bore's boundary and `p_m`, unchanged.
        let (junction, p_junction, tract_step) = match self.player_tract.as_mut() {
            Some(tract) => {
                let (folded, mouth_pa, step) = tract.fold(p_blow, p_series, boundary, self.zc, u_body)?;
                (folded, mouth_pa, Some(step))
            }
            None => (boundary, p_m, None),
        };
        let p_plus = if self.reed.mass_kg > 0.0 {
            let (pp, y, v) = self.step_massive_scattering(junction, p_junction, u_body)?;
            self.reed_y = y;
            self.reed_v = v;
            pp
        } else if let Some(slit) = self.viscous_slit {
            let outgoing = crate::reed_bore::solve_reed_wave_viscous(
                self.reed, self.rho, self.zc, junction.direct, junction.history,
                p_junction, self.p_plus_prev, u_body, slit,
            )?;
            if self.solver_mode == ReedSolverMode::FastNewton {
                // The old Newton Jacobian describes inviscid flow only.
                // Count this explicit handoff to the shared strict solver.
                self.fast_stats.fallback_samples += 1;
            }
            outgoing
        } else {
            match self.solver_mode {
                ReedSolverMode::Strict => solve_reed_wave(
                    self.reed,
                    self.rho,
                    self.zc,
                    junction.direct,
                    junction.history,
                    p_junction,
                    self.p_plus_prev,
                    u_body,
                )?,
                ReedSolverMode::FastNewton => crate::reed_bore::solve_reed_wave_fast_tolerance(
                    self.reed,
                    self.rho,
                    self.zc,
                    junction.direct,
                    junction.history,
                    p_junction,
                    self.p_plus_prev,
                    u_body,
                    &mut self.fast_stats,
                    self.junction_step_tolerance,
                )?,
            }
        };
        if self.reed.mass_kg == 0.0 {
            let residual = match self.viscous_slit {
                Some(slit) => crate::reed_bore::reed_viscous_flow_mismatch(
                    self.reed, self.rho, self.zc, junction.direct, junction.history,
                    p_junction, p_plus, u_body, slit,
                )?,
                None => crate::reed_bore::reed_flow_mismatch(
                    self.reed, self.rho, self.zc, junction.direct, junction.history,
                    p_junction, p_plus, u_body,
                ),
            }.abs();
            self.junction_residual_max = Some(self.junction_residual_max.unwrap_or(0.0).max(residual));
        }
        let p_plus = match tract_step {
            Some(step) => step.unfold(p_plus),
            None => p_plus,
        };
        Ok(ReedJunctionSample { p_plus, p_m, u_body, tract_step, shunt_incoming })
    }

    pub(crate) fn advance_bore(
        &mut self,
        sample: &ReedJunctionSample,
    ) -> Result<f64, AcousticRealizeError> {
        // Bore (unfolded) coordinates; with a tract it is only the next folded solve's bracket centre.
        self.p_plus_prev = sample.p_plus;
        let p_minus_now = self
            .line
            .push(sample.p_plus)
            .map_err(|_| AcousticRealizeError::Reed {
                what: "characteristic line left the finite set",
            })?
            + sample.shunt_incoming;
        Ok(p_minus_now)
    }

    pub(crate) fn accept_junction(
        &mut self,
        sample: ReedJunctionSample,
        p_minus_now: f64,
        slot: &mut f64,
    ) -> Result<(), AcousticRealizeError> {
        let ReedJunctionSample { p_plus, p_m, u_body, tract_step, .. } = sample;
        if let Some(source) = self.constriction_noise.as_mut() {
            source.record((p_plus - p_minus_now) / self.zc);
        }
        // With a tract, the flow into it is the bore's minus the plates' (`player_tract`), and the reed's opening and
        // jet force below read the mouth pressure the airway then holds at the reed.
        let p_m = match (tract_step, self.player_tract.as_mut()) {
            (Some(step), Some(tract)) => tract.commit(step, (p_plus - p_minus_now) / self.zc - u_body)?,
            _ => p_m,
        };
        if let Some(shunt) = &mut self.register_shunt {
            shunt.step(p_plus).map_err(|_| AcousticRealizeError::Reed {
                what: "register-hole orifice shunt left the finite set",
            })?;
        }
        let p_bore = p_plus + p_minus_now;
        let plate_pa = self.plates.drive_and_radiate(
            p_bore * self.area_bore,
            self.dt,
            self.rho,
            self.listener_m,
        )?;
        let mut p_obs = p_bore;
        p_obs += plate_pa;
        let opening = if self.reed.mass_kg > 0.0 {
            self.reed_y.max(0.0)
        } else {
            crate::reed_bore::aperture_of(self.reed)
                .opening_m(p_m - p_bore)
                .max(0.0)
        };
        let f_jet = (p_m - p_bore) * self.reed.width_m * opening;
        let dfdt = (f_jet - self.f_jet_prev) / self.dt;
        self.f_jet_prev = f_jet;
        // Actual pressure-times-area force is already in N. This legacy
        // on-axis far-field proxy stays on the source clock; its existing
        // observer consumer owns delay. It is not a separate exterior
        // source to add to the physical duct-outlet microphone.
        let jet_pa = self.jet_observer.far_field_at_retarded([dfdt, 0.0, 0.0])
            .map_err(|_| AcousticRealizeError::Reed {
                what: "compact jet radiation left the finite set",
            })?;
        p_obs += jet_pa;
        *slot = p_obs;
        self.last_parts = ReedObserverParts { internal_pa: p_bore, radiated_pa: plate_pa + jet_pa };
        self.sample_index += 1;
        if let Some(tap) = self.opening_tap.as_mut() {
            std::io::Write::write_fmt(tap, format_args!("{:e} {:e}\n", self.reed_y, self.reed_v)).map_err(|_| AcousticRealizeError::Reed {
                what: "reed opening tap write failed",
            })?;
        }
        // Current accepted incoming wave, matching the affine boundary used
        // by the source up to convolution summation roundoff. The line
        // computes storage and dissipation independently on audit.
        let volume = self.dt*(p_plus-p_minus_now)/self.zc;
        self.ports.accept(crate::port_adoption::StepAccount {
            tick:self.sample_index,duration_s:self.dt,storage_change_j:None,
            loss_j:None,included_work_j:0.0,entropy_change_j_k:0.0,tolerance_j:None,
            unavailable: self.register_shunt.as_ref().map(|_| {
                "the accepted bore transfer combines the FIR line and register shunt"
            }),
        },[crate::port_adoption::PortTransfer::work(p_bore*volume,true)]);
        Ok(())
    }

    fn audit_line_window(&self) -> Result<fs_ports::ModuleWindowAudit, fs_ports::CoupleError> {
        use fs_vfit::discretize::FirEnergyError;

        self.ports.audit_with(|step| {
            if step.unavailable.is_some() {
                return;
            }
            // One FIR push seeds the voice. Further pushes must match the
            // accepted port clock, including after a downstream refusal.
            if self.line.fir_steps() != 0
                && Some(self.line.fir_steps()) != step.tick.checked_add(1)
            {
                step.unavailable = Some("FIR state and accepted bore transfer clocks differ");
                return;
            }
            match self.line.last_fir_energy_window(self.zc) {
                Ok(ledger) => {
                    step.storage_change_j = Some(ledger.storage_after_j - ledger.storage_before_j);
                    step.loss_j = Some(ledger.dissipated_j);
                    step.tolerance_j = Some(ledger.tolerance_j);
                }
                Err(error) => {
                    step.unavailable = Some(match error {
                        FirEnergyError::NotPlainFir => "bore line is not a plain FIR",
                        FirEnergyError::NoAcceptedSample => "FIR has no accepted energy sample",
                        FirEnergyError::TapLimitExceeded => "FIR exceeds the energy audit tap limit",
                        FirEnergyError::NoPositiveMargin => "FIR has no certified passivity margin",
                        FirEnergyError::InvalidEnergyScale => "invalid characteristic energy scale",
                        FirEnergyError::NonFiniteEnergy => "FIR energy exceeds the representable range",
                    });
                }
            }
        })
    }
}

crate::port_adoption::impl_ported_module!(ReedBoreVoice, ports, ReedBoreVoice::audit_line_window);

/// A modal string voice hosting the exact-ZOH runtime: per-sample free
/// decay (or a held generalized force) with the model's own observer
/// pressure. Candidate states and energy/loss diagnostics reuse a workspace
/// allocated at construction; the callback does not construct per-sample
/// vectors. All exact-ZOH budget and passivity gates remain active.
pub struct ModalStringVoice {
    model: ModalAcousticTimeModel,
    workspace: ModalAcousticWorkspace,
    held_force: Vec<f64>,
    sample_index: u64,
}

impl ModalStringVoice {
    /// Wrap an admitted model with a held (zero for free decay)
    /// generalized-force vector.
    ///
    /// # Errors
    /// Force-length mismatch against the model's mode count.
    pub fn new(
        model: ModalAcousticTimeModel,
        held_force: Vec<f64>,
    ) -> Result<Self, ModalAcousticTimeError> {
        if held_force.len() != model.modes().len() {
            return Err(ModalAcousticTimeError::ForceCountMismatch {
                expected: model.modes().len(),
                found: held_force.len(),
            });
        }
        let workspace = ModalAcousticWorkspace::new(&model);
        Ok(Self {
            model,
            workspace,
            held_force,
            sample_index: 0,
        })
    }

    /// Total samples rendered since construction.
    #[must_use]
    pub const fn samples_rendered(&self) -> u64 {
        self.sample_index
    }

    /// Advance exactly `out.len()` samples of observer pressure.
    ///
    /// # Errors
    /// Model refusals (budget ceilings, non-finite states).
    pub fn step_block(&mut self, out: &mut [f64]) -> Result<(), ModalAcousticTimeError> {
        for slot in out.iter_mut() {
            let frame = self
                .model
                .step_into(&self.held_force, &mut self.workspace)?;
            *slot = frame.observer_pressure_pa;
            self.sample_index += 1;
        }
        Ok(())
    }
}

/// Typed control deltas applied BETWEEN blocks (control rate). v1 carries
/// the minimal set the current voices support; gesture schedules
/// (bead 3ez8g.2.3) lower into these, and image-swap lifts land with
/// their track beads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlDelta {
    /// Held physical tangential speed and compressive load on a friction port.
    SetFrictionDrive {
        /// Friction-network voice slot.
        voice: usize,
        /// Signed surface speed [m/s].
        speed_m_s: f64,
        /// Nonnegative prescribed normal load [N]; zero releases the port.
        normal_force_n: f64,
    },
    /// Total signed force [N] on a plate reduction's declared footprint.
    SetPlateForce {
        /// Plate voice slot.
        voice: usize,
        /// Zero releases the load while preserving vibration.
        force_n: f64,
    },
    /// Replace one retained mode's held generalized force without changing state.
    /// Zero releases this input; existing vibration continues to decay.
    SetModalForce {
        /// Voice index in the context.
        voice: usize,
        /// Zero-based index in the voice's admitted modal basis.
        mode: usize,
        /// Signed mass-normalized generalized force [N/sqrt(kg)].
        force_n_per_sqrt_kg: f64,
    },
    /// Replace a reed voice's held blowing pressure [Pa].
    SetBlowingPressure {
        /// Voice index in the context.
        voice: usize,
        /// New held pressure [Pa].
        pressure_pa: f64,
    },
    /// Replace a massive reed voice's held generalized closing force [N].
    SetReedClosingForce {
        /// Voice index in the context.
        voice: usize,
        /// Nonnegative generalized closing force [N].
        force_n: f64,
    },
}

/// Canonical generic-control port name for a friction-network drive pair `(speed [m/s], normal_force [N])`.
pub const PORT_FRICTION_DRIVE: &str = "friction_drive";
/// Canonical generic-control port name for a compact plate footprint force `[N]`.
pub const PORT_PLATE_FORCE: &str = "plate_force";
/// Canonical generic-control port name for an indexed retained-mode generalized force `[N/sqrt(kg)]`.
pub const PORT_MODAL_FORCE: &str = "modal_force";
/// Canonical generic-control port name for a reed-bore blowing pressure `[Pa]`.
pub const PORT_BLOWING_PRESSURE: &str = "blowing_pressure";
/// Canonical generic-control port name for a massive reed generalized closing force `[N]`.
pub const PORT_REED_CLOSING_FORCE: &str = "reed_closing_force";

impl ControlDelta {
    /// Lower a legacy [`ControlDelta`] into its canonical dimensioned [`Control`] alias.
    #[must_use]
    pub fn to_control(self) -> Control {
        match self {
            Self::SetFrictionDrive {
                voice,
                speed_m_s,
                normal_force_n,
            } => Control {
                target: ControlTarget::Slot {
                    voice,
                    port: PORT_FRICTION_DRIVE,
                },
                value: GestureValue::pair(speed_m_s, Velocity::DIMS, normal_force_n, Force::DIMS),
            },
            Self::SetPlateForce { voice, force_n } => Control {
                target: ControlTarget::Slot {
                    voice,
                    port: PORT_PLATE_FORCE,
                },
                value: GestureValue::scalar(force_n, Force::DIMS),
            },
            Self::SetModalForce {
                voice,
                mode,
                force_n_per_sqrt_kg,
            } => Control {
                target: ControlTarget::IndexedSlot {
                    voice,
                    port: PORT_MODAL_FORCE,
                    index: mode,
                },
                value: GestureValue::scalar(force_n_per_sqrt_kg, ControlDimension::ModalForce),
            },
            Self::SetBlowingPressure { voice, pressure_pa } => Control {
                target: ControlTarget::Slot {
                    voice,
                    port: PORT_BLOWING_PRESSURE,
                },
                value: GestureValue::scalar(pressure_pa, Pressure::DIMS),
            },
            Self::SetReedClosingForce { voice, force_n } => Control {
                target: ControlTarget::Slot {
                    voice,
                    port: PORT_REED_CLOSING_FORCE,
                },
                value: GestureValue::scalar(force_n, Force::DIMS),
            },
        }
    }
}

/// One applied generic-control record at a block boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct GenericControlRecord {
    /// Block index the control applied BEFORE.
    pub block_index: u64,
    /// The generic control, verbatim.
    pub control: Control,
    /// Human-readable lift description (empty when no state moved).
    pub lift: &'static str,
}

/// One applied-control record: what changed at which block boundary, and
/// what state lift it required (empty = pure input-parameter move). This
/// is the D17 lift map made inspectable.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlRecord {
    /// Block index the delta applied BEFORE.
    pub block_index: u64,
    /// The delta, verbatim.
    pub delta: ControlDelta,
    /// Human-readable lift description (empty when no state moved).
    pub lift: &'static str,
}

/// Typed refusal from the render context.
#[derive(Debug)]
pub enum RenderError {
    /// The original physical acoustic observer refused a pressure sample.
    Acoustic(fs_aeroac::AeroacError),
    /// An original retained BEM field or pressure-channel observation refused.
    BemObservation(fs_bem::observation_transfers::TransferError),
    /// The implicit friction/network owner refused its physical sample.
    Friction(ModalFrictionError),
    /// A previous render refusal left partial state; construct a new context.
    Poisoned,
    /// A voice pressure or an intermediate coherent sum was not representable.
    /// Voices have already advanced, so the context is poisoned.
    NonFinitePressure {
        /// Zero-based sample index within the refused callback.
        sample: usize,
    },
    /// A voice refused mid-block; the context is poisoned.
    Voice(AcousticRealizeError),
    /// The modal voice refused mid-block; the context is poisoned.
    Modal(ModalAcousticTimeError),
    /// A retained bow performance refused; its incomplete callback is discarded.
    #[cfg(feature = "resolved-spatial")]
    Bowed(BowedScheduleError),
    /// A two-way coupled modal network refused its complete sample transaction.
    Coupled(ModalCouplingError),
    /// A control named a voice that does not exist or cannot accept it.
    Control {
        /// What was wrong.
        what: &'static str,
    },
    /// A control named a voice slot beyond the admitted voices.
    UnknownVoice {
        /// The zero-based slot the control named.
        index: usize,
    },
    /// A caller-supplied size exceeds a documented pre-sized budget (block
    /// length versus construction-time scratch, or a block-count product).
    /// This is an admission failure of the request shape, not a control
    /// defect.
    Sizing {
        /// What was wrong.
        what: &'static str,
    },
    /// `block` was called with an empty output slice.
    EmptyBlock,
}

impl core::fmt::Display for RenderError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Acoustic(e) => write!(f, "acoustic observation refusal: {e}"),
            Self::BemObservation(e) => write!(f, "BEM observation refusal: {e}"),
            Self::Friction(e) => write!(f, "friction voice refusal: {e}"),
            Self::Poisoned => write!(
                f,
                "render context has partial state after a render refusal; construct a new context"
            ),
            Self::NonFinitePressure { sample } => {
                write!(
                    f,
                    "render pressure is not representable at callback sample {sample}"
                )
            }
            Self::Voice(e) => write!(f, "voice refusal: {e:?}"),
            Self::Modal(e) => write!(f, "modal voice refusal: {e:?}"),
            #[cfg(feature = "resolved-spatial")]
            Self::Bowed(e) => write!(f, "bowed voice refusal: {e}"),
            Self::Coupled(e) => write!(f, "coupled modal voice refusal: {e}"),
            Self::Control { what } => write!(f, "control refusal: {what}"),
            Self::UnknownVoice { index } => {
                write!(f, "control names unknown voice slot {index}")
            }
            Self::Sizing { what } => write!(f, "sizing refusal: {what}"),
            Self::EmptyBlock => write!(f, "block output slice is empty"),
        }
    }
}

impl std::error::Error for RenderError {}

/// One voice slot: the admitted performance images this context can host.
#[allow(clippy::large_enum_variant)] // a handful of voice slots; boxing would ripple the API
pub enum RenderVoice {
    /// Two-way mechanical network with an implicit driven friction port.
    FrictionModal(Box<FrictionModalVoice>),
    /// A physical bow performance and its compact-body pressure observer.
    /// Bow controls remain owned by the existing sample-clock scheduler; outer
    /// callbacks and other voices' event splits never reset the string or body.
    #[cfg(feature = "resolved-spatial")]
    BowedString(Box<ScheduledBowedRenderer>),
    /// Reed on a characteristic line (wind-reed filling).
    ReedBore(ReedBoreVoice),
    /// Exact-ZOH modal string (string filling).
    ModalString(ModalStringVoice),
    /// Geometry/material-derived compact plate, using the existing body stepper.
    CompactPlate(CompactPlateVoice),
    /// Modal components exchanging two-way physical connection forces.
    CoupledModal(Box<CoupledModalVoice>),
    /// Modal network with an implicit two-body unilateral contact.
    ContactModal(Box<ContactModalVoice>),
    /// Modal network with a jointly solved set of compliant normal contacts.
    MultiContactModal(Box<MultiContactModalVoice>),
}

const REED_CONTROLS: &[ControlSpec] = &[
    ControlSpec::scalar(PORT_BLOWING_PRESSURE, ControlDimension::Si(Pressure::DIMS)),
    ControlSpec::scalar(PORT_REED_CLOSING_FORCE, ControlDimension::Si(Force::DIMS)),
];
const MODAL_FORCE_CONTROLS: &[ControlSpec] = &[ControlSpec::indexed_scalar(
    PORT_MODAL_FORCE,
    ControlDimension::ModalForce,
)];
const FRICTION_MODAL_CONTROLS: &[ControlSpec] = &[
    ControlSpec::pair(
        PORT_FRICTION_DRIVE,
        ControlDimension::Si(Velocity::DIMS),
        ControlDimension::Si(Force::DIMS),
    ),
    ControlSpec::indexed_scalar(PORT_MODAL_FORCE, ControlDimension::ModalForce),
];
const PLATE_CONTROLS: &[ControlSpec] = &[ControlSpec::scalar(
    PORT_PLATE_FORCE,
    ControlDimension::Si(Force::DIMS),
)];
const EMPTY_CONTROLS: &[ControlSpec] = &[];

fn check_declared_control(
    specs: &'static [ControlSpec],
    control: &Control,
) -> Result<&'static ControlSpec, RenderError> {
    let Some(spec) = specs.iter().find(|s| s.port == control.target.port()) else {
        return Err(RenderError::Control {
            what: "undeclared control target for this voice",
        });
    };
    if !spec.matches(&control.target, &control.value) {
        return Err(RenderError::Control {
            what: "control target indexing or physical dimension mismatch",
        });
    }
    Ok(spec)
}

impl Voice<RenderError> for FrictionModalVoice {
    fn sample_period_s(&self) -> f64 {
        FrictionModalVoice::sample_period_s(self)
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        FRICTION_MODAL_CONTROLS
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        check_declared_control(FRICTION_MODAL_CONTROLS, control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_FRICTION_DRIVE,
                    ..
                },
                GestureValue::Pair {
                    first: speed_m_s,
                    second: normal_force_n,
                    ..
                },
            ) => self.validate_drive(FrictionDrive {
                speed_m_s,
                normal_force_n,
            }),
            (
                ControlTarget::IndexedSlot {
                    port: PORT_MODAL_FORCE,
                    index: mode,
                    ..
                },
                GestureValue::Scalar {
                    value: force_n_per_sqrt_kg,
                    ..
                },
            ) => {
                if !force_n_per_sqrt_kg.is_finite() {
                    return Err(RenderError::Control {
                        what: "modal force must be finite N/sqrt(kg)",
                    });
                }
                self.validate_force(*mode, force_n_per_sqrt_kg)
            }
            _ => Err(RenderError::Control {
                what: "undeclared control target for friction-network voice",
            }),
        }
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_FRICTION_DRIVE,
                    ..
                },
                GestureValue::Pair {
                    first: speed_m_s,
                    second: normal_force_n,
                    ..
                },
            ) => {
                self.set_drive_admitted(FrictionDrive {
                    speed_m_s,
                    normal_force_n,
                });
                Ok("")
            }
            (
                ControlTarget::IndexedSlot {
                    port: PORT_MODAL_FORCE,
                    index: mode,
                    ..
                },
                GestureValue::Scalar {
                    value: force_n_per_sqrt_kg,
                    ..
                },
            ) => {
                self.set_force_admitted(*mode, force_n_per_sqrt_kg);
                Ok("")
            }
            _ => unreachable!("validated above"),
        }
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        FrictionModalVoice::step_block(self, out)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
        self
    }
}

#[cfg(feature = "resolved-spatial")]
impl Voice<RenderError> for ScheduledBowedRenderer {
    fn sample_period_s(&self) -> f64 {
        f64::from(self.state().sample_rate_hz()).recip()
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        EMPTY_CONTROLS
    }

    fn validate_ready(&self) -> Result<(), RenderError> {
        if !self.state().has_radiation() {
            return Err(RenderError::Control {
                what: "a mixed bowed voice requires a physical pressure observer",
            });
        }
        Ok(())
    }

    fn validate_block_len(&self, len: usize) -> Result<(), RenderError> {
        self.validate_ready()?;
        let samples = u64::try_from(len).map_err(|_| RenderError::Sizing {
            what: "block length cannot be represented by the sample clock",
        })?;
        if len > self.state().max_block_len() || samples > self.remaining_samples() {
            return Err(RenderError::Sizing {
                what: "callback exceeds a bowed voice's capacity or performance horizon",
            });
        }
        Ok(())
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        check_declared_control(EMPTY_CONTROLS, control)?;
        Ok(())
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        unreachable!("bowed string accepts no runtime controls")
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        self.pressure_block(out).map_err(RenderError::Bowed)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
        self
    }
}

impl Voice<RenderError> for ReedBoreVoice {
    fn sample_period_s(&self) -> f64 {
        self.dt
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        REED_CONTROLS
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        check_declared_control(REED_CONTROLS, control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_BLOWING_PRESSURE,
                    ..
                },
                GestureValue::Scalar {
                    value: pressure_pa, ..
                },
            ) => {
                if !pressure_pa.is_finite() || pressure_pa < 0.0 {
                    return Err(RenderError::Control {
                        what: "blowing pressure must be finite and non-negative",
                    });
                }
                Ok(())
            }
            (
                ControlTarget::Slot {
                    port: PORT_REED_CLOSING_FORCE,
                    ..
                },
                GestureValue::Scalar { value: force_n, .. },
            ) => {
                if !force_n.is_finite() || force_n < 0.0 {
                    return Err(RenderError::Control {
                        what: "reed closing force must be finite and non-negative",
                    });
                }
                if self.reed.mass_kg <= 0.0 {
                    return Err(RenderError::Control {
                        what: "reed closing force requires a massive reed voice",
                    });
                }
                Ok(())
            }
            _ => Err(RenderError::Control {
                what: "undeclared control target for reed-bore voice",
            }),
        }
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_BLOWING_PRESSURE,
                    ..
                },
                GestureValue::Scalar {
                    value: pressure_pa, ..
                },
            ) => {
                self.set_blowing_pressure(pressure_pa);
                Ok("")
            }
            (
                ControlTarget::Slot {
                    port: PORT_REED_CLOSING_FORCE,
                    ..
                },
                GestureValue::Scalar { value: force_n, .. },
            ) => {
                self.set_closing_force(force_n);
                Ok("")
            }
            _ => unreachable!("validated above"),
        }
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        ReedBoreVoice::step_block(self, out).map_err(RenderError::Voice)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
        self
    }
}

impl Voice<RenderError> for ModalStringVoice {
    fn sample_period_s(&self) -> f64 {
        self.model.sample_period_s()
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        MODAL_FORCE_CONTROLS
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        check_declared_control(MODAL_FORCE_CONTROLS, control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::IndexedSlot {
                    port: PORT_MODAL_FORCE,
                    index: mode,
                    ..
                },
                GestureValue::Scalar {
                    value: force_n_per_sqrt_kg,
                    ..
                },
            ) => {
                if !force_n_per_sqrt_kg.is_finite() {
                    return Err(RenderError::Control {
                        what: "modal force must be finite N/sqrt(kg)",
                    });
                }
                if *mode >= self.held_force.len() {
                    return Err(RenderError::Control {
                        what: "modal force index is outside the admitted basis",
                    });
                }
                Ok(())
            }
            _ => Err(RenderError::Control {
                what: "undeclared control target for modal string voice",
            }),
        }
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::IndexedSlot {
                    port: PORT_MODAL_FORCE,
                    index: mode,
                    ..
                },
                GestureValue::Scalar {
                    value: force_n_per_sqrt_kg,
                    ..
                },
            ) => {
                self.held_force[*mode] = force_n_per_sqrt_kg;
                Ok("")
            }
            _ => unreachable!("validated above"),
        }
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        ModalStringVoice::step_block(self, out).map_err(RenderError::Modal)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
        self
    }
}

impl Voice<RenderError> for CompactPlateVoice {
    fn sample_period_s(&self) -> f64 {
        CompactPlateVoice::sample_period_s(self)
    }

    fn accepted_controls(&self) -> &'static [ControlSpec] {
        PLATE_CONTROLS
    }

    fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
        check_declared_control(PLATE_CONTROLS, control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_PLATE_FORCE,
                    ..
                },
                GestureValue::Scalar { value: force_n, .. },
            ) => self.validate_force(force_n),
            _ => Err(RenderError::Control {
                what: "undeclared control target for compact plate voice",
            }),
        }
    }

    fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
        self.validate_control(control)?;
        match (&control.target, control.value) {
            (
                ControlTarget::Slot {
                    port: PORT_PLATE_FORCE,
                    ..
                },
                GestureValue::Scalar { value: force_n, .. },
            ) => {
                self.set_force_admitted(force_n);
                Ok("")
            }
            _ => unreachable!("validated above"),
        }
    }

    fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        CompactPlateVoice::step_block(self, out)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
        self
    }
}

macro_rules! impl_modal_force_voice {
    ($ty:ty) => {
        impl Voice<RenderError> for $ty {
            fn sample_period_s(&self) -> f64 {
                <$ty>::sample_period_s(self)
            }

            fn accepted_controls(&self) -> &'static [ControlSpec] {
                MODAL_FORCE_CONTROLS
            }

            fn validate_control(&self, control: &Control) -> Result<(), RenderError> {
                check_declared_control(MODAL_FORCE_CONTROLS, control)?;
                match (&control.target, control.value) {
                    (
                        ControlTarget::IndexedSlot {
                            port: PORT_MODAL_FORCE,
                            index: mode,
                            ..
                        },
                        GestureValue::Scalar {
                            value: force_n_per_sqrt_kg,
                            ..
                        },
                    ) => {
                        if !force_n_per_sqrt_kg.is_finite() {
                            return Err(RenderError::Control {
                                what: "modal force must be finite N/sqrt(kg)",
                            });
                        }
                        self.validate_force(*mode, force_n_per_sqrt_kg)
                    }
                    _ => Err(RenderError::Control {
                        what: "undeclared control target for modal network voice",
                    }),
                }
            }

            fn apply_control(&mut self, control: &Control) -> Result<&'static str, RenderError> {
                self.validate_control(control)?;
                match (&control.target, control.value) {
                    (
                        ControlTarget::IndexedSlot {
                            port: PORT_MODAL_FORCE,
                            index: mode,
                            ..
                        },
                        GestureValue::Scalar {
                            value: force_n_per_sqrt_kg,
                            ..
                        },
                    ) => {
                        self.set_force_admitted(*mode, force_n_per_sqrt_kg);
                        Ok("")
                    }
                    _ => unreachable!("validated above"),
                }
            }

            fn step_block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
                <$ty>::step_block(self, out)
            }

            fn as_any(&self) -> &dyn core::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                self
            }

            fn into_any(self: Box<Self>) -> Box<dyn core::any::Any> {
                self
            }
        }
    };
}

impl_modal_force_voice!(CoupledModalVoice);
impl_modal_force_voice!(ContactModalVoice);
impl_modal_force_voice!(MultiContactModalVoice);

impl From<RenderVoice> for Box<dyn Voice<RenderError>> {
    fn from(voice: RenderVoice) -> Self {
        match voice {
            RenderVoice::FrictionModal(v) => v,
            #[cfg(feature = "resolved-spatial")]
            RenderVoice::BowedString(v) => v,
            RenderVoice::ReedBore(v) => Box::new(v),
            RenderVoice::ModalString(v) => Box::new(v),
            RenderVoice::CompactPlate(v) => Box::new(v),
            RenderVoice::CoupledModal(v) => v,
            RenderVoice::ContactModal(v) => v,
            RenderVoice::MultiContactModal(v) => v,
        }
    }
}

/// The block render context: an open set of [`Voice`] implementors summed in
/// slot order into one observer channel, advanced a block at a time, with
/// controls applied only at block boundaries and cancellation polled only
/// between blocks. Type erasure happens once at composition (`Box<dyn Voice>`),
/// never per sample.
/// Every hosted voice must use the same physical sample period. Control and
/// callback admission enforce this even when no audio sink is attached.
pub struct RenderContext {
    voices: Vec<Box<dyn Voice<RenderError>>>,
    /// Scratch buffer reused across blocks so summation allocates nothing
    /// after construction.
    scratch: Vec<f64>,
    /// Retain signed pressure residuals until every voice has contributed.
    /// Solo and empty contexts need no extended-precision mix storage.
    pressure_sum: Vec<Dd>,
    blocks_rendered: u64,
    samples_rendered: u64,
    controls_applied: Vec<ControlRecord>,
    generic_controls_applied: Vec<GenericControlRecord>,
    poisoned: bool,
}

impl RenderContext {
    /// Build a context over an open list of boxed [`Voice`] implementors,
    /// pre-sizing the scratch buffer to `max_block` samples (larger blocks
    /// refuse rather than allocate).
    #[must_use]
    pub fn from_voices(voices: Vec<Box<dyn Voice<RenderError>>>, max_block: usize) -> Self {
        let pressure_sum = if voices.len() > 1 {
            vec![Dd::ZERO; max_block]
        } else {
            Vec::new()
        };
        Self {
            voices,
            scratch: vec![0.0; max_block],
            pressure_sum,
            blocks_rendered: 0,
            samples_rendered: 0,
            controls_applied: Vec::new(),
            generic_controls_applied: Vec::new(),
            poisoned: false,
        }
    }

    /// Build a context over legacy [`RenderVoice`] slots, erasing each slot
    /// once into `Box<dyn Voice<RenderError>>` at construction.
    #[must_use]
    pub fn new(voices: Vec<RenderVoice>, max_block: usize) -> Self {
        let boxed = voices.into_iter().map(Into::into).collect();
        Self::from_voices(boxed, max_block)
    }

    /// Blocks rendered so far.
    #[must_use]
    pub const fn blocks_rendered(&self) -> u64 {
        self.blocks_rendered
    }

    /// Samples completed since this context was constructed. Unlike the block
    /// counter, this clock is independent of the callback partition.
    #[must_use]
    pub const fn samples_rendered(&self) -> u64 {
        self.samples_rendered
    }

    /// Construction-time scratch capacity in samples.
    #[must_use]
    pub fn max_block_len(&self) -> usize {
        self.scratch.len()
    }

    /// The applied-control log (the inspectable D17 record for legacy deltas).
    #[must_use]
    pub fn control_log(&self) -> &[ControlRecord] {
        &self.controls_applied
    }

    /// The applied generic-control log (the inspectable D17 record for [`Control`] inputs).
    #[must_use]
    pub fn generic_control_log(&self) -> &[GenericControlRecord] {
        &self.generic_controls_applied
    }

    /// Inspect the declared control specifications for a hosted voice slot.
    #[must_use]
    pub fn voice_controls(&self, index: usize) -> Option<&'static [ControlSpec]> {
        self.voices.get(index).map(|voice| voice.accepted_controls())
    }

    /// Type-erased read-only downcast to a concrete hosted voice type `T`.
    #[must_use]
    pub fn voice_downcast_ref<T: 'static>(&self, index: usize) -> Option<&T> {
        self.voices
            .get(index)
            .and_then(|voice| voice.as_any().downcast_ref::<T>())
    }

    /// Type-erased mutable downcast to a concrete hosted voice type `T`.
    #[must_use]
    pub fn voice_downcast_mut<T: 'static>(&mut self, index: usize) -> Option<&mut T> {
        self.voices
            .get_mut(index)
            .and_then(|voice| voice.as_any_mut().downcast_mut::<T>())
    }

    /// Inspect a hosted bow's state, pending inputs and finite horizon without
    /// allowing its clock to advance behind the shared renderer.
    #[must_use]
    #[cfg(feature = "resolved-spatial")]
    pub fn bowed_performance(&self, index: usize) -> Option<&ScheduledBowedRenderer> {
        self.voices
            .get(index)
            .and_then(|voice| voice.as_any().downcast_ref::<ScheduledBowedRenderer>())
    }

    /// Inspect the accepted friction mechanics without bypassing the shared clock.
    #[must_use]
    pub fn friction_voice(&self, index: usize) -> Option<&FrictionModalVoice> {
        self.voices
            .get(index)
            .and_then(|voice| voice.as_any().downcast_ref::<FrictionModalVoice>())
    }

    /// Inspect a hosted reed-bore voice without bypassing the shared clock.
    #[must_use]
    pub fn reed_voice(&self, index: usize) -> Option<&ReedBoreVoice> {
        self.voices
            .get(index)
            .and_then(|voice| voice.as_any().downcast_ref::<ReedBoreVoice>())
    }

    /// Validate a sink clock using the same physical periods as direct rendering.
    /// Empty contexts can produce silence at any positive rate. This never
    /// retunes a voice or resamples its retained pressure history.
    pub fn validate_sample_rate(&self, sample_rate_hz: u32) -> Result<(), RenderError> {
        self.validate_controls(&[])?;
        if sample_rate_hz == 0 {
            return Err(RenderError::Control {
                what: "output sample rate must be positive",
            });
        }
        let expected = f64::from(sample_rate_hz).recip().to_bits();
        if self
            .voices
            .first()
            .is_some_and(|voice| voice.sample_period_s().to_bits() != expected)
        {
            return Err(RenderError::Control {
                what: "audio sink sample rate must match every hosted voice",
            });
        }
        Ok(())
    }

    fn validate_voice_clocks(&self) -> Result<(), RenderError> {
        if self.poisoned {
            return Err(RenderError::Poisoned);
        }
        let Some(first) = self.voices.first() else {
            return Ok(());
        };
        let expected = first.sample_period_s();
        if !expected.is_finite()
            || expected <= 0.0
            || self
                .voices
                .iter()
                .any(|voice| voice.sample_period_s().to_bits() != expected.to_bits())
        {
            return Err(RenderError::Control {
                what: "all hosted voices must share one positive finite physical sample period",
            });
        }
        Ok(())
    }

    /// Check an entire generic control batch without changing inputs, state or logs.
    ///
    /// # Errors
    /// A poisoned context, unknown voice index, undeclared target, dimension
    /// mismatch, or out-of-range physical value.
    pub fn validate_generic_controls(&self, controls: &[Control]) -> Result<(), RenderError> {
        self.validate_voice_clocks()?;
        for voice in &self.voices {
            voice.validate_ready()?;
        }
        for control in controls {
            let slot = control.target.voice();
            let Some(voice) = self.voices.get(slot) else {
                return Err(RenderError::UnknownVoice { index: slot });
            };
            voice.validate_control(control)?;
        }
        Ok(())
    }

    /// Apply generic controls transactionally at the CURRENT block boundary.
    /// Refusals leave every voice and log untouched.
    ///
    /// # Errors
    /// A poisoned context, unknown voice index, undeclared target, dimension
    /// mismatch, or incompatible/invalid input.
    pub fn apply_generic_controls(&mut self, controls: &[Control]) -> Result<(), RenderError> {
        self.validate_generic_controls(controls)?;
        for control in controls {
            let slot = control.target.voice();
            let lift = self.voices[slot].apply_control(control)?;
            self.generic_controls_applied.push(GenericControlRecord {
                block_index: self.blocks_rendered,
                control: control.clone(),
                lift,
            });
        }
        Ok(())
    }

    /// Check an entire legacy control-delta batch without changing inputs, state
    /// or logs, routing each delta through its canonical [`Control`] alias.
    ///
    /// # Errors
    /// A poisoned context, unknown voice index, or a delta the voice kind
    /// cannot accept.
    pub fn validate_controls(&self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        self.validate_voice_clocks()?;
        for voice in &self.voices {
            voice.validate_ready()?;
        }
        for delta in deltas {
            let control = delta.to_control();
            let slot = control.target.voice();
            let Some(voice) = self.voices.get(slot) else {
                return Err(RenderError::UnknownVoice { index: slot });
            };
            voice.validate_control(&control)?;
        }
        Ok(())
    }

    /// Apply legacy control deltas at the CURRENT block boundary (before the next
    /// `block` call). Refusals leave every voice untouched.
    ///
    /// # Errors
    /// A poisoned context, unknown voice index, or incompatible/invalid input.
    pub fn apply_controls(&mut self, deltas: &[ControlDelta]) -> Result<(), RenderError> {
        self.validate_controls(deltas)?;
        for delta in deltas {
            let control = delta.to_control();
            let slot = control.target.voice();
            let lift = self.voices[slot].apply_control(&control)?;
            self.controls_applied.push(ControlRecord {
                block_index: self.blocks_rendered,
                delta: *delta,
                lift,
            });
        }
        Ok(())
    }

    /// Render exactly one block: advance every voice `out.len()` samples and
    /// sum their physical pressure into the output in exact slot order. No
    /// allocation occurs within the pre-sized maximum and no-alloc voices;
    /// larger blocks refuse.
    /// Ensembles accumulate signed physical pressure with double-double
    /// residuals, preserving quiet sources when louder coherent sources cancel.
    /// The rounded output never feeds back into that sum. Solo voices retain
    /// their original binary64 path; no pressure normalization is applied.
    ///
    /// # Errors
    /// Voice refusals and nonfinite intermediate pressure sums poison the
    /// context (mid-sample state is not rewound); discard that block's partial
    /// output. Later calls refuse without touching output or state. An oversized or empty block
    /// refuses before any state moves and does not poison a healthy context.
    pub fn block(&mut self, out: &mut [f64]) -> Result<(), RenderError> {
        self.validate_block_len(out.len())?;
        let mixed = self.voices.len() > 1;
        if mixed {
            self.pressure_sum[..out.len()].fill(Dd::ZERO);
        } else {
            out.fill(0.0);
        }
        for voice in &mut self.voices {
            let scratch = &mut self.scratch[..out.len()];
            let result = voice.step_block(scratch);
            if let Err(error) = result {
                self.poisoned = true;
                return Err(error);
            }
            if mixed {
                for (sample, (accumulator, pressure)) in self
                    .pressure_sum
                    .iter_mut()
                    .zip(scratch.iter())
                    .enumerate()
                {
                    *accumulator = *accumulator + Dd::from_f64(*pressure);
                    if !(accumulator.hi.is_finite() && accumulator.lo.is_finite()) {
                        self.poisoned = true;
                        return Err(RenderError::NonFinitePressure { sample });
                    }
                }
            } else {
                for (sample, (output, pressure)) in out.iter_mut().zip(scratch.iter()).enumerate() {
                    if !pressure.is_finite() {
                        self.poisoned = true;
                        return Err(RenderError::NonFinitePressure { sample });
                    }
                    *output += *pressure;
                }
            }
        }
        if mixed {
            for (output, accumulator) in out.iter_mut().zip(self.pressure_sum.iter()) {
                *output = accumulator.to_f64();
            }
        }
        self.blocks_rendered += 1;
        // The conversion and both additions were admitted before stepping.
        self.samples_rendered += out.len() as u64;
        Ok(())
    }

    fn validate_block_len(&self, len: usize) -> Result<(), RenderError> {
        if self.poisoned {
            return Err(RenderError::Poisoned);
        }
        if len == 0 {
            return Err(RenderError::EmptyBlock);
        }
        if len > self.scratch.len() {
            return Err(RenderError::Sizing {
                what: "block exceeds the pre-sized maximum; grow max_block at construction",
            });
        }
        let samples = u64::try_from(len).map_err(|_| RenderError::Sizing {
            what: "block length cannot be represented by the sample clock",
        })?;
        if self.samples_rendered.checked_add(samples).is_none()
            || self.blocks_rendered.checked_add(1).is_none()
        {
            return Err(RenderError::Sizing {
                what: "render sample or block clock would overflow",
            });
        }
        self.validate_voice_clocks()?;
        for voice in &self.voices {
            voice.validate_block_len(len)?;
        }
        Ok(())
    }
}

/// Outcome of a gated multi-block render.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedRenderOutcome {
    /// Every requested block rendered.
    Completed {
        /// Blocks rendered.
        blocks: u64,
    },
    /// Cancellation was observed at a block boundary; the render stopped
    /// cleanly after a whole number of blocks (request -> drain the
    /// current block -> stop).
    Cancelled {
        /// Whole blocks rendered before stopping.
        blocks: u64,
    },
}

/// Render `blocks` blocks of `block_len` samples into `out` under a
/// cancellation gate, polling ONLY at block boundaries: an in-flight
/// block always completes (drain semantics), so the rendered prefix is a
/// whole number of blocks and a resumed context continues
/// bitwise-identically from the boundary.
///
/// # Errors
/// Voice refusals, oversized blocks, or an output slice smaller than the
/// requested render.
pub fn render_under_gate(
    context: &mut RenderContext,
    gate: &CancelGate,
    out: &mut [f64],
    block_len: usize,
    blocks: usize,
) -> Result<GatedRenderOutcome, RenderError> {
    let required_samples = block_len.checked_mul(blocks).ok_or(RenderError::Sizing {
        what: "block_len * blocks overflows usize",
    })?;
    if block_len == 0 || out.len() < required_samples {
        return Err(RenderError::Sizing {
            what: "output slice must hold block_len * blocks samples",
        });
    }
    for index in 0..blocks {
        if gate.is_requested() {
            return Ok(GatedRenderOutcome::Cancelled {
                blocks: index as u64,
            });
        }
        let start = index * block_len;
        context.block(&mut out[start..start + block_len])?;
    }
    Ok(GatedRenderOutcome::Completed {
        blocks: blocks as u64,
    })
}
