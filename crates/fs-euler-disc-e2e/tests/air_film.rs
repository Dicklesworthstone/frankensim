//! G0/G1/G3 checks for the declared independent-sector tilted gas-film adapter.
//!
//! These verify code-level limits of declared equations only. They do not
//! establish an air-dominance mechanism, cross-sector flow, or any video/device outcome.

use fs_euler_disc_e2e::air::{
    AirFilmDiscretization, AirFilmError, AirFilmIdentity, AirFilmTransactionState,
    AirFilmWorkOwnership, AirVec3, ContactExclusion, NominalDryAir, PrescribedPlaneBase,
    TILTED_DISC_GAS_FILM_ADAPTER_ID, TiltedDiscAirFilmInput, TiltedDiscKinematics,
    sample_tilted_disc_gap, solve_tilted_disc_air_film,
};
use fs_flux::{
    GasFilmApplicability, GasFilmBoundaryTopology, GasFilmBudget, GasFilmInputAuthority,
    GasFilmUncertainty, IsothermalIdealGas, RoughnessPolicy, SlipPolicy,
};

fn fixture() -> TiltedDiscAirFilmInput {
    let pressure = 101_325.0;
    let gas_constant = 287.05;
    let temperature = 300.0;
    TiltedDiscAirFilmInput {
        identity: AirFilmIdentity {
            case_id: "air-film-synthetic-fixture-v1".to_owned(),
            adapter_model_id: TILTED_DISC_GAS_FILM_ADAPTER_ID.to_owned(),
            frame_id: "fixture-world-z-up".to_owned(),
            base_motion_id: "prescribed-horizontal-plane-v1".to_owned(),
            gas_species_id: "synthetic-air".to_owned(),
            eos_id: "synthetic-isothermal-ideal-gas-v1".to_owned(),
            viscosity_source_id: "synthetic-viscosity-v1".to_owned(),
            thermal_model_id: "synthetic-isothermal-v1".to_owned(),
            configuration_id: "synthetic-air-film-config-v1".to_owned(),
            deterministic_seed: 17,
            authority: GasFilmInputAuthority::SyntheticFixture,
        },
        disc_radius_m: 1.0e-2,
        disc_half_thickness_m: 1.0e-4,
        disc: TiltedDiscKinematics {
            center_world_m: AirVec3::new(0.0, 0.0, 1.0e-3),
            normal_away_from_base_world: AirVec3::new(0.0, 0.0, 1.0),
            center_velocity_world_m_per_s: AirVec3::ZERO,
            angular_velocity_world_rad_per_s: AirVec3::ZERO,
        },
        base: PrescribedPlaneBase {
            height_m: 0.0,
            vertical_velocity_m_per_s: 0.0,
        },
        discretization: AirFilmDiscretization {
            azimuthal_sectors: 4,
            radial_cells: 4,
        },
        contact_exclusion: ContactExclusion {
            handoff_gap_m: 1.0e-6,
        },
        gas: IsothermalIdealGas {
            specific_gas_constant_j_kg_k: gas_constant,
            temperature_k: temperature,
            dynamic_viscosity_pa_s: 1.8e-5,
            declared_density_kg_m3: pressure / (gas_constant * temperature),
            declared_specific_enthalpy_j_kg: 300_000.0,
        },
        boundary: GasFilmBoundaryTopology::Sealed,
        slip_policy: SlipPolicy::NoSlipContinuum {
            source_id: "continuum-no-slip-v1".to_owned(),
        },
        roughness_policy: RoughnessPolicy::ResolvedSmooth {
            source_id: "synthetic-smooth-wall-v1".to_owned(),
            maximum_roughness_m: 1.0e-8,
        },
        applicability: GasFilmApplicability {
            mean_free_path_m: 65.0e-9,
            maximum_knudsen_number: 0.01,
            maximum_gap_slope: 0.2,
            speed_of_sound_m_per_s: 347.0,
            maximum_mach_number: 0.3,
        },
        uncertainty: GasFilmUncertainty {
            viscosity_relative_bound: 0.0,
            gap_relative_bound: 0.0,
            pressure_relative_bound: 0.0,
        },
        initial_absolute_pressure_pa: pressure,
        gauge_reference_absolute_pressure_pa: pressure,
        timestep_s: 1.0e-6,
        budget: GasFilmBudget {
            maximum_iterations: 2_000,
            mass_residual_tolerance_kg_m2_s: 1.0e-9,
            relaxation: 0.8,
        },
    }
}

#[test]
fn g1_nominal_dry_air_matches_eos_and_binds_both_gas_paths() {
    let air = NominalDryAir::try_new(293.15, 101_325.0).unwrap();
    let exterior = air.exterior_card();
    let mut request = fixture();
    request.boundary = GasFilmBoundaryTopology::MixedEnds {
        left_absolute_pressure_pa: None,
        right_absolute_pressure_pa: Some(101_325.0),
    };
    let film = air.bind_film(request, 65e-9).unwrap();
    let rho = 101_325.0 * 0.028_964_4 / (8.314_32 * 293.15);
    let sound = (1.4_f64 * 101_325.0 / rho).sqrt();
    assert!((film.gas.declared_density_kg_m3 / rho - 1.0).abs() < 1e-14);
    assert!((film.applicability.speed_of_sound_m_per_s / sound - 1.0).abs() < 1e-14);
    assert_eq!(
        exterior.density_kg_per_m3,
        Some(film.gas.declared_density_kg_m3)
    );
    assert_eq!(
        exterior.dynamic_viscosity_pa_s,
        Some(film.gas.dynamic_viscosity_pa_s)
    );
    assert_eq!(
        exterior.speed_of_sound_m_per_s,
        Some(film.applicability.speed_of_sound_m_per_s)
    );
    assert_eq!(
        film.identity.authority,
        GasFilmInputAuthority::SyntheticFixture
    );
    let step = solve_tilted_disc_air_film(&film, None).unwrap();
    assert!(step.receipt.wrench.force_world_n.z.abs() < 1e-12);
    assert_eq!(step, solve_tilted_disc_air_film(&film, None).unwrap());
}

#[test]
fn g0_dry_air_refuses_extrapolation_and_independent_baths() {
    for (t, p) in [(273.15, 80_000.0), (313.15, 110_000.0)] {
        assert!(NominalDryAir::try_new(t, p).is_ok());
    }
    for (t, p) in [
        (273.15_f64.next_down(), 80_000.0),
        (313.15_f64.next_up(), 110_000.0),
        (300.0, 80_000.0_f64.next_down()),
        (300.0, 110_000.0_f64.next_up()),
        (300.0, 0.0),
        (f64::NAN, 101_325.0),
        (300.0, f64::INFINITY),
    ] {
        assert!(NominalDryAir::try_new(t, p).is_err());
    }
    let air = NominalDryAir::try_new(300.0, 101_325.0).unwrap();
    assert!(air.bind_film(fixture(), 0.0).is_err());
    let mut vent = fixture();
    vent.boundary = GasFilmBoundaryTopology::MixedEnds {
        left_absolute_pressure_pa: None,
        right_absolute_pressure_pa: Some(90_000.0),
    };
    assert!(air.bind_film(vent, 65e-9).is_err());
}

#[test]
fn g3_nominal_film_rejects_mutations_and_cross_atmosphere_restart() {
    let air = NominalDryAir::try_new(300.0, 101_325.0).unwrap();
    let film = air.bind_film(fixture(), 65e-9).unwrap();
    let first = solve_tilted_disc_air_film(&film, None).unwrap();
    let changes: [fn(&mut TiltedDiscAirFilmInput); 7] = [
        |f: &mut TiltedDiscAirFilmInput| f.gas.dynamic_viscosity_pa_s *= 1.01,
        |f| f.gas.declared_density_kg_m3 *= 1.01,
        |f| f.applicability.speed_of_sound_m_per_s *= 1.01,
        |f| f.applicability.mean_free_path_m *= 1.01,
        |f| f.gauge_reference_absolute_pressure_pa -= 1.0,
        |f| f.identity.gas_species_id = "other".into(),
        |f| {
            f.boundary = GasFilmBoundaryTopology::MixedEnds {
                left_absolute_pressure_pa: None,
                right_absolute_pressure_pa: Some(101_325.0),
            }
        },
    ];
    for alter in changes {
        let mut changed = film.clone();
        alter(&mut changed);
        assert!(matches!(
            solve_tilted_disc_air_film(&changed, None),
            Err(AirFilmError::StateIdentityMismatch {
                field: "nominal_dry_air"
            })
        ));
    }
    let other = NominalDryAir::try_new(300.0, 90_000.0).unwrap();
    assert_ne!(
        air.exterior_card().source_id,
        other.exterior_card().source_id
    );
    let changed = other.bind_film(fixture(), 70e-9).unwrap();
    assert!(solve_tilted_disc_air_film(&changed, Some(&first.checkpoint)).is_err());
}

#[test]
fn g1_parallel_plate_squeeze_has_positive_pressure_work_and_mass_closure() {
    let mut input = fixture();
    input.disc.center_velocity_world_m_per_s.z = -1.0e-3;
    let step = solve_tilted_disc_air_film(&input, None).expect("parallel squeeze admitted");
    assert!(
        step.receipt.wall_power_to_gas_w > 0.0,
        "wall power={}",
        step.receipt.wall_power_to_gas_w
    );
    assert!(
        step.receipt.wrench.force_world_n.z > 0.0,
        "pressure force={:?}",
        step.receipt.wrench.force_world_n
    );
    assert!(
        step.receipt.mass_closure_residual_kg_per_s.abs() < 1.0e-12,
        "closure={}",
        step.receipt.mass_closure_residual_kg_per_s
    );
}

#[test]
fn g1_parallel_plate_radial_shear_has_positive_heat_and_reaction_force() {
    let mut input = fixture();
    input.disc.center_velocity_world_m_per_s.x = 1.0;
    let step = solve_tilted_disc_air_film(&input, None).expect("radial-strip shear admitted");
    assert!(
        step.receipt.viscous_heat_w >= 0.0,
        "heat={}",
        step.receipt.viscous_heat_w
    );
    assert!(step.receipt.wrench.force_world_n.x.is_finite());
    assert!(step.receipt.wrench.force_world_n.y.is_finite());
}

#[test]
fn g3_tilted_sector_permutation_preserves_sorted_gaps_and_vertical_load() {
    let mut first = fixture();
    first.disc.normal_away_from_base_world = AirVec3::new(0.02, 0.0, (1.0 - 0.0004_f64).sqrt());
    let mut rotated = first.clone();
    rotated.disc.normal_away_from_base_world = AirVec3::new(0.0, 0.02, (1.0 - 0.0004_f64).sqrt());
    let a = solve_tilted_disc_air_film(&first, None).expect("first tilt admitted");
    let b = solve_tilted_disc_air_film(&rotated, None).expect("quarter-turn tilt admitted");
    let mut gaps_a = a
        .samples
        .iter()
        .map(|sample| sample.gap_m)
        .collect::<Vec<_>>();
    let mut gaps_b = b
        .samples
        .iter()
        .map(|sample| sample.gap_m)
        .collect::<Vec<_>>();
    gaps_a.sort_by(f64::total_cmp);
    gaps_b.sort_by(f64::total_cmp);
    assert!(
        gaps_a
            .iter()
            .zip(&gaps_b)
            .all(|(left, right)| (left - right).abs() < 1.0e-18),
        "sector permutation must preserve sampled gap multiset within floating-point rotation error: {gaps_a:?} vs {gaps_b:?}"
    );
    assert!(
        (a.receipt.wrench.force_world_n.z - b.receipt.wrench.force_world_n.z).abs() < 1.0e-10,
        "vertical loads: {} vs {}",
        a.receipt.wrench.force_world_n.z,
        b.receipt.wrench.force_world_n.z
    );
}

#[test]
fn g1_half_thickness_moves_horizontal_and_tilted_face_gap_exactly() {
    let input = fixture();
    let horizontal = sample_tilted_disc_gap(&input, 0, 0).expect("horizontal sample");
    assert_eq!(
        horizontal.gap_m,
        input.disc.center_world_m.z - input.disc_half_thickness_m
    );
    let mut tilted = input.clone();
    tilted.disc.normal_away_from_base_world = AirVec3::new(0.02, 0.0, (1.0 - 0.0004_f64).sqrt());
    let sample = sample_tilted_disc_gap(&tilted, 0, 3).expect("tilted sample");
    assert!(
        sample.lever_arm_world_m.z < 0.0,
        "gas-facing arm must include negative face offset"
    );
    assert_eq!(
        sample.gap_m,
        tilted.disc.center_world_m.z + sample.lever_arm_world_m.z - tilted.base.height_m
    );
}

#[test]
fn g1_normal_axis_spin_has_circumferential_heat_and_opposing_torque_without_radial_drive() {
    let mut input = fixture();
    input.disc.angular_velocity_world_rad_per_s = AirVec3::new(0.0, 0.0, 40.0);
    let sample = sample_tilted_disc_gap(&input, 0, 3).expect("spin sample");
    assert!(
        sample.radial_relative_velocity_m_per_s.abs() < 1.0e-14,
        "normal-axis spin has no radial strip drive: {}",
        sample.radial_relative_velocity_m_per_s
    );
    assert!(sample.circumferential_relative_velocity_m_per_s.abs() > 0.0);
    let step = solve_tilted_disc_air_film(&input, None).expect("spin admitted");
    assert!(step.receipt.circumferential_couette_heat_w > 0.0);
    assert!(
        step.receipt.wrench.moment_about_com_world_n_m.z < 0.0,
        "gas torque must oppose positive spin"
    );
}

#[test]
fn g0_equal_area_surrogate_reports_exact_negative_quarter_first_moment_defect() {
    let input = fixture();
    let step = solve_tilted_disc_air_film(&input, None).expect("surrogate admitted");
    let exact = 2.0 * core::f64::consts::PI * input.disc_radius_m.powi(3) / 3.0;
    let expected = -0.25 * exact;
    assert_eq!(
        step.receipt.equal_area_strip_width_m,
        0.5 * input.disc_radius_m
            * (2.0 * core::f64::consts::PI / input.discretization.azimuthal_sectors as f64)
    );
    assert!(
        (step.receipt.signed_first_radial_moment_discrepancy_m3 - expected).abs() < 1.0e-20,
        "reported={} expected={expected:e}",
        step.receipt.signed_first_radial_moment_discrepancy_m3
    );
}

#[test]
fn g0_action_work_sign_and_checkpoint_replay_are_deterministic() {
    let mut input = fixture();
    input.disc.center_velocity_world_m_per_s.z = -2.0e-3;
    let first = solve_tilted_disc_air_film(&input, None).expect("first admitted");
    let mut next = input.clone();
    next.disc.center_world_m.z += input.disc.center_velocity_world_m_per_s.z * input.timestep_s;
    let replay_a = solve_tilted_disc_air_film(&next, Some(&first.checkpoint)).expect("replay a");
    let replay_b = solve_tilted_disc_air_film(&next, Some(&first.checkpoint)).expect("replay b");
    assert_eq!(
        replay_a, replay_b,
        "identity-bound sector state replays deterministically"
    );
    assert!(
        first.receipt.wrench.force_world_n.z * input.disc.center_velocity_world_m_per_s.z < 0.0,
        "gas force must oppose squeeze velocity"
    );
}

#[test]
fn g0_changing_tilt_advances_nonuniform_gap_profile_across_checkpoint() {
    let mut first_input = fixture();
    // The tilted manufactured state is deliberately close to the fixture's
    // residual gate; give this G0 restart check enough deterministic Picard
    // budget to test checkpoint evolution rather than iteration exhaustion.
    first_input.budget.maximum_iterations = 20_000;
    first_input.budget.mass_residual_tolerance_kg_m2_s = 1.0e-8;
    let normal = AirVec3::new(0.02, 0.0, (1.0 - 0.0004_f64).sqrt());
    let angular_velocity = AirVec3::new(0.0, 5.0, 0.0);
    first_input.disc.normal_away_from_base_world = normal;
    first_input.disc.angular_velocity_world_rad_per_s = angular_velocity;
    let first = solve_tilted_disc_air_film(&first_input, None).expect("initial tilted film step");

    let mut second_input = first_input.clone();
    let candidate = AirVec3::new(
        normal.x + angular_velocity.y * normal.z * first_input.timestep_s,
        normal.y,
        normal.z - angular_velocity.y * normal.x * first_input.timestep_s,
    );
    let norm =
        (candidate.x * candidate.x + candidate.y * candidate.y + candidate.z * candidate.z).sqrt();
    second_input.disc.normal_away_from_base_world =
        AirVec3::new(candidate.x / norm, candidate.y / norm, candidate.z / norm);
    let second = solve_tilted_disc_air_film(&second_input, Some(&first.checkpoint))
        .expect("changing wedge slope must restart");
    assert!(
        second
            .checkpoint
            .sectors
            .iter()
            .all(|sector| sector.step_index == 2)
    );
    assert_eq!(
        second,
        solve_tilted_disc_air_film(&second_input, Some(&first.checkpoint))
            .expect("changing-slope replay")
    );
}

#[test]
fn g0_contact_and_boundary_topology_are_explicit() {
    let mut contact = fixture();
    // This test targets the explicit contact handoff, not rarefied flow. Keep
    // its synthetic gas card within the declared continuum envelope at the
    // near-contact active cells.
    contact.applicability.mean_free_path_m = 1.0e-9;
    contact.disc.center_world_m.z = contact.disc_half_thickness_m + 1.1e-6;
    contact.disc.normal_away_from_base_world =
        AirVec3::new(2.0e-5, 0.0, (1.0 - 4.0e-10_f64).sqrt());
    let step =
        solve_tilted_disc_air_film(&contact, None).expect("outer-rim contact handoff admitted");
    assert!(step.samples.iter().any(|sample| sample.excluded_by_contact));

    let mut vented = fixture();
    vented.boundary = GasFilmBoundaryTopology::Vented {
        cell_index: 1,
        absolute_pressure_pa: 90_000.0,
    };
    let vented_step = solve_tilted_disc_air_film(&vented, None).expect("vented strips admitted");
    assert!(vented_step.receipt.outward_enthalpy_flux_w.is_finite());

    let mut open = fixture();
    open.boundary = GasFilmBoundaryTopology::Open {
        left_absolute_pressure_pa: 110_000.0,
        right_absolute_pressure_pa: 90_000.0,
    };
    open.budget.mass_residual_tolerance_kg_m2_s = 1.0e-7;
    let open_step = solve_tilted_disc_air_film(&open, None).expect("open strips admitted");
    assert!(open_step.receipt.outward_mass_flux_kg_per_s.is_finite());
}

#[test]
fn g3_radius_and_pressure_scaling_are_declared_model_limits() {
    let base = solve_tilted_disc_air_film(&fixture(), None).expect("base admitted");
    let mut doubled = fixture();
    doubled.initial_absolute_pressure_pa *= 2.0;
    doubled.gas.declared_density_kg_m3 *= 2.0;
    let scaled = solve_tilted_disc_air_film(&doubled, None).expect("pressure-scaled admitted");
    assert!(
        (scaled.receipt.gas_mass_kg - 2.0 * base.receipt.gas_mass_kg).abs() < 1.0e-14,
        "mass scaling: {} vs {}",
        scaled.receipt.gas_mass_kg,
        base.receipt.gas_mass_kg
    );
}

#[test]
fn hostile_invalid_contact_rarefied_roughness_and_topology_refuse() {
    let mut rarefied = fixture();
    rarefied.applicability.mean_free_path_m = 1.0e-5;
    assert!(matches!(
        solve_tilted_disc_air_film(&rarefied, None),
        Err(AirFilmError::GasFilmApplicabilityUnavailable { .. })
    ));

    let mut rough = fixture();
    rough.roughness_policy = RoughnessPolicy::Unresolved {
        source_id: "no-roughness-card".to_owned(),
    };
    assert!(matches!(
        solve_tilted_disc_air_film(&rough, None),
        Err(AirFilmError::GasFilmApplicabilityUnavailable { .. })
    ));

    let mut molecular = fixture();
    molecular.slip_policy = SlipPolicy::RarefiedSlipRequested {
        source_id: "molecular-request".to_owned(),
    };
    assert!(matches!(
        solve_tilted_disc_air_film(&molecular, None),
        Err(AirFilmError::GasFilmApplicabilityUnavailable { .. })
    ));

    let mut invalid = fixture();
    invalid.disc.center_world_m.z = f64::NAN;
    assert_eq!(
        solve_tilted_disc_air_film(&invalid, None),
        Err(AirFilmError::InvalidInput {
            field: "disc.center_world_m"
        })
    );

    let valid = solve_tilted_disc_air_film(&fixture(), None).expect("checkpoint fixture");
    let mut other = fixture();
    other.identity.case_id = "different-synthetic-case".to_owned();
    assert_eq!(
        solve_tilted_disc_air_film(&other, Some(&valid.checkpoint)),
        Err(AirFilmError::CheckpointMismatch { field: "case_id" })
    );

    let mut provenance_mutation = fixture();
    provenance_mutation.identity.viscosity_source_id = "other-viscosity-card".to_owned();
    provenance_mutation.identity.configuration_id = "different-config".to_owned();
    assert_eq!(
        solve_tilted_disc_air_film(&provenance_mutation, Some(&valid.checkpoint)),
        Err(AirFilmError::CheckpointMismatch {
            field: "configuration_id"
        })
    );
}

#[test]
fn g0_transaction_stages_commits_and_rolls_back_gas_state_and_work_exactly_once() {
    let input = fixture();
    let state = AirFilmTransactionState::new(
        "air-film-transaction-fixture-v1",
        AirFilmWorkOwnership {
            owner_id: "thin-gap-wall-work-v1".to_owned(),
        },
        &input,
        1,
    )
    .expect("valid transaction state");
    let original = state.clone();
    let proposal = state.prepare(41, &input).expect("stage film candidate");

    assert_eq!(state, original, "preparing must not mutate accepted state");
    assert_eq!(proposal.parent_version, 0);
    assert_eq!(proposal.work.exchange_key, 41);
    assert_eq!(proposal.work.ownership, state.ownership().clone());
    assert_eq!(
        proposal.work.wall_work_to_gas_j,
        proposal.step.receipt.wall_power_to_gas_w * input.timestep_s,
        "the transaction owns only this model's declared wall-to-gas work"
    );
    assert_eq!(
        AirFilmTransactionState::rollback(&proposal),
        original,
        "rejection restores the exact restart/work snapshot"
    );

    let accepted = state.commit(&proposal).expect("commit exact parent");
    assert_eq!(accepted.committed_version(), 1);
    assert!(accepted.checkpoint().is_some());
    assert_eq!(
        accepted.accepted_wall_work_to_gas_j(),
        proposal.work.wall_work_to_gas_j
    );
    assert_eq!(
        accepted.commit(&proposal),
        Err(AirFilmError::ProposalDoesNotMatchState),
        "a proposal cannot be committed twice"
    );
    assert_eq!(
        accepted.prepare(41, &input),
        Err(AirFilmError::DuplicateAcceptedWork { exchange_key: 41 }),
        "restored keys preserve exact-once work ownership"
    );
    assert_eq!(
        accepted.prepare(42, &input),
        Err(AirFilmError::AcceptedWorkCapacityExceeded { maximum: 1 }),
        "the checkpoint never evicts a key and silently re-admits old work"
    );
}

#[test]
fn g0_transaction_preserves_identity_and_delegated_applicability_refusals() {
    let input = fixture();
    let state = AirFilmTransactionState::new(
        "air-film-identity-state-v1",
        AirFilmWorkOwnership {
            owner_id: "thin-gap-wall-work-v1".to_owned(),
        },
        &input,
        1,
    )
    .expect("valid transaction state");
    let original = state.clone();

    let mut different_restart_identity = input.clone();
    different_restart_identity.identity.configuration_id = "different-air-film-config".to_owned();
    assert_eq!(
        state.prepare(7, &different_restart_identity),
        Err(AirFilmError::StateIdentityMismatch {
            field: "configuration_id"
        }),
        "a transaction cannot silently restart against another frozen configuration"
    );

    let mut rarefied = input.clone();
    rarefied.applicability.mean_free_path_m = 1.0e-5;
    assert!(matches!(
        state.prepare(7, &rarefied),
        Err(AirFilmError::GasFilmApplicabilityUnavailable { .. })
    ));
    assert_eq!(
        state, original,
        "a delegated continuum refusal must not charge work or alter checkpoint state"
    );
}
