//! Gauntlet G0-G5 verification for material-point enthalpy and reversible
//! shear transport across splitting, merging, and returning contact footprints
//! (`frankensim-m9s9n`).

use std::rc::Rc;

use fs_mbd_material::contact_footprint::{
    ContactFootprintSegment, ContactFootprintTransport, ContactInterfaceConfig,
    FootprintStepInput, FootprintTransportError, FreeSurfaceShearPolicy, FrictionTemperatureLaw,
    MaterialTrackSpec, MaterialVelocityStationMap, SolidSide, TrackTopology,
    periodic_moving_band_analytic_temp_rise_k,
};
use fs_thermal::enthalpy::{DepositionError, MaterialId, StepConfig, ThermalLaw};
use fs_tribo::partial_slip::NormalPatchAuthority;

/// Simple constant-Cp linear caloric law `h(T) = cp * (T - t_ref)` for
/// independent analytical and conservation verification.
struct ConstantCpLaw {
    cp_j_kg_k: f64,
    t_ref_k: f64,
}

impl ThermalLaw for ConstantCpLaw {
    fn temperature_k(&self, specific_h_j_kg: f64) -> Result<f64, DepositionError> {
        let t = self.t_ref_k + specific_h_j_kg / self.cp_j_kg_k;
        if t.is_finite() && t > 1.0 && t < 5_000.0 {
            Ok(t)
        } else {
            Err(DepositionError::MaterialDomain)
        }
    }

    fn maximum_temperature_slope(&self) -> f64 {
        1.0 / self.cp_j_kg_k
    }
}

fn default_law() -> Rc<dyn ThermalLaw> {
    Rc::new(ConstantCpLaw {
        cp_j_kg_k: 500.0,
        t_ref_k: 300.0,
    })
}

fn build_belt_on_track(
    n_belt: usize,
    n_track: usize,
    belt_topology: TrackTopology,
    track_topology: TrackTopology,
    conductivity_a: f64,
    conductivity_b: f64,
    friction: FrictionTemperatureLaw,
    free_policy: FreeSurfaceShearPolicy,
) -> ContactFootprintTransport {
    let law = default_law();
    let track_a = MaterialTrackSpec {
        side: SolidSide::A,
        topology: belt_topology,
        material_id: MaterialId(1),
        thermal_law: Rc::clone(&law),
        length_m: 1.0,
        width_m: 0.05,
        thickness_m: 0.004,
        density_kg_m3: 2_000.0,
        conductivity_w_m_k: conductivity_a,
        cell_count: n_belt,
        initial_specific_h_j_kg: 0.0,
        ambient_k: 300.0,
        ambient_htc_w_m2_k: 0.0, // Insulated!
    };
    let track_b = MaterialTrackSpec {
        side: SolidSide::B,
        topology: track_topology,
        material_id: MaterialId(1),
        thermal_law: law,
        length_m: 1.0,
        width_m: 0.05,
        thickness_m: 0.004,
        density_kg_m3: 2_000.0,
        conductivity_w_m_k: conductivity_b,
        cell_count: n_track,
        initial_specific_h_j_kg: 0.0,
        ambient_k: 300.0,
        ambient_htc_w_m2_k: 0.0, // Insulated!
    };
    let interface = ContactInterfaceConfig {
        model_id: "m9s9n-two-region-partial-slip".to_string(),
        source_id: "synthetic-test-card-v1".to_string(),
        authority: NormalPatchAuthority::SyntheticFixture,
        friction,
        tangential_stiffness_n_per_m3: 2.0e7,
        partial_slip_onset_fraction: 0.35,
        partial_slip_hardening_fraction: 0.45,
        elastic_compliance_share_a: 0.5,
        heat_partition_a: 0.5,
        thermal_contact_resistance_m2_k_w: 1.0e-4,
        free_surface_shear: free_policy,
        thermal_step: StepConfig {
            max_dt_s: 0.02,
            energy_tolerance_j: 1.0e-9,
        },
        combined_energy_tolerance_j: 1.0e-9,
    };
    ContactFootprintTransport::new(track_a, track_b, interface).expect("transport constructs")
}

/// G0: Insulated periodic sliding belt returning over the same track for >2
/// full revolutions verifies exact First-Law conservation of total heat plus
/// elastic shear storage and Second-Law nonnegativity of every dissipation channel.
#[test]
fn g0_insulated_returning_belt_exact_heat_and_elastic_storage_conservation() {
    let mut sim = build_belt_on_track(
        20,
        20,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        15.0,
        15.0,
        FrictionTemperatureLaw::Constant {
            static_mu: 0.35,
            kinetic_mu: 0.30,
        },
        FreeSurfaceShearPolicy::Retain,
    );

    let belt_speed = 0.8; // m/s => 2.4 m travel over 3.0 s (>2 full belt revolutions!)
    let dt = 0.025;
    let steps = 120usize;
    let normal_line_load = 1_600.0; // N/m => 480 N total normal load across 0.30 m (32 kPa)
    let footprint = [ContactFootprintSegment {
        segment_id: 1,
        x_min_m: 0.25,
        x_max_m: 0.55,
        normal_line_load_n_per_m: normal_line_load,
        lateral_slip_velocity_mps: 0.0,
    }];

    let mut origin_a = 0.0;
    let mut max_step_residual = 0.0_f64;
    for _ in 0..steps {
        let receipt = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: origin_a,
                        velocity_mps: belt_speed,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &footprint,
                },
                || false,
            )
            .expect("insulated returning belt step succeeds");

        assert!(receipt.active_overlap_count > 0);
        assert!(receipt.friction_heat_j >= 0.0);
        assert!(receipt.mismatch_heat_j >= 0.0);
        assert!(receipt.remap_heat_j >= 0.0);
        assert!(receipt.free_surface_relax_heat_j == 0.0);
        assert!(
            receipt.external_ambient_heat_j.abs() <= 1.0e-12,
            "insulated belt/track must have zero ambient heat exchange, got {}",
            receipt.external_ambient_heat_j
        );
        max_step_residual = max_step_residual.max(receipt.combined_energy_residual_j.abs());
        origin_a += belt_speed * dt;
    }

    assert!(
        max_step_residual <= 1.0e-10,
        "worst per-step First-Law residual {max_step_residual:.3e} J exceeded 1e-10 J"
    );
    let cum_res = sim.cumulative_energy_residual_j();
    assert!(
        cum_res.abs() <= 1.0e-9,
        "cumulative First-Law residual {cum_res:.3e} J exceeded 1e-9 J"
    );

    // Total mechanical work should be substantial and match ~mu_k * N * v * T.
    let w_total = sim.cumulative_mechanical_work_j();
    let expected_gross_slide_work =
        0.30 * (normal_line_load * 0.30) * belt_speed * (steps as f64 * dt);
    assert!(
        (w_total - expected_gross_slide_work).abs() / expected_gross_slide_work < 0.03,
        "mechanical work {w_total:.3} J should track steady gross-slide work {expected_gross_slide_work:.3} J"
    );

    // Every single cell on the returning periodic belt was swept >2x and warmed up!
    let temps_belt = sim.temperatures_a_k().expect("belt temps");
    let min_belt_t = temps_belt.iter().copied().fold(f64::INFINITY, f64::min);
    let max_belt_t = temps_belt.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_belt_t > 300.5,
        "every returning belt material point must carry accumulated heat: min={min_belt_t:.3} K"
    );
    assert!(max_belt_t >= min_belt_t);

    // Track cells inside [0.25, 0.55] must be much hotter than far track ends.
    let temps_track = sim.temperatures_b_k().expect("track temps");
    let mid_track_t = temps_track[8]; // s in [0.40, 0.45], dead center of contact
    let end_track_t = temps_track[0]; // s in [0.00, 0.05], outside contact
    assert!(
        mid_track_t > end_track_t + 1.0,
        "contacted track interior ({mid_track_t:.3} K) must be hotter than uncontacted end ({end_track_t:.3} K)"
    );

    // Retained elastic shear energy must be strictly positive on both belt and track.
    assert!(sim.elastic_energy_a_j() > 0.0);
    assert!(sim.elastic_energy_b_j() > 0.0);
}

/// G1: Spatial refinement against the independent closed-form Fourier-series
/// solution for a translating heat band on a periodic conducting ring.
#[test]
fn g1_translating_heat_source_mesh_refinement_convergence() {
    let ring_len = 1.0;
    let width = 0.05;
    let thickness = 0.004;
    let density = 2_000.0;
    let cp = 500.0;
    let k_cond = 40.0; // alpha = 40 / (2000 * 500) = 4e-5 m^2/s
    let alpha = k_cond / (density * cp);
    let band_width = 0.20;
    let band_center_0 = 0.10;
    let speed = 0.40; // m/s
    let total_time = 1.20; // s -> translates 0.48 m around ring
    let normal_line_load = 500.0; // N/m -> 100 N total
    let mu = 0.25;
    // Steady gross-slide heat rate routed 100% into Solid B (heat_partition_a = 0.0,
    // high tangential stiffness so elastic ramp is negligible) -> P = mu * N * v = 10 W.
    let expected_power_w = mu * (normal_line_load * band_width) * speed;

    let mut l2_errors = Vec::new();
    let mut remap_heats = Vec::new();

    for &n_cells in &[16usize, 32usize, 64usize] {
        let law = default_law();
        let track_a = MaterialTrackSpec {
            side: SolidSide::A,
            topology: TrackTopology::PeriodicLoop,
            material_id: MaterialId(1),
            thermal_law: Rc::clone(&law),
            length_m: ring_len,
            width_m: width,
            thickness_m: thickness,
            density_kg_m3: density,
            conductivity_w_m_k: 0.0, // Adiabatic rider so 100% of heat stays in ring B
            cell_count: n_cells,
            initial_specific_h_j_kg: 0.0,
            ambient_k: 300.0,
            ambient_htc_w_m2_k: 0.0,
        };
        let track_b = MaterialTrackSpec {
            side: SolidSide::B,
            topology: TrackTopology::PeriodicLoop,
            material_id: MaterialId(1),
            thermal_law: law,
            length_m: ring_len,
            width_m: width,
            thickness_m: thickness,
            density_kg_m3: density,
            conductivity_w_m_k: k_cond,
            cell_count: n_cells,
            initial_specific_h_j_kg: 0.0,
            ambient_k: 300.0,
            ambient_htc_w_m2_k: 0.0,
        };
        let interface = ContactInterfaceConfig {
            model_id: "m9s9n-translating-source-oracle".to_string(),
            source_id: "analytic-fourier-moving-band".to_string(),
            authority: NormalPatchAuthority::SyntheticFixture,
            friction: FrictionTemperatureLaw::Constant {
                static_mu: mu,
                kinetic_mu: mu,
            },
            tangential_stiffness_n_per_m3: 1.0e10, // Stiff elastic ramp -> near-pure Coulomb heat
            partial_slip_onset_fraction: 0.4,
            partial_slip_hardening_fraction: 0.5,
            elastic_compliance_share_a: 0.5,
            heat_partition_a: 0.0, // 100% heat into conducting ring B
            thermal_contact_resistance_m2_k_w: 1.0e9, // Insulate cross-body heat transfer for pure 1-ring PDE oracle
            free_surface_shear: FreeSurfaceShearPolicy::RelaxToEnthalpy,
            thermal_step: StepConfig {
                max_dt_s: 0.01,
                energy_tolerance_j: 1.0e-9,
            },
            combined_energy_tolerance_j: 1.0e-9,
        };

        let mut sim = ContactFootprintTransport::new(track_a, track_b, interface).expect("sim");
        // Scale time steps inversely with N so spatial & temporal errors refine together.
        let n_steps = 3 * n_cells;
        let dt = total_time / (n_steps as f64);

        for step_idx in 0..n_steps {
            let t_mid = (step_idx as f64 + 0.5) * dt;
            let c_mid = band_center_0 + speed * t_mid;
            let seg = [ContactFootprintSegment {
                segment_id: 1,
                x_min_m: c_mid - 0.5 * band_width,
                x_max_m: c_mid + 0.5 * band_width,
                normal_line_load_n_per_m: normal_line_load,
                lateral_slip_velocity_mps: 0.0,
            }];
            sim.step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: speed * (step_idx as f64) * dt,
                        velocity_mps: speed,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &seg,
                },
                || false,
            )
            .expect("refinement step succeeds");
        }

        assert!(sim.cumulative_energy_residual_j().abs() <= 1.0e-9);

        let temps_b = sim.temperatures_b_k().expect("ring B temps");
        let ds = ring_len / (n_cells as f64);
        let mut sq_err = 0.0_f64;
        let mut sq_ref = 0.0_f64;
        for (i, &t_num) in temps_b.iter().enumerate() {
            let x_mid = (i as f64 + 0.5) * ds;
            let dt_ref = periodic_moving_band_analytic_temp_rise_k(
                x_mid,
                total_time,
                ring_len,
                band_center_0,
                band_width,
                speed,
                expected_power_w,
                density * cp,
                alpha,
                width,
                thickness,
                96,
            );
            let dt_num = t_num - 300.0;
            let err = dt_num - dt_ref;
            sq_err += err * err * ds;
            sq_ref += dt_ref * dt_ref * ds;
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        l2_errors.push(rel_l2);
        remap_heats.push(sim.cumulative_remap_heat_j());
    }

    assert!(
        l2_errors[1] < l2_errors[0] && l2_errors[2] < l2_errors[1],
        "L2 error vs analytic moving-band PDE must decrease monotonically under refinement: {l2_errors:?}"
    );
    assert!(
        l2_errors[2] < 0.03,
        "finest mesh (N=64) must match analytic moving-band temperature profile within 3%: got {:.4}",
        l2_errors[2]
    );
    assert!(
        remap_heats[2] <= remap_heats[0] + 1.0e-12,
        "sub-cell remap heat must not grow on mesh refinement: {remap_heats:?}"
    );
}

/// G2: Full contact lifecycle — empty -> birth -> elastic buildup -> split (1->2,
/// zero spurious loss) -> slide & heat -> merge (2->1, exact convex remap) ->
/// lift-off (testing both Retain and RelaxToEnthalpy policies).
#[test]
fn g2_contact_birth_split_merge_and_liftoff_conservation() {
    for policy in [
        FreeSurfaceShearPolicy::Retain,
        FreeSurfaceShearPolicy::RelaxToEnthalpy,
    ] {
        let mut sim = build_belt_on_track(
            10,
            10,
            TrackTopology::Open,
            TrackTopology::Open,
            12.0,
            12.0,
            FrictionTemperatureLaw::Constant {
                static_mu: 0.45,
                kinetic_mu: 0.35,
            },
            policy,
        );

        let dt = 0.01;
        // Phase 0: No contact yet (empty segments).
        let r0 = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &[],
                },
                || false,
            )
            .expect("empty step");
        assert_eq!(r0.active_overlap_count, 0);
        assert_eq!(r0.active_thermal_link_count, 0);
        assert!(r0.combined_energy_residual_j.abs() <= 1.0e-12);

        // Phase 1: Contact birth on [0.2, 0.8] with small sticking elastic shear buildup.
        let single_seg = [ContactFootprintSegment {
            segment_id: 10,
            x_min_m: 0.2,
            x_max_m: 0.8,
            normal_line_load_n_per_m: 500.0,
            lateral_slip_velocity_mps: 0.0,
        }];
        let r_birth = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.015,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &single_seg,
                },
                || false,
            )
            .expect("birth step");
        assert_eq!(r_birth.active_overlap_count, 6);
        assert!(sim.total_elastic_energy_j() > 0.0);
        assert!(r_birth.combined_energy_residual_j.abs() <= 1.0e-11);

        // Phase 2: Split footprint [0.2, 0.8] -> [0.2, 0.4] and [0.6, 0.8] (opening a central gap!).
        let split_segs = [
            ContactFootprintSegment {
                segment_id: 20,
                x_min_m: 0.2,
                x_max_m: 0.4,
                normal_line_load_n_per_m: 500.0,
                lateral_slip_velocity_mps: 0.0,
            },
            ContactFootprintSegment {
                segment_id: 21,
                x_min_m: 0.6,
                x_max_m: 0.8,
                normal_line_load_n_per_m: 500.0,
                lateral_slip_velocity_mps: 0.0,
            },
        ];
        let e_before_split = sim.total_elastic_energy_j();
        // Zero-slip step across exact cell boundaries: Retain must lose ZERO elastic energy!
        let r_split = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &split_segs,
                },
                || false,
            )
            .expect("split step");
        assert_eq!(r_split.active_overlap_count, 4);
        assert!(r_split.combined_energy_residual_j.abs() <= 1.0e-11);
        if policy == FreeSurfaceShearPolicy::Retain {
            assert!(
                (sim.total_elastic_energy_j() - e_before_split).abs() <= 1.0e-12,
                "contact split under Retain must conserve stored shear energy exactly"
            );
            assert_eq!(r_split.remap_heat_j, 0.0);
        } else {
            assert!(
                r_split.free_surface_relax_heat_j > 0.0,
                "RelaxToEnthalpy must convert newly freed center-gap shear directly into enthalpy"
            );
        }

        // Phase 3: Slide the split patches (creating unequal shear between patches & gap),
        // then merge back into [0.2, 0.8] across partial-cell translation!
        let mut x_a = 0.0;
        for _ in 0..8 {
            let r_slide = sim
                .step(
                    &FootprintStepInput {
                        dt_s: dt,
                        station_a: MaterialVelocityStationMap::RigidTranslation {
                            origin_x_m: x_a,
                            velocity_mps: 0.5,
                        },
                        station_b: MaterialVelocityStationMap::RigidTranslation {
                            origin_x_m: 0.0,
                            velocity_mps: 0.0,
                        },
                        segments: &split_segs,
                    },
                    || false,
                )
                .expect("split slide step");
            assert!(r_slide.combined_energy_residual_j.abs() <= 1.0e-10);
            x_a += 0.5 * dt;
        }

        // Merge back to single wide footprint [0.2, 0.8].
        let r_merge = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: x_a,
                        velocity_mps: 0.25,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &single_seg,
                },
                || false,
            )
            .expect("merge step");
        assert!(r_merge.active_overlap_count >= 6);
        assert!(r_merge.combined_energy_residual_j.abs() <= 1.0e-10);

        // Phase 4: Full lift-off (`segments = &[]`).
        let r_lift = sim
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: x_a,
                        velocity_mps: 0.0,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &[],
                },
                || false,
            )
            .expect("lift-off step");
        assert_eq!(r_lift.active_overlap_count, 0);
        assert_eq!(r_lift.active_thermal_link_count, 0);
        assert!(r_lift.combined_energy_residual_j.abs() <= 1.0e-10);
        if policy == FreeSurfaceShearPolicy::RelaxToEnthalpy {
            assert_eq!(sim.total_elastic_energy_j(), 0.0);
        } else {
            assert!(sim.total_elastic_energy_j() > 0.0);
        }

        assert!(sim.cumulative_energy_residual_j().abs() <= 1.0e-9);
    }
}

/// G2: Compare reversal on a heated previously swept surface vs reversal on a
/// fresh cold surface, AND compare repeated strokes from identical mechanical
/// inputs — demonstrating emergent history sensitivity strictly from material-point
/// enthalpy and stored shear transport.
#[test]
fn g2_reversal_on_fresh_vs_heated_surface_and_repeated_strokes() {
    let thermal_softening = FrictionTemperatureLaw::LinearThermalSensitivity {
        t_ref_k: 300.0,
        static_mu_ref: 0.50,
        kinetic_mu_ref: 0.42,
        slope_per_k: -0.02, // -2%/K thermal softening -> strong measurable fade on heating
        min_factor: 0.35,
        max_factor: 1.5,
    };

    let dt = 0.02;
    let v_fwd = 0.75; // m/s
    // 20 kN/m across 0.25 m × 0.05 m = 0.40 MPa industrial brake/clutch contact pressure
    // (generates ~1.5 kW frictional heating so the 4 mm track warms ~10 K in 0.8 s,
    // producing >10% thermal fade without saturating the 0.35 floor clamp).
    let seg_heated_zone = [ContactFootprintSegment {
        segment_id: 1,
        x_min_m: 0.20,
        x_max_m: 0.45,
        normal_line_load_n_per_m: 20_000.0,
        lateral_slip_velocity_mps: 0.0,
    }];

    // Case 1: Forward stroke heats the track under [0.20, 0.45], then reverse OVER THE SAME HEATED TRACK.
    let mut sim_heated = build_belt_on_track(
        16,
        16,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        10.0,
        10.0,
        thermal_softening,
        FreeSurfaceShearPolicy::Retain,
    );
    let mut pos_a = 0.0;
    for _ in 0..40 {
        sim_heated
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: pos_a,
                        velocity_mps: v_fwd,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &seg_heated_zone,
                },
                || false,
            )
            .expect("forward heating pass");
        pos_a += v_fwd * dt;
    }

    // Now reverse over the ALREADY HEATED track [0.20, 0.45].
    let mut rev_force_heated_sum = 0.0;
    let mut rev_work_heated = 0.0;
    let mut pos_rev_h = pos_a;
    for _ in 0..15 {
        let r = sim_heated
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: pos_rev_h,
                        velocity_mps: -v_fwd,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &seg_heated_zone,
                },
                || false,
            )
            .expect("reverse on heated track");
        rev_force_heated_sum += r.total_tangent_force_n[0].abs();
        rev_work_heated += r.mechanical_work_j;
        pos_rev_h -= v_fwd * dt;
    }

    // Case 2: Identical reverse stroke executed on a FRESH COLD track (still at 300 K, zero shear).
    let mut sim_fresh = build_belt_on_track(
        16,
        16,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        10.0,
        10.0,
        thermal_softening,
        FreeSurfaceShearPolicy::Retain,
    );
    let mut rev_force_fresh_sum = 0.0;
    let mut rev_work_fresh = 0.0;
    let mut pos_rev_f = pos_a;
    for _ in 0..15 {
        let r = sim_fresh
            .step(
                &FootprintStepInput {
                    dt_s: dt,
                    station_a: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: pos_rev_f,
                        velocity_mps: -v_fwd,
                    },
                    station_b: MaterialVelocityStationMap::RigidTranslation {
                        origin_x_m: 0.0,
                        velocity_mps: 0.0,
                    },
                    segments: &seg_heated_zone,
                },
                || false,
            )
            .expect("reverse on fresh track");
        rev_force_fresh_sum += r.total_tangent_force_n[0].abs();
        rev_work_fresh += r.mechanical_work_j;
        pos_rev_f -= v_fwd * dt;
    }

    // Thermal softening on the heated surface must produce strictly lower mean
    // reversing friction force and work than reversing on the fresh cold track!
    assert!(
        rev_force_heated_sum < rev_force_fresh_sum * 0.92,
        "reversal on heated surface ({rev_force_heated_sum:.3} N) must show clear thermal softening vs fresh surface ({rev_force_fresh_sum:.3} N)"
    );
    assert!(
        rev_work_heated < rev_work_fresh * 0.92,
        "reversing work on heated track ({rev_work_heated:.3} J) must be lower than fresh track ({rev_work_fresh:.3} J)"
    );
    assert!(sim_heated.cumulative_energy_residual_j().abs() <= 1.0e-9);
    assert!(sim_fresh.cumulative_energy_residual_j().abs() <= 1.0e-9);

    // Case 3: Repeated strokes with IDENTICAL mechanical inputs on the same device.
    let mut sim_repeat = build_belt_on_track(
        16,
        16,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        10.0,
        10.0,
        thermal_softening,
        FreeSurfaceShearPolicy::Retain,
    );
    let mut stroke_works = Vec::new();
    let mut stroke_peak_temps = Vec::new();
    for _stroke in 0..3 {
        let mut work_this_stroke = 0.0;
        let mut x_s = 0.0;
        for _ in 0..30 {
            let r = sim_repeat
                .step(
                    &FootprintStepInput {
                        dt_s: dt,
                        station_a: MaterialVelocityStationMap::RigidTranslation {
                            origin_x_m: x_s,
                            velocity_mps: v_fwd,
                        },
                        station_b: MaterialVelocityStationMap::RigidTranslation {
                            origin_x_m: 0.0,
                            velocity_mps: 0.0,
                        },
                        segments: &seg_heated_zone,
                    },
                    || false,
                )
                .expect("repeated stroke step");
            work_this_stroke += r.mechanical_work_j;
            x_s += v_fwd * dt;
        }
        let peak_t = sim_repeat
            .temperatures_b_k()
            .expect("temps")
            .into_iter()
            .fold(0.0_f64, f64::max);
        stroke_works.push(work_this_stroke);
        stroke_peak_temps.push(peak_t);
    }

    // Identical mechanical inputs across strokes 1 -> 2 -> 3 must yield
    // strictly increasing material-point temperature and decreasing mechanical work!
    assert!(
        stroke_peak_temps[1] > stroke_peak_temps[0] + 1.0
            && stroke_peak_temps[2] > stroke_peak_temps[1] + 0.5,
        "repeated strokes must accumulate material-point temperature: {stroke_peak_temps:?}"
    );
    assert!(
        stroke_works[1] < stroke_works[0] * 0.95 && stroke_works[2] < stroke_works[1],
        "repeated strokes from identical mechanical inputs must evolve measurably due to carried enthalpy/shear: {stroke_works:?}"
    );
    assert!(sim_repeat.cumulative_energy_residual_j().abs() <= 1.0e-9);
}

/// G4 & G5: Hostile input refusals, cancellation with strict atomic rollback
/// (zero partial mutation), and bitwise determinism across independent runs.
#[test]
fn g4_g5_hostile_refusals_atomic_rollback_and_bitwise_determinism() {
    let friction = FrictionTemperatureLaw::LinearThermalSensitivity {
        t_ref_k: 300.0,
        static_mu_ref: 0.42,
        kinetic_mu_ref: 0.36,
        slope_per_k: -0.01,
        min_factor: 0.5,
        max_factor: 1.5,
    };

    let mut sim_a = build_belt_on_track(
        12,
        12,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        14.0,
        14.0,
        friction,
        FreeSurfaceShearPolicy::Retain,
    );
    let mut sim_b = build_belt_on_track(
        12,
        12,
        TrackTopology::PeriodicLoop,
        TrackTopology::Open,
        14.0,
        14.0,
        friction,
        FreeSurfaceShearPolicy::Retain,
    );

    let seg = [ContactFootprintSegment {
        segment_id: 1,
        x_min_m: 0.15,
        x_max_m: 0.55,
        normal_line_load_n_per_m: 450.0,
        lateral_slip_velocity_mps: 0.05,
    }];

    // Run 10 identical steps on both sims and confirm bitwise equality.
    for k in 0..10usize {
        let input = FootprintStepInput {
            dt_s: 0.02,
            station_a: MaterialVelocityStationMap::AffineStationVelocity {
                origin_x_m: (k as f64) * 0.012,
                stretch: 1.0,
                base_velocity_mps: 0.6,
                velocity_gradient_per_s: 0.05,
            },
            station_b: MaterialVelocityStationMap::RigidTranslation {
                origin_x_m: 0.0,
                velocity_mps: 0.0,
            },
            segments: &seg,
        };
        let ra = sim_a.step(&input, || false).expect("sim_a step");
        let rb = sim_b.step(&input, || false).expect("sim_b step");
        assert_eq!(ra.time_s.to_bits(), rb.time_s.to_bits());
        assert_eq!(
            ra.total_tangent_force_n[0].to_bits(),
            rb.total_tangent_force_n[0].to_bits()
        );
        assert_eq!(
            ra.total_tangent_force_n[1].to_bits(),
            rb.total_tangent_force_n[1].to_bits()
        );
        assert_eq!(
            ra.mechanical_work_j.to_bits(),
            rb.mechanical_work_j.to_bits()
        );
        assert_eq!(
            ra.combined_energy_residual_j.to_bits(),
            rb.combined_energy_residual_j.to_bits()
        );
    }

    let snapshot_time = sim_a.time_s().to_bits();
    let snapshot_h = sim_a.thermal().energy_j().to_bits();
    let snapshot_shear_a = sim_a.shear_a().to_vec();
    let snapshot_shear_b = sim_a.shear_b().to_vec();
    let snapshot_temps_a: Vec<u64> = sim_a
        .temperatures_a_k()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();

    // 1. Overlapping segments must refuse cleanly.
    let overlapping = [
        ContactFootprintSegment {
            segment_id: 1,
            x_min_m: 0.1,
            x_max_m: 0.4,
            normal_line_load_n_per_m: 300.0,
            lateral_slip_velocity_mps: 0.0,
        },
        ContactFootprintSegment {
            segment_id: 2,
            x_min_m: 0.35,
            x_max_m: 0.6,
            normal_line_load_n_per_m: 300.0,
            lateral_slip_velocity_mps: 0.0,
        },
    ];
    let err_ov = sim_a
        .step(
            &FootprintStepInput {
                dt_s: 0.02,
                station_a: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.5,
                },
                station_b: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.0,
                },
                segments: &overlapping,
            },
            || false,
        )
        .expect_err("overlapping segments must refuse");
    assert!(matches!(err_ov, FootprintTransportError::InvalidInput(_)));

    // 2. Non-positive dt and NaN velocity must refuse cleanly.
    let err_dt = sim_a
        .step(
            &FootprintStepInput {
                dt_s: 0.0,
                station_a: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.5,
                },
                station_b: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.0,
                },
                segments: &seg,
            },
            || false,
        )
        .expect_err("zero dt must refuse");
    assert!(matches!(err_dt, FootprintTransportError::InvalidInput(_)));

    let err_nan = sim_a
        .step(
            &FootprintStepInput {
                dt_s: 0.02,
                station_a: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: f64::NAN,
                },
                station_b: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.0,
                },
                segments: &seg,
            },
            || false,
        )
        .expect_err("NaN velocity must refuse");
    assert!(matches!(err_nan, FootprintTransportError::InvalidInput(_)));

    // 3. Cancellation must refuse cleanly with zero state mutation.
    let err_cancel = sim_a
        .step(
            &FootprintStepInput {
                dt_s: 0.02,
                station_a: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.12,
                    velocity_mps: 0.5,
                },
                station_b: MaterialVelocityStationMap::RigidTranslation {
                    origin_x_m: 0.0,
                    velocity_mps: 0.0,
                },
                segments: &seg,
            },
            || true,
        )
        .expect_err("cancellation must refuse");
    assert!(matches!(err_cancel, FootprintTransportError::Cancelled));

    // Verify strict bit-identical atomic rollback across all 4 refusals.
    assert_eq!(sim_a.time_s().to_bits(), snapshot_time);
    assert_eq!(sim_a.thermal().energy_j().to_bits(), snapshot_h);
    assert_eq!(sim_a.shear_a(), snapshot_shear_a.as_slice());
    assert_eq!(sim_a.shear_b(), snapshot_shear_b.as_slice());
    let after_temps_a: Vec<u64> = sim_a
        .temperatures_a_k()
        .unwrap()
        .into_iter()
        .map(f64::to_bits)
        .collect();
    assert_eq!(after_temps_a, snapshot_temps_a);
}
