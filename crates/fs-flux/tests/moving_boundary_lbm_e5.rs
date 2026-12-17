//! Phase E5 canonical contribution gate for `frankensim-ext-flux-lbm-moving-4v7w`
//! (`e5.moving_boundary_lbm`):
//! 1. `fs-lbm` D2Q9 moving-wall Couette deck with PO-14 equal-and-opposite
//!    boundary-relative wall impulse/torque/work balance + fresh-cell wall-topology
//!    transition mass/momentum ledger (`transition_wall_topology`).
//! 2. `fs-flux::ale` discrete Geometric Conservation Law (GCL) audit on deforming
//!    affine triangle meshes (`audit_affine_triangle_gcl2`) with exact interior edge
//!    cancellation and mid-step collapse refusal.
//! 3. `fs-flux::hydraulics` compliant-line Korteweg-Moens wave speed & Method-of-
//!    Characteristics (MOC) water-hammer solver verified against the exact Joukowsky
//!    closed-form G1 oracle (`Delta_p = rho * a * u_0`), aerated-gas bulk modulus,
//!    cavitation inception model-card validity refusal, gas-charged accumulator,
//!    check/relief/spool/leakage valves, and coupled pump-accumulator-cylinder
//!    First-Law power-to-heat closure.
//! 4. Bit-exact replay and 4/4 hostile twin refusals.

use fs_flux::ale::{AleGclError2, audit_affine_triangle_gcl2};
use fs_flux::hydraulics::{
    CavitationPolicy, CavitationRegime, CompliantPipeSpec, FluidCardAuthority,
    HydraulicAccumulator, HydraulicFluidCard, HydraulicValveKind, HydraulicsError,
    audit_cavitation_inception, evaluate_hydraulic_valve, evaluate_pump_accumulator_cylinder_step,
    simulate_water_hammer_moc,
};
use fs_flux::trimesh::TriMesh;
use fs_lbm::{Cell, Grid};
use fs_math::det;
use fs_solid::Mesh2;

fn build_two_triangle_unit_square_trimesh() -> TriMesh {
    let m2 = Mesh2 {
        nodes: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        elems: vec![vec![0, 1, 2], vec![0, 2, 3]],
        patches: Vec::new(),
    };
    TriMesh::from_mesh2(&m2)
}

#[test]
fn g1_lbm_moving_couette_fresh_cell_ledger_and_ale_gcl_verification() {
    // 1. D2Q9 moving-wall Couette flow: stationary bottom wall (y=0), moving top wall (y=ny-1, u_w=0.04)
    let (nx, ny) = (8usize, 12usize);
    let mut grid = Grid::uniform(nx, ny, 0.8);
    grid.periodic_x = true;
    grid.periodic_y = false;
    let mut wall_vel = vec![[0.0_f64; 2]; nx * ny];
    let mut top_mask = vec![false; nx * ny];
    let mut bot_mask = vec![false; nx * ny];
    let u_wall = 0.04_f64;
    for x in 0..nx {
        let i_bot = grid.idx(x, 0);
        let i_top = grid.idx(x, ny - 1);
        grid.flags[i_bot] = Cell::Wall;
        grid.flags[i_top] = Cell::Wall;
        wall_vel[i_top] = [u_wall, 0.0];
        top_mask[i_top] = true;
        bot_mask[i_bot] = true;
    }

    let mut scratch = Vec::new();
    let mut last_top = fs_lbm::core2::MovingWallMomentumExchange2::default();
    // Advance past viscous diffusion time H^2 / nu = (ny-2)^2 / ((tau-0.5)/3) ~ 1440 steps
    // so the Couette shear profile reaches steady state before comparing opposing wall impulses.
    for _ in 0..1500 {
        last_top = grid.step_with_moving_wall_momentum(
            &mut scratch,
            &top_mask,
            &wall_vel,
            [0.0, 0.0],
        );
    }
    let last_bot = grid.step_with_moving_wall_momentum(
        &mut scratch,
        &bot_mask,
        &wall_vel,
        [0.0, 0.0],
    );
    // Verify PO-14 discrete momentum-exchange balance on top moving wall:
    // wall_impulse + fluid_population_impulse == wall_velocity_mass_impulse!
    let bal_x = (last_top.wall_impulse[0] + last_top.fluid_population_impulse[0]
        - last_top.wall_velocity_mass_impulse[0])
        .abs();
    let bal_y = (last_top.wall_impulse[1] + last_top.fluid_population_impulse[1]
        - last_top.wall_velocity_mass_impulse[1])
        .abs();
    assert!(bal_x < 1.0e-13 && bal_y < 1.0e-13, "PO-14 LBM balance defect: ({bal_x:e}, {bal_y:e})");
    // Top wall moves right (+x), so fluid drags it left (-x), doing negative work on wall (wall drives fluid!),
    // while stationary bottom wall receives opposite (+x) shear impulse and zero work!
    assert!(last_top.wall_impulse[0] < 0.0 && last_top.wall_work < 0.0);
    assert!(last_bot.wall_impulse[0] > 0.0 && last_bot.wall_work == 0.0);
    assert!(
        (last_top.wall_impulse[0] + last_bot.wall_impulse[0]).abs()
            < 0.05 * last_top.wall_impulse[0].abs(),
        "steady Couette top ({:e}) and bottom ({:e}) shear impulses must oppose",
        last_top.wall_impulse[0],
        last_bot.wall_impulse[0]
    );
    // Linear Couette shear velocity profile strictly monotone from bottom to top:
    let u_lo = grid.moments(grid.idx(0, 2)).u[0];
    let u_mid = grid.moments(grid.idx(0, ny / 2)).u[0];
    let u_hi = grid.moments(grid.idx(0, ny - 3)).u[0];
    assert!(u_lo > 0.0 && u_lo < u_mid && u_mid < u_hi && u_hi < u_wall);

    // 2. Atomic fresh-cell wall-topology transition ledger (shift one interior obstacle cell right):
    let mut grid2 = Grid::uniform(8, 8, 0.8);
    grid2.periodic_x = true;
    grid2.periodic_y = true;
    let wall_idx = grid2.idx(3, 3);
    grid2.flags[wall_idx] = Cell::Wall;
    let mut next_walls = vec![false; 64];
    next_walls[grid2.idx(4, 3)] = true; // cell (3,3) becomes fresh fluid; cell (4,3) becomes covered wall!
    let tr = grid2.transition_wall_topology(&next_walls);
    assert_eq!(tr.covered_fluid_cells, 1);
    assert_eq!(tr.fresh_fluid_cells, 1);
    assert!(tr.fresh_donor_samples >= 4);
    assert!((tr.net_mass_change - (tr.fresh_mass - tr.removed_mass)).abs() < 1.0e-14);

    // 3. fs-flux ALE discrete GCL audit on deforming affine triangle mesh + mid-step collapse refusal:
    let mesh = build_two_triangle_unit_square_trimesh();
    // Non-rigid affine shear + expansion:
    let next_verts = [[0.0, 0.0], [1.15, 0.05], [1.25, 1.18], [-0.08, 1.10]];
    let gcl = audit_affine_triangle_gcl2(&mesh, &next_verts, 0.01).unwrap();
    assert!(
        gcl.worst_abs_cell_defect() < 1.0e-14,
        "ALE GCL per-cell defect too large: {:e}",
        gcl.worst_abs_cell_defect()
    );
    assert!(gcl.worst_abs_interior_cancellation() < 1.0e-14);
    assert!(gcl.total_area_defect().abs() < 1.0e-14);

    // Hostile ALE refusal: inverting a vertex across the diagonal triggers collapse refusal!
    let collapsed = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
    assert!(matches!(
        audit_affine_triangle_gcl2(&mesh, &collapsed, 0.01),
        Err(AleGclError2::DegenerateCell { .. } | AleGclError2::TrajectoryCollapse { .. })
    ));
}

#[test]
fn g1_hydraulic_water_hammer_joukowsky_aerated_cavitation_and_pump_cylinder_network() {
    // 1. Exact Joukowsky water-hammer G1 oracle on frictionless compliant steel water pipe!
    let water = HydraulicFluidCard::deaerated_water_20c_estimate();
    let pipe = CompliantPipeSpec {
        length_m: 1_000.0,
        diameter_m: 0.25,
        wall_thickness_m: 0.010,
        wall_youngs_modulus_pa: 210.0e9, // steel
        darcy_friction_factor: 0.0,
    };
    let a_expected = det::sqrt(
        water.bulk_modulus_pa
            / (water.density_kg_m3
                * (1.0 + (pipe.diameter_m / pipe.wall_thickness_m) * (water.bulk_modulus_pa / pipe.wall_youngs_modulus_pa))),
    );
    let a_calc = pipe.wave_speed_m_s(&water, 1.0e6, 293.15).unwrap();
    assert!((a_calc - a_expected).abs() < 1.0e-9);

    // Instantaneous closure (t_close = 0 < 2*L/a ~ 1.56 s) -> exact Joukowsky surge Delta_p == rho*a*u0!
    // Use p_res = 2.0 MPa so reflected negative rarefaction wave (p_res - rho*a*u0 ~ 0.72 MPa) stays > p_vapor!
    let wh = simulate_water_hammer_moc(
        &water,
        &pipe,
        2.0e6,
        293.15,
        1.0,
        0.0,
        40,
        2.0 * pipe.length_m / a_calc,
        CavitationPolicy::RefuseBelowVaporPressure,
        &mut || false,
    )
    .unwrap();
    assert!(
        wh.joukowsky_rel_err < 1.0e-12,
        "MOC frictionless rapid closure must match exact Joukowsky surge: rel_err={:e}",
        wh.joukowsky_rel_err
    );
    assert!(!wh.cavitation_detected);

    // 2. Aerated/dissolved gas dramatically reduces effective bulk modulus at low pressure
    //    and compresses back toward pure liquid K at high pressure!
    let oil = HydraulicFluidCard::iso_vg46_mineral_oil_estimate();
    let k_low = oil.effective_bulk_modulus_pa(2.0e5, 313.15).unwrap();
    let k_high = oil.effective_bulk_modulus_pa(2.0e7, 313.15).unwrap();
    assert!(k_low < 0.1 * oil.bulk_modulus_pa, "entrained air must soften K_eff at 2 bar");
    assert!(k_high > 0.9 * oil.bulk_modulus_pa, "high pressure compresses air restoring K_eff");

    // 3. Cavitation inception receipt & strict single-phase refusal below vapor pressure:
    let cav_inc = audit_cavitation_inception(
        &water,
        50_000.0,
        12.0, // q_dyn = 0.5*998.2*144 = 71.9 kPa -> sigma = (50k-2.34k)/71.9k = 0.66 < 1.0 => Inception!
        293.15,
        CavitationPolicy::AuditWithReceipt,
    )
    .unwrap();
    assert_eq!(cav_inc.regime, CavitationRegime::Inception);
    assert!(matches!(
        audit_cavitation_inception(&water, 1_500.0, 2.0, 293.15, CavitationPolicy::RefuseBelowVaporPressure),
        Err(HydraulicsError::CavitationRefused { .. })
    ));

    // 4. Gas-charged accumulator + check/relief/spool/leakage valves + First-Law pump-cylinder network:
    let acc = HydraulicAccumulator {
        precharge_volume_m3: 0.010, // 10 L
        precharge_pressure_pa: 8.0e6,
        polytropic_exponent: 1.4,
    };
    let v_16 = acc.stored_fluid_volume_m3(16.0e6).unwrap();
    let c_16 = acc.capacitance_m3_per_pa(16.0e6).unwrap();
    let e_16 = acc.stored_energy_j(16.0e6).unwrap();
    // Verify capacitance dV/dp against central FD:
    let dp = 100.0;
    let dv_dp_fd =
        (acc.stored_fluid_volume_m3(16.0e6 + dp).unwrap() - acc.stored_fluid_volume_m3(16.0e6 - dp).unwrap())
            / (2.0 * dp);
    assert!((c_16 - dv_dp_fd).abs() / c_16 < 1.0e-7 && v_16 > 0.003 && e_16 > 10_000.0);

    // Check valve blocks reverse flow strictly:
    let chk_rev = evaluate_hydraulic_valve(
        &oil,
        HydraulicValveKind::CheckValve {
            area_m2: 1.0e-4,
            discharge_coeff: 0.65,
            cracking_pressure_pa: 5.0e4,
        },
        1.0e5,
        2.0e6,
        313.15,
    )
    .unwrap();
    assert_eq!(chk_rev.volume_flow_m3_s, 0.0);

    // Coupled pump -> relief -> accumulator -> spool -> cylinder step: exact First-Law power closure!
    let net_step = evaluate_pump_accumulator_cylinder_step(
        &oil,
        18.0e6,
        1.0e5,
        313.15,
        1.2e-3,
        HydraulicValveKind::AnnularLeakage {
            diameter_m: 0.030,
            radial_clearance_m: 20.0e-6,
            land_length_m: 0.025,
        },
        HydraulicValveKind::PressureRelief {
            set_pressure_pa: 17.0e6,
            override_band_pa: 2.0e6,
            max_area_m2: 5.0e-6,
            discharge_coeff: 0.65,
        },
        HydraulicValveKind::Spool {
            max_area_m2: 2.0e-5,
            discharge_coeff: 0.65,
            opening_fraction: 0.6,
        },
        0.005,
        50_000.0, // p_cyl = 10.1 MPa < 18 MPa header!
        20.0,
        0.1,
    )
    .unwrap();
    assert!(net_step.cylinder_mechanical_power_w > 1_000.0);
    assert!(net_step.thermal_dissipation_w > 100.0 && net_step.bulk_temp_rise_k > 0.0);
    assert!(
        net_step.power_balance_residual_w < 1.0e-10,
        "pump-accumulator-cylinder First-Law residual {:e} W",
        net_step.power_balance_residual_w
    );
}

#[test]
fn e5_moving_boundary_lbm_end_to_end_gate() {
    // Positive journey combining LBM moving wall + ALE GCL + MOC Joukowsky water hammer + replay + 4/4 hostile refusals!
    let mesh = build_two_triangle_unit_square_trimesh();
    let next_verts = [[0.0, 0.0], [1.15, 0.05], [1.25, 1.18], [-0.08, 1.10]];
    let gcl1 = audit_affine_triangle_gcl2(&mesh, &next_verts, 0.01).unwrap();
    let gcl2 = audit_affine_triangle_gcl2(&mesh, &next_verts, 0.01).unwrap();
    assert!(gcl1.worst_abs_cell_defect() < 1.0e-14);

    let water = HydraulicFluidCard::deaerated_water_20c_estimate();
    let pipe = CompliantPipeSpec {
        length_m: 1_000.0,
        diameter_m: 0.25,
        wall_thickness_m: 0.010,
        wall_youngs_modulus_pa: 210.0e9,
        darcy_friction_factor: 0.0,
    };
    let a = pipe.wave_speed_m_s(&water, 2.0e6, 293.15).unwrap();
    let wh1 = simulate_water_hammer_moc(
        &water,
        &pipe,
        2.0e6,
        293.15,
        1.0,
        0.0,
        40,
        pipe.length_m / a,
        CavitationPolicy::RefuseBelowVaporPressure,
        &mut || false,
    )
    .unwrap();
    let wh2 = simulate_water_hammer_moc(
        &water,
        &pipe,
        2.0e6,
        293.15,
        1.0,
        0.0,
        40,
        pipe.length_m / a,
        CavitationPolicy::RefuseBelowVaporPressure,
        &mut || false,
    )
    .unwrap();
    assert!(wh1.joukowsky_rel_err < 1.0e-12);

    // LBM moving-wall momentum balance check:
    let mut grid = Grid::uniform(6, 8, 0.8);
    grid.periodic_x = true;
    grid.periodic_y = false;
    let mut wv = vec![[0.0; 2]; 48];
    let mut mask = vec![false; 48];
    for x in 0..6 {
        let bot = grid.idx(x, 0);
        grid.flags[bot] = Cell::Wall;
        let top = grid.idx(x, 7);
        grid.flags[top] = Cell::Wall;
        wv[top] = [0.03, 0.0];
        mask[top] = true;
    }
    let mut scratch = Vec::new();
    let mut lbm_rec = fs_lbm::core2::MovingWallMomentumExchange2::default();
    for _ in 0..40 {
        lbm_rec = grid.step_with_moving_wall_momentum(&mut scratch, &mask, &wv, [0.0, 0.0]);
    }
    let lbm_bal_err = (lbm_rec.wall_impulse[0] + lbm_rec.fluid_population_impulse[0]
        - lbm_rec.wall_velocity_mass_impulse[0])
        .abs();
    assert!(lbm_bal_err < 1.0e-13);

    let replay_exact = gcl1.total_area_defect().to_bits() == gcl2.total_area_defect().to_bits()
        && wh1.peak_valve_pressure_pa.to_bits() == wh2.peak_valve_pressure_pa.to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: Water hammer driving rarefaction wave below vapor pressure refused under RefuseBelowVaporPressure!
    let h1 = matches!(
        simulate_water_hammer_moc(
            &water,
            &pipe,
            5.0e5, // 5 bar < 12.8 bar Joukowsky drop -> reflection dips below p_vapor!
            293.15,
            1.0,
            0.0,
            20,
            3.5 * pipe.length_m / a,
            CavitationPolicy::RefuseBelowVaporPressure,
            &mut || false,
        ),
        Err(HydraulicsError::CavitationRefused { .. })
    );
    // H2: Fluid card calibration-as-validation reuse refused!
    let h2 = matches!(
        FluidCardAuthority::ValidatedPerDataset {
            calibration_dataset_ref: "same".into(),
            validation_dataset_ref: "same".into(),
        }
        .validate(),
        Err(HydraulicsError::InvalidCardAuthority(_))
    );
    // H3: ALE mid-step mesh inversion/collapse refused!
    let h3 = matches!(
        audit_affine_triangle_gcl2(&mesh, &[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], 0.01),
        Err(AleGclError2::DegenerateCell { .. } | AleGclError2::TrajectoryCollapse { .. })
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        simulate_water_hammer_moc(
            &water,
            &pipe,
            2.0e6,
            293.15,
            1.0,
            0.0,
            20,
            pipe.length_m / a,
            CavitationPolicy::AuditWithReceipt,
            &mut || true,
        ),
        Err(HydraulicsError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    println!(
        "E5_MOVING_BOUNDARY_LBM_OK case=e5.moving_boundary_lbm seed=0 lbm_bal={lbm_bal_err:.3e} ale_gcl={:.3e} joukowsky_err={:.3e} replay_exact={replay_exact} hostile_refused=4/4",
        gcl1.worst_abs_cell_defect(),
        wh1.joukowsky_rel_err
    );
}

#[test]
fn pass1_regression_initial_cavitation_near_isothermal_accumulator_and_valve_bounds() {
    let water = HydraulicFluidCard::deaerated_water_20c_estimate();
    let oil = HydraulicFluidCard::iso_vg46_mineral_oil_estimate();
    let pipe = CompliantPipeSpec {
        length_m: 1_000.0,
        diameter_m: 0.25,
        wall_thickness_m: 0.010,
        wall_youngs_modulus_pa: 210.0e9,
        darcy_friction_factor: 0.0,
    };

    // 1. Initial pressure already below vapor pressure under AuditWithReceipt flags cavitation_detected.
    let sub_vapor_wh = simulate_water_hammer_moc(
        &water,
        &pipe,
        1_500.0, // below water vapor pressure 2339 Pa
        293.15,
        0.01,
        1.0,
        10,
        0.05,
        CavitationPolicy::AuditWithReceipt,
        &mut || false,
    )
    .expect("AuditWithReceipt should emit receipt for initial sub-vapor HGL");
    assert!(sub_vapor_wh.cavitation_detected);
    assert!(sub_vapor_wh.min_valve_pressure_pa <= water.vapor_pressure_pa);

    // 2. Gas-charged accumulator stored_energy_j avoids catastrophic cancellation as n -> 1.
    let p0 = 8.0e6;
    let v0 = 0.010;
    let p_gas = 16.0e6;
    let e_iso = p0 * v0 * det::ln(p_gas / p0);
    for n in [1.0, 1.0 + 1.0e-12, 1.0 + 1.0e-9, 1.0 + 1.0e-6] {
        let acc = HydraulicAccumulator {
            precharge_volume_m3: v0,
            precharge_pressure_pa: p0,
            polytropic_exponent: n,
        };
        let e = acc.stored_energy_j(p_gas).unwrap();
        let rel = (e - e_iso).abs() / e_iso;
        assert!(
            rel < 1.0e-5,
            "accumulator stored energy near n={n} drifted: e={e}, e_iso={e_iso}, rel={rel:e}"
        );
    }
    let bad_n_acc = HydraulicAccumulator {
        precharge_volume_m3: v0,
        precharge_pressure_pa: p0,
        polytropic_exponent: 1.0 - 1.0e-12,
    };
    assert!(matches!(
        bad_n_acc.stored_energy_j(p_gas),
        Err(HydraulicsError::InvalidInput(_))
    ));

    // 3. Discharge coefficient outside (0, 1] is refused across valve kinds.
    for bad_cd in [0.0, -0.5, 1.25] {
        assert!(matches!(
            evaluate_hydraulic_valve(
                &oil,
                HydraulicValveKind::Orifice { area_m2: 1.0e-4, discharge_coeff: bad_cd },
                1.0e6,
                5.0e5,
                313.15,
            ),
            Err(HydraulicsError::InvalidInput(_))
        ));
        assert!(matches!(
            evaluate_hydraulic_valve(
                &oil,
                HydraulicValveKind::Spool {
                    max_area_m2: 1.0e-4,
                    discharge_coeff: bad_cd,
                    opening_fraction: 0.5,
                },
                1.0e6,
                5.0e5,
                313.15,
            ),
            Err(HydraulicsError::InvalidInput(_))
        ));
    }

    // 4. Pump-accumulator-cylinder step refuses sub-vapor tank/suction pressure.
    let cav_pump = evaluate_pump_accumulator_cylinder_step(
        &water,
        18.0e6,
        1_000.0, // below water vapor pressure 2339 Pa
        293.15,
        1.2e-3,
        HydraulicValveKind::AnnularLeakage {
            diameter_m: 0.030,
            radial_clearance_m: 20.0e-6,
            land_length_m: 0.025,
        },
        HydraulicValveKind::PressureRelief {
            set_pressure_pa: 17.0e6,
            override_band_pa: 2.0e6,
            max_area_m2: 5.0e-6,
            discharge_coeff: 0.65,
        },
        HydraulicValveKind::Spool {
            max_area_m2: 2.0e-5,
            discharge_coeff: 0.65,
            opening_fraction: 0.6,
        },
        0.005,
        50_000.0,
        20.0,
        0.1,
    );
    assert!(matches!(cav_pump, Err(HydraulicsError::CavitationRefused { .. })));
}
