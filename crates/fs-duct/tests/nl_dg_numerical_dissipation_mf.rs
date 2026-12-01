use core::f64::consts::TAU;
use fs_duct::dg::nonlinear::{IsentropicBoundary, IsentropicShockCapture};
use fs_duct::dg::{DgBoundary, DgDuct, DgMesh, DgWallResolution, MAX_DG_SPARSE_DOFS};
use fs_duct::{Duct, Segment};
use fs_material::gas::{GasSpec, GasState};
use std::time::Instant;

#[test]
#[ignore = "explicit one-second native nonlinear DG qualification"]
fn nl_dg_numerical_dissipation_mf() {
    const FREQUENCY_HZ: usize = 220;
    const AMPLITUDE_PA: f64 = 200.0;
    const ELEMENTS: usize = 48;
    const ORDER: usize = 3;
    const PERIOD_STEPS: usize = 2048;
    const STARTUP_PERIODS: usize = 10;
    const MAXIMUM_LOSS_RATIO: f64 = 0.01;
    const MAXIMUM_BALANCE_RESIDUAL: f64 = 1e-12;
    let started = Instant::now();
    let step_s = 1.0 / (FREQUENCY_HZ * PERIOD_STEPS) as f64;
    let geometry = Duct {
        segments: vec![
            Segment::Cylinder {
                radius: 0.0065,
                length: 2.50,
            },
            Segment::Cone {
                inlet_radius: 0.0065,
                outlet_radius: 0.018,
                length: 0.25,
            },
            Segment::Cone {
                inlet_radius: 0.018,
                outlet_radius: 0.10,
                length: 0.15,
            },
        ],
    };
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    let duct = DgDuct::new(
        &geometry,
        &gas,
        DgMesh {
            elements: ELEMENTS,
            order: ORDER,
        },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap()
    .with_dof_cap(MAX_DG_SPARSE_DOFS)
    .unwrap()
    .with_spatial_viscothermal(DgWallResolution {
        poles_per_field: 19,
        quadrature_points: 5,
        band_rad_s: [20.0, 20_000.0].map(|frequency| frequency * TAU),
        maximum_relative_error: 1e-4,
    })
    .unwrap();
    let mut dg = duct
        .nonlinear_isentropic(Some(IsentropicShockCapture {
            minimum_signal_pa: 0.2,
            start: 0.5 / (ORDER as f64).powi(4),
            full: 2.0 / (ORDER as f64).powi(4),
            maximum_blend: 1.0,
            maximum_saturated_fraction: 0.25,
        }))
        .unwrap();
    dg.bind_baffled_piston_outlet(step_s).unwrap();
    let drive: Vec<_> = (0..PERIOD_STEPS)
        .map(|index| {
            let phase = TAU * (index as f64 + 0.5) / PERIOD_STEPS as f64;
            IsentropicBoundary::IncomingPressurePa(AMPLITUDE_PA * fs_math::det::sin(phase))
        })
        .collect();
    let mut counted_energy = [0.0; 5];
    let mut before = 0.0;
    let mut maximum_blend: f64 = 0.0;
    let mut maximum_entropy_residual: f64 = 0.0;
    for period in 0..STARTUP_PERIODS + FREQUENCY_HZ {
        if period == STARTUP_PERIODS {
            before = dg.stored_energy_j();
        }
        let mut period_energy = [0.0; 5];
        for (index, &inlet) in drive.iter().enumerate() {
            let report = dg
                .step(step_s, [inlet, IsentropicBoundary::BaffledPiston])
                .unwrap_or_else(|error| panic!("period {period}, step {index}: {error}"));
            if period >= STARTUP_PERIODS {
                maximum_blend = maximum_blend.max(report.maximum_blend);
                maximum_entropy_residual =
                    maximum_entropy_residual.max(report.maximum_relative_residual);
                for (sum, sample) in period_energy.iter_mut().zip([
                    report.interface_dissipation_j,
                    report.subcell_dissipation_j,
                    report.wall_dissipation_j,
                    report.radiation_dissipation_j,
                    report.boundary_energy_j,
                ]) {
                    *sum += sample;
                }
            }
        }
        for (sum, sample) in counted_energy.iter_mut().zip(period_energy) {
            *sum += sample;
        }
    }
    let [interface, subcell, wall, radiation, boundary] = counted_energy;
    let numerical = interface + subcell;
    let physical = wall + radiation;
    let after = dg.stored_energy_j();
    let loss = interface + subcell + wall + radiation;
    let balance =
        (after - before + loss - boundary).abs() / (after + before + loss + boundary.abs());
    let ratio = numerical / physical;
    let passed = wall > 0.0
        && radiation > 0.0
        && ratio < MAXIMUM_LOSS_RATIO
        && balance <= MAXIMUM_BALANCE_RESIDUAL;
    println!(
        "{{\"case\":\"nl_dg_numerical_dissipation_mf\",\"inputs\":\"declared synthetic cylinder and bell\",\"frequency_hz\":{FREQUENCY_HZ},\"drive_pa\":{AMPLITUDE_PA},\"elements\":{ELEMENTS},\"order\":{ORDER},\"step_s\":{step_s:e},\"accepted_steps\":{},\"counted_s\":1,\"interface_j\":{interface:e},\"subcell_j\":{subcell:e},\"wall_j\":{wall:e},\"radiation_j\":{radiation:e},\"boundary_j\":{boundary:e},\"storage_before_j\":{before:e},\"storage_after_j\":{after:e},\"balance\":{balance:e},\"maximum_blend\":{maximum_blend:e},\"maximum_entropy_residual\":{maximum_entropy_residual:e},\"observed\":{ratio:e},\"tol\":{MAXIMUM_LOSS_RATIO:e},\"verdict\":\"{}\",\"elapsed_s\":{:.3}}}",
        FREQUENCY_HZ * PERIOD_STEPS,
        if passed { "pass" } else { "fail" },
        started.elapsed().as_secs_f64(),
    );
    assert!(
        passed,
        "loss ratio {ratio:e}, energy-balance residual {balance:e}"
    );
}
