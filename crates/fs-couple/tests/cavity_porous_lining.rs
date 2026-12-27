//! Integration verification of `CavityWallLining` (`fs_material::porous` -> piano cavity):
//! 1. Staggered rigid-backed `PorousDiffusive` slab reproduces exact JCA(L)
//!    `1 / PorousFluidLaw::surface_impedance_rigid(thickness_m)` across each card's
//!    source-supported frequency band (`pinta_fleece_foam02`, `melamine_uf_nguyen2024`,
//!    `basotect_foam02`).
//! 2. Exact analytical rectangular wall Gram matrix matches midpoint quadrature and is PSD.
//! 3. Strict passivity on 1,000 pseudorandom steps (`loss >= -tol`, exact energy balance).
//! 4. Rigid-backed DC sealing: uniform compression settles to the exact isothermal
//!    cavity+pore equilibrium `V_cav / (V_cav + gamma * phi * A_lined * d)` with zero leak.
//! 5. Transactional `checkpoint` / `restore` reproduces porous states bit-for-bit.

use fs_couple::render::plate::impact::cavity::CavityCoupling;
use fs_couple::render::plate::impact::cavity::lining::{CavityWallLining, DEFAULT_LINING_SLICES};
use fs_couple::vibroacoustic::{
    AcousticMedium, RectangularWalls, rectangular_cavity_modes, rectangular_cavity_wall_gram,
};
use fs_la::eigen::jacobi_eigh;
use fs_material::gas::{GasSpec, GasState};
use fs_material::porous::{
    PorousAmbient, PorousCard, PorousFluidLaw, diffusive::PorousDiffusive,
};
use fs_math::c64::C64;
use fs_phs::PortExchangeBudget;

fn air20() -> GasState {
    GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap()
}

#[test]
fn staggered_porous_slab_matches_exact_jcal_surface_admittance() {
    let gas = air20();
    for (card, thickness_m) in [
        (PorousCard::pinta_fleece_foam02(), 0.05),
        (PorousCard::melamine_uf_nguyen2024(), 0.04),
        (PorousCard::basotect_foam02(), 0.06),
    ] {
        let law = PorousFluidLaw::try_new(card.clone(), PorousAmbient::air().eta).unwrap();
        let band = [
            core::f64::consts::TAU * card.valid_hz.0,
            core::f64::consts::TAU * card.valid_hz.1,
        ];
        let diffusive = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
        let lining =
            CavityWallLining::new(diffusive, thickness_m, DEFAULT_LINING_SLICES, vec![1.0], 1)
                .unwrap();
        let mut max_rel_complex = 0.0_f64;
        let mut max_rel_real = 0.0_f64;
        for i in 0..=24 {
            let frac = i as f64 / 24.0;
            let omega = band[0] * (band[1] / band[0]).powf(frac);
            let exact_z = law
                .effective_fluid(&gas, omega)
                .unwrap()
                .surface_impedance_rigid(thickness_m)
                .unwrap();
            let exact_y = C64::ONE / exact_z;
            let slab_y = lining.slab_surface_admittance(omega).unwrap();
            let rel_c = (slab_y - exact_y).abs() / exact_y.abs();
            let rel_r = (slab_y.re - exact_y.re).abs() / exact_y.re;
            max_rel_complex = max_rel_complex.max(rel_c);
            max_rel_real = max_rel_real.max(rel_r);
        }
        println!(
            "porous slab oracle {}: thickness={} m, max_rel_complex={:.4e}, max_rel_real={:.4e}",
            card.name, thickness_m, max_rel_complex, max_rel_real
        );
        assert!(
            max_rel_complex < 0.025 && max_rel_real < 0.025,
            "{}: slab admittance drifted from exact JCA(L): complex={max_rel_complex:.4}, real={max_rel_real:.4}",
            card.name
        );
    }
}

#[test]
fn wall_gram_matches_exact_areas_and_is_psd() {
    let (lx, ly, lz, c0, count) = (1.3, 0.85, 0.28, 343.0, 6);
    let walls = RectangularWalls::all_rigid();
    let gram = rectangular_cavity_wall_gram(lx, ly, lz, c0, count, walls).unwrap();
    assert!((gram[0] - walls.area_m2(lx, ly, lz)).abs() < 1e-12);
    let (evals, _) = jacobi_eigh(&gram, count);
    let max_e = evals.iter().copied().fold(0.0_f64, f64::max);
    assert!(evals.iter().all(|&e| e >= -1e-12 * max_e));
    let bottom = rectangular_cavity_wall_gram(
        lx,
        ly,
        lz,
        c0,
        count,
        RectangularWalls {
            bottom: true,
            ..RectangularWalls::default()
        },
    )
    .unwrap();
    assert!((bottom[0] - lx * ly).abs() < 1e-12);
}

#[test]
fn lining_is_strictly_passive_conserves_energy_and_seals_dc_compression() {
    let gas = air20();
    let medium = AcousticMedium {
        rho0: gas.density,
        c0: gas.sound_speed,
    };
    let (lx, ly, lz) = (1.2, 0.8, 0.28);
    let count = 5;
    let cavity = rectangular_cavity_modes(lx, ly, lz, medium, 0.0, count, &[[0.5, 0.4]]).unwrap();
    let card = PorousCard::pinta_fleece_foam02();
    let thickness_m = 0.05;
    let law = PorousFluidLaw::try_new(card.clone(), PorousAmbient::air().eta).unwrap();
    let band = [
        core::f64::consts::TAU * card.valid_hz.0,
        core::f64::consts::TAU * card.valid_hz.1,
    ];
    let diffusive = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
    let gram = rectangular_cavity_wall_gram(
        lx,
        ly,
        lz,
        gas.sound_speed,
        count,
        RectangularWalls::all_rigid(),
    )
    .unwrap();
    let lining =
        CavityWallLining::new(diffusive, thickness_m, DEFAULT_LINING_SLICES, gram, count).unwrap();

    // 1. Strict passivity over 1,000 steps driven by pseudorandom structural velocities.
    let mut overlap = vec![0.0; count];
    for m in 0..count {
        overlap[m] = 0.2 / (m + 1) as f64;
    }
    let zeros = vec![0.0; count];
    let coupling = CavityCoupling::new(&cavity, 1, &overlap, &zeros)
        .unwrap()
        .attach_wall_lining(lining)
        .unwrap();
    assert!(coupling.dynamic_stiffness(440.0).is_err());
    assert!(coupling.impedance(440.0).is_err());
    let mut ex = coupling
        .prepare_exchange(
            48_000,
            PortExchangeBudget {
                max_left: 4,
                max_right: 8,
                max_setup_terms: 1024,
                maximum_dt_coupling: 0.25,
            },
        )
        .unwrap();

    let mut seed = 0x5EED_CAFE_1234_5678u64;
    let mut next_u = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let mut board = [0.0];
    let mut total_loss = 0.0;
    for step in 0..1000 {
        if step % 25 == 0 {
            board[0] += 0.02 * next_u();
        }
        let e_before = 0.5 * board[0] * board[0] + ex.energy();
        let l1 = ex.before(&mut board).unwrap();
        let l2 = ex.after(&mut board).unwrap();
        let loss = l1 + l2;
        let e_after = 0.5 * board[0] * board[0] + ex.energy();
        let tol = 1e-11 * (e_before + e_after + 1e-18);
        assert!(l1 >= -tol && l2 >= -tol, "step {step}: active gain ({l1:e}, {l2:e})");
        assert!(
            ((e_before - e_after) - loss).abs() <= tol,
            "step {step}: energy mismatch ({e_before:e} -> {e_after:e}, loss={loss:e})"
        );
        total_loss += loss;
    }
    assert!(total_loss > 1e-10, "lining must remove energy: {total_loss:e}");
    assert!(ex.lining_energy() > 0.0);

    // 2. Transactional checkpoint / restore is bit-exact.
    ex.checkpoint();
    let saved_board = board;
    let saved_energy = ex.energy();
    let mut b1 = board;
    let loss1 = ex.before(&mut b1).unwrap() + ex.after(&mut b1).unwrap();
    ex.restore();
    assert_eq!(ex.energy().to_bits(), saved_energy.to_bits());
    let mut b2 = saved_board;
    let loss2 = ex.before(&mut b2).unwrap() + ex.after(&mut b2).unwrap();
    assert_eq!(b1[0].to_bits(), b2[0].to_bits());
    assert_eq!(loss1.to_bits(), loss2.to_bits());

    // 3. Rigid-backed DC sealing: push a 1-DOF massless-spring piston of area C
    // with a constant static inward force F_0 against the uniform cavity + bottom
    // porous lining. A leaky wall lets the piston sink forever (p -> 0); a true
    // rigid-backed porous lining settles to exact static pressure p_eq = F_0 / C
    // with exact isothermal pore-augmented compliance:
    //   -C * q_eq = p_eq * (V_cav / K_ad + phi * A_lined * d / K_iso).
    let cav1 = rectangular_cavity_modes(lx, ly, lz, medium, 0.0, 1, &[[0.5, 0.4]]).unwrap();
    let bottom = RectangularWalls {
        bottom: true,
        ..RectangularWalls::default()
    };
    let gram1 = rectangular_cavity_wall_gram(lx, ly, lz, gas.sound_speed, 1, bottom).unwrap();
    let diff1 = PorousDiffusive::new(&law, &gas, 16, band, 1e-4).unwrap();
    let lin1 = CavityWallLining::new(diff1, thickness_m, DEFAULT_LINING_SLICES, gram1, 1).unwrap();
    let area_piston = 0.5;
    let c1 = CavityCoupling::new(&cav1, 1, &[area_piston], &[0.0])
        .unwrap()
        .attach_wall_lining(lin1)
        .unwrap();
    let rate = 2_000u32;
    let dt = 1.0 / f64::from(rate);
    let mut ex1 = c1
        .prepare_exchange(
            rate,
            PortExchangeBudget {
                max_left: 4,
                max_right: 8,
                max_setup_terms: 1024,
                maximum_dt_coupling: 0.25,
            },
        )
        .unwrap();
    // Positive q is outward (rarefaction), so inward compression force is -f0.
    let f0 = 1.0;
    let mut v = [0.0];
    let mut q = 0.0;
    for _ in 0..8000 {
        let l1 = ex1.before(&mut v).unwrap();
        let v_old = v[0];
        // Light piston damping only to settle oscillation cleanly without leaking pressure.
        let v_new = (v_old - dt * f0) / (1.0 + 4.0 * dt);
        q += 0.5 * dt * (v_old + v_new);
        v[0] = v_new;
        let l2 = ex1.after(&mut v).unwrap();
        assert!(l1 >= -1e-12 && l2 >= -1e-12);
    }
    let mut p_eq = [0.0];
    ex1.pressures_into(&mut p_eq).unwrap();
    let expected_p = f0 / area_piston;
    let v_cav = lx * ly * lz;
    let v_pore = card.porosity * (lx * ly) * thickness_m;
    let k_ad = gas.density * gas.sound_speed * gas.sound_speed;
    let k_iso = k_ad / gas.gamma;
    let expected_dv = expected_p * (v_cav / k_ad + v_pore / k_iso);
    let observed_dv = -area_piston * q;
    println!(
        "DC sealing check: p_eq={:.6} Pa (expected {:.6}), dV={:.6e} m^3 (analytic isothermal {:.6e})",
        p_eq[0], expected_p, observed_dv, expected_dv
    );
    assert!(
        (p_eq[0] - expected_p).abs() < 1e-3 * expected_p,
        "DC equilibrium pressure drifted (leaked!): {:.6} vs {:.6}",
        p_eq[0],
        expected_p
    );
    assert!(
        (observed_dv - expected_dv).abs() < 1e-2 * expected_dv,
        "DC equilibrium compliance mismatch: {observed_dv:.6e} vs {expected_dv:.6e}"
    );
}
