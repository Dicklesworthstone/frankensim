//! End-to-end adapter tests proving `fs_airscrew::PolarRotorSections` reads
//! shared `fs_airfoil::polar::SectionPolar` packs inside `bemt_solve` and
//! refuses out-of-domain Reynolds numbers (bead `3gc12.11.20.1`).

#![deny(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use fs_airfoil::polar::{SectionPolar, SeparatedModel};
use fs_airscrew::{BladeStation, PolarRotorSections, Rotor, RotorInput, bemt_solve};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_pack(name: &str, separated: SeparatedModel) -> SectionPolar {
    let path = repo_root().join("examples/assemblies/packs").join(name);
    let bytes = fs::read(&path).expect("read airfoil pack");
    SectionPolar::from_pack_bytes(&bytes, separated).expect("decode airfoil pack")
}

fn sample_rotor() -> Rotor {
    Rotor {
        radius_m: 1.0,
        n_blades: 2,
        camber_ratio: 0.0,
        stations: [
            (0.35, 0.14, 0.52),
            (0.55, 0.16, 0.38),
            (0.75, 0.14, 0.29),
            (0.90, 0.10, 0.24),
        ]
        .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
            r_over_r,
            chord_m,
            beta_rad,
        })
        .to_vec(),
    }
}

#[test]
fn polar_rotor_sections_matches_shared_polar_and_solves_bemt_with_naca0012() {
    let polar = load_pack(
        "airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk",
        SeparatedModel::CardTable,
    );
    let rotor = sample_rotor();
    let mu = 1.81e-5; // dry air at ~293 K [Pa*s]
    let rho = 1.225;
    let bound = PolarRotorSections::new(&rotor, &polar, mu).expect("valid adapter");

    // Local station lookup matches direct SectionPolar::eval bit-for-bit.
    let v_rel = 45.0;
    let alpha = 0.09;
    let re = rho * v_rel * rotor.stations[1].chord_m / mu;
    let direct = polar.eval(alpha, re).unwrap();
    let via_input = bound.section_cl_cd(1, alpha, rho, v_rel).unwrap();
    assert_eq!(via_input.0.to_bits(), direct.cl.to_bits());
    assert_eq!(via_input.1.to_bits(), direct.cd.to_bits());

    // Full BEMT solve succeeds cleanly across stations (Re ~ 2.5e5..8e5 in [1e4, 1e7]).
    let sol = bemt_solve(&bound, rho, 12.0, 90.0).expect("BEMT solve succeeds");
    assert!(sol.thrust_n > 0.0 && sol.thrust_n.is_finite());
    assert!(sol.torque_nm > 0.0 && sol.torque_nm.is_finite());

    // Legacy analytic Rotor baseline remains intact.
    let legacy = bemt_solve(&rotor, rho, 12.0, 90.0).expect("legacy BEMT succeeds");
    assert!(legacy.thrust_n > 0.0 && legacy.torque_nm > 0.0);
}

#[test]
fn polar_rotor_sections_refuses_out_of_domain_reynolds_and_bad_viscosity() {
    let polar_2412 = load_pack(
        "airfoil-naca2412-naca-tr824.fsmcdpk",
        SeparatedModel::CardTable,
    );
    let rotor = sample_rotor();
    assert_eq!(
        PolarRotorSections::new(&rotor, &polar_2412, 0.0)
            .unwrap_err()
            .code,
        "rotor-section-invalid"
    );

    let bound = PolarRotorSections::new(&rotor, &polar_2412, 1.81e-5).unwrap();
    // Model-scale local Re (~4e5) is far below NACA TR-824's [3.1e6, 8.9e6] domain.
    let err = bound.section_cl_cd(1, 0.05, 1.225, 40.0).unwrap_err();
    assert_eq!(err.code, "reynolds-outside-domain");
    assert!(bemt_solve(&bound, 1.225, 12.0, 60.0).is_err());

    // High-Re local state (Re ~ 4.9e6) admits cleanly.
    let ok = bound.section_cl_cd(1, 0.05, 1.225, 450.0).unwrap();
    assert!(ok.0 > 0.5 && ok.1 > 0.005);
}
