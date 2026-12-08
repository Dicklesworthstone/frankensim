//! End-to-end gallery emergence test for `examples/assemblies/involute_gear_pair.fsim`
//! (bead `frankensim-rc-1109-root-3gc12.11.16`, GM3):
//!
//! - Uses the tracked ISO 6336:1996 Method C stiffness card (`iso1996-method-c-spur-20t-40t.fsintpk`,
//!   `k_t = 105,962.67 N*m/rad`) and OnlineMetals A36 structural steel (`steel-a36-onlinemetals`).
//! - Matches the independent implicit-midpoint recurrence for all 501 samples to machine precision.
//! - Conserves the true gear-ratio angular momentum invariant `(z2/z1)*I1*w1 - I2*w2` (and rejects
//!   the inverted-ratio invariant `(z1/z2)*I1*w1 - I2*w2` that originally failed `.11.16`).
//! - Conserves total mechanical energy `H = 0.5*I1*w1^2 + 0.5*I2*w2^2 + 0.5*k_t*(th1 + 2*th2)^2`.
//! - Reproduces bit-for-bit identical probe traces (`BLAKE3`) across independent runs.

#![deny(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use fs_blake3::hash_bytes;
use fs_fsim::{PackCatalog, admit_assembly_source};
use fs_runtime::AssemblyRuntime;
use fs_system::LoweringRegistry;
use fs_system::lowering::ParameterSource;
use fs_system::lowering::owners::register_owner_defaults;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn involute_gear_pair_gallery_matches_implicit_midpoint_invariant_and_replays_bitwise() {
    let root = repo_root();
    let fsim = fs::read(root.join("examples/assemblies/involute_gear_pair.fsim")).expect("read fsim");
    let a36 = fs::read(root.join("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk"))
        .expect("read a36 pack");
    let mesh = fs::read(root.join("examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk"))
        .expect("read iso1996 mesh pack");
    let packs = [a36.as_slice(), mesh.as_slice()];

    // Check lowering receipt provenance (matdb_claim on mesh_stiffness and ratio = -0.5).
    let catalog = PackCatalog::from_raw_bytes(&packs).expect("pack catalog");
    let admitted = admit_assembly_source(&fsim, &catalog).expect("admit gear pair");
    let mut reg = LoweringRegistry::with_kernel_defaults();
    register_owner_defaults(&mut reg);
    let lowered = reg
        .lower(&admitted.draft, &admitted.card_store)
        .expect("lower gear pair");

    let param_src = |part: &str, name: &str| {
        lowered
            .receipt
            .components
            .iter()
            .find(|c| c.part_name == part)
            .unwrap()
            .parameter_sources
            .iter()
            .find(|p| p.parameter == name)
            .unwrap()
    };
    let rho1_src = param_src("pinion", "density");
    let rho2_src = param_src("wheel", "density");
    assert!(matches!(rho1_src.source, ParameterSource::MatDbClaim { .. }));
    assert!(matches!(rho2_src.source, ParameterSource::MatDbClaim { .. }));
    assert_eq!(rho1_src.value, rho2_src.value);
    let rho = rho1_src.value;
    let i1 = param_src("pinion", "moment_of_inertia").value;
    let i2 = param_src("wheel", "moment_of_inertia").value;
    let b = 0.015_f64;
    let expected_i1 = 0.5 * rho * core::f64::consts::PI * b * (0.020_f64.powi(4) - 0.004_f64.powi(4));
    let expected_i2 = 0.5 * rho * core::f64::consts::PI * b * (0.040_f64.powi(4) - 0.006_f64.powi(4));
    assert!(
        (i1 - expected_i1).abs() <= 1.0e-15 * expected_i1,
        "pinion inertia mismatch: {i1} vs {expected_i1}"
    );
    assert!(
        (i2 - expected_i2).abs() <= 1.0e-15 * expected_i2,
        "wheel inertia mismatch: {i2} vs {expected_i2}"
    );
    let gm = &lowered.receipt.gear_meshes[0];
    assert_eq!(gm.ratio, -0.5, "20T driving 40T receipt ratio must be -0.5");
    let kt_src = gm
        .parameter_sources
        .iter()
        .find(|p| p.parameter == "mesh_stiffness")
        .expect("mesh_stiffness receipt");
    assert!(matches!(kt_src.source, ParameterSource::MatDbClaim { .. }));
    let k_t = kt_src.value;
    let r_b1 = 0.020_f64 * (20.0_f64.to_radians()).cos();
    let expected_kt = 20.0e9_f64 * b * r_b1 * r_b1;
    assert!(
        (k_t - expected_kt).abs() <= 1.0e-12 * expected_kt,
        "mesh_stiffness mismatch: {k_t} vs ISO 6336:1996 Method C {expected_kt}"
    );

    // Run through AssemblyRuntime (500 steps @ dt = 2 us = 1 ms, ~10.65 mesh periods).
    let dt = 2.0e-6_f64;
    let steps = 500usize;
    let run_once = || {
        let mut rt = AssemblyRuntime::load(&fsim, &packs, None).expect("load runtime");
        let mut buf = [0.0_f64; 4];
        let mut trace = Vec::with_capacity(steps + 1);
        let mut raw = Vec::with_capacity((steps + 1) * 4 * 8);
        assert_eq!(rt.read_probes(&mut buf).expect("read t=0"), 4);
        trace.push(buf);
        for v in buf {
            raw.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for s in 0..steps {
            rt.step(dt).unwrap_or_else(|e| panic!("step {s}: {e:?}"));
            assert_eq!(rt.read_probes(&mut buf).expect("read"), 4);
            trace.push(buf);
            for v in buf {
                raw.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        (trace, hash_bytes(&raw))
    };
    let (trace, digest_a) = run_once();
    let (_, digest_b) = run_once();
    assert_eq!(digest_a, digest_b, "bitwise replay digest mismatch");

    // Independent implicit-midpoint recurrence for M*q'' + K*q = 0, d = th1 + (z2/z1)*th2.
    let inv_r = 2.0_f64; // z2 / z1 = 40 / 20
    let w0 = 20.0_f64;
    let inv0 = inv_r * i1 * w0;
    let bad_inv0 = 0.5 * i1 * w0; // inverted-ratio bug invariant (must NOT hold!)
    let h0 = 0.5 * i1 * w0 * w0;
    let wn2 = k_t * (1.0 / i1 + inv_r * inv_r / i2);
    let c_m = 1.0 + 0.25 * dt * dt * wn2;
    let (mut q1, mut q2, mut v1, mut v2) = (0.0, 0.0, w0, 0.0);
    let (mut max_a, mut max_w, mut max_mom, mut max_bad_mom, mut max_h) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for &[a1, a2, w1, w2] in &trace {
        max_a = max_a.max((a1 - q1).abs()).max((a2 - q2).abs());
        max_w = max_w.max((w1 - v1).abs()).max((w2 - v2).abs());
        max_mom = max_mom.max(((inv_r * i1 * w1 - i2 * w2) - inv0).abs());
        max_bad_mom = max_bad_mom.max(((0.5 * i1 * w1 - i2 * w2) - bad_inv0).abs());
        let d = a1 + inv_r * a2;
        let h = 0.5 * i1 * w1 * w1 + 0.5 * i2 * w2 * w2 + 0.5 * k_t * d * d;
        max_h = max_h.max((h - h0).abs());

        let u_mid = ((q1 + inv_r * q2) + 0.5 * dt * (v1 + inv_r * v2)) / c_m;
        let tau = k_t * u_mid;
        let v1_n = v1 - dt * tau / i1;
        let v2_n = v2 - dt * inv_r * tau / i2;
        q1 += 0.5 * dt * (v1 + v1_n);
        q2 += 0.5 * dt * (v2 + v2_n);
        v1 = v1_n;
        v2 = v2_n;
    }

    let final_ratio = trace[steps][1] / trace[steps][0];
    assert!(
        (final_ratio - (-0.5)).abs() < 0.05 && (final_ratio - (-2.0)).abs() > 1.0,
        "expected final wheel/pinion turn ratio near -0.5, got {final_ratio}"
    );
    assert!(max_a < 1.0e-14, "max angle error vs IM oracle: {max_a:.3e}");
    assert!(max_w < 1.0e-11, "max spin error vs IM oracle: {max_w:.3e}");
    assert!(max_mom < 1.0e-15, "momentum invariant error: {max_mom:.3e}");
    assert!(
        max_bad_mom > 1.0e-4,
        "plant check: inverted-ratio invariant must fail badly, got {max_bad_mom:.3e}"
    );
    assert!(max_h < 1.0e-14, "Hamiltonian conservation error: {max_h:.3e}");
}
