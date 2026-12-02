//! Tier-2 PDE teaching-toy honesty disclosures and bounded execution checks
//! (bead `frankensim-rc-1109-root-3gc12.13.4`, Do 3).

use fs_wasm::{
    PDE_TEACHING_TOY_CLASSIFICATION, PDE_TEACHING_TOY_DISCLOSURES, fluid_frames, gray_scott_frames,
    pde_teaching_toy_manifest_json, topopt_frames, wave2d_frames,
};

const CONTRACT: &str = include_str!("../CONTRACT.md");

#[test]
fn tier2_pde_steppers_carry_explicit_teaching_toy_disclosure_and_contract_text() {
    assert_eq!(
        PDE_TEACHING_TOY_CLASSIFICATION,
        "teaching toy outside the FrankenSim claim"
    );
    let expected_exports = [
        "topopt_frames",
        "wave2d_frames",
        "gray_scott_frames",
        "fluid_frames",
    ];
    let names: Vec<&str> = PDE_TEACHING_TOY_DISCLOSURES
        .iter()
        .map(|(name, _, _)| *name)
        .collect();
    assert_eq!(names, expected_exports);
    for (name, class, note) in PDE_TEACHING_TOY_DISCLOSURES {
        assert_eq!(class, PDE_TEACHING_TOY_CLASSIFICATION, "{name}");
        assert!(!note.is_empty(), "{name} disclosure note must be non-empty");
        assert!(
            CONTRACT.contains(name),
            "CONTRACT.md must explicitly disclose {name}"
        );
    }
    assert!(
        CONTRACT.contains(PDE_TEACHING_TOY_CLASSIFICATION),
        "CONTRACT.md must carry the exact teaching-toy classification label"
    );

    let json = pde_teaching_toy_manifest_json();
    assert_eq!(json, pde_teaching_toy_manifest_json());
    assert!(json.contains("\"schema\":\"frankensim.fs-wasm.pde-disclosures.v1\""));
    assert!(json.contains(PDE_TEACHING_TOY_CLASSIFICATION));
    for name in expected_exports {
        assert!(json.contains(name), "manifest missing {name}: {json}");
    }
    assert!(json.contains("buoyancy=0.12"));
    assert!(json.contains("density*0.994"));
}

#[test]
fn tier2_pde_teaching_toys_are_bounded_deterministic_and_finite() {
    // 1. topopt_frames: clamps tiny inputs cleanly and stays within [0.001, 1.0].
    let top_a = topopt_frames(6, 4, 3, 0.4);
    let top_b = topopt_frames(6, 4, 3, 0.4);
    assert_eq!(top_a, top_b);
    assert_eq!(top_a.len(), 6 * 4 * 3);
    assert!(
        top_a
            .iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );
    let top_clamped = topopt_frames(0, 0, 0, -5.0);
    assert_eq!(top_clamped.len(), 2 * 2);
    assert!(top_clamped.iter().all(|v| v.is_finite()));

    // 2. wave2d_frames: rounds n to power of two in [8, 128], finite evolution from Gaussian.
    let wave_a = wave2d_frames(8, 3, 2);
    let wave_b = wave2d_frames(8, 3, 2);
    assert_eq!(wave_a, wave_b);
    assert_eq!(wave_a.len(), 8 * 8 * 3);
    assert!(wave_a.iter().all(|v| v.is_finite()));
    assert!(wave_a[..64].iter().copied().fold(0.0_f64, f64::max) > 0.5);
    assert_ne!(&wave_a[..64], &wave_a[64..128]);

    // 3. gray_scott_frames: deterministic reaction-diffusion bounded in [0, 1.5].
    let gs_a = gray_scott_frames(16, 2, 0.037, 0.06);
    let gs_b = gray_scott_frames(16, 2, 0.037, 0.06);
    assert_eq!(gs_a, gs_b);
    assert_eq!(gs_a.len(), 16 * 16 * 2);
    assert!(
        gs_a.iter()
            .all(|&v| v.is_finite() && (0.0..=1.5).contains(&v))
    );
    assert_ne!(&gs_a[..256], &gs_a[256..512]);

    // 4. fluid_frames: deterministic smoke advection + CG projection bounded in [0, 1].
    let fl_a = fluid_frames(16, 3);
    let fl_b = fluid_frames(16, 3);
    assert_eq!(fl_a, fl_b);
    assert_eq!(fl_a.len(), 16 * 16 * 3);
    assert!(
        fl_a.iter()
            .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
    );
    assert!(fl_a.iter().copied().fold(0.0_f64, f64::max) > 0.1);
    assert_ne!(&fl_a[..256], &fl_a[256..512]);
}
