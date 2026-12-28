//! Tests for recorded ground-motion pack admission, licence refusal, checksum
//! verification, timestep subdivision, and El Centro response spectrum
//! (`frankensim-rc-1109-root-3gc12.29.14`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use fs_uq::seismic::recorded_pack::{
    AdmittedMotionPack, DEFAULT_MAX_SAMPLES_PER_MOTION, RECORDED_MOTION_PACK_SCHEMA,
    RecordedPackError, SequentialExceedanceTracker,
};
use fs_uq::seismic::LinearSdofControls;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn pack_without_license_is_refused_fail_closed() {
    let manifest = format!(
        r#"{{
  "schema": "{RECORDED_MOTION_PACK_SCHEMA}",
  "pack_id": "missing-license-test",
  "source": "Synthetic unit fixture",
  "motions": [
    {{
      "id": "m1",
      "station": "Test Station",
      "event": "Test Event",
      "component": "NS",
      "units": "g",
      "format": "inline",
      "dt_s": 0.02,
      "samples": [0.0, 0.1, -0.1, 0.0],
      "scaling": {{ "mode": "factor", "value": 1.0 }}
    }}
  ]
}}"#
    );
    let err = AdmittedMotionPack::parse_and_admit(&manifest, None, DEFAULT_MAX_SAMPLES_PER_MOTION)
        .expect_err("pack without license must be refused");
    assert_eq!(err, RecordedPackError::MissingLicense);

    let blank_license = manifest.replace(
        "\"source\": \"Synthetic unit fixture\",",
        "\"source\": \"Synthetic unit fixture\", \"license\": \"   \",",
    );
    let err2 =
        AdmittedMotionPack::parse_and_admit(&blank_license, None, DEFAULT_MAX_SAMPLES_PER_MOTION)
            .expect_err("pack with blank license must be refused");
    assert_eq!(err2, RecordedPackError::MissingLicense);
}

#[test]
fn checksum_mismatch_is_refused_fail_closed() {
    let manifest = format!(
        r#"{{
  "schema": "{RECORDED_MOTION_PACK_SCHEMA}",
  "pack_id": "bad-checksum",
  "source": "Synthetic unit fixture",
  "license": "BSD-3-Clause",
  "motions": [
    {{
      "id": "m1",
      "station": "Test Station",
      "event": "Test Event",
      "component": "NS",
      "units": "g",
      "format": "inline",
      "dt_s": 0.02,
      "blake3": "0000000000000000000000000000000000000000000000000000000000000000",
      "samples": [0.0, 0.1, -0.1, 0.0],
      "scaling": {{ "mode": "factor", "value": 1.0 }}
    }}
  ]
}}"#
    );
    let err = AdmittedMotionPack::parse_and_admit(&manifest, None, DEFAULT_MAX_SAMPLES_PER_MOTION)
        .expect_err("bad checksum must be refused");
    assert!(matches!(err, RecordedPackError::ChecksumMismatch { .. }));
}

#[test]
fn admits_redistributable_el_centro_pack_subdivides_dt_and_computes_response_spectrum() {
    let pack_path = repo_root().join("data/seismic/el_centro_1940_bsd/pack.json");
    let pack = AdmittedMotionPack::load_from_file(&pack_path, DEFAULT_MAX_SAMPLES_PER_MOTION)
        .expect("admit redistributable El Centro BSD pack");
    assert_eq!(pack.license, "BSD-3-Clause");
    assert!(pack.motions.len() >= 4);

    let unscaled = pack
        .motions
        .iter()
        .find(|m| (m.resolved_scale_factor - 1.0).abs() < 1e-12)
        .expect("1.0x unscaled El Centro entry");
    assert_eq!(unscaled.raw_record.dt_s(), 0.02);
    assert_eq!(unscaled.raw_record.acceleration_m_s2().len(), 1_559);
    assert!((unscaled.scaled_pga_m_s2() / 9.806_65 - 0.31882).abs() < 1e-6);

    // Exact linear timestep halving preserves endpoints & midpoints.
    let (a1, dt1) = unscaled.scaled_acceleration_m_s2(1).unwrap();
    let (a2, dt2) = unscaled.scaled_acceleration_m_s2(2).unwrap();
    assert_eq!(dt2, 0.5 * dt1);
    assert_eq!(a2.len(), 2 * a1.len() - 1);
    assert!((a2[0] - a1[0]).abs() < 1e-15);
    assert!((a2[1] - 0.5 * (a1[0] + a1[1])).abs() < 1e-15);
    assert!((a2[a2.len() - 1] - a1[a1.len() - 1]).abs() < 1e-15);

    // Exact linear SDOF response spectrum on El Centro 1940 NS at T = 0.5 s, zeta = 0.05.
    let controls = LinearSdofControls {
        maximum_samples: 10_000,
        maximum_acceleration_zeros_per_interval: 256,
        maximum_transition_evaluations: 1_000_000,
        maximum_bisections_per_extremum: 128,
        extremum_time_tolerance_s: 1.0e-11,
    };
    let spec = unscaled
        .scaled_linear_response_spectrum(&[0.5, 1.0], 0.05, controls)
        .expect("El Centro response spectrum");
    assert_eq!(spec.points.len(), 2);
    assert!(spec.points[0].pseudo_spectral_acceleration_m_s2 > 5.0);
    assert!(spec.points[1].response.peak_displacement_m > 0.05);
}

#[test]
fn sequential_tracker_counts_refused_motions_openly_and_conservatively() {
    let mut tracker = SequentialExceedanceTracker::new(0.05);
    for _ in 0..8 {
        tracker.observe_converged(false);
    }
    tracker.observe_refused();
    tracker.observe_refused();
    let s = tracker.summary().unwrap();
    assert_eq!(s.attempted, 10);
    assert_eq!(s.converged, 8);
    assert_eq!(s.exceedances, 0);
    assert_eq!(s.refused, 2);
    assert_eq!(s.empirical_p_converged, 0.0);
    assert!((s.empirical_p_conservative - 0.2).abs() < 1e-12);
    assert!(s.cs_upper >= s.empirical_p_conservative);
}
