//! Exercise the shipped compiler binary and runtime law on original 205 data.

use fs_matdb::NormalizedModelPack;
use fs_matdb::performance::{CurveCard, CurveFlag};
use fs_qty::Dims;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

const SOURCE: &str =
    include_str!("../../data/matdb/ashrae205-rs0001-example/chiller-aa.rs0001.json");
const MANIFEST: &str = include_str!("../../data/matdb/ashrae205-rs0001-example/manifest.tsv");
const POWER: Dims = Dims([2, 1, -3, 0, 0, 0]);
const AXES: [&str; 5] = [
    "evaporator_liquid_volumetric_flow_rate",
    "evaporator_liquid_leaving_temperature",
    "condenser_liquid_volumetric_flow_rate",
    "condenser_liquid_entering_temperature",
    "compressor_sequence_number",
];

struct Attempt {
    directory: PathBuf,
    result: Output,
}
impl Attempt {
    fn run(source: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let nonce = format!("{nonce}-{}", next_temp_seq());
        let directory =
            std::env::temp_dir().join(format!("fsim-ashrae205-{}-{nonce}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("chiller-aa.rs0001.json"), source).unwrap();
        fs::write(directory.join("manifest.tsv"), MANIFEST).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_xtask"))
            .arg("matdb-pack")
            .arg("--manifest")
            .arg(directory.join("manifest.tsv"))
            .arg("--out")
            .arg(directory.join("map.fsmodpk"))
            .output()
            .unwrap();
        Self { directory, result }
    }
    fn pack(&self) -> NormalizedModelPack {
        assert!(
            self.result.status.success(),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&self.result.stdout),
            String::from_utf8_lossy(&self.result.stderr)
        );
        NormalizedModelPack::from_bytes(&fs::read(self.directory.join("map.fsmodpk")).unwrap())
            .unwrap()
    }
}
impl Drop for Attempt {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

// Read only the numeric arrays in the pinned simple fixture. Production uses
// the existing bounded JSON parser; this independently reads original values.
fn array(source: &str, name: &str) -> Vec<f64> {
    let key = format!("\"{name}\"");
    let rest = &source[source.find(&key).unwrap() + key.len()..];
    let values = &rest[rest.find('[').unwrap() + 1..rest.find(']').unwrap()];
    values
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}
fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs().max(1.0),
        "{actual:e} != {expected:e}"
    );
}

#[test]
fn official_chiller_maps_compile_to_exact_knots_and_physical_si_responses() {
    let attempt = Attempt::run(SOURCE);
    let pack = attempt.pack();
    let decoded =
        NormalizedModelPack::from_bytes_verified(pack.content_hash(), &pack.to_bytes()).unwrap();
    assert_eq!(decoded.to_bytes(), pack.to_bytes());
    assert_eq!(decoded.models().len(), 5);
    let source = &SOURCE[SOURCE.find("\"performance_map_cooling\"").unwrap()..];
    let rows: Vec<_> = AXES.iter().map(|name| array(source, name)).collect();
    let source_hash = fs_blake3::hash_domain(
        "org.frankensim.xtask.matdb-pack.source-file.v1",
        SOURCE.as_bytes(),
    );
    for model in decoded.models() {
        let name = model
            .provenance
            .source
            .rsplit("[lookup:")
            .next()
            .unwrap()
            .trim_end_matches(']');
        assert!(
            [
                "input_power",
                "net_evaporator_capacity",
                "net_condenser_capacity",
                "oil_cooler_heat",
                "auxiliary_heat"
            ]
            .contains(&name)
        );
        assert!(
            model
                .provenance
                .source
                .contains("synthetic and does not represent any physical products")
        );
        assert!(model.sources.contains(&source_hash));
        let original = array(source, name);
        let curve = CurveCard::from_model(model).unwrap();
        assert_eq!(curve.output_dims(), POWER);
        assert_eq!(
            curve
                .axes()
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>(),
            AXES
        );
        assert_eq!(original.len(), 64);
        for (flat, expected) in original.iter().enumerate() {
            let mut remainder = flat;
            let mut point = [0.0; 5];
            for axis in (0..5).rev() {
                point[axis] = rows[axis][remainder % rows[axis].len()];
                remainder /= rows[axis].len();
            }
            let actual = curve.eval_in_domain(&point).unwrap();
            assert_eq!(actual.value.to_bits(), expected.to_bits());
            assert_eq!(actual.flag, CurveFlag::InBox);
        }
        let point = [
            rows[0][0],
            (rows[1][0] + rows[1][1]) / 2.0,
            rows[2][0],
            (rows[3][0] + rows[3][1]) / 2.0,
            1.5,
        ];
        let actual = curve.eval_in_domain(&point).unwrap();
        let corners = [0, 1, 4, 5, 16, 17, 20, 21];
        near(
            actual.value,
            corners.iter().map(|&i| original[i]).sum::<f64>() / 8.0,
        );
        let evaporator_slope = [0, 1, 4, 5]
            .iter()
            .map(|&i| original[i + 16] - original[i])
            .sum::<f64>()
            / 4.0
            / (rows[1][1] - rows[1][0]);
        near(actual.gradient[1], evaporator_slope);
        assert_eq!(actual.gradient[0], 0.0);
        assert_eq!(actual.gradient[2], 0.0);
        let mut outside = point;
        outside[1] = rows[1][0] - 1.0;
        assert!(matches!(
            curve.eval(&outside).unwrap().flag,
            CurveFlag::Extrapolated { .. }
        ));
        assert!(curve.eval_in_domain(&outside).is_err());
    }
}

#[test]
fn unsupported_205_operating_semantics_and_malformed_maps_refuse_without_an_artifact() {
    for source in [
        SOURCE.replacen(
            "\"schema_version\": \"3.0.0\"",
            "\"schema_version\": \"9.0.0\"",
            1,
        ),
        SOURCE.replacen("\"CONTINUOUS\"", "\"DISCRETE\"", 1),
        SOURCE.replacen("\"LIQUID\"", "\"AIR\"", 1),
        SOURCE.replacen("\"NORMAL\"", "\"UNAVAILABLE\"", 1),
        SOURCE.replacen("43227.77381997539", "-43227.77381997539", 1),
        SOURCE.replacen("43227.77381997539", "\"missing\"", 1),
        SOURCE.replacen(
            "\"compressor_sequence_number\": [",
            "\"extra_axis\": [1], \"compressor_sequence_number\": [",
            1,
        ),
    ] {
        assert_ne!(
            source, SOURCE,
            "fixture mutation must affect its intended source field"
        );
        let attempt = Attempt::run(&source);
        assert!(!attempt.result.status.success());
        assert!(!attempt.directory.join("map.fsmodpk").exists());
    }
}

/// A per-process sequence number for temporary names. `SystemTime` has only
/// microsecond resolution on macOS, so two tests that compiled the same input
/// in the same microsecond built the same path and one of them failed.
fn next_temp_seq() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
