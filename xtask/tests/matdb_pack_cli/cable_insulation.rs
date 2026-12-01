//! MP-03 (partial, FE bead B-W0-MP-03): NIST SP 1013-1 cable compounds reach a
//! layered conductor, insulation and jacket cylinder. This checks source
//! transport and consumer wiring; the steady solve does not validate a cable.

use super::common_material_acquisition::{close, compile, point};
use fs_conduction::layered::{
    GeneratedSolidRadialSolution, LayeredWall, NonlinearGenerationOptions, NonlinearWallOptions,
    PlanarThermalLayer, SolidRadialLayeredBody,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSelection, MaterialCard, MaterialStateId, NormalizedMaterialCardPack, SelectionPolicy,
};
use fs_matdb_store::{CatalogPack, MaterialStore};
use fs_material::state_point::{
    MaterialPropertySelection, ScalarAdmissibility, ScalarPropertyRequirement,
    resolve_material_state_point,
};

const PI: f64 = core::f64::consts::PI;
const PVC: &str = "pvc-cable-insulation-nist-sp1013-1";
const XLP: &str = "xlpe-fr-cable-insulation-nist-sp1013-1";
const COPPER: &str = "copper-pure-nasa-cr-71699";

/// SP 1013-1 Table A-2 (p. 145) rows at 23..150 C, typed from the report.
const ROWS_K: [f64; 6] = [296.15, 323.15, 348.15, 373.15, 398.15, 423.15];
struct Table {
    k: [f64; 6],
    alpha: [f64; 6],
    cp: [f64; 6],
}
const PVC_TABLE: Table = Table {
    k: [0.192, 0.175, 0.172, 0.147, 0.141, 0.134],
    alpha: [1.08e-7, 9.4e-8, 8.9e-8, 7.3e-8, 6.7e-8, 6.2e-8],
    cp: [1289.0, 1353.0, 1407.0, 1469.0, 1530.0, 1586.0],
};
const XLP_TABLE: Table = Table {
    k: [0.235, 0.232, 0.223, 0.210, 0.190, 0.192],
    alpha: [1.23e-7, 1.14e-7, 1.06e-7, 9.8e-8, 8.7e-8, 8.7e-8],
    cp: [1390.0, 1476.0, 1526.0, 1560.0, 1585.0, 1607.0],
};
/// NASA CR-71699 Table I-4 pure-copper knots around the study interval.
const COPPER_KNOTS: [(f64, f64); 5] = [
    (273.0, 401.0),
    (300.0, 398.0),
    (350.0, 394.0),
    (400.0, 392.0),
    (450.0, 390.0),
];

// Test inputs, not material claims: a 2.053 mm conductor carrying 8 W/m,
// one metre long, behind a 0.1 m2 K/W outer film to a 303.15 K reservoir.
const CORE_RADIUS_M: f64 = 1.0265e-3;
const HEAT_W_PER_M: f64 = 8.0;
const LENGTH_M: f64 = 1.0;
const FILM_M2_K_PER_W: f64 = 0.1;
const RESERVOIR_K: f64 = 303.15;
const TEMPERATURE_TOLERANCE_K: f64 = 1.0e-9;

fn table_knots(table: &Table) -> Vec<(f64, f64)> {
    ROWS_K.iter().copied().zip(table.k).collect()
}

/// Temperature above `cold` where the integral of the piecewise-linear k(T)
/// through `knots` reaches `drop` (W/m): the independent Kirchhoff oracle.
fn kirchhoff_rise(knots: &[(f64, f64)], cold: f64, drop: f64) -> f64 {
    let mut remaining = drop;
    let mut temperature = cold;
    for pair in knots.windows(2) {
        let ((ta, ka), (tb, kb)) = (pair[0], pair[1]);
        if tb <= temperature {
            continue;
        }
        let slope = (kb - ka) / (tb - ta);
        let k_here = slope.mul_add(temperature - ta, ka);
        let segment = 0.5 * (k_here + kb) * (tb - temperature);
        if segment >= remaining {
            let root = k_here.mul_add(k_here, 2.0 * slope * remaining).sqrt();
            return temperature + 2.0 * remaining / (k_here + root);
        }
        remaining -= segment;
        temperature = tb;
    }
    panic!("the oracle left the source table above {cold} K");
}

fn near(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= TEMPERATURE_TOLERANCE_K,
        "{what}: solved {actual} K, oracle {expected} K"
    );
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 0x3a03,
            kernel_id: 303,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Compile the three committed packs, store them, and load them back.
fn stored_cards() -> [NormalizedMaterialCardPack; 3] {
    let originals = [
        (PVC, "PVC cable compound, NIST SP 1013-1 cables 2 and 4"),
        (
            XLP,
            "flame-retarded XLP cable compound, NIST SP 1013-1 cables 1 and 3",
        ),
        (COPPER, "pure copper, NASA CR-71699"),
    ]
    .map(|(slug, chemistry)| {
        let (pack, _) = compile(slug);
        NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: chemistry.into(),
                phase: "solid".into(),
                process: "source specimen preparation unstated".into(),
                revision: 0,
            },
            pack,
        )
        .unwrap()
    });
    let store = MaterialStore::open(":memory:").unwrap();
    let bundle: Vec<_> = originals
        .iter()
        .cloned()
        .map(CatalogPack::MaterialCard)
        .collect();
    store.ingest_bundle(&bundle).unwrap();
    store.seal_corpus().unwrap();
    originals.map(|original| {
        let CatalogPack::MaterialCard(loaded) =
            store.load_catalog_pack(original.pack_id()).unwrap()
        else {
            panic!("{} changed family during storage", original.pack_id())
        };
        assert_eq!(loaded, original);
        loaded
    })
}

fn resolve(card: &MaterialCard, name: &str, temperature: f64) -> Result<f64, String> {
    let found = card.claims().claims_for(name);
    assert_eq!(found.len(), 1, "one {name} claim");
    let claim = found[0].1;
    let requirement =
        ScalarPropertyRequirement::try_with_key(&claim.key, ScalarAdmissibility::StrictlyPositive)
            .unwrap();
    resolve_material_state_point(
        card,
        &point(claim, &[("temperature", temperature)]),
        std::slice::from_ref(&requirement),
        MaterialPropertySelection::SingleClaimOnly,
    )
    .map(|resolved| resolved.property(name).unwrap().value_si())
    .map_err(|error| format!("{error:?}"))
}

/// Every printed row comes back through the store; density is exactly the
/// recorded reduction k / (alpha cp) and exists only at the printed rows.
fn check_rows(card: &MaterialCard, table: &Table) {
    for (index, &temperature) in ROWS_K.iter().enumerate() {
        let k = resolve(card, "thermal-conductivity", temperature).unwrap();
        let alpha = resolve(card, "thermal-diffusivity", temperature).unwrap();
        let cp = resolve(card, "specific-heat-capacity", temperature).unwrap();
        let rho = resolve(card, "density", temperature).unwrap();
        close(k, table.k[index]);
        close(alpha, table.alpha[index]);
        close(cp, table.cp[index]);
        close(rho, table.k[index] / (table.alpha[index] * table.cp[index]));
        assert!((rho * alpha * cp - k).abs() <= 1.0e-12 * k);
    }
    let between = 335.0;
    let k = resolve(card, "thermal-conductivity", between).unwrap();
    let fraction = (between - ROWS_K[1]) / (ROWS_K[2] - ROWS_K[1]);
    close(k, fraction.mul_add(table.k[2] - table.k[1], table.k[1]));
    assert!(resolve(card, "density", between).is_err());
    assert!(resolve(card, "thermal-conductivity", 295.0).is_err());
    assert!(resolve(card, "specific-heat-capacity", 424.0).is_err());
}

/// The 1200 K Planck-weighted band value is carried with its definition and
/// is never offered as a surface emissivity at conductor temperatures.
fn check_band_emissivity(card: &MaterialCard) {
    assert!(card.claims().claims_for("emissivity").is_empty());
    let found = card
        .claims()
        .claims_for("planck-weighted-band-hemispherical-emissivity");
    assert_eq!(found.len(), 1);
    let claim = found[0].1;
    let policy = SelectionPolicy::SingleClaimOnly;
    let answer = card
        .claims()
        .query_typed(&claim.key, &point(claim, &[]), policy)
        .unwrap();
    close(answer.evidence.value.value, 0.95);
    for weighting in [300.0, 350.0, 400.0] {
        let at = point(claim, &[("planck-weighting-temperature", weighting)]);
        assert!(card.claims().query_typed(&claim.key, &at, policy).is_err());
    }
}

fn layer(
    name: &str,
    thickness_m: f64,
    card: &MaterialCard,
    temperatures: &[f64],
) -> PlanarThermalLayer {
    let found = card.claims().claims_for("thermal-conductivity");
    assert_eq!(found.len(), 1, "{name}: one conductivity claim");
    let claim = found[0].1;
    let points: Vec<_> = temperatures
        .iter()
        .map(|&temperature| point(claim, &[("temperature", temperature)]))
        .collect();
    let made = PlanarThermalLayer::from_card(
        name,
        thickness_m,
        card,
        &claim.key,
        "temperature",
        &points,
        ClaimSelection::Policy(SelectionPolicy::SingleClaimOnly),
    )
    .unwrap();
    assert_eq!(made.material_card(), Some(card.content_hash()));
    made
}

fn solve(layers: Vec<PlanarThermalLayer>) -> GeneratedSolidRadialSolution {
    let contacts = vec![0.0; layers.len() - 1];
    let mut generation = vec![0.0; layers.len()];
    generation[0] = HEAT_W_PER_M / (PI * CORE_RADIUS_M * CORE_RADIUS_M);
    let wall = LayeredWall::new(layers, contacts, [0.0, FILM_M2_K_PER_W]).unwrap();
    let body = SolidRadialLayeredBody::cylindrical(wall, LENGTH_M).unwrap();
    let options = NonlinearGenerationOptions {
        temperature_interval_k: [ROWS_K[0], ROWS_K[5]],
        solver: NonlinearWallOptions {
            max_iterations: 128,
            temperature_tolerance_k: 1.0e-10,
            flux_absolute_tolerance_w_per_m2: 1.0e-8,
            flux_relative_tolerance: 1.0e-11,
        },
    };
    let solution = with_cx(|cx| {
        body.solve_temperature_dependent_with_generation(cx, RESERVOIR_K, &generation, options)
    })
    .unwrap();
    close(solution.generated_heat_rate_w, HEAT_W_PER_M * LENGTH_M);
    close(solution.reservoir_heat_rate_w, HEAT_W_PER_M * LENGTH_M);
    solution
}

/// One insulating shell for the oracle: k(T) knots, inner and outer radius.
type Shell<'a> = (&'a [(f64, f64)], f64, f64);

/// Oracle face temperatures, outermost first, then the conductor centre.
fn oracle(shells: &[Shell<'_>]) -> Vec<f64> {
    let outer = shells.last().unwrap().2;
    let mut cold = RESERVOIR_K + HEAT_W_PER_M * FILM_M2_K_PER_W / (2.0 * PI * outer);
    let mut faces = vec![cold];
    for (knots, inner, outer) in shells.iter().rev() {
        cold = kirchhoff_rise(
            knots,
            cold,
            HEAT_W_PER_M * (outer / inner).ln() / (2.0 * PI),
        );
        faces.push(cold);
    }
    faces.push(kirchhoff_rise(
        &COPPER_KNOTS,
        cold,
        HEAT_W_PER_M / (4.0 * PI),
    ));
    faces
}

fn copper_query_temperatures() -> [f64; 5] {
    [ROWS_K[0], 300.0, 350.0, 400.0, ROWS_K[5]]
}

/// Conductor, XLP insulation and PVC jacket (an XHHW-2 / SER-like build).
fn check_xlp_insulated_pvc_jacketed(cards: &[NormalizedMaterialCardPack; 3]) {
    let [pvc, xlp, copper] = cards;
    let (insulation_m, jacket_m) = (0.76e-3, 1.4e-3);
    let solution = solve(vec![
        layer(
            "copper",
            CORE_RADIUS_M,
            copper.card(),
            &copper_query_temperatures(),
        ),
        layer("xlp insulation", insulation_m, xlp.card(), &ROWS_K),
        layer("pvc jacket", jacket_m, pvc.card(), &ROWS_K),
    ]);
    let r1 = CORE_RADIUS_M + insulation_m;
    let r2 = r1 + jacket_m;
    let (xlp_knots, pvc_knots) = (table_knots(&XLP_TABLE), table_knots(&PVC_TABLE));
    let faces = oracle(&[
        (xlp_knots.as_slice(), CORE_RADIUS_M, r1),
        (pvc_knots.as_slice(), r1, r2),
    ]);
    let rows = &solution.layer_temperatures;
    near(rows[2].face_temperatures_k[1], faces[0], "jacket surface");
    near(
        rows[2].face_temperatures_k[0],
        faces[1],
        "jacket inner face",
    );
    near(
        rows[1].face_temperatures_k[1],
        faces[1],
        "insulation outer face",
    );
    near(
        rows[1].face_temperatures_k[0],
        faces[2],
        "insulation inner face",
    );
    near(
        rows[0].face_temperatures_k[1],
        faces[2],
        "conductor surface",
    );
    near(rows[0].face_temperatures_k[0], faces[3], "conductor centre");
    let middle = r1 + 0.5 * jacket_m;
    let expected = kirchhoff_rise(
        &pvc_knots,
        faces[0],
        HEAT_W_PER_M * (r2 / middle).ln() / (2.0 * PI),
    );
    let solved = with_cx(|cx| solution.temperature_at(cx, 2, 0.5 * jacket_m)).unwrap();
    near(solved, expected, "jacket mid-radius");

    // Heat capacity per metre of each polymer layer at the 75 C row.
    let row = ROWS_K[2];
    for (card, table, inner, outer) in [
        (xlp.card(), &XLP_TABLE, CORE_RADIUS_M, r1),
        (pvc.card(), &PVC_TABLE, r1, r2),
    ] {
        let rho = resolve(card, "density", row).unwrap();
        let cp = resolve(card, "specific-heat-capacity", row).unwrap();
        let area = PI * (outer * outer - inner * inner);
        close(rho * cp * area, table.k[2] / table.alpha[2] * area);
    }
    eprintln!(
        "MP03 cu/xlp/pvc K: surface {:.6} interface {:.6} conductor {:.6} centre {:.6}",
        faces[0], faces[1], faces[2], faces[3]
    );
}

/// NM-B-like: PVC insulation inside a PVC sheath. With zero contact
/// resistance two PVC layers must equal one PVC layer of their total thickness.
fn check_pvc_insulated_pvc_sheathed(cards: &[NormalizedMaterialCardPack; 3]) {
    let [pvc, _, copper] = cards;
    let (insulation_m, sheath_m) = (0.38e-3, 0.76e-3);
    let copper_points = copper_query_temperatures();
    let two = solve(vec![
        layer("copper", CORE_RADIUS_M, copper.card(), &copper_points),
        layer("pvc insulation", insulation_m, pvc.card(), &ROWS_K),
        layer("pvc sheath", sheath_m, pvc.card(), &ROWS_K),
    ]);
    let one = solve(vec![
        layer("copper", CORE_RADIUS_M, copper.card(), &copper_points),
        layer("pvc", insulation_m + sheath_m, pvc.card(), &ROWS_K),
    ]);
    let r2 = CORE_RADIUS_M + insulation_m + sheath_m;
    let pvc_knots = table_knots(&PVC_TABLE);
    let faces = oracle(&[(pvc_knots.as_slice(), CORE_RADIUS_M, r2)]);
    near(
        two.layer_temperatures[2].face_temperatures_k[1],
        faces[0],
        "sheath surface",
    );
    near(
        two.layer_temperatures[0].face_temperatures_k[1],
        faces[1],
        "conductor surface",
    );
    near(
        two.layer_temperatures[0].face_temperatures_k[0],
        faces[2],
        "conductor centre",
    );
    near(
        two.layer_temperatures[0].face_temperatures_k[0],
        one.layer_temperatures[0].face_temperatures_k[0],
        "two PVC layers against one",
    );
    eprintln!(
        "MP03 cu/pvc/pvc K: surface {:.6} conductor {:.6} centre {:.6}",
        faces[0], faces[1], faces[2]
    );
}

#[test]
fn g1_g3_sp1013_cable_compounds_reach_layered_cylinder() {
    let cards = stored_cards();
    check_rows(cards[0].card(), &PVC_TABLE);
    check_rows(cards[1].card(), &XLP_TABLE);
    check_band_emissivity(cards[0].card());
    check_band_emissivity(cards[1].card());
    check_xlp_insulated_pvc_jacketed(&cards);
    check_pvc_insulated_pvc_sheathed(&cards);
}
