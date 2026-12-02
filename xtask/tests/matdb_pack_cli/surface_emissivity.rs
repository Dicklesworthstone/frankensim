//! MP-05 (partial, FE bead B-W0-MP-05): bare copper and aluminium surface
//! emittances reach fs-conduction's gray radiation boundary. Only the Nyman
//! 2022 polished-copper value is a total hemispherical emissivity, so only it
//! feeds the radiation law; the four total normal emittances keep their own
//! key and measurement definition. This checks source transport and consumer
//! wiring, not a cable's surface.

use super::common_material_acquisition::{close, compile, point};
use fs_conduction::radiation::{
    AmbientRadiationPatch, SURFACE_EMISSIVITY_PROPERTY as HEMISPHERICAL, SurfaceEmissivity,
};
use fs_matdb::{
    MaterialCard, MaterialStateId, NormalizedMaterialCardPack, QueryPoint, SelectionPolicy,
    UncertaintyModel,
};
use fs_matdb_store::{CatalogPack, MaterialStore};
use fs_material::state_point::MaterialPropertySelection;
use fs_material::thermal::source::ThermalMaterialPoint;

const PI: f64 = core::f64::consts::PI;
const NYMAN: &str = "copper-polished-emissivity-nyman-2022";
const RP_CU: &str = "copper-buffed-normal-emittance-nasa-rp1121";
const RP_AL: &str = "aluminum-buffed-normal-emittance-nasa-rp1121";
const SP_AL: &str = "aluminum-1100-polished-normal-emittance-nasa-sp31";
const SP_CU: &str = "copper-sandblasted-normal-emittance-nasa-sp31";
const NORMAL: &str = "normal-total-emissivity";

/// Values typed from the printed tables: Nyman et al. 2022 Table 2 (1.00
/// percent at 300 K, k = 2 bound under 7 percent); RP-1121 Metals and
/// Conversion Coatings (buffed Cu and Al, room temperature, DB-100 5-25 um);
/// SP-31 Table 29-II (polished 1100 Al at 370 K, sand-blasted Cu at 356 K).
const NYMAN_EPSILON: f64 = 0.0100;
const NYMAN_TEMPERATURE_K: f64 = 300.0;
const NYMAN_RELATIVE: f64 = 0.07;
const RP_BUFFED: f64 = 0.03;
const DB100_BAND_M: (f64, f64) = (5.0e-6, 25.0e-6);
const SP_AL_EPSILON: f64 = 0.022;
const SP_AL_K: f64 = 370.0;
const SP_CU_EPSILON: f64 = 0.147;
const SP_CU_K: f64 = 356.0;

// Test inputs, not material claims: MP-03's bare 2.053 mm conductor at 300 K
// seeing a black 273.15 K reservoir; CODATA 2018 exact Stefan-Boltzmann.
const AMBIENT_K: f64 = 273.15;
const DIAMETER_M: f64 = 2.053e-3;
const SIGMA_W_M2_K4: f64 = 5.670_374_419e-8;

/// Compile the five committed packs, store them, and load them back.
fn stored_cards() -> [NormalizedMaterialCardPack; 5] {
    let originals = [
        (
            NYMAN,
            "copper 99.9 percent",
            "mechanically polished, uncoated",
        ),
        (RP_CU, "copper, grade unstated", "buffed"),
        (RP_AL, "aluminium, alloy unstated", "buffed"),
        (SP_AL, "aluminium 1100", "polished with MgO and water"),
        (SP_CU, "copper, grade unstated", "sand-blasted"),
    ]
    .map(|(slug, chemistry, process)| {
        let (pack, _) = compile(slug);
        NormalizedMaterialCardPack::new(
            MaterialStateId {
                chemistry: chemistry.into(),
                phase: "solid".into(),
                process: process.into(),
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

/// fs-conduction's typed material entry point, as its pointwise and
/// enthalpy-history radiation boundaries call it.
fn surface_emissivity(
    card: &MaterialCard,
    context: &QueryPoint,
) -> Result<SurfaceEmissivity, String> {
    let binding = ThermalMaterialPoint {
        material: card,
        context,
        temperature_axis: "temperature",
        liquid_fraction_axis: None,
    };
    let selection = MaterialPropertySelection::SingleClaimOnly;
    SurfaceEmissivity::from_condition("bare metal surface", binding, selection)
        .map(|(emissivity, _)| emissivity)
        .map_err(|error| format!("{error:?}"))
}

/// The hemispherical value reaches the gray ambient-radiation law at its one
/// printed temperature and is refused at every other surface temperature.
fn check_hemispherical(card: &MaterialCard) {
    assert!(card.claims().claims_for(NORMAL).is_empty());
    let found = card.claims().claims_for(HEMISPHERICAL);
    assert_eq!(found.len(), 1);
    let claim = found[0].1;
    let at = |temperature: f64| point(claim, &[("temperature", temperature)]);
    let emissivity = surface_emissivity(card, &at(NYMAN_TEMPERATURE_K)).unwrap();
    close(emissivity.value(), NYMAN_EPSILON);
    assert_eq!(emissivity.card_identity(), card.content_hash());
    assert_eq!(
        emissivity.temperature_validity_k(),
        Some((NYMAN_TEMPERATURE_K, NYMAN_TEMPERATURE_K))
    );
    let UncertaintyModel::RelativeHalfWidth {
        fraction,
        confidence,
    } = *emissivity.uncertainty()
    else {
        panic!("Nyman's k = 2 bound must stay a relative half-width")
    };
    close(fraction, NYMAN_RELATIVE);
    close(confidence, 0.95);
    for temperature in [299.0, 301.0, 350.0, 400.0] {
        assert!(surface_emissivity(card, &at(temperature)).is_err());
    }
    // The card entry points (bead tyllb) query with the claim's own
    // absolute-temperature descriptor and select the same claim; before,
    // their untyped coordinate was refused by every compiled pack.
    let policy = SelectionPolicy::SingleClaimOnly;
    let by_card =
        |temperature| SurfaceEmissivity::from_card("bare metal surface", card, temperature, policy);
    let pinned = SurfaceEmissivity::from_card_pinned(
        "bare metal surface",
        card,
        NYMAN_TEMPERATURE_K,
        found[0].0,
    )
    .unwrap();
    for other in [by_card(NYMAN_TEMPERATURE_K).unwrap(), pinned] {
        assert_eq!(other.value().to_bits(), emissivity.value().to_bits());
        assert_eq!(other.card_identity(), emissivity.card_identity());
        assert_eq!(
            other.temperature_validity_k(),
            emissivity.temperature_validity_k()
        );
        assert_eq!(other.uncertainty(), emissivity.uncertainty());
    }
    for temperature in [299.0, 301.0, 350.0] {
        assert!(by_card(temperature).is_err());
    }

    let patch = AmbientRadiationPatch::new("conductor surface", emissivity, AMBIENT_K).unwrap();
    let flux = patch.heat_flux_w_m2(NYMAN_TEMPERATURE_K).unwrap();
    let oracle = NYMAN_EPSILON * SIGMA_W_M2_K4 * (NYMAN_TEMPERATURE_K.powi(4) - AMBIENT_K.powi(4));
    assert!(
        (flux - oracle).abs() <= 1.0e-12 * oracle,
        "radiated flux {flux} W/m2, oracle {oracle} W/m2"
    );
    let per_metre = flux * PI * DIAMETER_M;
    eprintln!("MP05 bare Cu 300 K to 273.15 K: {flux:.9} W/m2, {per_metre:.9} W/m");
    for temperature in [300.5, 330.0, 400.0] {
        assert!(patch.heat_flux_w_m2(temperature).is_err());
    }
}

/// A normal emittance never answers as hemispherical emissivity; it answers
/// under its own key only at its declared measurement conditions.
fn check_normal(card: &MaterialCard, expected: f64, at: &[(&str, f64)], refused: &[(&str, f64)]) {
    let policy = SelectionPolicy::SingleClaimOnly;
    assert!(card.claims().claims_for(HEMISPHERICAL).is_empty());
    assert!(card.claims().claims_for("emissivity").is_empty());
    let found = card.claims().claims_for(NORMAL);
    assert_eq!(found.len(), 1);
    let claim = found[0].1;
    if claim.validity.bound("temperature").is_some() {
        assert!(surface_emissivity(card, &point(claim, at)).is_err());
    }
    let answer = card
        .claims()
        .query_typed(&claim.key, &point(claim, at), policy)
        .unwrap();
    close(answer.evidence.value.value, expected);
    assert_eq!(
        answer.evidence.value.uncertainty,
        UncertaintyModel::Unstated
    );
    for &wrong in refused {
        let mut moved = at.to_vec();
        moved.retain(|(axis, _)| *axis != wrong.0);
        moved.push(wrong);
        let query = point(claim, &moved);
        assert!(
            card.claims()
                .query_typed(&claim.key, &query, policy)
                .is_err()
        );
    }
}

/// G1/G3: the MP-05 surface packs reach the radiation consumer they define.
#[test]
fn g1_g3_bare_metal_surface_emittances_reach_radiation_boundary() {
    let [nyman, rp_cu, rp_al, sp_al, sp_cu] = stored_cards();
    check_hemispherical(nyman.card());

    let room = [
        ("source-sample-at-room-temperature", 1.0),
        ("spectral-band-short-wavelength", DB100_BAND_M.0),
        ("spectral-band-long-wavelength", DB100_BAND_M.1),
    ];
    let room_refused = [
        ("source-sample-at-room-temperature", 0.0),
        ("spectral-band-short-wavelength", 1.5e-6),
        ("spectral-band-long-wavelength", 19.2e-6),
    ];
    for card in [rp_cu.card(), rp_al.card()] {
        check_normal(card, RP_BUFFED, &room, &room_refused);
        // The same typed room-temperature axis without the detector band.
        let claim = card.claims().claims_for(NORMAL)[0].1;
        let axis = "source-sample-at-room-temperature";
        let quantity = claim.validity.axis_quantities()[axis];
        let unbanded = QueryPoint::new()
            .with_quantity(axis, quantity, 1.0)
            .unwrap();
        let policy = SelectionPolicy::SingleClaimOnly;
        assert!(
            card.claims()
                .query_typed(&claim.key, &unbanded, policy)
                .is_err()
        );
    }
    check_normal(
        sp_al.card(),
        SP_AL_EPSILON,
        &[("temperature", SP_AL_K)],
        &[("temperature", 300.0), ("temperature", 400.0)],
    );
    check_normal(
        sp_cu.card(),
        SP_CU_EPSILON,
        &[("temperature", SP_CU_K)],
        &[("temperature", 300.0), ("temperature", SP_AL_K)],
    );
}
