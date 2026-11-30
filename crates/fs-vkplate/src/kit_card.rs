//! Card loader for Salamander drum-kit physical presets
//! (`data/instruments/descriptions/kit/salamander-kit.preset.tsv`, bead
//! `frankensim-rc-1109-root-3gc12.12.3`).
//!
//! Every drum, cymbal, wire, striker, alloy, and modal-damping table row is
//! parsed from the committed TSV card with its declared provenance class so no
//! physical preset tables remain hardcoded in `crates/fs-vkplate/src/kit.rs`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::Law;
use crate::coil::CANOPUS_VINTAGE;
use crate::kit::{Head, Wires};

const KIT_PRESET_CARD: &str =
    include_str!("../../../data/instruments/descriptions/kit/salamander-kit.preset.tsv");

/// Parsed drum preset row from `salamander-kit.preset.tsv`.
#[derive(Debug, Clone, Copy)]
pub struct DrumCardRow {
    pub radius: f64,
    pub depth: f64,
    pub batter: Head,
    pub reso: Head,
    pub grid: f64,
    pub oversample: usize,
    pub strike_xy: (f64, f64),
    pub striker_mass_kg: f64,
    /// `Some(tip_r)` for Hertz stick contact; `None` for explicit power-law beater.
    pub hertz_tip_radius_m: Option<f64>,
    pub explicit_law: Option<Law>,
    pub striker_footprint_m: f64,
    pub muffle: Option<(f64, f64, f64, f64)>,
    pub mic: [f64; 3],
    pub floor_axis_z: bool,
    pub floor_coord: f64,
}

/// Parsed card-route tuning row from `salamander-kit.preset.tsv`.
#[derive(Debug, Clone, Copy)]
pub struct CardDrumRow {
    pub batter_tension: f64,
    pub reso_tension: f64,
    pub strike_xy: (f64, f64),
    pub kick_beater: Option<(f64, Law, f64, f64)>,
}

/// Parsed cymbal preset row from `salamander-kit.preset.tsv`.
#[derive(Debug, Clone, Copy)]
pub struct CymbalCardRow {
    pub radius: f64,
    pub bow_thickness: f64,
    pub bell_thickness: f64,
    pub bell_radius: f64,
    pub bow_rise: f64,
    pub bell_rise: f64,
    pub grid: f64,
    pub t60: [(f64, f64); 2],
    pub use_cusn8: bool,
}

/// Complete parsed Salamander drum-kit preset card with per-key provenance classes.
#[derive(Debug)]
pub struct KitPresetCard {
    pub stick_tip_kg: f64,
    pub hihat_fitted_stick_tip_radius_m: f64,
    pub hihat_declared_stick_tip_radius_m: f64,
    pub hihat_fitted_rim_waviness_m: f64,
    pub hihat_declared_rim_waviness_m: f64,
    pub mylar: (f64, f64, f64),
    pub bronze: (f64, f64, f64),
    pub cusn8: (f64, f64, f64),
    pub preset_hickory: (f64, f64),
    pub fitted_stick_loss_s_m: f64,
    pub declared_stick_loss_s_m: f64,
    pub bronze_rim_friction: f64,
    pub hihat_rim_law_k: f64,
    pub hihat_rim_law_alpha: f64,
    pub hihat_fitted_rim_mu_s_m: f64,
    pub hihat_declared_rim_mu_s_m: f64,
    pub kick_hoop_rise_m: f64,
    pub cymbal_hole_radius_m: f64,
    pub wire_loss_reference_speed_m_s: f64,
    pub wires_estimated: Wires,
    pub wires_card: Wires,
    pub drums: BTreeMap<String, DrumCardRow>,
    pub card_drums: BTreeMap<String, CardDrumRow>,
    pub cymbals: BTreeMap<String, CymbalCardRow>,
    pub skrodzka_2006_table_1: [(usize, usize, f64); 6],
    pub provenance_classes: BTreeMap<String, String>,
}

/// Return the parsed shipped Salamander kit preset card.
#[must_use]
pub fn shipped() -> &'static KitPresetCard {
    static CARD: OnceLock<KitPresetCard> = OnceLock::new();
    CARD.get_or_init(parse_shipped)
}

fn f(parts: &[&str], idx: usize) -> f64 {
    parts[idx]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("invalid f64 `{}`: {e}", parts[idx]))
}

fn parse_wires(val: &str) -> Wires {
    let p: Vec<&str> = val.split(',').collect();
    assert_eq!(p.len(), 10, "wires row must have 10 fields");
    Wires {
        strands: p[0].parse::<i32>().expect("wire strands"),
        spacing: f(&p, 1),
        length: f(&p, 2),
        mass_per_m: f(&p, 3),
        tension: f(&p, 4),
        preload_per_m: f(&p, 5),
        t60: f(&p, 6),
        contact: Law::Power {
            k: f(&p, 7),
            alpha: f(&p, 8),
            mu: f(&p, 9),
        },
        coil: CANOPUS_VINTAGE,
    }
}

fn parse_shipped() -> KitPresetCard {
    let mut lines = KIT_PRESET_CARD.lines();
    assert_eq!(
        lines.next(),
        Some("frankensim.instrument-preset.v1"),
        "invalid kit preset card header"
    );
    let _header = lines.next();

    let mut scalars: BTreeMap<String, f64> = BTreeMap::new();
    let mut wires_estimated = None;
    let mut wires_card = None;
    let mut drums = BTreeMap::new();
    let mut card_drums = BTreeMap::new();
    let mut cymbals = BTreeMap::new();
    let mut skrodzka = Vec::with_capacity(6);
    let mut provenance_classes = BTreeMap::new();

    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 7, "kit preset row must have 7 tab columns");
        let (section, key, val, prov) = (cols[0], cols[1], cols[2], cols[4]);
        provenance_classes.insert(format!("{section}:{key}"), prov.to_owned());
        match section {
            "scalar" => {
                scalars.insert(key.to_owned(), val.parse::<f64>().expect("kit scalar f64"));
            }
            "wires" => match key {
                "estimated" => wires_estimated = Some(parse_wires(val)),
                "card" => wires_card = Some(parse_wires(val)),
                _ => panic!("unknown wires preset `{key}`"),
            },
            "drum" => {
                let p: Vec<&str> = val.split(',').collect();
                let batter = Head {
                    thickness: f(&p, 2),
                    tension: f(&p, 3),
                    t60: [(f(&p, 4), f(&p, 5)), (f(&p, 6), f(&p, 7))],
                };
                let reso = Head {
                    thickness: f(&p, 8),
                    tension: f(&p, 9),
                    t60: [(f(&p, 10), f(&p, 11)), (f(&p, 12), f(&p, 13))],
                };
                let row = if key == "kick 18x18" {
                    assert_eq!(p.len(), 31, "kick row needs 31 fields");
                    let radius = f(&p, 0);
                    DrumCardRow {
                        radius,
                        depth: f(&p, 1),
                        batter,
                        reso,
                        grid: f(&p, 14),
                        oversample: p[15].parse().expect("oversample"),
                        strike_xy: (f(&p, 16), f(&p, 17)),
                        striker_mass_kg: f(&p, 18),
                        hertz_tip_radius_m: None,
                        explicit_law: Some(Law::Power {
                            k: f(&p, 19),
                            alpha: f(&p, 20),
                            mu: f(&p, 21),
                        }),
                        striker_footprint_m: f(&p, 22),
                        muffle: Some((f(&p, 23), f(&p, 24), f(&p, 25), f(&p, 26))),
                        mic: [f(&p, 27), radius + 1.0, f(&p, 29)],
                        floor_axis_z: false,
                        floor_coord: f(&p, 30),
                    }
                } else {
                    assert_eq!(p.len(), 25, "drum row `{key}` needs 25 fields");
                    DrumCardRow {
                        radius: f(&p, 0),
                        depth: f(&p, 1),
                        batter,
                        reso,
                        grid: f(&p, 14),
                        oversample: p[15].parse().expect("oversample"),
                        strike_xy: (f(&p, 16), f(&p, 17)),
                        striker_mass_kg: f(&p, 18),
                        hertz_tip_radius_m: Some(f(&p, 19)),
                        explicit_law: None,
                        striker_footprint_m: f(&p, 20),
                        muffle: None,
                        mic: [f(&p, 21), f(&p, 22), f(&p, 23)],
                        floor_axis_z: true,
                        floor_coord: f(&p, 24),
                    }
                };
                drums.insert(key.to_owned(), row);
            }
            "card_drum" => {
                let p: Vec<&str> = val.split(',').collect();
                let bt = f(&p, 0);
                let rt = bt * f(&p, 1) / f(&p, 2);
                let row = match p.len() {
                    5 => CardDrumRow {
                        batter_tension: bt,
                        reso_tension: rt,
                        strike_xy: (f(&p, 3), f(&p, 4)),
                        kick_beater: None,
                    },
                    6 => CardDrumRow {
                        batter_tension: bt,
                        reso_tension: rt,
                        strike_xy: (f(&p, 3) * f(&p, 4), f(&p, 5)),
                        kick_beater: None,
                    },
                    11 => CardDrumRow {
                        batter_tension: bt,
                        reso_tension: rt,
                        strike_xy: (f(&p, 3), f(&p, 4)),
                        kick_beater: Some((
                            f(&p, 5),
                            Law::Power {
                                k: f(&p, 6),
                                alpha: f(&p, 7),
                                mu: f(&p, 8),
                            },
                            f(&p, 9),
                            f(&p, 10),
                        )),
                    },
                    _ => panic!("unexpected card_drum arity for `{key}`"),
                };
                card_drums.insert(key.to_owned(), row);
            }
            "cymbal" => {
                let p: Vec<&str> = val.split(',').collect();
                assert_eq!(p.len(), 12, "cymbal row needs 12 fields");
                let use_cusn8 = match p[11] {
                    "bronze" => false,
                    "cusn8" => true,
                    other => panic!("unknown cymbal alloy `{other}`"),
                };
                cymbals.insert(
                    key.to_owned(),
                    CymbalCardRow {
                        radius: f(&p, 0),
                        bow_thickness: f(&p, 1),
                        bell_thickness: f(&p, 2),
                        bell_radius: f(&p, 3),
                        bow_rise: f(&p, 4),
                        bell_rise: f(&p, 5),
                        grid: f(&p, 6),
                        t60: [(f(&p, 7), f(&p, 8)), (f(&p, 9), f(&p, 10))],
                        use_cusn8,
                    },
                );
            }
            "skrodzka_mode" => {
                let mut kp = key.split(',');
                let m: usize = kp.next().unwrap().parse().expect("mode m");
                let n: usize = kp.next().unwrap().parse().expect("mode n");
                let zeta: f64 = val.parse().expect("zeta f64");
                skrodzka.push((m, n, zeta));
            }
            _ => {}
        }
    }

    let s = |k: &str| *scalars.get(k).unwrap_or_else(|| panic!("missing scalar `{k}`"));
    let skrodzka_2006_table_1: [(usize, usize, f64); 6] =
        skrodzka.try_into().expect("exactly 6 Skrodzka 2006 rows");

    KitPresetCard {
        stick_tip_kg: s("stick_tip_kg"),
        hihat_fitted_stick_tip_radius_m: s("hihat_fitted_stick_tip_radius_m"),
        hihat_declared_stick_tip_radius_m: s("hihat_declared_stick_tip_radius_m"),
        hihat_fitted_rim_waviness_m: s("hihat_fitted_rim_waviness_m"),
        hihat_declared_rim_waviness_m: s("hihat_declared_rim_waviness_m"),
        mylar: (s("mylar_e_pa"), s("mylar_nu"), s("mylar_rho_kg_m3")),
        bronze: (s("bronze_e_pa"), s("bronze_nu"), s("bronze_rho_kg_m3")),
        cusn8: (s("cusn8_e_pa"), s("cusn8_nu"), s("cusn8_rho_kg_m3")),
        preset_hickory: (s("preset_hickory_e_pa"), s("preset_hickory_nu")),
        fitted_stick_loss_s_m: s("fitted_stick_loss_s_m"),
        declared_stick_loss_s_m: s("declared_stick_loss_s_m"),
        bronze_rim_friction: s("bronze_rim_friction"),
        hihat_rim_law_k: s("hihat_rim_law_k"),
        hihat_rim_law_alpha: s("hihat_rim_law_alpha"),
        hihat_fitted_rim_mu_s_m: s("hihat_fitted_rim_mu_s_m"),
        hihat_declared_rim_mu_s_m: s("hihat_declared_rim_mu_s_m"),
        kick_hoop_rise_m: s("kick_hoop_rise_m"),
        cymbal_hole_radius_m: s("cymbal_hole_radius_m"),
        wire_loss_reference_speed_m_s: s("wire_loss_reference_speed_m_s"),
        wires_estimated: wires_estimated.expect("missing wires:estimated"),
        wires_card: wires_card.expect("missing wires:card"),
        drums,
        card_drums,
        cymbals,
        skrodzka_2006_table_1,
        provenance_classes,
    }
}
