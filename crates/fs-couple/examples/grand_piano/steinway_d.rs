//! A usable source-derived Model D soundboard, not an empty measurement slot.
//!
//! Geometry: Boutillon, Ege & Paulello, Acoustics 2012, Fig. 2 (Claire Pichet's
//! technical drawing), https://arxiv.org/abs/1210.3948 . Coordinates below are
//! our approximate manual transcription of the geometric facts in that figure;
//! the copyrighted drawing is NOT redistributed. Table 1's 0.127 m mean rib
//! spacing sets the scale. Ribs are made parallel in this reduced reconstruction.
//! The 17 heights follow the diagram's H labels; rib widths and end tapers,
//! bridge widths, cut-off bar section and damping are explicit estimates.
//!
//! Materials/dimensions: https://www.steinway.com/pianos/steinway/grand/model-d
//! Sitka spruce panel (9 -> 6 mm), sugar pine ribs, hard-maple bridges. Their
//! elastic constants and densities are DATA: fs-matdb packs compiled from the
//! FPL-GTR-282 seeds of those species (`packs/`), resolved through
//! fs-material's reference-ratio law at the tables' 12 % moisture content, then
//! moved to the wood's equilibrium moisture content in the declared environment
//! (the one environment record the built-in instruments share): FPL eq. (4-5)
//! gives the EMC, eq. (5-3) the moduli and eqs. (4-9) with (1 + M) the density.
//! The elastic ratios and Poisson ratios are held at their 12 % values; the
//! source gives them no moisture law. A pack with no wood moisture laws (a
//! carbon-fibre laminate) is read at the environment's temperature, which its
//! claims must bound. Swapping a pack or the environment changes the board with
//! no code change; a pack that lacks a required property refuses. Grain follows the long bridge, perpendicular to
//! the ribs. Crown, rim/plate flexibility, glue slip and downbearing remain
//! outside this flat-plate image.
//!
//! The shipped board keeps its authored `damping,0.015`. The opt-in
//! `build*_with_material_loss` boards declare `damping,material` instead: each
//! share of the board's stiffness takes a loss factor from a loss pack at the
//! board environment (pexfp.373, board_loss.rs). Sitka panel L from Qiu 2026
//! at the wood's EMC; panel R and LR from Ono 1996 board 1, held at its
//! unprinted measured moisture; the maple bridges' bending and torsion from
//! Ono 1996; the Poisson part unsourced. Sugar pine (ribs and cut-off bar) has
//! no loss source: its loss is omitted only under `sugar_pine_loss_unknown`,
//! as a printed lower bound, and every claim measured at other frequencies
//! applies to the board's modes only under `extrapolate_frequency`.
//!
//! Produces BOTH the existing fs-plate input and an OBJ from the SAME vertices,
//! sections and beams. All work is cold. No eigensolver or contact law lives here.
use fs_matdb::{MaterialCard, MaterialStateId, NormalizedPack, PropertyValue, QueryPoint};
use fs_material::gas::{GasState, saturation_pressure_water_pa};
use fs_material::gas_species::input::read_gas_record;
use fs_material::plane_stress_viscosity::MaterialPlane;
use fs_material::wood_moisture::{self, REFERENCE_MOISTURE_CONTENT, WoodMoistureLaw};
use fs_material::state_point::{
    MaterialPropertySelection, OrthotropicPlaneElastic, OrthotropicRequirementSet,
    PoissonReciprocityRule, ReferenceRatioOrthotropicStatePoint,
    resolve_orthotropic_elastic_state_point_from_reference_ratios,
};
use std::collections::BTreeMap;
use std::fmt::Write;

#[path = "steinway_resolution.rs"]
mod resolution;

const SLOPE: f64 = 0.8;
const FIRST_RIB: f64 = 241.0;
const LAST_RIB: f64 = 1439.0;
const SPACING_M: f64 = 0.127;
// Coordinates in the 722 x 1000 raster representation of Fig. 2, not metres.
const OUTLINE: &[[f64; 2]] = &[
    [57.,100.],[61.,75.],[89.,54.],[137.,44.],[186.,41.],
    [243.,42.],[285.,50.],[334.,65.],[378.,90.],[399.,129.],
    [410.,220.],[420.,306.],[432.,391.],[445.,461.],[456.,540.],
    [467.,616.],[487.,671.],[508.,710.],[550.,757.],[590.,789.],
    [638.,825.],[676.,861.],[677.,970.],[55.,920.],[57.,730.],
];
// (transverse sweep station, maximum height in mm), ribs 17 down to 1.
const RIBS: &[(f64, f64)] = &[
    (241.,27.),(328.,27.),(402.,26.),(481.,29.),(565.,26.),
    (648.,26.),(732.,23.),(816.,26.),(891.,25.),(969.,26.),
    (1048.,23.),(1118.,24.),(1187.,23.),(1254.,22.),
    (1321.,19.),(1387.,19.),(1439.,17.),
];
// Bass end -> treble end. These describe a bridge CURVE, not the string scale.
const LONG_BRIDGE: &[[f64; 2]] = &[
    [150.,153.],[132.,178.],[128.,212.],[138.,252.],
    [156.,300.],[178.,350.],[197.,401.],[217.,450.],[242.,500.],
    [259.,550.],[287.,607.],[320.,663.],[352.,718.],[393.,772.],
    [431.,825.],[472.,868.],[519.,905.],[570.,932.],[624.,953.],[670.,960.],
];
// The drawing's bass bridge ended at RT-0425's D2 coupling point: D#2 and E2
// projected onto its free end, D2 to within 2 mm of it. The last point
// continues the final segment to 3 cm past E2's published contact.
const BASS_BRIDGE: &[[f64; 2]] = &[
    [150.,153.],[184.,147.],[224.,165.],[260.,193.],[286.,239.],[302.,294.],
    [315.,358.],[326.,429.],[333.,474.],
];
const CUTOFF: &[[f64; 2]] = &[[57.,730.],[193.,930.]];

// RT-0425 Appendix A, C1..B7 (MIDI 24..107): bridge coupling centre (x0,y0)
// in metres. These belong to its reference board, not to this reconstructed
// outline; project onto the nearest point of the corresponding structural
// bridge below. A0..B0 and C8 are extrapolated because Appendix A omits them.
const RT0425_BRIDGE: [[f64; 2]; 84] = [
    [0.40,1.69], [0.42,1.67], [0.44,1.65], [0.46,1.63], [0.48,1.60], [0.50,1.56],
    [0.52,1.52], [0.53,1.48], [0.55,1.44], [0.56,1.39], [0.57,1.35], [0.58,1.30],
    [0.59,1.26], [0.60,1.22], [0.61,1.18], [0.61,1.14], [0.62,1.11], [0.23,1.58],
    [0.25,1.49], [0.27,1.41], [0.30,1.34], [0.32,1.26], [0.35,1.19], [0.37,1.13],
    [0.40,1.06], [0.42,1.01], [0.45,0.95], [0.47,0.90], [0.49,0.85], [0.51,0.80],
    [0.54,0.75], [0.56,0.71], [0.58,0.67], [0.60,0.63], [0.62,0.60], [0.64,0.56],
    [0.66,0.53], [0.68,0.50], [0.70,0.47], [0.71,0.44], [0.73,0.41], [0.75,0.39],
    [0.76,0.36], [0.78,0.34], [0.80,0.32], [0.81,0.30], [0.83,0.28], [0.85,0.27],
    [0.86,0.25], [0.88,0.23], [0.90,0.22], [0.91,0.21], [0.93,0.19], [0.94,0.18],
    [0.96,0.17], [0.97,0.16], [0.99,0.15], [1.01,0.14], [1.02,0.13], [1.04,0.12],
    [1.05,0.11], [1.07,0.10], [1.09,0.09], [1.10,0.08], [1.12,0.07], [1.13,0.06],
    [1.15,0.06], [1.16,0.05], [1.18,0.04], [1.19,0.04], [1.21,0.03], [1.22,0.02],
    [1.24,0.02], [1.25,0.01], [1.27,0.01], [1.28,0.00], [1.29,0.00], [1.31,-0.01],
    [1.32,-0.01], [1.33,-0.02], [1.34,-0.02], [1.36,-0.02], [1.37,-0.03], [1.38,-0.03],
];

pub struct Preset {
    pub geometry: String,
    pub obj: String,
}

/// Declared small-strain domain of the linear law, not a measured failure strain.
const STRAIN_LIMIT: f64 = 1e-3;

/// A pack as the board source line records it.
#[derive(Clone, Debug, PartialEq)]
pub struct PackIdentity {
    pub pack_id: String,
    pub content_hash: String,
}

/// Panel law in the quarter-sawn board plane: material axis 1 is L, along the
/// grain; axis 2 is R, across the board.
#[derive(Clone, Debug, PartialEq)]
pub struct PanelMaterial {
    pub density: f64,
    pub e_l: f64,
    pub e_r: f64,
    pub nu_lr: f64,
    pub g_lr: f64,
    pub pack: PackIdentity,
}

/// Beam law along the grain. fs-plate's stiffener takes one torsion modulus;
/// it is sqrt(G_LR*G_LT), the pack's two longitudinal shear moduli. That is an
/// approximation: orthotropic Saint-Venant torsion also rescales the section's
/// effective aspect ratio by (G_LR/G_LT)^(1/4), which is not represented.
#[derive(Clone, Debug, PartialEq)]
pub struct BeamMaterial {
    pub density: f64,
    pub e_l: f64,
    pub g: f64,
    pub pack: PackIdentity,
}

/// Every material of the board, each resolved from one pack, and the
/// environment they were resolved in.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardMaterials {
    pub environment: BoardEnvironment,
    pub panel: PanelMaterial,
    pub ribs: BeamMaterial,
    pub bridges: BeamMaterial,
    pub cutoff_bar: BeamMaterial,
}

fn identity(pack: &NormalizedPack) -> PackIdentity {
    PackIdentity { pack_id: pack.pack_id().to_owned(), content_hash: pack.content_hash().to_hex() }
}

fn card(pack: &NormalizedPack, phase: &str) -> Result<MaterialCard, String> {
    let id = pack.pack_id();
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: format!("source-pack:{id}"),
            phase: phase.into(),
            process: "frozen source-pack realization".into(),
            revision: 0,
        },
        pack.claims().clone(),
        vec![],
    ).map_err(|e| format!("board pack {id}: {e:?}"))
}

/// The board's operating state, from the one environment record: the gas the
/// instrument sounds in also sets its wood's equilibrium moisture content.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoardEnvironment {
    pub temperature_k: f64,
    pub relative_humidity: f64,
    /// FPL eq. (4-5) EMC at that state (fraction).
    pub moisture_content: f64,
}

const EMC_PACK: &[u8] = include_bytes!("packs/wood-emc-hailwood-horrobin-fpl-gtr282.fsmatpk");
/// The committed environment record of the built-in instruments: the gas the
/// grand_piano examples radiate into (ambient.rs) and the live piano sounds in.
pub const ENVIRONMENT_RECORD: &str = include_str!("../moist-air-20c-65rh.gas");

impl BoardEnvironment {
    /// RH from the gas's water mole fraction by the gas owner's own saturation
    /// law, then the EMC from the isotherm pack. A state outside the isotherm's
    /// validity (dry air, RH 0) refuses rather than inventing a moisture content.
    pub fn from_gas(gas: &GasState) -> Result<Self, String> {
        let saturation = saturation_pressure_water_pa(gas.temperature).map_err(|e| format!("board environment: {e}"))?;
        let relative_humidity = gas.water_mole_fraction * gas.pressure / saturation;
        let isotherm = load_pack(EMC_PACK)?;
        let moisture_content = wood_moisture::equilibrium_moisture_content(
            &card(&isotherm, "wood sorption")?, gas.temperature, relative_humidity)
            .map_err(|e| format!("board environment, isotherm {}: {e}", isotherm.pack_id()))?;
        Ok(Self { temperature_k: gas.temperature, relative_humidity, moisture_content })
    }

    /// The committed environment record, read through the gas owner.
    pub fn reference() -> Result<Self, String> {
        let mut words = ENVIRONMENT_RECORD.split_ascii_whitespace();
        let gas = read_gas_record(&mut words, None, None).map_err(|e| format!("environment record: {e}"))?;
        if words.next().is_some() { return Err("environment record has trailing fields".into()); }
        Self::from_gas(gas.state())
    }
}

/// The FPL wood moisture laws a wood pack carries (fs_material::wood_moisture).
const WOOD_MOISTURE_CLAIMS: [&str; 4] = ["moisture_law_green_bending_modulus",
    "moisture_law_intersection_moisture_content", "volumetric_shrinkage_green_to_ovendry",
    "fiber_saturation_moisture_content"];

/// Where a pack's elastic claims are read: a wood pack (one carrying any FPL
/// moisture law) at its tables' 12 %, later moved to the EMC; any other pack
/// at the environment's temperature. Neither falls back to the other: a wood
/// pack missing a law refuses by its name, a pack whose claims bound neither
/// state refuses at the query.
fn reading_point(card: &MaterialCard, id: &str, environment: &BoardEnvironment) -> Result<(bool, QueryPoint), String> {
    let wood = WOOD_MOISTURE_CLAIMS.iter().any(|name| !card.claims().claims_for(name).is_empty());
    let point = if wood {
        QueryPoint::new().with("moisture_content", REFERENCE_MOISTURE_CONTENT)
    } else {
        QueryPoint::new().with("temperature", environment.temperature_k)
    }.map_err(|e| format!("board pack {id}: {e:?}"))?;
    Ok((wood, point))
}

/// Why a non-wood pack refuses at `temperature_k`: each claim whose
/// temperature validity excludes it, with that validity.
fn outside_temperature(card: &MaterialCard, temperature_k: f64) -> String {
    let outside: Vec<String> = card.claims().claims_ordered().filter_map(|(_, claim)| {
        claim.validity.bound("temperature").filter(|(lo, hi)| !(*lo..=*hi).contains(&temperature_k))
            .map(|(lo, hi)| format!("{} [{lo:.3}, {hi:.3}] K", claim.key.name()))
    }).collect();
    if outside.is_empty() { String::new() } else {
        format!("; read at T {temperature_k:.2} K, outside the validity of {}", outside.join(", "))
    }
}

/// One material plane of a pack at `point`, resolved with receipts; a missing
/// property refuses by name.
fn resolve_plane(card: &MaterialCard, id: &str, plane: MaterialPlane, point: &QueryPoint)
    -> Result<(f64, OrthotropicPlaneElastic), String> {
    match resolve_orthotropic_elastic_state_point_from_reference_ratios(
        card, point, MaterialPropertySelection::SingleClaimOnly, STRAIN_LIMIT,
        OrthotropicRequirementSet::Plane(plane), PoissonReciprocityRule::MajorRatios,
    ).map_err(|e| format!("board pack {id}: {e:?}"))? {
        ReferenceRatioOrthotropicStatePoint::Plane(state) => Ok((state.density_kg_m3(), state.law().clone())),
        ReferenceRatioOrthotropicStatePoint::Full3d(_) => Err(format!("board pack {id}: a plane request returned a 3-D law")),
    }
}

/// A wood pack's moisture laws at the environment's EMC: the factors on its
/// 12 % moduli (eq. 5-3) and density (eq. 4-9 with 1 + M).
fn moisture_factors(card: &MaterialCard, id: &str, environment: &BoardEnvironment) -> Result<(f64, f64), String> {
    let law = WoodMoistureLaw::from_card(card, environment.moisture_content)
        .map_err(|e| format!("board pack {id} at moisture content {}: {e}", environment.moisture_content))?;
    Ok((law.modulus_factor(), law.density_factor()))
}

impl PanelMaterial {
    pub fn from_pack(pack: &NormalizedPack, environment: &BoardEnvironment) -> Result<Self, String> {
        let (id, card) = (pack.pack_id(), card(pack, "board material")?);
        let (wood, point) = reading_point(&card, id, environment)?;
        let explain = |e: String| if wood { e } else { e + &outside_temperature(&card, environment.temperature_k) };
        let (density, lr) = resolve_plane(&card, id, MaterialPlane::Axes12, &point).map_err(explain)?;
        let (stiffness, mass) = if wood { moisture_factors(&card, id, environment)? } else { (1.0, 1.0) };
        Ok(Self { density: density * mass, e_l: lr.e[0] * stiffness, e_r: lr.e[1] * stiffness, nu_lr: lr.nu,
            g_lr: lr.g * stiffness, pack: identity(pack) })
    }
}

impl BeamMaterial {
    pub fn from_pack(pack: &NormalizedPack, environment: &BoardEnvironment) -> Result<Self, String> {
        let (id, card) = (pack.pack_id(), card(pack, "board material")?);
        let (wood, point) = reading_point(&card, id, environment)?;
        let explain = |e: String| if wood { e } else { e + &outside_temperature(&card, environment.temperature_k) };
        let (density, lr) = resolve_plane(&card, id, MaterialPlane::Axes12, &point).map_err(explain)?;
        let (_, lt) = resolve_plane(&card, id, MaterialPlane::Axes13, &point).map_err(explain)?;
        let (stiffness, mass) = if wood { moisture_factors(&card, id, environment)? } else { (1.0, 1.0) };
        Ok(Self { density: density * mass, e_l: lr.e[0] * stiffness, g: (lr.g * lt.g).sqrt() * stiffness,
            pack: identity(pack) })
    }
}

/// The built-in Model D packs. A caller may supply others (grand_piano
/// --board-panel-pack / --board-rib-pack / --board-bridge-pack).
pub const SITKA_SPRUCE: &[u8] = include_bytes!("packs/spruce-sitka-fpl-gtr282.fsmatpk");
pub const SUGAR_PINE: &[u8] = include_bytes!("packs/pine-sugar-fpl-gtr282.fsmatpk");
pub const HARD_MAPLE: &[u8] = include_bytes!("packs/maple-sugar-fpl-gtr282.fsmatpk");

/// Loss packs of the material-damping board (pexfp.373).
pub const SITKA_LOSS_MOISTURE: &[u8] = include_bytes!("packs/spruce-sitka-loss-moisture-qiu2026.fsmatpk");
pub const SITKA_LOSS: &[u8] = include_bytes!("packs/spruce-sitka-loss-ono1996.fsmatpk");
pub const HARD_MAPLE_LOSS: &[u8] = include_bytes!("packs/maple-sugar-loss-ono1996.fsmatpk");
/// Norway spruce loss against frequency, for the printed sensitivity only.
pub const NORWAY_SPRUCE_LOSS_SPYCHER: &[u8] = include_bytes!("packs/spruce-norway-loss-frequency-spycher2008.fsmatpk");
pub const NORWAY_SPRUCE_LOSS_MERHAR: &[u8] =
    include_bytes!("packs/spruce-norway-loss-frequency-moisture-merhar2025.fsmatpk");
/// Along-grain loss of five Pinus species (not sugar pine): the printed
/// composition-proxy bracket of the ribs' and cut-off bar's bending loss only.
pub const PINE_LOSS_PROXY: &[u8] = include_bytes!("packs/pine-loss-longitudinal-bremaud2012.fsmatpk");

/// What a material-damping board declares beyond its loss packs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LossPolicy {
    /// Take each loss claim at board modes outside the frequencies it was
    /// measured at: constant loss there, printed with its sensitivity.
    pub extrapolate_frequency: bool,
    /// Omit the sugar pine ribs' and cut-off bar's loss (no source exists),
    /// printing the lower bound; otherwise the board refuses by name.
    pub sugar_pine_loss_unknown: bool,
}

/// How rim and case support dissipation is declared for a `damping,total` board
/// (`frankensim-gi0p1`). Nothing falls back to an authored literal.
#[derive(Clone, Debug, PartialEq)]
pub enum SupportLossPolicy {
    /// Refuse: rim/support loss was not declared.
    Refuse,
    /// Acknowledge that no measured Steinway Model D rim/case dissipation pack
    /// exists: omit rim loss (`eta_support = 0`, strict lower bound) and print
    /// the implied residual upper bound against Boutillon & Ege (2013)'s
    /// playing-condition total soundboard loss band (0.02 +/- 0.01, i.e. 0.01..0.03).
    StatedUnknownLowerBound,
    /// Supply an explicit cited rim/case loss factor claim.
    Cited {
        eta: f64,
        domain_hz: (f64, f64),
        extrapolate_frequency: bool,
        receipt: String,
    },
}

/// Complete declaration policy for a `damping,total` Model D soundboard
/// (material + baffled Rayleigh radiation + rim/support, `frankensim-gi0p1`).
#[derive(Clone, Debug, PartialEq)]
pub struct TotalLossPolicy {
    pub material: LossPolicy,
    /// Number of radiating half-spaces (2 for both faces of the flat baffled board).
    pub radiation_sides: u8,
    /// Declared acoustic gas record (`T P RH`, `mixture ...`, etc.); `None` refuses by name.
    pub radiation_gas_record: Option<String>,
    pub support: SupportLossPolicy,
}

impl TotalLossPolicy {
    /// Reference live-piano total-loss policy: cited wood-loss packs with
    /// declared frequency extrapolation and stated-unknown sugar pine ribs,
    /// two-sided baffled Rayleigh radiation in the committed humid air record
    /// (`ENVIRONMENT_RECORD`), and stated-unknown rim/support lower bound.
    #[must_use]
    pub fn model_d_reference() -> Self {
        Self {
            material: LossPolicy {
                extrapolate_frequency: true,
                sugar_pine_loss_unknown: true,
            },
            radiation_sides: 2,
            radiation_gas_record: Some(ENVIRONMENT_RECORD.trim().to_owned()),
            support: SupportLossPolicy::StatedUnknownLowerBound,
        }
    }
}

/// What the rim/support hunt established (`unknowns.tsv` u-board-damping).
const RIM_SUPPORT_UNKNOWN: &str = "no separate Steinway Model D rim/case dissipation pack exists \
    (crown, rim/plate flexibility and glue slip remain outside this flat-plate image); support loss \
    is omitted (eta_support = 0, strict lower bound); Boutillon & Ege 2013 (J. Sound Vib. 332:4261, \
    arXiv:1305.3057 p. 5) report 0.02 +/- 0.01 (0.01..0.03) total playing-condition soundboard loss \
    factor over several kHz (upright reference, not a Model D measurement)";

/// What the sugar pine hunt tried (pexfp.373); printed in every refusal and receipt.
const SUGAR_PINE_SEARCHED: &str = "no sugar pine loss source: Bremaud et al. 2012's 98 woods and Bremaud's 2006 \
    thesis (five Pinus species, not lambertiana: a printed composition-proxy bracket only), the FPL Wood Handbook and \
    softwood tech sheet, Wegst 2006 (not reachable), Bremaud's 2011-2021 reviews, Aizawa 1998, Obataya 2016 and web searches";

fn claim_at<'a>(pack: &'a NormalizedPack, property: &str, frequency_hz: f64)
    -> Result<(fs_matdb::ClaimId, &'a fs_matdb::PropertyClaim), String> {
    let found: Vec<_> = pack.claims().claims_for(property).into_iter()
        .filter(|(_, claim)| claim.validity.bounds().get("frequency") == Some(&(frequency_hz, frequency_hz)))
        .collect();
    match found.as_slice() {
        [one] => Ok(*one),
        _ => Err(format!("loss pack {}: {} claims of '{property}' measured at {frequency_hz} Hz, need exactly one",
            pack.pack_id(), found.len())),
    }
}

/// One pinned scalar loss claim measured at one frequency, held at its
/// measured state: `loss-share` row text.
fn pinned_share(share: &str, pack: &NormalizedPack, property: &str, frequency_hz: f64, flag: &str, note: &str)
    -> Result<String, String> {
    let (id, claim) = claim_at(pack, property, frequency_hz)?;
    let mut point = QueryPoint::new().with("frequency", frequency_hz).map_err(|e| e.to_string())?;
    for axis in claim.validity.bounds().keys().filter(|axis| axis.as_str() != "frequency") {
        let (lo, hi) = claim.validity.bounds()[axis];
        if lo != hi { return Err(format!("loss pack {}: '{property}' axis {axis} is not one measured state", pack.pack_id())); }
        point = point.with(axis.clone(), lo).map_err(|e| e.to_string())?;
    }
    let answer = pack.claims().query_pinned(property, &point, id)
        .map_err(|e| format!("loss pack {}: {e}", pack.pack_id()))?;
    let eta = answer.evidence.value.value;
    Ok(format!("loss-share,{share},{eta:.17e},{frequency_hz:.17e},{frequency_hz:.17e},{flag},{} {} {property} measured at {frequency_hz} Hz; {note}\n",
        pack.pack_id(), pack.content_hash().to_hex()))
}

/// The loss rows of a material-damping board at `environment`, from the
/// built-in loss packs.
///
/// # Errors
/// A loss pack without its pinned claim, an EMC outside the Sitka moisture
/// curve's 2-12 percent, and sugar pine without `sugar_pine_loss_unknown`
/// refuse by name.
pub fn model_d_loss_rows(environment: &BoardEnvironment, policy: LossPolicy) -> Result<String, String> {
    use fs_qty::{Dims, QuantitySpec, semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm}};
    if !policy.sugar_pine_loss_unknown {
        return Err(format!("sugar pine ribs and cut-off bar: {SUGAR_PINE_SEARCHED}; declare sugar_pine_loss_unknown \
            to omit their loss as a printed lower bound, or the board refuses"));
    }
    let flag = if policy.extrapolate_frequency { "extrapolate-frequency" } else { "strict" };
    let mut rows = String::new();
    // Panel L: Qiu 2026, the first mode's loss over moisture content, at the board's EMC.
    let qiu = load_pack(SITKA_LOSS_MOISTURE)?;
    let curve = qiu.claims().claims_for("loss_factor_longitudinal");
    let [(id, claim)] = curve.as_slice() else { return Err("Sitka moisture pack: need one along-grain curve".into()) };
    let (lo, hi) = *claim.validity.bounds().get("frequency").ok_or("Sitka moisture curve states no frequency")?;
    let typed = |kind| QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static));
    let point = QueryPoint::new()
        .with_quantity("moisture_content", QuantitySpec::dimensional(Dims::NONE), environment.moisture_content)
        .and_then(|p| p.with_quantity("frequency", typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)), lo))
        .map_err(|e| e.to_string())?;
    let answer = qiu.claims().query_pinned("loss_factor_longitudinal", &point, *id).map_err(|e|
        format!("Sitka moisture curve at EMC {:.6}: {e} (its moisture domain is 2-12 percent)", environment.moisture_content))?;
    let decision = match &answer.receipt.decision {
        fs_matdb::EvaluationDecision::LinearInside { x_lo, x_hi } => format!("linear between the {x_lo} and {x_hi} moisture rows"),
        fs_matdb::EvaluationDecision::ExactTabulated { at } => format!("the {at} moisture row"),
        other => format!("{other:?}"),
    };
    writeln!(rows, "loss-share,panel-l,{:.17e},{lo:.17e},{hi:.17e},{flag},{} {} loss_factor_longitudinal at EMC {:.6} ({decision}); \
        Sitka along-grain, first flexural mode of 550 x 25 x 3 mm beams", answer.evidence.value.value, qiu.pack_id(),
        qiu.content_hash().to_hex(), environment.moisture_content).unwrap();
    // Panel R and LR: Ono 1996, board 1; bridges: Ono 1996 hard maple.
    let ono = load_pack(SITKA_LOSS)?;
    let held = "held at its measured state (moisture content not printed; 20-25 C, 50-60 percent RH)";
    // Source-disagreement bracket (gi0p1): Ono 1996 board 1 along-grain Sitka spruce
    // beside Qiu 2026 (printed only, never altering the primary damping).
    let (ono_l_id, _) = claim_at(&ono, "loss_factor_longitudinal", 1049.4)?;
    let ono_l_point = QueryPoint::new()
        .with("frequency", 1049.4)
        .and_then(|p| p.with("source_moisture_condition_known", 0.0))
        .map_err(|e| e.to_string())?;
    let ono_l_eta = ono
        .claims()
        .query_pinned("loss_factor_longitudinal", &ono_l_point, ono_l_id)
        .map_err(|e| format!("loss pack {}: {e}", ono.pack_id()))?
        .evidence
        .value
        .value;
    writeln!(
        rows,
        "loss-source-bracket,panel-l,{ono_l_eta:.17e},1.0494e3,1.0494e3,{} {} loss_factor_longitudinal board 1 of two (Qiu 2026 vs Ono 1996 source bracket); {held}",
        ono.pack_id(),
        ono.content_hash().to_hex()
    )
    .unwrap();
    rows.push_str(&pinned_share("panel-r", &ono, "loss_factor_radial", 231.7, flag, &format!("board 1 of two; {held}"))?);
    rows.push_str(&pinned_share("panel-lr", &ono, "loss_factor_shear_lr", 241.0, flag,
        &format!("board 1 of two, first torsional mode; {held}"))?);
    rows.push_str("loss-unknown,panel-12,no Poisson-coupling loss is sourced\n");
    let maple = load_pack(HARD_MAPLE_LOSS)?;
    rows.push_str(&pinned_share("bridges-bending", &maple, "loss_factor_longitudinal", 616.6, flag,
        &format!("hard maple along-grain flexure; {held}"))?);
    rows.push_str(&pinned_share("bridges-torsion", &maple, "loss_factor_shear_lr", 229.7, flag,
        &format!("hard maple LR-plane torsion of a thin board; the beam's torsion also strains LT, whose loss is unsourced; {held}"))?);
    for group in ["ribs", "cutoff-bar"] {
        for part in ["bending", "torsion"] {
            writeln!(rows, "loss-unknown,{group}-{part},sugar pine, {SUGAR_PINE_SEARCHED}").unwrap();
        }
    }
    // Ruling 6431: the bending (along-grain) loss of the sugar pine members is
    // bracketed, printed only, by every Pinus species of the proxy pack, each
    // claim pinned at its own measured state.
    let pine = load_pack(PINE_LOSS_PROXY)?;
    let mut bracket: Option<((f64, f64), (f64, f64), (f64, f64))> = None; // (eta, frequency domain, moisture range)
    let claims = pine.claims().claims_for("loss_factor_longitudinal");
    for (id, claim) in &claims {
        let bounds = claim.validity.bounds();
        let (Some(&domain), Some(&(mc, mc_hi))) = (bounds.get("frequency"), bounds.get("moisture_content")) else {
            return Err("Pinus loss pack: every claim needs its frequency domain and one moisture content".into());
        };
        if mc != mc_hi || bracket.is_some_and(|b| b.1 != domain) {
            return Err("Pinus loss pack: the bracket's claims need one measured moisture content each and one frequency domain".into());
        }
        let point = QueryPoint::new()
            .with_quantity("moisture_content", QuantitySpec::dimensional(Dims::NONE), mc)
            .and_then(|p| p.with_quantity("frequency", typed(QuantityKind::Frequency(FrequencyConvention::Cyclic)), domain.0))
            .map_err(|e| e.to_string())?;
        let eta = pine.claims().query_pinned("loss_factor_longitudinal", &point, *id)
            .map_err(|e| format!("Pinus loss pack: {e}"))?.evidence.value.value;
        bracket = Some(match bracket {
            None => ((eta, eta), domain, (mc, mc)),
            Some((e, d, m)) => ((e.0.min(eta), e.1.max(eta)), d, (m.0.min(mc), m.1.max(mc))),
        });
    }
    let Some(((lo, hi), (f_lo, f_hi), (mc_lo, mc_hi))) = bracket else { return Err("Pinus loss pack: no along-grain claims".into()) };
    for group in ["ribs", "cutoff-bar"] {
        writeln!(rows, "loss-proxy,{group}-bending,{lo:.17e},{hi:.17e},{f_lo:.17e},{f_hi:.17e},composition-proxy,{} {} \
            loss_factor_longitudinal of {} Pinus species at EMC {:.1}-{:.1} percent (20 C, 60-65 percent RH), not Pinus \
            lambertiana; along the grain only, so {group}-torsion stays unknown", pine.pack_id(), pine.content_hash().to_hex(),
            claims.len(), 100.0 * mc_lo, 100.0 * mc_hi).unwrap();
    }
    // Printed sensitivity: Spycher 2008's Norway spruce rise (first to last
    // point) and Merhar 2025's LR-plane rise at the EMC nearest the board's.
    let spycher = load_pack(NORWAY_SPRUCE_LOSS_SPYCHER)?;
    let point = |name: &str| -> Result<(f64, f64), String> {
        let claims = spycher.claims().claims_for(name);
        let [(_, claim)] = claims.as_slice() else { return Err(format!("Spycher pack: need one '{name}'")) };
        let (lo, hi) = *claim.validity.bounds().get("frequency").ok_or("Spycher point states no frequency")?;
        match claim.value { PropertyValue::Scalar { value, .. } => Ok((0.5 * (lo + hi), value)),
            _ => Err("Spycher point is not a scalar".into()) }
    };
    let (f1, d1) = point("log_decrement_longitudinal_fig4_point1")?;
    let (f3, d3) = point("log_decrement_longitudinal_fig4_point3")?;
    writeln!(rows, "loss-sensitivity,spycher2008,{f1:.17e},{f3:.17e},{:.17e},{} {} Norway spruce axial log decrement {d1} to {d3} \
        (graph-read Fig. 4, fixture-only data)", d3 / d1, spycher.pack_id(), spycher.content_hash().to_hex()).unwrap();
    let merhar = load_pack(NORWAY_SPRUCE_LOSS_MERHAR)?;
    let lr = merhar.claims().claims_for("flexural_damping_ratio_lr_plane");
    let at = |claim: &fs_matdb::PropertyClaim, axis: &str| claim.validity.bounds().get(axis).map(|b| b.0);
    let mc = lr.iter().filter_map(|(_, c)| at(c, "moisture_content"))
        .min_by(|a, b| (a - environment.moisture_content).abs().total_cmp(&(b - environment.moisture_content).abs()))
        .ok_or("Merhar pack: no LR-plane claims")?;
    let mut rows_at: Vec<(f64, f64)> = lr.iter().filter(|(_, c)| at(c, "moisture_content") == Some(mc))
        .filter_map(|(_, c)| match c.value { PropertyValue::Scalar { value, .. } => at(c, "frequency").map(|f| (f, value)), _ => None })
        .collect();
    rows_at.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (Some(first), Some(last)) = (rows_at.first(), rows_at.last()) else { return Err("Merhar pack: empty LR rows".into()) };
    writeln!(rows, "loss-sensitivity,merhar2025,{:.17e},{:.17e},{:.17e},{} {} Norway spruce LR-plane bar damping ratio {} to {} \
        at EMC {mc} (deep bars: includes shear loss)", first.0, last.0, last.1 / first.1, merhar.pack_id(),
        merhar.content_hash().to_hex(), first.1, last.1).unwrap();
    Ok(rows)
}

/// The loss rows of a `damping,total` board (`material + radiation + support`,
/// `frankensim-gi0p1`) at `environment`.
///
/// # Errors
/// Missing or malformed material claims, missing or malformed radiation gas
/// record, invalid radiating sides, or undeclared rim/support policy refuse by
/// name; nothing falls back to an authored damping ratio.
pub fn model_d_total_loss_rows(
    environment: &BoardEnvironment,
    policy: &TotalLossPolicy,
) -> Result<String, String> {
    let mut rows = model_d_loss_rows(environment, policy.material)?;
    if !matches!(policy.radiation_sides, 1 | 2) {
        return Err("radiation_sides must be 1 or 2 for baffled board radiation loss".into());
    }
    let Some(gas_record) = policy
        .radiation_gas_record
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "radiation gas record is missing: declare a gas record for board radiation loss; no default gas or authored damping replaces it"
                .into(),
        );
    };
    let mut words = gas_record.split_ascii_whitespace();
    read_gas_record(&mut words, None, None)
        .map_err(|e| format!("radiation gas record '{gas_record}': {e}"))?;
    if words.next().is_some() {
        return Err(format!(
            "radiation gas record '{gas_record}' has trailing fields"
        ));
    }
    writeln!(rows, "radiation-loss,{},{gas_record}", policy.radiation_sides).unwrap();
    match &policy.support {
        SupportLossPolicy::Refuse => {
            return Err(format!(
                "rim/support loss is undeclared: {RIM_SUPPORT_UNKNOWN}; supply SupportLossPolicy::Cited or SupportLossPolicy::StatedUnknownLowerBound; no authored damping replaces it"
            ));
        }
        SupportLossPolicy::StatedUnknownLowerBound => {
            writeln!(rows, "support-loss,unknown,1.0e-2,3.0e-2,{RIM_SUPPORT_UNKNOWN}").unwrap();
        }
        SupportLossPolicy::Cited {
            eta,
            domain_hz: (lo, hi),
            extrapolate_frequency,
            receipt,
        } => {
            let flag = if *extrapolate_frequency {
                "extrapolate-frequency"
            } else {
                "strict"
            };
            writeln!(
                rows,
                "support-loss,claim,{eta:.17e},{lo:.17e},{hi:.17e},{flag},{receipt}"
            )
            .unwrap();
        }
    }
    Ok(rows)
}

/// `build_with_materials` with the material-loss declaration instead of the
/// authored damping ratio.
pub fn build_with_material_loss(divisions: usize, published_contacts: bool, materials: &BoardMaterials,
    policy: LossPolicy) -> Result<Preset, String> {
    if !(4..=32).contains(&divisions) { return Err("Model D mesh divisions must be 4..32".into()); }
    let rows = model_d_loss_rows(&materials.environment, policy)?;
    build_inner_with_loss(divisions, published_contacts, None, materials, Some(("material", &rows)))
}

/// `build_resolved_with_materials` with the material-loss declaration instead
/// of the authored damping ratio.
pub fn build_resolved_with_material_loss(divisions: usize, maximum_rib_normal_step_m: f64,
    published_contacts: bool, materials: &BoardMaterials, policy: LossPolicy) -> Result<Preset, String> {
    if !(4..=64).contains(&divisions) {
        return Err("resolved Model D mesh divisions must be 4..64".into());
    }
    let rows = model_d_loss_rows(&materials.environment, policy)?;
    let gap=resolution::drawing_gap(maximum_rib_normal_step_m,scale(),SLOPE)?;
    let mut preset=build_inner_with_loss(divisions,published_contacts,Some(gap),materials,Some(("material", &rows)))?;
    let note=format!("# mechanical mesh: {divisions} transverse divisions; maximum rib-normal row spacing {maximum_rib_normal_step_m:.17e} m; same source fields resampled, no convergence certificate\n");
    preset.geometry.insert_str(0,&note);
    preset.obj.insert_str(0,&note);
    Ok(preset)
}

/// `build_with_materials` with total data-derived loss (`material + radiation + support`,
/// `frankensim-gi0p1`) instead of the authored damping ratio.
pub fn build_with_total_loss(
    divisions: usize,
    published_contacts: bool,
    materials: &BoardMaterials,
    policy: &TotalLossPolicy,
) -> Result<Preset, String> {
    if !(4..=32).contains(&divisions) {
        return Err("Model D mesh divisions must be 4..32".into());
    }
    let rows = model_d_total_loss_rows(&materials.environment, policy)?;
    build_inner_with_loss(divisions, published_contacts, None, materials, Some(("total", &rows)))
}

/// `build_resolved_with_materials` with total data-derived loss
/// (`material + radiation + support`, `frankensim-gi0p1`) instead of the
/// authored damping ratio.
pub fn build_resolved_with_total_loss(
    divisions: usize,
    maximum_rib_normal_step_m: f64,
    published_contacts: bool,
    materials: &BoardMaterials,
    policy: &TotalLossPolicy,
) -> Result<Preset, String> {
    if !(4..=64).contains(&divisions) {
        return Err("resolved Model D mesh divisions must be 4..64".into());
    }
    let rows = model_d_total_loss_rows(&materials.environment, policy)?;
    let gap = resolution::drawing_gap(maximum_rib_normal_step_m, scale(), SLOPE)?;
    let mut preset =
        build_inner_with_loss(divisions, published_contacts, Some(gap), materials, Some(("total", &rows)))?;
    let note = format!(
        "# mechanical mesh: {divisions} transverse divisions; maximum rib-normal row spacing {maximum_rib_normal_step_m:.17e} m; same source fields resampled, no convergence certificate\n"
    );
    preset.geometry.insert_str(0, &note);
    preset.obj.insert_str(0, &note);
    Ok(preset)
}

/// The source's species, from their packs: Sitka spruce panel, sugar pine
/// ribs, hard (sugar) maple bridges. The source names no cut-off bar
/// material; it takes the rib pack, as the former constants did.
pub fn model_d_materials(environment: &BoardEnvironment) -> Result<BoardMaterials, String> {
    model_d_materials_from(&load_pack(SITKA_SPRUCE)?, &load_pack(SUGAR_PINE)?, &load_pack(HARD_MAPLE)?, environment)
}

/// The Model D board's materials from supplied panel, rib and bridge packs;
/// the cut-off bar takes the rib pack.
pub fn model_d_materials_from(panel: &NormalizedPack, ribs: &NormalizedPack, bridges: &NormalizedPack,
    environment: &BoardEnvironment) -> Result<BoardMaterials, String> {
    let ribs = BeamMaterial::from_pack(ribs, environment)?;
    Ok(BoardMaterials {
        environment: *environment,
        panel: PanelMaterial::from_pack(panel, environment)?,
        cutoff_bar: ribs.clone(),
        ribs,
        bridges: BeamMaterial::from_pack(bridges, environment)?,
    })
}

/// The board's materials in the committed environment record.
pub fn reference_materials() -> Result<BoardMaterials, String> {
    model_d_materials(&BoardEnvironment::reference()?)
}

/// Admit compiled pack bytes; truncated or corrupt bytes refuse.
pub fn load_pack(bytes: &[u8]) -> Result<NormalizedPack, String> {
    NormalizedPack::from_bytes(bytes).map_err(|e| format!("board pack: {e}"))
}
#[derive(Clone)]
struct Row { station: f64, nodes: Vec<usize>, features: [Option<usize>; 3] }
struct Beam { a: usize, b: usize, width: f64, height: f64, z: f64,
    e: f64, g: f64, rho: f64, group: String }

fn station(p: [f64; 2]) -> f64 { p[1] + SLOPE * p[0] }
fn scale() -> f64 { SPACING_M * (1.0 + SLOPE*SLOPE).sqrt() * 16.0 / (LAST_RIB-FIRST_RIB) }
fn si(p: [f64; 2]) -> [f64; 2] { [(p[0]-55.0)*scale(), (970.0-p[1])*scale()] }
fn area2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
}
fn intersections(curve: &[[f64; 2]], t: f64, closed: bool) -> Vec<f64> {
    let mut xs = Vec::new();
    let count = if closed { curve.len() } else { curve.len()-1 };
    for i in 0..count {
        let a=curve[i]; let b=curve[(i+1)%curve.len()];
        let (ta,tb)=(station(a),station(b));
        if (tb-ta).abs()<1e-10 { continue; }
        let u=(t-ta)/(tb-ta);
        if (-1e-10..=1.0+1e-10).contains(&u) { xs.push(a[0]+u.clamp(0.0,1.0)*(b[0]-a[0])); }
    }
    xs.sort_by(f64::total_cmp); xs.dedup_by(|a,b| (*a-*b).abs()<1e-8); xs
}
fn distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d=[b[0]-a[0],b[1]-a[1]];
    let u=(((p[0]-a[0])*d[0]+(p[1]-a[1])*d[1])/(d[0]*d[0]+d[1]*d[1])).clamp(0.,1.);
    ((p[0]-a[0]-u*d[0]).powi(2)+(p[1]-a[1]-u*d[1]).powi(2)).sqrt()
}
fn thickness(p: [f64; 2]) -> f64 {
    let d=(0..OUTLINE.len()).map(|i| distance(p,si(OUTLINE[i]),si(OUTLINE[(i+1)%OUTLINE.len()])))
        .fold(f64::INFINITY,f64::min);
    // Authored smooth taper profile; only its 9/6 mm endpoints are published.
    0.006+0.003*(d/0.20).clamp(0.0,1.0)
}
fn append_triangle(tris: &mut Vec<[usize; 3]>, xy: &[[f64; 2]], a:usize,b:usize,c:usize) {
    if area2(xy[a],xy[b],xy[c])>0.0 { tris.push([a,b,c]); } else { tris.push([a,c,b]); }
}
fn curve_point(curve: &[[f64;2]], fraction:f64)->[f64;2] {
    let lengths:Vec<f64>=curve.windows(2).map(|p| ((p[1][0]-p[0][0]).powi(2)+(p[1][1]-p[0][1]).powi(2)).sqrt()).collect();
    let mut remaining=fraction*lengths.iter().sum::<f64>();
    for (p,len) in curve.windows(2).zip(lengths) {
        if remaining<=len { return [p[0][0]+remaining/len*(p[1][0]-p[0][0]),p[0][1]+remaining/len*(p[1][1]-p[0][1])]; }
        remaining-=len;
    }
    *curve.last().expect("nonempty source curve")
}
fn nearest_bridge_point(p: [f64; 2], curve: &[[f64; 2]]) -> ([f64; 2], f64) {
    let mut best = ([0.0, 0.0], f64::INFINITY);
    for segment in curve.windows(2) {
        let (a, b) = (si(segment[0]), si(segment[1]));
        let d = [b[0] - a[0], b[1] - a[1]];
        let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1])
            / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
        let q = [a[0] + t * d[0], a[1] + t * d[1]];
        let error = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
        if error < best.1 { best = (q, error); }
    }
    best
}
fn published_bridge_point(key: u8) -> ([f64; 2], f64) {
    let p = match key {
        21..=23 => {
            let steps = f64::from(24 - key);
            [RT0425_BRIDGE[0][0] - steps * 0.02,
             RT0425_BRIDGE[0][1] + steps * 0.02]
        }
        24..=107 => RT0425_BRIDGE[usize::from(key - 24)],
        108 => [1.39, -0.04],
        _ => unreachable!("piano key range is A0..C8"),
    };
    nearest_bridge_point(p, if key <= 40 { BASS_BRIDGE } else { LONG_BRIDGE })
}
fn locate(p:[f64;2],xy:&[[f64;2]],tris:&[[usize;3]])->Result<(usize,[f64;3]),String> {
    for (i,&[a,b,c]) in tris.iter().enumerate() {
        let twice=area2(xy[a],xy[b],xy[c]);
        let mut w=[area2(p,xy[b],xy[c])/twice,area2(xy[a],p,xy[c])/twice,area2(xy[a],xy[b],p)/twice];
        if w.iter().all(|x| *x>=-1e-9 && *x<=1.0+1e-9) {
            for x in &mut w { *x=x.clamp(0.0,1.0); }
            let sum=w.iter().sum::<f64>(); for x in &mut w { *x/=sum; }
            return Ok((i,w));
        }
    }
    Err("source bridge station falls outside reconstructed panel".into())
}

/// Rib-aligned, conforming sweep of this particular drawing. Feature points are
/// inserted in each row, so structural bridges/cut-off and ribs are actual mesh
/// beams, not nearest-node decorations. `divisions` controls transverse refinement.
/// Strings meet their bridges at RT-0425's published coupling points.
pub fn build(divisions: usize) -> Result<Preset,String> {
    build_with_contacts(divisions, true)
}

/// The same board as `build`, named for callers that state the contact source.
pub fn build_with_rt0425_contacts(divisions: usize) -> Result<Preset,String> {
    build_with_contacts(divisions, true)
}

/// The former default: stations spaced evenly along each bridge. With the
/// published string lengths they put most agraffes over the soundboard itself
/// and reverse the bass order. Kept only to reproduce earlier renders.
pub fn build_with_estimated_contacts(divisions: usize) -> Result<Preset,String> {
    build_with_contacts(divisions, false)
}

fn build_with_contacts(divisions: usize, published_contacts: bool) -> Result<Preset,String> {
    build_with_materials(divisions, published_contacts, &reference_materials()?)
}

/// `build` with explicitly supplied materials, e.g. another spruce pack.
pub fn build_with_materials(divisions: usize, published_contacts: bool,
    materials: &BoardMaterials) -> Result<Preset,String> {
    if !(4..=32).contains(&divisions) { return Err("Model D mesh divisions must be 4..32".into()); }
    build_inner(divisions, published_contacts, None, materials)
}

/// Production two-direction mechanical resolution of the same source drawing.
/// `maximum_rib_normal_step_m` is an SI distance perpendicular to the ribs,
/// not a pixel increment, acoustic quadrature level or global triangle diameter.
/// Sections and beam tapers are sampled from the SAME authored source fields;
/// this is not subdivision of a frozen piecewise-constant material mesh.
/// Both the RT-0425-projected and the former estimated key maps remain available.
/// The unrefined constructors above keep their original mesh arithmetic.
pub fn build_resolved(divisions: usize, maximum_rib_normal_step_m: f64,
    published_contacts: bool) -> Result<Preset,String> {
    build_resolved_with_materials(divisions, maximum_rib_normal_step_m, published_contacts,
        &reference_materials()?)
}

/// `build_resolved` with explicitly supplied materials.
pub fn build_resolved_with_materials(divisions: usize, maximum_rib_normal_step_m: f64,
    published_contacts: bool, materials: &BoardMaterials) -> Result<Preset,String> {
    if !(4..=64).contains(&divisions) {
        return Err("resolved Model D mesh divisions must be 4..64".into());
    }
    let gap=resolution::drawing_gap(maximum_rib_normal_step_m,scale(),SLOPE)?;
    let mut preset=build_inner(divisions,published_contacts,Some(gap),materials)?;
    // Comments are accepted by both existing geometry readers and OBJ tools;
    // keep authority labels and every physical material row unchanged.
    let note=format!("# mechanical mesh: {divisions} transverse divisions; maximum rib-normal row spacing {maximum_rib_normal_step_m:.17e} m; same source fields resampled, no convergence certificate\n");
    preset.geometry.insert_str(0,&note);
    preset.obj.insert_str(0,&note);
    Ok(preset)
}

#[cfg(test)]
pub(crate) fn build_probe(divisions: usize) -> Result<Preset,String> {
    if !(33..=64).contains(&divisions) { return Err("research mesh divisions must be 33..64".into()); }
    build_inner(divisions, false, None, &reference_materials()?)
}

#[cfg(test)]
pub(crate) fn build_probe_refined(divisions: usize, maximum_station_gap: f64) -> Result<Preset,String> {
    if !(33..=64).contains(&divisions) || !maximum_station_gap.is_finite()
        || maximum_station_gap<=0. {
        return Err("invalid research mesh divisions or row gap".into());
    }
    build_inner(divisions, false, Some(maximum_station_gap), &reference_materials()?)
}

fn build_inner(divisions: usize, published_contacts: bool, maximum_station_gap: Option<f64>,
    materials: &BoardMaterials) -> Result<Preset,String> {
    build_inner_with_loss(divisions, published_contacts, maximum_station_gap, materials, None)
}

/// The board source; `loss` rows replace the authored damping with
/// `damping,material` (pexfp.373) or `damping,total` (gi0p1) and its stiffener groups.
fn build_inner_with_loss(divisions: usize, published_contacts: bool, maximum_station_gap: Option<f64>,
    materials: &BoardMaterials, loss: Option<(&str, &str)>) -> Result<Preset,String> {
    let curves=[LONG_BRIDGE,BASS_BRIDGE,CUTOFF];
    let mut levels:Vec<f64>=OUTLINE.iter().copied().map(station).collect();
    levels.extend(RIBS.iter().map(|r|r.0));
    for curve in curves { levels.extend(curve.iter().copied().map(station)); }
    levels.sort_by(f64::total_cmp); levels.dedup_by(|a,b|(*a-*b).abs()<1e-8);
    let mut extra=Vec::new();
    for p in levels.windows(2) { if p[1]-p[0]>55.0 {extra.push((p[0]+p[1])*0.5);} }
    levels.extend(extra); levels.sort_by(f64::total_cmp);
    if let Some(maximum_gap)=maximum_station_gap {
        levels=resolution::refine(&levels,divisions,maximum_gap)?;
    }
    let mut xy=Vec::new(); let mut rows=Vec::new();
    for t in levels {
        let ends=intersections(OUTLINE,t,true);
        if ends.is_empty()||ends.len()>2 {return Err("source outline is not sweep-monotone".into());}
        let lo=ends[0]; let hi=*ends.last().expect("nonempty span");
        let mut xs=if hi-lo<1e-8 {vec![lo]} else {(0..=divisions).map(|i|lo+(hi-lo)*i as f64/divisions as f64).collect()};
        let mut feature_x=[None;3];
        for (k,curve) in curves.iter().enumerate() {
            let hit=intersections(curve,t,false);
            if hit.len()>1 {return Err("source feature is not sweep-monotone".into());}
            if let Some(&x)=hit.first() {
                if x<lo-1e-7||x>hi+1e-7 {return Err("source feature lies outside panel".into());}
                xs.push(x.clamp(lo,hi));feature_x[k]=Some(x.clamp(lo,hi));
            }
        }
        // A resolved mesh lets each structural crossing replace an interior
        // regular position within a quarter spacing of it. Otherwise a bridge
        // crossing beside a regular node on a rib row leaves a rib segment tens
        // of micrometres long, whose 12EI/L^3 stiffness pushed legitimate
        // pivots of K under the factorization's zero-pivot floor at some exact
        // resolutions (frankensim-52edk). Default constructors are unchanged.
        if maximum_station_gap.is_some() && hi-lo>=1e-8 {
            let snap=0.25*(hi-lo)/divisions as f64;
            let crossings:Vec<f64>=feature_x.iter().flatten().copied().collect();
            let mut index=0;
            xs.retain(|&x| {
                let keep=index==0||index>=divisions||crossings.iter().all(|c|(c-x).abs()>=snap);
                index+=1; keep
            });
        }
        xs.sort_by(f64::total_cmp);xs.dedup_by(|a,b|(*a-*b).abs()<1e-8);
        let mut row=Row{station:t,nodes:Vec::new(),features:[None;3]};
        for x in xs {
            let id=xy.len();xy.push(si([x,t-SLOPE*x]));row.nodes.push(id);
            for k in 0..3 {if feature_x[k].is_some_and(|p|(p-x).abs()<1e-8){row.features[k]=Some(id);}}
        }
        rows.push(row);
    }
    let mut tris=Vec::new();
    // Each bridge/cut-off beam between rows must also be a triangle edge.
    // Partition the strip at features shared by both rows, then merge the
    // normalized abscissae within each partition. Merging entire rows lets
    // the chosen diagonal cross a structural beam, disconnecting its span
    // from the plate interior except at the two endpoint nodes.
    for pair in rows.windows(2) {
        let (a,b)=(&pair[0].nodes,&pair[1].nodes);
        let mut cuts=vec![(0,0)];
        for k in 0..3 {
            if let (Some(left),Some(right))=(pair[0].features[k],pair[1].features[k]) {
                let ia=a.iter().position(|&node|node==left).ok_or("missing upper feature node")?;
                let ib=b.iter().position(|&node|node==right).ok_or("missing lower feature node")?;
                cuts.push((ia,ib));
            }
        }
        cuts.push((a.len()-1,b.len()-1));
        cuts.sort_unstable();cuts.dedup();
        for limits in cuts.windows(2) {
            let ((a0,b0),(a1,b1))=(limits[0],limits[1]);
            if b0>b1 {return Err("structural feature edges cross inside a sweep strip".into());}
            let (left,right)=(&a[a0..=a1],&b[b0..=b1]);
            let (mut i,mut j)=(0,0);
            while i+1<left.len()||j+1<right.len() {
                let next=|ids:&[usize],k:usize| {
                    if k+1==ids.len(){f64::INFINITY}else{
                        (xy[ids[k+1]][0]-xy[ids[0]][0])/(xy[*ids.last().unwrap()][0]-xy[ids[0]][0])
                    }
                };
                if next(left,i)<=next(right,j) {
                    append_triangle(&mut tris,&xy,left[i],left[i+1],right[j]);i+=1;
                } else {
                    append_triangle(&mut tris,&xy,left[i],right[j+1],right[j]);j+=1;
                }
            }
        }
    }
    if xy.len()>resolution::MAX_NODES || tris.len()>resolution::MAX_TRIANGLES {
        return Err("source mesh exceeds the existing piano geometry capacity".into());
    }
    let mut edges:BTreeMap<(usize,usize),usize>=BTreeMap::new();
    for &[a,b,c] in &tris {
        if area2(xy[a],xy[b],xy[c])<=1e-15 {return Err("degenerate reconstruction triangle".into());}
        for (u,v) in [(a,b),(b,c),(c,a)] {*edges.entry((u.min(v),u.max(v))).or_default()+=1;}
    }
    let mut beams=Vec::new();
    for (index,&(t,max_h)) in RIBS.iter().enumerate() {
        let row=rows.iter().find(|r|(r.station-t).abs()<1e-8).ok_or("missing rib row")?;
        let left=xy[row.nodes[0]][0];let span=xy[*row.nodes.last().unwrap()][0]-left;
        for p in row.nodes.windows(2) {
            let mid=[0.5*(xy[p[0]][0]+xy[p[1]][0]),0.5*(xy[p[0]][1]+xy[p[1]][1])];
            let u=(mid[0]-left)/span;
            let h=max_h*0.001*(0.30+0.70*(4.0*u*(1.0-u)).min(1.0));
            let m=&materials.ribs;
            beams.push(Beam{a:p[0],b:p[1],width:0.025,height:h,z:-0.5*(thickness(mid)+h),
                e:m.e_l,g:m.g,rho:m.density,group:format!("sugar_pine_rib_{}",17-index)});
        }
    }
    for k in 0..3 {
        for pair in rows.windows(2) {
            if let (Some(a),Some(b))=(pair[0].features[k],pair[1].features[k]) {
                let mid=[0.5*(xy[a][0]+xy[b][0]),0.5*(xy[a][1]+xy[b][1])];
                let s=0.5*(pair[0].station+pair[1].station);
                let first=station(curves[k][0]);let last=station(*curves[k].last().unwrap());
                let u=((s-first)/(last-first)).clamp(0.,1.);
                let (w,h,m,name,side)=if k==2 {(0.040,0.035,&materials.cutoff_bar,"cutoff_bar",-1.)}
                    else {(0.026,0.044-0.022*u,&materials.bridges,if k==0{"maple_long_bridge"}else{"maple_bass_bridge"},1.)};
                beams.push(Beam{a,b,width:w,height:h,z:side*0.5*(thickness(mid)+h),e:m.e_l,g:m.g,rho:m.density,group:name.into()});
            }
        }
    }
    for beam in &beams {
        if !edges.contains_key(&(beam.a.min(beam.b),beam.a.max(beam.b))) {
            return Err("structural beam crosses a panel triangle interior".into());
        }
    }
    let contacts = if published_contacts {
        "RT-0425 Appendix A coupling points projected to reconstructed bridges; four extrapolated end keys"
    } else { "estimated per-key bridge stations" };
    let env=&materials.environment;
    let environment=format!("T {:.2} K / RH {:.4} / wood EMC {:.6} by FPL eq. (4-5)",env.temperature_k,env.relative_humidity,env.moisture_content);
    let packs=|label:&str,p:&PackIdentity| format!("{label} {} {}",p.pack_id,p.content_hash);
    let packs=[packs("panel",&materials.panel.pack),packs("ribs",&materials.ribs.pack),
        packs("bridges",&materials.bridges.pack),packs("cut-off bar",&materials.cutoff_bar.pack)].join("; ");
    let mut geometry=format!("frankensim-board-geometry-si-v1\nsource,mixed,Approximate Model D reconstruction: Boutillon Ege Paulello 2012 Fig 2/Table 1; Steinway Model D specifications; {contacts}; see steinway_d.rs for estimates; material packs: {packs}; environment {environment}\nsupport,clamped\npretension,0\n");
    match loss {
        None => {
            let damping = include_str!(
                "../../../../data/instruments/descriptions/piano/steinway-d-rt0425.preset.tsv"
            )
            .lines()
            .find_map(|line| {
                let mut cols = line.split('\t');
                (cols.next() == Some("scalar") && cols.next() == Some("board_modal_damping_ratio"))
                    .then(|| cols.next())
                    .flatten()
            })
            .expect("board_modal_damping_ratio row in steinway-d-rt0425.preset.tsv");
            writeln!(geometry, "damping,{damping}").unwrap();
        }
        Some((kind, rows)) => {
            writeln!(geometry, "damping,{kind}").unwrap();
            geometry.push_str(rows);
        }
    }
    let mut obj=String::from("# Source-derived Model D SOUND BOARD assembly, SI metres, z up; not full piano CAD\n# Same flat structural image as the FSB. No invented crown or measured-data claim.\no sitka_spruce_panel\n");
    for (i,p) in xy.iter().enumerate() {
        writeln!(geometry,"node,{i},{:.17e},{:.17e}",p[0],p[1]).unwrap();
        writeln!(obj,"v {:.9} {:.9} {:.9}",p[0],p[1],0.5*thickness(*p)).unwrap();
    }
    for p in &xy {writeln!(obj,"v {:.9} {:.9} {:.9}",p[0],p[1],-0.5*thickness(*p)).unwrap();}
    let n=xy.len();
    // Grain direction in SI x/y, normal to a rib's (1,0.8) tangent.
    let grain=1.0f64.atan2(-SLOPE);
    for (i,&[a,b,c]) in tris.iter().enumerate() {
        let mid=[(xy[a][0]+xy[b][0]+xy[c][0])/3.,(xy[a][1]+xy[b][1]+xy[c][1])/3.];
        let m=&materials.panel;
        writeln!(geometry,"triangle,{i},{a},{b},{c},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{grain:.17e}",
            thickness(mid),m.density,m.e_l,m.e_r,m.nu_lr,m.g_lr).unwrap();
        writeln!(obj,"f {} {} {}\nf {} {} {}",a+1,b+1,c+1,c+1+n,b+1+n,a+1+n).unwrap();
    }
    let mut fixed=std::collections::BTreeSet::new();
    for (&(a,b),&count) in &edges {if count==1 {fixed.insert(a);fixed.insert(b);}}
    for node in fixed {writeln!(geometry,"fixed,{node}").unwrap();}
    // OBJ side walls follow oriented boundary edges, keeping the panel closed.
    for &[a,b,c] in &tris {for (u,v) in [(a,b),(b,c),(c,a)] {
        if edges[&(u.min(v),u.max(v))]==1 {writeln!(obj,"f {} {} {} {}",v+1,u+1,u+1+n,v+1+n).unwrap();}
    }}
    if loss.is_some() {
        // Stiffener rows follow `beams` order: one group per loss material.
        for (name, member) in [("ribs", "sugar_pine_rib_"), ("bridges", "maple_"), ("cutoff-bar", "cutoff_bar")] {
            let indices: Vec<String> = beams.iter().enumerate()
                .filter(|(_, beam)| beam.group.starts_with(member)).map(|(i, _)| i.to_string()).collect();
            if indices.is_empty() { return Err(format!("no {name} stiffeners for the loss groups")); }
            writeln!(geometry, "stiffener-group,{name},{}", indices.join(",")).unwrap();
        }
    }
    let mut vertices=2*n;
    for beam in &beams {
        let (w,h)=(beam.width,beam.height);let area=w*h;let inertia=w*h.powi(3)/12.;
        // Saint-Venant torsion approximation for a rectangular section.
        let (long,short)=(w.max(h),w.min(h));let ratio=short/long;
        let torsion=long*short.powi(3)*(1./3.-0.21*ratio*(1.-ratio.powi(4)/12.));
        writeln!(geometry,"stiffener,{:.17e},{:.17e},{area:.17e},{inertia:.17e},{torsion:.17e},{:.17e},{:.17e},{},{}",beam.e,beam.g,beam.z,beam.rho,beam.a,beam.b).unwrap();
        writeln!(obj,"g {}",beam.group).unwrap();
        let (a,b)=(xy[beam.a],xy[beam.b]);let len=((b[0]-a[0]).powi(2)+(b[1]-a[1]).powi(2)).sqrt();
        let normal=[-(b[1]-a[1])/len*w/2.,(b[0]-a[0])/len*w/2.];
        for z in [beam.z-h/2.,beam.z+h/2.] {for (p,sign) in [(a,-1.),(b,-1.),(b,1.),(a,1.)] {
            writeln!(obj,"v {:.9} {:.9} {:.9}",p[0]+sign*normal[0],p[1]+sign*normal[1],z).unwrap();
        }}
        for face in [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]] {
            writeln!(obj,"f {} {} {} {}",vertices+face[0]+1,vertices+face[1]+1,vertices+face[2]+1,vertices+face[3]+1).unwrap();
        }
        vertices+=8;
    }
    // RT-0425's 84 published contacts go to the closest point of each
    // reconstructed bridge; four end keys remain extrapolations. The former
    // estimate spaced stations by arc length (build_with_estimated_contacts).
    for key in 21u8..=108 {
        let p=if published_contacts { published_bridge_point(key).0 }
            else {
                let raster=if key<=40 {curve_point(BASS_BRIDGE,0.95-0.90*f64::from(key-21)/19.)}
                    else {curve_point(LONG_BRIDGE,0.04+0.92*f64::from(key-41)/67.)};
                si(raster)
            };
        let (tri,w)=locate(p,&xy,&tris)?;
        writeln!(geometry,"bridge,{key},{tri},{:.17e},{:.17e},{:.17e}",w[0],w[1],w[2]).unwrap();
    }
    Ok(Preset{geometry,obj})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_reconstruction_is_admitted_by_existing_plate_front_door() {
        let p=build(6).unwrap();
        super::super::board_geometry::BoardGeometry::read(&p.geometry).unwrap();
        assert_eq!(p.geometry.lines().filter(|l|l.starts_with("bridge,")).count(),88);
        assert!(p.obj.contains("sugar_pine_rib_17"));
        assert!(p.obj.contains("sugar_pine_rib_1\n"));
        assert!(p.obj.contains("maple_bass_bridge"));
        assert!(p.obj.contains("cutoff_bar"));
        assert_eq!(p.geometry,build(6).unwrap().geometry);
    }
    #[test]
    fn generated_bridge_contacts_lie_on_conforming_structural_edges() {
        for divisions in [6, 12, 24, 28, 32] {
            for published in [false, true] {
                let p=build_with_contacts(divisions,published).unwrap();
                super::super::board_geometry::BoardGeometry::read(&p.geometry).unwrap();
                let mut edges=std::collections::BTreeSet::new();
                for row in p.geometry.lines().filter(|row|row.starts_with("triangle,")) {
                    let nodes=row.split(',').skip(2).take(3)
                        .map(|x|x.parse::<usize>().unwrap()).collect::<Vec<_>>();
                    for pair in [(nodes[0],nodes[1]),(nodes[1],nodes[2]),(nodes[2],nodes[0])] {
                        edges.insert((pair.0.min(pair.1),pair.0.max(pair.1)));
                    }
                }
                let mut beam_count=0;
                for row in p.geometry.lines().filter(|row|row.starts_with("stiffener,")) {
                    let nodes=row.split(',').rev().take(2)
                        .map(|x|x.parse::<usize>().unwrap()).collect::<Vec<_>>();
                    assert!(edges.contains(&(nodes[0].min(nodes[1]),nodes[0].max(nodes[1]))),
                        "mesh={divisions} published={published}: beam crosses panel: {row}");
                    beam_count+=1;
                }
                assert!(beam_count>0);
                let mut count=0;
                for row in p.geometry.lines().filter(|row|row.starts_with("bridge,")) {
                    let weights=row.split(',').skip(3).map(|x|x.parse::<f64>().unwrap()).collect::<Vec<_>>();
                    assert_eq!(weights.len(),3);
                    assert!(weights.iter().any(|w|w.abs()<1e-8),
                        "mesh={divisions} published={published}: contact inside triangle: {row}");
                    count+=1;
                }
                assert_eq!(count,88);
            }
        }
    }
    #[test]
    fn source_scale_and_bounds_are_physical() {
        let spacing=(LAST_RIB-FIRST_RIB)/16.*scale()/(1.+SLOPE*SLOPE).sqrt();
        assert!((spacing-SPACING_M).abs()<1e-14);
        for p in OUTLINE {let q=si(*p);assert!((0.0..1.56).contains(&q[0]));assert!((0.0..2.74).contains(&q[1]));}
        assert_eq!(RIBS.len(),17);
        assert!(build(0).is_err());assert!(build(33).is_err());
        let fine=build(32).unwrap();
        super::super::board_geometry::BoardGeometry::read(&fine.geometry).unwrap();
        assert_eq!(fine.geometry.lines().filter(|l|l.starts_with("bridge,")).count(),88);
    }
    #[test]
    fn rt0425_contacts_cover_published_keys_and_remain_on_reconstructed_bridges() {
        let p = build_with_rt0425_contacts(12).unwrap();
        super::super::board_geometry::BoardGeometry::read(&p.geometry).unwrap();
        assert_eq!(p.geometry.lines().filter(|l| l.starts_with("bridge,")).count(), 88);
        for key in 24..=107 {
            let (_, correction) = published_bridge_point(key);
            assert!(correction < 0.08, "key {key}: {correction} m projection");
        }
        let (a4, correction) = published_bridge_point(69);
        assert!((a4[0] - 0.81).abs() < 0.03);
        assert!((a4[1] - 0.30).abs() < 0.03);
        assert!(correction < 0.03);
        assert_eq!(p.geometry, build(12).unwrap().geometry);
        assert_ne!(p.geometry, build_with_estimated_contacts(12).unwrap().geometry);
    }
    /// Why the published contacts are the default: run each string straight back
    /// from its contact by its speaking length (a simplification for the
    /// overstrung bass). Every published contact puts the agraffe in front of the
    /// board; the former estimate put most of them over the soundboard itself.
    #[test]
    fn published_contacts_put_every_agraffe_in_front_of_the_board() {
        let lengths: BTreeMap<u8, f64> = super::super::steinway_scale::courses().unwrap()
            .iter().map(|c| (c.midi, c.length_m)).collect();
        let estimated = |key: u8| si(if key <= 40 { curve_point(BASS_BRIDGE, 0.95 - 0.90 * f64::from(key - 21) / 19.) }
            else { curve_point(LONG_BRIDGE, 0.04 + 0.92 * f64::from(key - 41) / 67.) });
        let agraffe_y = |contact: [f64; 2], key: u8| contact[1] - lengths[&key];
        // The front edge runs from y = 0 at the treble corner to its bass corner.
        let front_corner = si([55.0, 920.0])[1];
        assert!((21u8..=108).all(|key| agraffe_y(published_bridge_point(key).0, key) < 0.0));
        let over_board = (21u8..=108).filter(|&key| agraffe_y(estimated(key), key) > front_corner).count();
        assert!(over_board > 40, "{over_board} estimated agraffes beyond the front edge");
    }
}

#[cfg(test)]
#[path = "steinway_resolution_tests.rs"]
mod resolution_tests;

#[cfg(test)]
#[path = "steinway_material_tests.rs"]
mod material_tests;

#[cfg(test)]
#[path = "steinway_loss_tests.rs"]
mod loss_tests;
