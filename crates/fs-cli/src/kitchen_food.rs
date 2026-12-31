//! Food-body runner for the kitchen twin (bead `frankensim-hzfis.2`).
//!
//! One piece of food is a 1-D body (slab, cylinder or sphere) in the `fs-porous` multiphase
//! solver: Choi-Okos properties from the food's proximate composition, ice below its initial
//! freezing point, GAB sorption, van Genuchten capillary transport and the card-driven cooking
//! kinetics (browning, protein denaturation, starch, FSIS pasteurization and the FDA danger-zone
//! clock). A load of food is that piece scaled to the load's mass.
//!
//! Each step takes the conditions at the food's faces ([`Surface`]): hot oil, moist air, steam,
//! contact with a pan, or the air of a closed box (headspace) whose humidity the food raises. It
//! returns the heat that entered the food and the water and oil that crossed its surface, so an
//! appliance can couple both ways (the fryer's oil gives the heat the fries take).
//!
//! The food comes from a `data/matdb/kitchen-v1/foods/<id>/constitutive.tsv` card: proximate
//! fractions (USDA FoodData Central), bound water, initial freezing point, gas porosity, solid
//! density, permeability, residual saturation, capillary entry pressure, van Genuchten `n`,
//! tortuosity and the GAB isotherm. The closures a card does not carry (deformation, kinetics,
//! the expulsion and evaporation coefficients) come from the `fs-porous` preset of the food's
//! [`ClosureFamily`], which the request names.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use crate::json_read::SmallMap;

use fs_exec::Cx;
use fs_material::gas::{GasSpec, GasState};
use fs_porous::solver1d::saturation_vapor_pressure_water_pa;
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, PorousMaterialSpec, PorousSolver1d,
    PorousState1d, StepConfig1d,
};
use fs_qty::Temperature;
use fs_thermochem::caloric::proximate::{ProximateComposition, ProximateFractions};
use fs_thermochem::caloric::sorption::GabIsothermV1;

/// Result type of this module: errors are plain messages naming what failed.
pub type FoodResult<T> = Result<T, String>;

/// Specific gas constant of water vapour [J/(kg K)] (R / M_H2O, CODATA 2018, M = 18.015 g/mol).
pub const R_VAPOR_J_KG_K: f64 = 8.314_462_618 / 18.015e-3;

/// Smallest gas-pore volume fraction the porous solver admits. A card with less (a sauce, a
/// stock) is raised to it, and the run says so in its assumptions.
pub const MIN_GAS_VOLUME_FRACTION: f64 = 0.005;

/// Oil-film hydraulic conductance at an immersed surface [m/(Pa s)] (`K_surf / (mu_oil
/// delta_film)`), the value the wave-2a fryer oracle uses. Oil uptake is not graded.
pub const FRY_OIL_FILM_CONDUCTANCE_M_PER_PA_S: f64 = 2.5e-11;

/// Thickness of the solver cell at a face the food works through [m]. A surface dries, crusts,
/// browns and boils within its first fraction of a millimetre; a uniform grid's 3-5 mm outer
/// cell sat at the wet bulb until all of it had dried, holding a roast's surface near 40 C for
/// most of its cook. The cells grow geometrically inward from this one.
pub const SURFACE_CELL_M: f64 = 2.5e-4;

/// The proximate parameters every food card must carry.
const PROXIMATE_KEYS: [&str; 18] = [
    "water",
    "protein",
    "fat",
    "carbohydrate",
    "fiber",
    "ash",
    "x_b",
    "t_f_k",
    "porosity_gas",
    "rho_ref_20c",
    "rho_solid",
    "permeability_k",
    "s_wr",
    "pc_entry",
    "vg_n",
    "vg_m",
    "tortuosity_factor",
    "krischer_anisotropy",
];

/// A parsed `kitchen-food-proximate-porous` card.
#[derive(Debug, Clone, PartialEq)]
pub struct FoodCard {
    /// Card id (the pack directory name, e.g. `potato-russet-fry-cut`).
    pub id: String,
    /// Present when a kitchen uses an installed, normalized model pack.
    pub(crate) pack_hash: Option<fs_blake3::ContentHash>,
    params: SmallMap<(String, String), f64>,
    validity: SmallMap<(String, String), (f64, f64)>,
}

impl FoodCard {
    /// Parse a card's `constitutive.tsv`.
    ///
    /// # Errors
    /// A malformed row, a missing proximate parameter or a missing sorption model.
    pub fn parse(id: &str, text: &str) -> FoodResult<Self> {
        let mut params = SmallMap::new();
        let mut validity = SmallMap::new();
        let mut lines = text.lines();
        if lines.next() != Some("frankensim.constitutive-source.v1") {
            return Err(format!(
                "food card {id}: not a frankensim.constitutive-source.v1 file"
            ));
        }
        for (n, line) in lines.enumerate() {
            let cols: Vec<&str> = line.split('\t').collect();
            let num = |i: usize| -> FoodResult<f64> {
                cols.get(i)
                    .ok_or_else(|| format!("food card {id} line {}: missing column {i}", n + 2))?
                    .parse::<f64>()
                    .map_err(|e| format!("food card {id} line {}: {e}", n + 2))
            };
            match cols.first().copied() {
                Some("parameter") if cols.len() >= 4 => {
                    params.insert((cols[1].to_owned(), cols[2].to_owned()), num(3)?);
                }
                Some("validity") if cols.len() >= 5 => {
                    validity.insert((cols[1].to_owned(), cols[2].to_owned()), (num(3)?, num(4)?));
                }
                _ => {}
            }
        }
        Self {
            id: id.to_owned(),
            pack_hash: None,
            params,
            validity,
        }
        .checked()
    }

    /// Bind the same food laws from an FSMODPK. Parameter values are already in SI.
    pub(crate) fn from_pack(id: &str, pack: &fs_matdb::NormalizedModelPack) -> FoodResult<Self> {
        use fs_matdb::{InitialStatePolicy, ModelNormalizationTarget};
        use fs_qty::Dims;
        use fs_thermochem::caloric::sorption::GAB_ISOTHERM_LAW_ID_V1;

        let mut params = SmallMap::new();
        let mut validity = SmallMap::new();
        let mut laws = Vec::new();
        for model in pack.models() {
            let group = match model.law.0.as_str() {
                "kitchen-food-proximate-porous" => "proximate",
                "kitchen-food-skin-vapour-permeance" => "skin",
                GAB_ISOTHERM_LAW_ID_V1 => {
                    GabIsothermV1::from_card(model)
                        .map_err(|e| format!("food card {id}: invalid sorption model: {e:?}"))?;
                    "sorption"
                }
                law => return Err(format!("food card {id}: unsupported law {law}")),
            };
            if laws.contains(&group)
                || model.law_version != 1
                || model.state_schema_version != 0
                || model.initial_state != InitialStatePolicy::ZeroInternalState
            {
                return Err(format!(
                    "food card {id}: expected a single stateless {group} v1 law"
                ));
            }
            laws.push(group);
            for (name, parameter) in &model.parameters {
                let expected = match name.as_str() {
                    "rho_ref_20c" | "rho_solid" => Dims([-3, 1, 0, 0, 0, 0]),
                    "pc_entry" => Dims([-1, 1, -2, 0, 0, 0]),
                    "permeability_k" | "permeability_k_liquid" => Dims([2, 0, 0, 0, 0, 0]),
                    "t_f_k" | "melt_lo_k" | "melt_hi_k" => Dims([0, 0, 0, 1, 0, 0]),
                    "permeance_cold" | "permeance_hot" => Dims([1, 0, -1, 0, 0, 0]),
                    "delta_h_c" | "delta_h_k" => Dims([2, 1, -2, 0, 0, -1]),
                    _ => Dims::NONE,
                };
                if parameter.dims != expected {
                    return Err(format!("food card {id}: wrong unit for {group}.{name}"));
                }
                params.insert((group.to_owned(), name.clone()), parameter.value);
            }
            for (axis, bounds) in model.validity.bounds() {
                validity.insert((group.to_owned(), axis.clone()), *bounds);
            }
        }
        for receipt in pack.normalizations() {
            if let ModelNormalizationTarget::ValidityBound { axis, .. } = receipt.target()
                && axis == "T"
                && receipt.dims() != Dims([0, 0, 0, 1, 0, 0])
            {
                return Err(format!(
                    "food card {id}: temperature bounds must be in kelvin"
                ));
            }
        }
        Self {
            id: id.to_owned(),
            pack_hash: Some(pack.content_hash()),
            params,
            validity,
        }
        .checked()
    }

    fn checked(self) -> FoodResult<Self> {
        for key in PROXIMATE_KEYS {
            self.get("proximate", key)?;
        }
        for key in ["x_m", "c0", "delta_h_c", "k0", "delta_h_k"] {
            self.get("sorption", key)?;
        }
        self.validity_range("sorption", "T")?;
        Ok(self)
    }

    /// Parameter `name` of model `model`.
    ///
    /// # Errors
    /// The card does not carry it.
    pub fn get(&self, model: &str, name: &str) -> FoodResult<f64> {
        self.params
            .get(&(model.to_owned(), name.to_owned()))
            .copied()
            .ok_or_else(|| format!("food card {} has no {model}.{name}", self.id))
    }

    /// Validity range `(low, high)` of `axis` for `model`.
    ///
    /// # Errors
    /// The card does not carry it.
    pub fn validity_range(&self, model: &str, axis: &str) -> FoodResult<(f64, f64)> {
        self.validity
            .get(&(model.to_owned(), axis.to_owned()))
            .copied()
            .ok_or_else(|| format!("food card {} has no {model} validity on {axis}", self.id))
    }

    /// Mass fraction of water (liquid plus ice) in the fresh food.
    ///
    /// # Errors
    /// The card does not carry it.
    pub fn water_fraction(&self) -> FoodResult<f64> {
        self.get("proximate", "water")
    }
}

/// Find card `id` by walking up from `start`, then from the working directory, to a directory
/// holding `data/matdb/kitchen-v1/foods/<id>/constitutive.tsv`; returns the path and the text.
/// A request kept outside the repository (a temporary directory, a build host's scratch) still
/// finds the cards of the repository it runs in.
///
/// A card no ancestor holds falls back to the build's own copy ([`EMBEDDED_FOOD_CARDS`]), so a
/// build without the repository (the browser's, which has no file system) still runs the foods
/// the kitchen uses; a card file on disk always wins, so a native run reads the same bytes.
///
/// # Errors
/// The id is not a plain card name, or no ancestor of either holds the card and the build does
/// not carry it.
pub fn find_food_card(start: &Path, id: &str) -> FoodResult<(PathBuf, String)> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Err(format!(
            "food card id `{id}` must be lowercase letters, digits and hyphens"
        ));
    }
    // The working directory as an absolute path: a relative "." has no parent to climb to.
    let cwd = std::env::current_dir().unwrap_or_default();
    for from in [start, cwd.as_path()] {
        let mut dir = Some(from);
        while let Some(d) = dir {
            let path = d
                .join("data/matdb/kitchen-v1/foods")
                .join(id)
                .join("constitutive.tsv");
            if path.is_file() {
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
                return Ok((path, text));
            }
            dir = d.parent();
        }
    }
    if let Some(text) = embedded_food_card(id) {
        let path = Path::new("data/matdb/kitchen-v1/foods")
            .join(id)
            .join("constitutive.tsv");
        return Ok((path, text.to_owned()));
    }
    Err(format!(
        "no data/matdb/kitchen-v1/foods/{id}/constitutive.tsv above `{}` or the working \
         directory `{}`, and this build carries only {}",
        start.display(),
        cwd.display(),
        EMBEDDED_FOOD_CARDS
            .iter()
            .map(|(k, _)| *k)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// `(id, card text)` for each food card in the build, in id order.
macro_rules! food_cards {
    ($($id:literal),* $(,)?) => {
        &[$((
            $id,
            include_str!(concat!(
                "../../../data/matdb/kitchen-v1/foods/",
                $id,
                "/constitutive.tsv"
            )),
        )),*]
    };
}

/// The food cards compiled into the build (bead `frankensim-jm0o9.2.2`), byte for byte the
/// files under `data/matdb/kitchen-v1/foods/`: the 20 of the 70 that the repository's kitchens,
/// references and tests name (22,593 bytes of text). [`find_food_card`] falls back to them when
/// no card file is on disk.
pub const EMBEDDED_FOOD_CARDS: &[(&str, &str)] = food_cards![
    "beef-brisket-flat",
    "beef-ground-80-20-patty",
    "beef-ribeye-steak",
    "beef-top-sirloin",
    "bread-dough-lean-70pct",
    "bread-white-crumb",
    "carrot-raw",
    "cheese-cheddar-aged",
    "chicken-breast-skinless",
    "chicken-drumstick",
    "chicken-thigh-skin-on",
    "chicken-wing-whole",
    "potato-fry-shoestring-frozen",
    "potato-russet-fry-cut",
    "potato-russet-whole",
    "potato-yukon-gold",
    "rice-long-grain-cooked",
    "salmon-atlantic-fillet",
    "sauce-marinara-tomato",
    "shrimp-raw-peeled",
];

/// The build's copy of food card `id`, if it carries one.
#[must_use]
pub fn embedded_food_card(id: &str) -> Option<&'static str> {
    EMBEDDED_FOOD_CARDS
        .binary_search_by(|(k, _)| (*k).cmp(id))
        .ok()
        .map(|i| EMBEDDED_FOOD_CARDS[i].1)
}

/// Which `fs-porous` preset supplies the closures a food card does not carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClosureFamily {
    /// Muscle foods (meat, poultry, fish): shrinkage on denaturation, protein kinetics.
    Muscle,
    /// Plant tissue (potato, vegetables) and wet foods without a muscle structure: rigid with
    /// freezing expansion, starch and pectin kinetics.
    PlantTissue,
    /// Yeast doughs and breads: oven spring, gelatinization and fermentation.
    Dough,
}

impl ClosureFamily {
    /// Parse `muscle`, `plant-tissue` or `dough`.
    ///
    /// # Errors
    /// Any other name.
    pub fn parse(name: &str) -> FoodResult<Self> {
        match name {
            "muscle" => Ok(Self::Muscle),
            "plant-tissue" => Ok(Self::PlantTissue),
            "dough" => Ok(Self::Dough),
            other => Err(format!(
                "closure family `{other}` is not one of muscle, plant-tissue, dough"
            )),
        }
    }

    /// The name [`Self::parse`] reads.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Muscle => "muscle",
            Self::PlantTissue => "plant-tissue",
            Self::Dough => "dough",
        }
    }
}

/// The shape of one representative piece.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FoodGeometry {
    /// A slab of `thickness_m` and face area `area_m2`. With `both_faces` the two faces see the
    /// same surroundings (a fry, a patty in oil) and the solver runs half the thickness against a
    /// symmetry plane; otherwise the inner face (a pan's floor) and the outer face (the top)
    /// take their own [`Surface`].
    Slab {
        /// Thickness [m].
        thickness_m: f64,
        /// Face area [m^2].
        area_m2: f64,
        /// Both faces see the same surroundings.
        both_faces: bool,
    },
    /// A cylinder of `radius_m` and `length_m` heated on its curved face (ends not counted).
    Cylinder {
        /// Radius [m].
        radius_m: f64,
        /// Length [m].
        length_m: f64,
    },
    /// A sphere of `radius_m`.
    Sphere {
        /// Radius [m].
        radius_m: f64,
    },
    /// A spheroid of the volume of a sphere of `radius_m`, its axis of revolution `aspect` times
    /// its round one: above 1 an elongated body lying on its side (a whole potato), below 1 a
    /// flattened one lying flat (a round loaf, a bun). It runs as [`spheroid_shells`]: nested
    /// similar shells with the spheroid's own surface and volume and a fitted shape factor.
    Spheroid {
        /// Radius of the sphere of the same volume [m].
        radius_m: f64,
        /// Axis of revolution over round axis, in [0.2, 3].
        aspect: f64,
    },
}

/// Shape factor `kappa` of a spheroid against its aspect (axis of revolution over round axis).
/// FITTED to exact conduction solutions, not measured: at each aspect, the factor on the
/// similar-shell conduction (see [`spheroid_shells`]) for which a constant-property shells body's
/// centre takes the same time as the converged finite-volume solution of the same body in
/// spheroidal coordinates (recomputed by `spheroid_shells_match_the_exact_spheroid` in
/// tests/kitchen_oven_grade.rs), divided by the aspect-1 value so a sphere is exactly itself.
/// Between the rows it is interpolated linearly. The two halves are fitted where each is used:
///
/// - Elongated (frankensim-jm0o9.1.12.8): the centre reaching theta = 0.5 at Bi = h R / k = 2, `R`
///   the equal-volume radius. The centre time holds within 2 % for Bi 1.5-3 and end points theta
///   0.3-0.6 at aspects up to about 2.2 (a dry oven's potato); at high Bi and early end points the
///   error passes 5 % (frankensim-jm0o9.2.13).
/// - Flattened (frankensim-vnvos): the centre reaching theta = 1/16 under a surface held at its
///   end temperature, which is how dough bakes: its face stays near water's boiling point while
///   the inside comes up to it (20 to 95 C under a 100 C front). Away from there the centre time
///   is off by up to 5 % at aspect 0.5, 8 % at 0.4 and 17 % at 0.23 (Bi 1 and up, theta 1/2 to
///   1/16).
const SPHEROID_SHAPE_FACTOR: [(f64, f64); 19] = [
    (0.2, 0.892_4),
    (0.25, 0.908_5),
    (0.3, 0.924_8),
    (0.35, 0.939_7),
    (0.4, 0.952_7),
    (0.5, 0.972_2),
    (0.6, 0.984_9),
    (0.7, 0.992_7),
    (0.8, 0.997_2),
    (0.9, 0.999_4),
    (1.0, 1.0),
    (1.25, 0.992_22),
    (1.5, 0.974_91),
    (1.75, 0.956_98),
    (2.0, 0.941_12),
    (2.25, 0.927_90),
    (2.5, 0.917_12),
    (2.75, 0.908_33),
    (3.0, 0.901_07),
];

/// [`SPHEROID_SHAPE_FACTOR`] at `aspect` (linear between rows); `None` outside [0.2, 3].
#[must_use]
pub fn spheroid_shape_factor(aspect: f64) -> Option<f64> {
    if !(0.2..=3.0).contains(&aspect) {
        return None;
    }
    let k = SPHEROID_SHAPE_FACTOR.partition_point(|&(a, _)| a <= aspect);
    if k >= SPHEROID_SHAPE_FACTOR.len() {
        return Some(SPHEROID_SHAPE_FACTOR[SPHEROID_SHAPE_FACTOR.len() - 1].1);
    }
    let ((a0, k0), (a1, k1)) = (SPHEROID_SHAPE_FACTOR[k - 1], SPHEROID_SHAPE_FACTOR[k]);
    Some(k0 + (k1 - k0) * (aspect - a0) / (a1 - a0))
}

/// Semi-axes `(a, b)` [m], along the axis of revolution and round it, of the spheroid of the
/// volume of a sphere of `radius_m` with `a / b = aspect`.
fn spheroid_semi_axes(radius_m: f64, aspect: f64) -> (f64, f64) {
    let cbrt = fs_math::det::exp(fs_math::det::ln(aspect) / 3.0);
    let cbrt = (2.0 * cbrt + aspect / (cbrt * cbrt)) / 3.0;
    (radius_m * cbrt * cbrt, radius_m / cbrt)
}

/// Surface [m^2] of the spheroid of the volume of a sphere of `radius_m` whose axis of revolution
/// is `aspect` times its round one. Elongated: `2 pi b^2 (1 + a asin(e) / (b e))` with
/// `e = (1 - b^2/a^2)^(1/2)`; flattened: `2 pi b^2 (1 + (a/b)^2 atanh(e) / e)` with
/// `e = (1 - a^2/b^2)^(1/2)`; `4 pi R^2` at aspect 1.
#[must_use]
pub fn spheroid_surface_m2(radius_m: f64, aspect: f64) -> f64 {
    let (a, b) = spheroid_semi_axes(radius_m, aspect);
    if aspect < 1.0 {
        let e = (1.0 - (a * a) / (b * b)).max(0.0).sqrt();
        // atanh(e) / e -> 1 + e^2 / 3 as e -> 0 (the sphere).
        let ratio = if e > 1.0e-6 {
            0.5 * fs_math::det::ln((1.0 + e) / (1.0 - e)) / e
        } else {
            1.0 + e * e / 3.0
        };
        return 2.0 * std::f64::consts::PI * b * b * (1.0 + a / b * (a / b) * ratio);
    }
    let e = (1.0 - (b * b) / (a * a)).max(0.0).sqrt();
    // asin(e) / e -> 1 + e^2 / 6 as e -> 0 (the sphere).
    let ratio = if e > 1.0e-6 {
        fs_math::det::asin(e) / e
    } else {
        1.0 + e * e / 6.0
    };
    2.0 * std::f64::consts::PI * b * b * (1.0 + a / b * ratio)
}

/// A spheroid of the volume of a sphere of `radius_m` and `aspect` (axis of revolution over round
/// axis, in [0.2, 3]) as nested similar shells: semi-axes `a = R aspect^(2/3)` (of revolution) and
/// `b = R aspect^(-1/3)`; its own volume `(4/3) pi R^3` and surface ([`spheroid_surface_m2`]);
/// conduction length `S / (kappa G1)`, where `G1 = (4 pi / 3) (2 a + b^2 / a)` is the surface
/// integral of `|grad s|` for the shell coordinate `s` (closed form) and `kappa` is
/// [`spheroid_shape_factor`]. A sphere (aspect 1) is exactly the sphere of `radius_m`.
///
/// # Errors
/// The radius is not positive and finite, or the aspect lies outside [0.2, 3].
pub fn spheroid_shells(radius_m: f64, aspect: f64) -> FoodResult<Geometry1d> {
    if !(radius_m.is_finite() && radius_m > 0.0) {
        return Err(format!(
            "spheroid radius must be positive, got {radius_m} m"
        ));
    }
    let kappa = spheroid_shape_factor(aspect)
        .ok_or_else(|| format!("spheroid aspect must lie in [0.2, 3], got {aspect}"))?;
    let pi = std::f64::consts::PI;
    let (a, b) = spheroid_semi_axes(radius_m, aspect);
    let area_m2 = spheroid_surface_m2(radius_m, aspect);
    let g1 = 4.0 * pi / 3.0 * (2.0 * a + b * b / a);
    Ok(Geometry1d::Shells {
        radius_m: area_m2 / (kappa * g1),
        area_m2,
        volume_m3: 4.0 / 3.0 * pi * radius_m * radius_m * radius_m,
    })
}

/// A food: card, closure family, piece shape and mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct FoodSpec {
    /// The food card.
    pub card: FoodCard,
    /// Closures the card does not carry.
    pub family: ClosureFamily,
    /// One piece.
    pub geometry: FoodGeometry,
    /// Finite-volume cells across the piece (half-thickness for a two-face slab).
    pub n_cells: usize,
}

/// Build the porous material of a card, with the assumptions the build makes.
///
/// # Errors
/// The card's numbers are refused by the proximate, sorption or porous validators.
pub fn material(
    card: &FoodCard,
    family: ClosureFamily,
) -> FoodResult<(PorousMaterialSpec, Vec<String>)> {
    let p = |name: &str| card.get("proximate", name);
    let mut base = match family {
        ClosureFamily::Muscle => PorousMaterialSpec::lean_beef(),
        ClosureFamily::PlantTissue => PorousMaterialSpec::potato_fry(),
        ClosureFamily::Dough => PorousMaterialSpec::bread_dough(),
    }
    .map_err(|e| format!("fs-porous {} preset: {e:?}", family.name()))?;
    let mut assumptions = vec![format!(
        "Deformation, cooking kinetics, oil suction, protein expulsion and evaporation rate come \
         from the fs-porous {} preset; composition, freezing point, bound water, porosity, solid \
         density, permeability, capillary curve, tortuosity and sorption come from card {}.",
        family.name(),
        card.id
    )];
    let proximate = ProximateComposition::new(
        ProximateFractions {
            water: p("water")?,
            protein: p("protein")?,
            fat: p("fat")?,
            carbohydrate: p("carbohydrate")?,
            fiber: p("fiber")?,
            ash: p("ash")?,
        },
        p("x_b")?,
        p("t_f_k")?,
    )
    .and_then(|c| c.with_porosity_gas(p("porosity_gas").unwrap_or(0.0)))
    .map_err(|e| format!("food card {} composition: {e}", card.id))?;
    let (t_lo, t_hi) = card.validity_range("sorption", "T")?;
    let s = |name: &str| card.get("sorption", name);
    let sorption = GabIsothermV1::new(
        s("x_m")?,
        s("c0")?,
        s("delta_h_c")?,
        s("k0")?,
        s("delta_h_k")?,
        Temperature::new(t_lo),
        Temperature::new(t_hi),
    )
    .map_err(|e| format!("food card {} sorption: {e:?}", card.id))?;
    base.proximate = proximate;
    base.sorption = sorption;
    base.capillary.intrinsic_permeability_m2 = p("permeability_k")?;
    // A card may give the liquid's intrinsic permeability apart from the gas's: intact plant
    // cells pass water through their membranes orders of magnitude more slowly than steam
    // leaves through cooked, ruptured tissue.
    if let Ok(k_liquid) = p("permeability_k_liquid") {
        base.capillary.liquid_permeability_factor =
            k_liquid / base.capillary.intrinsic_permeability_m2;
    }
    base.capillary.irreducible_water_saturation = p("s_wr")?;
    base.capillary.van_genuchten_p0_pa = p("pc_entry")?;
    base.capillary.van_genuchten_n = p("vg_n")?;
    base.capillary.gas_tortuosity = 1.0 / p("tortuosity_factor")?;
    base.solid_density_kg_m3 = p("rho_solid")?;
    let porosity = p("porosity_gas")?;
    if porosity < MIN_GAS_VOLUME_FRACTION {
        assumptions.push(format!(
            "Card {} gives a gas porosity of {porosity}; the solver needs at least \
             {MIN_GAS_VOLUME_FRACTION}, which the run uses.",
            card.id
        ));
    }
    base.initial_gas_volume_fraction = porosity.max(MIN_GAS_VOLUME_FRACTION);
    base.validate()
        .map_err(|e| format!("food card {} porous material: {e:?}", card.id))?;
    Ok((base, assumptions))
}

/// What one face of the food sees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Surface {
    /// Nothing crosses the face.
    Insulated,
    /// Immersed in frying oil at `t_k`; `h_w_m2_k` is the surface coefficient. A fryer passes
    /// its vat's immersed coefficient, which the food's own steam agitates
    /// (`kitchen_appliance::FryerRun`); measured nucleate-boiling values while food releases
    /// steam lie at 700-1100 W/(m^2 K) (Journal of Food Engineering, 1996).
    Oil {
        /// Oil temperature [K].
        t_k: f64,
        /// Surface heat-transfer coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
    },
    /// Moist air at `t_k` and relative humidity `rh`; mass transfer by the Chilton-Colburn
    /// analogy from `h_w_m2_k`.
    Air {
        /// Air temperature [K].
        t_k: f64,
        /// Relative humidity in [0, 1].
        rh: f64,
        /// Convective plus linearized radiative coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
    },
    /// Air at `t_k` and relative humidity `rh` with convective (`h_conv_w_m2_k`) and linearized
    /// radiative (`h_rad_w_m2_k`) heat transfer separated so Chilton-Colburn vapour mass transfer
    /// uses the convective film only while sensible heat transfer uses their sum.
    AirWithRadiation {
        /// Air temperature [K].
        t_k: f64,
        /// Relative humidity in [0, 1].
        rh: f64,
        /// Convective film coefficient [W/(m^2 K)] driving both heat and vapour transfer.
        h_conv_w_m2_k: f64,
        /// Linearized radiative coefficient [W/(m^2 K)] driving heat transfer only.
        h_rad_w_m2_k: f64,
    },
    /// Moist air at `t_k` and relative humidity `rh` plus an absorbed radiative sensible heat flux
    /// `q_rad_w_m2` [W/m^2] at the face (positive into the food), as produced by a multi-body
    /// radiosity enclosure (`EnclosureRadiosityComponent`): enters the face thermal balance and
    /// face temperature reconstruction while keeping ambient air temperature, ambient vapour
    /// partial pressure, and Chilton-Colburn `h_m` on the true air state.
    AirWithIrradiance {
        /// True ambient air temperature [K].
        t_k: f64,
        /// True ambient relative humidity in [0, 1].
        rh: f64,
        /// Convective film coefficient [W/(m^2 K)] driving both heat and vapour transfer.
        h_w_m2_k: f64,
        /// Absorbed radiative sensible heat flux [W/m^2] (positive into the food).
        q_rad_w_m2: f64,
    },
    /// Saturated steam-air at `t_k` (relative humidity 1, vapour pressure capped at the total
    /// pressure): condensation onto a colder surface.
    Steam {
        /// Steam temperature [K].
        t_k: f64,
        /// Surface heat-transfer coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
    },
    /// Contact with a solid (pan, griddle, shelf) at `t_k` through contact conductance
    /// `h_c_w_m2_k`; no mass crosses.
    Contact {
        /// Solid temperature [K].
        t_k: f64,
        /// Contact conductance [W/(m^2 K)].
        h_c_w_m2_k: f64,
    },
    /// Contact with a hot, greased open plate (griddle, flat-top, sear pan) at `t_k` through
    /// contact conductance `h_c_w_m2_k`. Unlike [`Contact`](Self::Contact), pore gas above the
    /// ambient pressure, the steam of water boiling at the face, escapes through the fat film
    /// along the plate to the food's edge, as it escapes through a fryer's oil; the film is not
    /// taken up.
    Griddle {
        /// Plate temperature [K].
        t_k: f64,
        /// Contact conductance [W/(m^2 K)].
        h_c_w_m2_k: f64,
    },
    /// Lifted from frying oil and draining in air at `t_k` and relative humidity `rh`, its face
    /// still wet with oil: as the crust cools its steam condenses, its pores fall below the
    /// room's pressure and draw the film in, where most of a fry's oil goes in.
    Drain {
        /// Air temperature [K].
        t_k: f64,
        /// Relative humidity in [0, 1].
        rh: f64,
        /// Convective plus linearized radiative coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
    },
    /// The air of a closed box (delivery bag, clamshell, hot-hold drawer) at `t_k`. Its water
    /// vapour is state: the food's moisture raises it, `exchanges_per_h` box volumes of outside
    /// air at `outside_t_k` and `outside_rh` replace it, and vapour above saturation condenses on
    /// the box walls.
    Headspace {
        /// Box air volume [m^3].
        volume_m3: f64,
        /// Box air temperature [K].
        t_k: f64,
        /// Surface heat-transfer coefficient [W/(m^2 K)].
        h_w_m2_k: f64,
        /// Air changes per hour through vents and seams.
        exchanges_per_h: f64,
        /// Outside air temperature [K].
        outside_t_k: f64,
        /// Outside relative humidity in [0, 1].
        outside_rh: f64,
    },
}

/// A skin on the food's outer face that slows the water vapour leaving it: a whole tuber's
/// periderm. In series with the air film it lowers the face's vapour exchange coefficient to
/// `1 / (1 / h_m + 1 / P)`; steam the food raises above the ambient pressure still leaves
/// through lenticels and cracks, so venting is not slowed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Skin {
    /// Vapour permeance below the melting range of the skin's soluble lipids [m/s].
    pub cold_m_s: f64,
    /// Vapour permeance above it [m/s].
    pub hot_m_s: f64,
    /// The lipids' melting range `(low, high)` [K].
    pub melt_k: (f64, f64),
}

impl Skin {
    /// The card's `skin` model, if it has one.
    ///
    /// # Errors
    /// The card has a skin without all four numbers, or they are not positive and ordered.
    pub fn from_card(card: &FoodCard) -> FoodResult<Option<Self>> {
        let Ok(cold_m_s) = card.get("skin", "permeance_cold") else {
            return Ok(None);
        };
        let s = |name: &str| card.get("skin", name);
        let skin = Self {
            cold_m_s,
            hot_m_s: s("permeance_hot")?,
            melt_k: (s("melt_lo_k")?, s("melt_hi_k")?),
        };
        if !(skin.cold_m_s > 0.0 && skin.hot_m_s > 0.0 && skin.melt_k.0 < skin.melt_k.1) {
            return Err(format!(
                "food card {} skin: permeances must be positive and the melting range ordered",
                card.id
            ));
        }
        Ok(Some(skin))
    }

    /// Vapour permeance at surface temperature `t_k` [m/s], log-linear across the melting
    /// range.
    #[must_use]
    pub fn permeance_m_s(&self, t_k: f64) -> f64 {
        let (lo, hi) = self.melt_k;
        let s = ((t_k - lo) / (hi - lo)).clamp(0.0, 1.0);
        self.cold_m_s * (self.hot_m_s / self.cold_m_s).powf(s)
    }

    /// `mode` with its vapour exchange slowed by the skin at surface temperature `t_k`.
    #[must_use]
    pub fn through(&self, mode: FaceFluxMode, t_k: f64) -> FaceFluxMode {
        match mode {
            FaceFluxMode::Convective {
                h_conv_w_m2_k,
                t_ambient_k,
                h_mass_m_s,
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                luikov_mass_transfer,
                q_rad_w_m2,
            } if h_mass_m_s > 0.0 => FaceFluxMode::Convective {
                h_conv_w_m2_k,
                t_ambient_k,
                h_mass_m_s: 1.0 / (1.0 / h_mass_m_s + 1.0 / self.permeance_m_s(t_k)),
                p_vapor_ambient_pa,
                p_ambient_pa,
                surface_oil_film,
                oil_transfer_conductance_m_per_pa_s,
                luikov_mass_transfer,
                q_rad_w_m2,
            },
            other => other,
        }
    }
}

/// The surroundings of the food for one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Boundary {
    /// The inner face: a one-sided slab's floor. Ignored (symmetry plane) for a two-face slab,
    /// a cylinder and a sphere.
    pub inner: Surface,
    /// The outer face (both faces of a two-face slab).
    pub outer: Surface,
    /// Ambient total pressure [Pa].
    pub p_pa: f64,
}

impl Boundary {
    /// Every face sees `surface`.
    #[must_use]
    pub const fn all(surface: Surface, p_pa: f64) -> Self {
        Self {
            inner: surface,
            outer: surface,
            p_pa,
        }
    }
}

/// Chilton-Colburn mass-transfer coefficient [m/s] for water vapour in air from heat-transfer
/// coefficient `h`: `h_m = h / (rho cp) Le^(-2/3)`, `Le = alpha / D_AB`, with air properties at
/// `t_k` (US Standard Atmosphere 1976 dry air) and `D_AB = 1.87e-10 T^2.072 / (p / 1 atm)`
/// (Marrero and Mason 1972, 280-450 K).
///
/// # Errors
/// The air model refuses the state.
pub fn chilton_colburn_h_m(h_w_m2_k: f64, t_k: f64, p_pa: f64) -> FoodResult<f64> {
    let air = GasState::try_new(&GasSpec::dry_air_ussa1976(), t_k, p_pa)
        .map_err(|e| format!("USSA 1976 dry air at {t_k} K: {e:?}"))?;
    let rho_cp = air.density * air.specific_heat_cp;
    let alpha = air.thermal_conductivity / rho_cp;
    let d_ab = 1.87e-10 * t_k.powf(2.072) / (p_pa / 101_325.0);
    let le = alpha / d_ab;
    Ok(h_w_m2_k / rho_cp * le.powf(-2.0 / 3.0))
}

/// One step of a food load.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodStep {
    /// Heat into the load through its faces [J].
    pub heat_in_j: f64,
    /// The part of [`heat_in_j`](Self::heat_in_j) through the inner face [J]: a one-sided slab's
    /// floor (zero against a symmetry plane).
    pub inner_heat_in_j: f64,
    /// The part of [`heat_in_j`](Self::heat_in_j) through the outer face [J].
    pub outer_heat_in_j: f64,
    /// Enthalpy carried into the load by matter crossing its faces [J] (vapour and gas leaving
    /// count negative; oil taken up counts positive).
    pub stream_enthalpy_in_j: f64,
    /// Water that left the load [kg] (negative when it condensed onto it).
    pub water_out_kg: f64,
    /// Air that steam drove out of the pores, and a dough's carbon dioxide and alcohol [kg].
    pub gas_out_kg: f64,
    /// Oil the load took up [kg].
    pub oil_in_kg: f64,
    /// Water vapour condensed on a headspace's walls this step [kg].
    pub condensed_kg: f64,
    /// Solver mass defect of the step (relative).
    pub mass_defect: f64,
    /// Solver enthalpy defect of the step (relative).
    pub enthalpy_defect: f64,
}

/// Permeability of the ways steam opens through a food that boils in its depth [m^2]: that of the
/// gaps, a tenth of the space, between grains 4 mm across (Kozeny-Carman). Any value this large
/// serves: the steam then leaves at a few kilopascals.
const STEAM_WAYS_M2: f64 = 1.0e-10;

/// A load of food: one representative piece in the porous solver, scaled to the load's mass.
#[derive(Clone)]
pub struct FoodBody {
    solver: PorousSolver1d,
    /// Card's Krischer series fraction until the first accepted immersion.
    /// The configured solver then follows the load through draining and holding.
    immersion_fraction: Option<f64>,
    state: PorousState1d,
    /// Pieces represented by the solver body (the load mass over the body mass).
    scale: f64,
    two_face: bool,
    /// Outer surface of the whole load at its starting size [m^2] (a cylinder's ends not
    /// counted, as the solver does not heat them).
    outer_area_m2: f64,
    /// A piece's drain height [m]: a cylinder's length, a sphere's diameter, a slab face's side
    /// (the square root of its area), each at least the piece's thickness.
    piece_extent_m: f64,
    initial_h2o_kg: f64,
    initial_mass_kg: f64,
    water_out_kg: f64,
    /// Box vapour [kg] while a headspace boundary is in effect.
    headspace_vapor_kg: Option<f64>,
    /// The card's skin on the outer face, if it has one.
    skin: Option<Skin>,
    /// Vapour condensed on box walls so far [kg].
    pub condensate_kg: f64,
    /// Assumptions the material build made.
    pub assumptions: Vec<String>,
}

impl FoodBody {
    /// A load of `mass_kg` of `spec` at uniform `t0_k`.
    ///
    /// # Errors
    /// The material, skin or geometry is refused, or the mass is not positive.
    pub fn new(spec: &FoodSpec, t0_k: f64, mass_kg: f64) -> FoodResult<Self> {
        Self::new_with_surface_cell_m(spec, t0_k, mass_kg, SURFACE_CELL_M)
    }

    /// A load of `mass_kg` of `spec` at uniform `t0_k`, grading the finite-volume grid from
    /// outer cell thickness `surface_cell_m` [m] inward so crust drying and browning resolve
    /// the sub-millimetre surface gradient.
    ///
    /// # Errors
    /// The material, skin, surface cell thickness or geometry is refused, or the mass is not
    /// positive.
    pub fn new_with_surface_cell_m(
        spec: &FoodSpec,
        t0_k: f64,
        mass_kg: f64,
        surface_cell_m: f64,
    ) -> FoodResult<Self> {
        let made = material(&spec.card, spec.family)?;
        Self::of_card(spec, made, t0_k, mass_kg, surface_cell_m)
    }

    /// A load as [`Self::new`] makes it, for heat that boils water in its depth, as microwaves
    /// do. A card's gas permeability is that of a grain or a piece of tissue. A kilowatt's steam
    /// would need 4 bar to pass through 12 mm of the potato's and 60 through the rice's, which
    /// no soft food holds: here the steam's way out has [`STEAM_WAYS_M2`]. Liquid water keeps
    /// the permeability the card gives it.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_vented(spec: &FoodSpec, t0_k: f64, mass_kg: f64) -> FoodResult<Self> {
        let (mut material, mut assumptions) = material(&spec.card, spec.family)?;
        let pores = &mut material.capillary;
        if pores.intrinsic_permeability_m2 < STEAM_WAYS_M2 {
            pores.liquid_permeability_factor *= pores.intrinsic_permeability_m2 / STEAM_WAYS_M2;
            pores.intrinsic_permeability_m2 = STEAM_WAYS_M2;
            assumptions.push(
                "Steam boiled inside the food opens its own ways out and leaves at a few \
                 kilopascals."
                    .to_owned(),
            );
        }
        Self::of_card(spec, (material, assumptions), t0_k, mass_kg, SURFACE_CELL_M)
    }

    /// A load of `spec` whose card gave `material` and the assumptions with it.
    fn of_card(
        spec: &FoodSpec,
        (material, assumptions): (PorousMaterialSpec, Vec<String>),
        t0_k: f64,
        mass_kg: f64,
        surface_cell_m: f64,
    ) -> FoodResult<Self> {
        let mut body = Self::from_material_with_surface_cell_m(
            material,
            spec.geometry,
            spec.n_cells,
            t0_k,
            mass_kg,
            surface_cell_m,
            assumptions,
        )?;
        body.immersion_fraction = Some(spec.card.get("proximate", "krischer_anisotropy")?);
        body.skin = Skin::from_card(&spec.card)?;
        if let Some(skin) = body.skin {
            body.assumptions.push(format!(
                "The outer face carries card {}'s skin: water vapour permeance {:.1e} m/s below \
                 {:.0}-{:.0} C and {:.1e} m/s above, in series with the air film.",
                spec.card.id,
                skin.cold_m_s,
                skin.melt_k.0 - 273.15,
                skin.melt_k.1 - 273.15,
                skin.hot_m_s
            ));
        }
        Ok(body)
    }

    /// A load built from an explicit porous material (tests and benchmark materials).
    ///
    /// # Errors
    /// The solver refuses the material or geometry, or the mass is not positive.
    pub fn from_material(
        material: PorousMaterialSpec,
        geometry: FoodGeometry,
        n_cells: usize,
        t0_k: f64,
        mass_kg: f64,
        assumptions: Vec<String>,
    ) -> FoodResult<Self> {
        Self::from_material_with_surface_cell_m(
            material,
            geometry,
            n_cells,
            t0_k,
            mass_kg,
            SURFACE_CELL_M,
            assumptions,
        )
    }

    fn from_material_with_surface_cell_m(
        material: PorousMaterialSpec,
        geometry: FoodGeometry,
        n_cells: usize,
        t0_k: f64,
        mass_kg: f64,
        surface_cell_m: f64,
        assumptions: Vec<String>,
    ) -> FoodResult<Self> {
        if !(mass_kg.is_finite() && mass_kg > 0.0) {
            return Err(format!("load mass must be positive, got {mass_kg} kg"));
        }
        if !(1..=200).contains(&n_cells) {
            return Err(format!("cells must lie in 1..=200, got {n_cells}"));
        }
        // A piece's outer surface [m^2] and drain height [m].
        let (piece_area_m2, piece_extent_m) = match geometry {
            FoodGeometry::Slab {
                thickness_m,
                area_m2,
                both_faces,
            } => (
                if both_faces { 2.0 * area_m2 } else { area_m2 },
                area_m2.sqrt().max(thickness_m),
            ),
            FoodGeometry::Cylinder { radius_m, length_m } => (
                2.0 * std::f64::consts::PI * radius_m * length_m,
                length_m.max(2.0 * radius_m),
            ),
            FoodGeometry::Sphere { radius_m } => (
                4.0 * std::f64::consts::PI * radius_m * radius_m,
                2.0 * radius_m,
            ),
            // An elongated body lies on its side and a flattened one lies flat, so the drain
            // height is the shorter axis.
            FoodGeometry::Spheroid { radius_m, aspect } => {
                let (a, b) = spheroid_semi_axes(radius_m, aspect);
                (spheroid_surface_m2(radius_m, aspect), 2.0 * a.min(b))
            }
        };
        let (geom, two_face) = match geometry {
            FoodGeometry::Slab {
                thickness_m,
                area_m2,
                both_faces,
            } => (
                Geometry1d::Slab {
                    area_m2,
                    thickness_m: if both_faces {
                        0.5 * thickness_m
                    } else {
                        thickness_m
                    },
                },
                both_faces,
            ),
            FoodGeometry::Cylinder { radius_m, length_m } => {
                (Geometry1d::Cylinder { radius_m, length_m }, false)
            }
            FoodGeometry::Sphere { radius_m } => (Geometry1d::Sphere { radius_m }, false),
            FoodGeometry::Spheroid { radius_m, aspect } => {
                (spheroid_shells(radius_m, aspect)?, false)
            }
        };
        // A one-sided slab works at both faces (the pan below, the air above); a symmetric body
        // only at its outer face.
        let one_sided = matches!(geom, Geometry1d::Slab { .. }) && !two_face;
        let solver = PorousSolver1d::new(
            geom,
            n_cells,
            material,
            StepConfig1d {
                theta: 1.0,
                ..StepConfig1d::default()
            },
        )
        .and_then(|s| {
            s.with_graded_cells(one_sided.then_some(surface_cell_m), Some(surface_cell_m))
        })
        .map_err(|e| format!("porous solver: {e:?}"))?;
        let state = solver
            .initial_uniform_state(t0_k, 0.0)
            .map_err(|e| format!("food initial state at {t0_k} K: {e:?}"))?;
        let piece_kg = if two_face {
            2.0 * state.initial_mass_kg
        } else {
            state.initial_mass_kg
        };
        let initial_h2o_kg = state.total_h2o_kg();
        Ok(Self {
            solver,
            immersion_fraction: None,
            scale: mass_kg / state.initial_mass_kg,
            outer_area_m2: piece_area_m2 * mass_kg / piece_kg,
            piece_extent_m,
            state,
            two_face,
            initial_h2o_kg,
            initial_mass_kg: mass_kg,
            water_out_kg: 0.0,
            headspace_vapor_kg: None,
            skin: None,
            condensate_kg: 0.0,
            assumptions: {
                let mut a = assumptions;
                a.push(format!(
                    "One piece of {:.4} g stands for the load ({:.0} pieces).",
                    piece_kg * 1.0e3,
                    mass_kg / piece_kg
                ));
                a
            },
        })
    }

    /// The load's mass when it went in [kg].
    #[must_use]
    pub const fn initial_mass_kg(&self) -> f64 {
        self.initial_mass_kg
    }

    /// Outer surface of the whole load at its starting size [m^2].
    #[must_use]
    pub const fn outer_area_m2(&self) -> f64 {
        self.outer_area_m2
    }

    /// A piece's drain height [m].
    #[must_use]
    pub const fn piece_extent_m(&self) -> f64 {
        self.piece_extent_m
    }

    /// The solver state of the representative body.
    #[must_use]
    pub const fn state(&self) -> &PorousState1d {
        &self.state
    }

    /// The solver.
    #[must_use]
    pub const fn solver(&self) -> &PorousSolver1d {
        &self.solver
    }

    /// Number of symmetric representative pieces composing this load.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Load enthalpy [J] on the solver's formation datum.
    #[must_use]
    pub fn enthalpy_j(&self) -> f64 {
        self.scale * self.state.total_enthalpy_j()
    }

    /// Temperature of the first cell [K]: the centre of a two-face slab, cylinder or sphere, the
    /// floor of a one-sided slab.
    #[must_use]
    pub fn core_k(&self) -> f64 {
        self.state
            .cells
            .first()
            .map_or(f64::NAN, |c| c.temperature_k)
    }

    /// Temperature of the outer cell [K].
    #[must_use]
    pub fn surface_k(&self) -> f64 {
        self.state
            .cells
            .last()
            .map_or(f64::NAN, |c| c.temperature_k)
    }

    /// Coldest cell [K].
    #[must_use]
    pub fn coldest_k(&self) -> f64 {
        self.state.coldest_temperature_k()
    }

    /// Every cell's temperature [K], centre (or a one-sided slab's floor) first.
    #[must_use]
    pub fn cell_temperatures_k(&self) -> Vec<f64> {
        self.state.cells.iter().map(|c| c.temperature_k).collect()
    }

    /// Warmest cell [K].
    #[must_use]
    pub fn warmest_k(&self) -> f64 {
        self.state
            .cells
            .iter()
            .map(|c| c.temperature_k)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Volume-mean temperature of the representative body [K]: each cell's temperature weighted
    /// by its current volume.
    #[must_use]
    pub fn volume_mean_k(&self) -> f64 {
        let cells = &self.state.cells;
        let total: f64 = cells.iter().map(|c| c.volume_m3).sum();
        cells
            .iter()
            .map(|c| c.volume_m3 * c.temperature_k)
            .sum::<f64>()
            / total
    }

    /// Temperature `fraction` of the way through the body's volume from its first cell [K],
    /// linear between cell centres and flat beyond the end ones: for a slab, the depth from
    /// the first face, so a one-sided slab's mid-depth is `0.5`.
    #[must_use]
    pub fn slab_temperature_at_k(&self, fraction: f64) -> f64 {
        let cells = &self.state.cells;
        let total: f64 = cells.iter().map(|c| c.volume_m3).sum();
        let at = fraction.clamp(0.0, 1.0) * total;
        let mut below = 0.0;
        let mut prev: Option<(f64, f64)> = None;
        for c in cells {
            let centre = below + 0.5 * c.volume_m3;
            if centre >= at {
                return match prev {
                    Some((x0, t0)) if centre > x0 => {
                        t0 + (c.temperature_k - t0) * (at - x0) / (centre - x0)
                    }
                    _ => c.temperature_k,
                };
            }
            prev = Some((centre, c.temperature_k));
            below += c.volume_m3;
        }
        prev.map_or(f64::NAN, |(_, t)| t)
    }

    /// Mass of the load now, with the oil it took up [kg].
    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.scale * self.state.total_mass_kg()
    }

    /// Mass lost (water out less oil in) over the initial mass.
    #[must_use]
    pub fn mass_loss_fraction(&self) -> f64 {
        1.0 - self.scale * self.state.total_mass_kg() / self.initial_mass_kg
    }

    /// Water that has left over the water the load started with.
    #[must_use]
    pub fn water_loss_fraction(&self) -> f64 {
        self.water_out_kg / (self.scale * self.initial_h2o_kg)
    }

    /// Water that has left the load so far [kg].
    #[must_use]
    pub const fn water_out_kg(&self) -> f64 {
        self.water_out_kg
    }

    /// Water held by the load now [kg].
    #[must_use]
    pub fn water_kg(&self) -> f64 {
        self.scale * self.state.total_h2o_kg()
    }

    /// Water the load started with [kg].
    #[must_use]
    pub fn initial_water_kg(&self) -> f64 {
        self.scale * self.initial_h2o_kg
    }

    /// Dry crust depth [mm] (cells below the closure family's crust moisture).
    #[must_use]
    pub fn crust_mm(&self) -> f64 {
        self.solver.crust_thickness_mm(&self.state)
    }

    /// Water vapour in the box air [kg] while the food sits under a headspace.
    #[must_use]
    pub fn headspace_vapour_kg(&self) -> Option<f64> {
        self.headspace_vapor_kg
    }

    /// Condense onto box walls at `wall_k` the headspace vapour above what `volume_m3` of box air
    /// at `air_k` holds at the walls' saturation pressure; returns the kilograms condensed.
    pub fn condense_headspace(&mut self, volume_m3: f64, air_k: f64, wall_k: f64) -> f64 {
        let Some(m_v) = self.headspace_vapor_kg.as_mut() else {
            return 0.0;
        };
        let held_kg =
            saturation_vapor_pressure_water_pa(wall_k) * volume_m3 / (R_VAPOR_J_KG_K * air_k);
        let condensed_kg = (*m_v - held_kg).max(0.0);
        *m_v -= condensed_kg;
        self.condensate_kg += condensed_kg;
        condensed_kg
    }

    /// Water in the outer cell per kilogram of its dry solids.
    #[must_use]
    pub fn surface_moisture_dry_basis(&self) -> f64 {
        self.state.cells.last().map_or(0.0, |c| c.dry_basis_water())
    }

    /// Water activity of the outer cell, from the card's sorption curve.
    #[must_use]
    pub fn surface_water_activity(&self) -> f64 {
        self.state
            .cells
            .last()
            .map_or(0.0, |c| self.solver.cell_water_activity(c))
    }

    /// The outer cell's Gordon-Taylor glass-transition temperature at its water content less
    /// its temperature [K]: positive while the crust is glassy (crisp), negative once water has
    /// made it rubbery (soggy).
    ///
    /// # Errors
    /// A card whose glass-transition parameters the solver refuses.
    pub fn crust_crispness_margin_k(&self) -> FoodResult<f64> {
        self.solver
            .outer_crust_crispness_margin_k(&self.state)
            .map_err(|e| format!("crust crispness: {e:?}"))
    }

    /// Maillard browning extent of the outer cell in [0, 1].
    #[must_use]
    pub fn surface_browning(&self) -> f64 {
        self.state.cells.last().map_or(0.0, |c| c.kinetics.maillard)
    }

    /// Coldest-point USDA FSIS pasteurization integral [s] (lethality at the reference
    /// temperature of the closure family's microbial card).
    #[must_use]
    pub fn coldest_pasteurization_s(&self) -> f64 {
        self.state.coldest_pasteurization_s()
    }

    /// Worst-cell FDA Food Code danger-zone residence (41-135 F) [s].
    #[must_use]
    pub fn danger_zone_s(&self) -> f64 {
        self.state.max_fda_danger_zone_s()
    }

    /// Resolve `surface` into the porous solver's [`FaceFluxMode`] at total pressure `p_pa`
    /// (for a non-headspace surface), applying the food body's skin permeance when present.
    ///
    /// # Errors
    /// Invalid surface humidity, non-finite radiative flux, or out-of-range air properties.
    pub fn resolved_face_mode(&self, surface: Surface, p_pa: f64) -> FoodResult<FaceFluxMode> {
        let mode = self.face(surface, p_pa, 0.0)?;
        Ok(match self.skin {
            Some(skin) => skin.through(mode, self.surface_k()),
            None => mode,
        })
    }

    fn face(&self, surface: Surface, p_pa: f64, vapor_box_pa: f64) -> FoodResult<FaceFluxMode> {
        Ok(match surface {
            Surface::Insulated => FaceFluxMode::Insulated,
            Surface::Oil { t_k, h_w_m2_k } => FaceFluxMode::Convective {
                h_conv_w_m2_k: h_w_m2_k,
                t_ambient_k: t_k,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: p_pa,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: FRY_OIL_FILM_CONDUCTANCE_M_PER_PA_S,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            Surface::Air { t_k, rh, h_w_m2_k } => {
                if !(0.0..=1.0).contains(&rh) {
                    return Err(format!("relative humidity {rh} is not in [0, 1]"));
                }
                FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s: chilton_colburn_h_m(h_w_m2_k, t_k, p_pa)?,
                    p_vapor_ambient_pa: rh * saturation_vapor_pressure_water_pa(t_k),
                    p_ambient_pa: p_pa,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                }
            }
            Surface::AirWithRadiation {
                t_k,
                rh,
                h_conv_w_m2_k,
                h_rad_w_m2_k,
            } => {
                if !(0.0..=1.0).contains(&rh) {
                    return Err(format!("relative humidity {rh} is not in [0, 1]"));
                }
                FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_conv_w_m2_k + h_rad_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s: chilton_colburn_h_m(h_conv_w_m2_k, t_k, p_pa)?,
                    p_vapor_ambient_pa: rh * saturation_vapor_pressure_water_pa(t_k),
                    p_ambient_pa: p_pa,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                }
            }
            Surface::AirWithIrradiance {
                t_k,
                rh,
                h_w_m2_k,
                q_rad_w_m2,
            } => {
                if !(0.0..=1.0).contains(&rh) {
                    return Err(format!("relative humidity {rh} is not in [0, 1]"));
                }
                if !q_rad_w_m2.is_finite() {
                    return Err(format!(
                        "absorbed radiative flux {q_rad_w_m2} must be finite"
                    ));
                }
                FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s: chilton_colburn_h_m(h_w_m2_k, t_k, p_pa)?,
                    p_vapor_ambient_pa: rh * saturation_vapor_pressure_water_pa(t_k),
                    p_ambient_pa: p_pa,
                    surface_oil_film: false,
                    oil_transfer_conductance_m_per_pa_s: 0.0,
                    luikov_mass_transfer: None,
                    q_rad_w_m2,
                }
            }
            Surface::Drain { t_k, rh, h_w_m2_k } => {
                if !(0.0..=1.0).contains(&rh) {
                    return Err(format!("relative humidity {rh} is not in [0, 1]"));
                }
                FaceFluxMode::Convective {
                    h_conv_w_m2_k: h_w_m2_k,
                    t_ambient_k: t_k,
                    h_mass_m_s: chilton_colburn_h_m(h_w_m2_k, t_k, p_pa)?,
                    p_vapor_ambient_pa: rh * saturation_vapor_pressure_water_pa(t_k),
                    p_ambient_pa: p_pa,
                    surface_oil_film: true,
                    oil_transfer_conductance_m_per_pa_s: FRY_OIL_FILM_CONDUCTANCE_M_PER_PA_S,
                    luikov_mass_transfer: None,
                    q_rad_w_m2: 0.0,
                }
            }
            Surface::Steam { t_k, h_w_m2_k } => FaceFluxMode::Convective {
                h_conv_w_m2_k: h_w_m2_k,
                t_ambient_k: t_k,
                h_mass_m_s: chilton_colburn_h_m(h_w_m2_k, t_k, p_pa)?,
                p_vapor_ambient_pa: saturation_vapor_pressure_water_pa(t_k).min(p_pa),
                p_ambient_pa: p_pa,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            Surface::Contact { t_k, h_c_w_m2_k } => FaceFluxMode::Convective {
                h_conv_w_m2_k: h_c_w_m2_k,
                t_ambient_k: t_k,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: p_pa,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            // The fat film opens the face to venting; zero film conductance keeps it out.
            Surface::Griddle { t_k, h_c_w_m2_k } => FaceFluxMode::Convective {
                h_conv_w_m2_k: h_c_w_m2_k,
                t_ambient_k: t_k,
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: p_pa,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
            Surface::Headspace { t_k, h_w_m2_k, .. } => FaceFluxMode::Convective {
                h_conv_w_m2_k: h_w_m2_k,
                t_ambient_k: t_k,
                h_mass_m_s: chilton_colburn_h_m(h_w_m2_k, t_k, p_pa)?,
                p_vapor_ambient_pa: vapor_box_pa,
                p_ambient_pa: p_pa,
                surface_oil_film: false,
                oil_transfer_conductance_m_per_pa_s: 0.0,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        })
    }

    /// For each face open to a headspace, the vapour it moves per pascal of vapour-pressure
    /// difference over `dt_s` [kg/Pa], and the vapour pressure at the face [Pa]: Chilton-Colburn
    /// at the face's film temperature, as the solver exchanges it, over every piece the body
    /// stands for.
    fn headspace_faces(
        &self,
        dt_s: f64,
        boundary: Boundary,
        symmetric: bool,
    ) -> FoodResult<Vec<(f64, f64)>> {
        let geometry = self.solver.geometry();
        let volumes: Vec<f64> = self.state.cells.iter().map(|c| c.volume_m3).collect();
        let r_out = geometry
            .face_coords_from_volumes(&volumes)
            .last()
            .copied()
            .unwrap_or(0.0);
        let inner = if symmetric {
            None
        } else {
            self.state.cells.first()
        };
        let open = [
            (
                boundary.outer,
                self.state.cells.last(),
                geometry.face_area_m2(r_out),
            ),
            (boundary.inner, inner, geometry.face_area_m2(0.0)),
        ];
        let mut faces = Vec::with_capacity(2);
        for (index, (surface, cell, area_m2)) in open.into_iter().enumerate() {
            let (Surface::Headspace { t_k, h_w_m2_k, .. }, Some(cell)) = (surface, cell) else {
                continue;
            };
            let mut h_m = chilton_colburn_h_m(h_w_m2_k, t_k, boundary.p_pa)?;
            // The outer face's skin, in series, as the step applies it.
            if let (0, Some(skin)) = (index, self.skin) {
                h_m = 1.0 / (1.0 / h_m + 1.0 / skin.permeance_m_s(self.surface_k()));
            }
            let t_film = 0.5 * (cell.temperature_k + t_k);
            let g = self.scale * h_m * area_m2 * dt_s / (R_VAPOR_J_KG_K * t_film);
            let p = self.solver.cell_water_activity(cell)
                * saturation_vapor_pressure_water_pa(cell.temperature_k);
            faces.push((g, p));
        }
        Ok(faces)
    }

    /// Advance the load by `dt_s` in `boundary`.
    ///
    /// # Errors
    /// The solver refuses the step, a surface is out of range, or a symmetric body is given a
    /// non-insulated inner face.
    pub fn step(&mut self, dt_s: f64, boundary: Boundary, cx: &Cx<'_>) -> FoodResult<FoodStep> {
        self.step_with_volumetric_heat(dt_s, boundary, None, cx)
    }

    /// Advance the load by `dt_s` in `boundary` with optional per-cell integrated volumetric heat
    /// loads `piece_volumetric_heat_w` [W] on the representative piece (positive into the cell).
    ///
    /// # Errors
    /// The solver refuses the step, a surface is out of range, or a symmetric body is given a
    /// non-insulated inner face.
    pub(crate) fn step_with_volumetric_heat(
        &mut self,
        dt_s: f64,
        boundary: Boundary,
        piece_volumetric_heat_w: Option<&[f64]>,
        cx: &Cx<'_>,
    ) -> FoodResult<FoodStep> {
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(format!("food step must be positive, got {dt_s} s"));
        }
        let symmetric = self.two_face || !matches!(self.solver.geometry(), Geometry1d::Slab { .. });
        let headspace = match boundary.outer {
            Surface::Headspace {
                volume_m3,
                t_k,
                exchanges_per_h,
                outside_t_k,
                outside_rh,
                ..
            } => Some((volume_m3, t_k, exchanges_per_h, outside_t_k, outside_rh)),
            _ => None,
        };
        let mut vapor_box_pa = 0.0;
        let mut headspace_vapor_kg = self.headspace_vapor_kg;
        match headspace {
            Some((volume_m3, t_k, ach, out_t, out_rh)) => {
                if !(volume_m3.is_finite() && volume_m3 > 0.0) {
                    return Err(format!(
                        "headspace volume must be positive, got {volume_m3}"
                    ));
                }
                if !(ach.is_finite() && ach >= 0.0) {
                    return Err(format!("headspace air changes must be >= 0, got {ach}"));
                }
                if !(0.0..=1.0).contains(&out_rh) {
                    return Err(format!(
                        "outside relative humidity {out_rh} is not in [0, 1]"
                    ));
                }
                // Outside air brought to the box temperature keeps its vapour per volume
                // scaled by the temperature ratio (ideal gas at one pressure).
                let outside_kg = out_rh * saturation_vapor_pressure_water_pa(out_t) * volume_m3
                    / (R_VAPOR_J_KG_K * out_t);
                let m_v = *headspace_vapor_kg.get_or_insert(outside_kg);
                // The box's vapour is implicit in its exchange with the food: the faces see the
                // pressure the box holds at the end of the step, m = (m0 + sum g p) / (1 + k sum g),
                // with g what a face moves per pascal over the step, p its vapour pressure and k
                // the box's pascals per kilogram. Taken explicitly, a small box beside a large
                // wet load swings past zero once k g passes 2 (a portion of fries in a clamshell).
                let pa_per_kg = R_VAPOR_J_KG_K * t_k / volume_m3;
                let faces = self.headspace_faces(dt_s, boundary, symmetric)?;
                let g: f64 = faces.iter().map(|&(g, _)| g).sum();
                let gp: f64 = faces.iter().map(|&(g, p)| g * p).sum();
                vapor_box_pa = (m_v + gp) / (1.0 + pa_per_kg * g) * pa_per_kg;
            }
            None => headspace_vapor_kg = None,
        }
        let inner = if symmetric {
            FaceFluxMode::Insulated
        } else {
            self.face(boundary.inner, boundary.p_pa, vapor_box_pa)?
        };
        let outer = self.face(boundary.outer, boundary.p_pa, vapor_box_pa)?;
        let outer = match self.skin {
            Some(skin) => skin.through(outer, self.surface_k()),
            None => outer,
        };
        let oil_before = self.state.total_oil_kg();
        let others_before = self.state.total_mass_kg() - self.state.total_h2o_kg();
        // The symmetry plane of a half slab or radial body never touches oil.
        // Do not switch a scheduled load early, or on a rejected immersion.
        let immersed = matches!(boundary.outer, Surface::Oil { .. })
            || (!symmetric && matches!(boundary.inner, Surface::Oil { .. }));
        let first_dip = if let Some(f) = self.immersion_fraction.filter(|_| immersed) {
            let solver = self
                .solver
                .clone()
                .with_krischer_anisotropy(f)
                .map_err(|e| format!("food card krischer_anisotropy: {e:?}"))?;
            Some((f, solver))
        } else {
            None
        };
        let solver = first_dip.as_ref().map_or(&self.solver, |(_, s)| s);
        let (next, receipt) = solver
            .advance_step(
                &self.state,
                dt_s,
                BoundaryCondition1d { inner, outer },
                piece_volumetric_heat_w,
                cx,
            )
            .map_err(|e| format!("food step: {e:?}"))?;
        self.headspace_vapor_kg = headspace_vapor_kg;
        if let Some((f, solver)) = first_dip {
            self.solver = solver;
            self.immersion_fraction = None;
            self.assumptions.push(format!(
                "The fried load uses the food card's Krischer series fraction {f} for internal conduction."
            ));
        }
        let oil_in = next.total_oil_kg() - oil_before;
        // Water crossed the surface: the boundary mass flux less what everything else in the
        // body gained: the oil that came in, the air that steam drove out of the pores, the
        // gases of a dough. In bread crumb the pore air weighs 1 % of the water. Inside the
        // body water only changes phase, so this equals the inventory change; the test
        // `water_leaving_plus_water_held_is_the_water_at_the_start` holds the two together.
        let others_in = next.total_mass_kg() - next.total_h2o_kg() - others_before;
        let water_in = receipt.boundary_mass_in_kg - others_in;
        let s = self.scale;
        let water_out_kg = -s * water_in;
        self.water_out_kg += water_out_kg;
        let mut condensed_kg = 0.0;
        if let (Some((volume_m3, t_k, ach, out_t, out_rh)), Some(m_v)) =
            (headspace, self.headspace_vapor_kg.as_mut())
        {
            *m_v += water_out_kg;
            let outside_kg = out_rh * saturation_vapor_pressure_water_pa(out_t) * volume_m3
                / (R_VAPOR_J_KG_K * out_t);
            *m_v = outside_kg + (*m_v - outside_kg) * (-ach * dt_s / 3_600.0).exp();
            let saturated_kg =
                saturation_vapor_pressure_water_pa(t_k) * volume_m3 / (R_VAPOR_J_KG_K * t_k);
            if *m_v > saturated_kg {
                condensed_kg = *m_v - saturated_kg;
                *m_v = saturated_kg;
                self.condensate_kg += condensed_kg;
            }
        }
        self.state = next;
        Ok(FoodStep {
            heat_in_j: s * (receipt.outer_heat_in_j + receipt.inner_heat_in_j),
            inner_heat_in_j: s * receipt.inner_heat_in_j,
            outer_heat_in_j: s * receipt.outer_heat_in_j,
            stream_enthalpy_in_j: s * receipt.boundary_stream_enthalpy_in_j,
            water_out_kg,
            gas_out_kg: s * (oil_in - others_in),
            oil_in_kg: s * oil_in,
            condensed_kg,
            mass_defect: receipt.mass_conservation_defect,
            enthalpy_defect: receipt.enthalpy_conservation_defect,
        })
    }
}

/// A food run's samples.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FoodTrace {
    /// Sample times [s].
    pub t_s: Vec<f64>,
    /// First-cell temperature [K] (centre, or a one-sided slab's floor).
    pub core_k: Vec<f64>,
    /// Outer-cell temperature [K].
    pub surface_k: Vec<f64>,
    /// Warmest cell [K].
    pub warmest_k: Vec<f64>,
    /// Coldest cell [K].
    pub coldest_k: Vec<f64>,
    /// Water lost over water at the start.
    pub water_loss_fraction: Vec<f64>,
    /// Crust depth [mm].
    pub crust_mm: Vec<f64>,
    /// Mean heat into the food over the step ending at the sample [W].
    pub heat_in_w: Vec<f64>,
    /// Total heat into the food [J].
    pub heat_in_j: f64,
    /// Total enthalpy carried in by matter crossing the faces [J].
    pub stream_enthalpy_in_j: f64,
    /// Total water out [kg].
    pub water_out_kg: f64,
    /// Total oil taken up [kg].
    pub oil_in_kg: f64,
    /// Vapour condensed on headspace walls [kg].
    pub condensate_kg: f64,
    /// Final surface browning extent.
    pub surface_browning: f64,
    /// Final coldest-point pasteurization integral [s].
    pub pasteurization_s: f64,
    /// Final worst-cell danger-zone residence [s].
    pub danger_zone_s: f64,
    /// Largest solver mass defect of any step.
    pub max_mass_defect: f64,
    /// Largest solver enthalpy defect of any step.
    pub max_enthalpy_defect: f64,
    /// Load enthalpy change over the run [J].
    pub enthalpy_change_j: f64,
    /// Assumptions.
    pub assumptions: Vec<String>,
}

/// Run a load of food through a piecewise-constant boundary schedule `(from_s, boundary)` for
/// `horizon_s` in steps of `dt_s`.
///
/// # Errors
/// The schedule is empty or unordered, or the body refuses a step.
pub fn run_food_body(
    spec: &FoodSpec,
    t0_k: f64,
    mass_kg: f64,
    schedule: &[(f64, Boundary)],
    horizon_s: f64,
    dt_s: f64,
    cx: &Cx<'_>,
) -> FoodResult<FoodTrace> {
    if schedule.is_empty() || schedule[0].0 > 0.0 {
        return Err("the boundary schedule must start at t = 0".to_owned());
    }
    if schedule.windows(2).any(|w| w[1].0 <= w[0].0) {
        return Err("boundary schedule times must increase".to_owned());
    }
    if !(horizon_s.is_finite() && horizon_s > 0.0 && dt_s.is_finite() && dt_s > 0.0) {
        return Err(format!(
            "horizon {horizon_s} s and step {dt_s} s must be positive"
        ));
    }
    let mut body = FoodBody::new(spec, t0_k, mass_kg)?;
    let h0 = body.enthalpy_j();
    let mut trace = FoodTrace::default();
    let mut t = 0.0_f64;
    while t < horizon_s - 1.0e-9 {
        let dt = dt_s.min(horizon_s - t);
        let mut boundary = schedule[0].1;
        for &(from, b) in schedule {
            if t >= from - 1.0e-9 {
                boundary = b;
            }
        }
        let st = body.step(dt, boundary, cx)?;
        t += dt;
        trace.heat_in_j += st.heat_in_j;
        trace.stream_enthalpy_in_j += st.stream_enthalpy_in_j;
        trace.oil_in_kg += st.oil_in_kg;
        trace.max_mass_defect = trace.max_mass_defect.max(st.mass_defect);
        trace.max_enthalpy_defect = trace.max_enthalpy_defect.max(st.enthalpy_defect);
        trace.t_s.push(t);
        trace.core_k.push(body.core_k());
        trace.surface_k.push(body.surface_k());
        trace.warmest_k.push(body.warmest_k());
        trace.coldest_k.push(body.coldest_k());
        trace.water_loss_fraction.push(body.water_loss_fraction());
        trace.crust_mm.push(body.crust_mm());
        trace.heat_in_w.push(st.heat_in_j / dt);
    }
    trace.water_out_kg = body.water_out_kg();
    trace.condensate_kg = body.condensate_kg;
    trace.surface_browning = body.surface_browning();
    trace.pasteurization_s = body.coldest_pasteurization_s();
    trace.danger_zone_s = body.danger_zone_s();
    trace.enthalpy_change_j = body.enthalpy_j() - h0;
    trace.assumptions = body.assumptions;
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_porous::{
        AleDeformationSpec, CapillaryClosureSpec, KineticsPack,
        solver1d::{ConstantThermalOverride, STANDARD_ATMOSPHERE_PA},
    };

    const POTATO: &str =
        include_str!("../../../data/matdb/kitchen-v1/foods/potato-russet-fry-cut/constitutive.tsv");

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        crate::kitchen_appliance::with_cx(2, f)
    }

    #[test]
    fn card_parses_and_refuses_missing_parameters() {
        let card = FoodCard::parse("potato-russet-fry-cut", POTATO).expect("card");
        assert!((card.water_fraction().unwrap() - 0.786).abs() < 1e-12);
        let cut: String = POTATO
            .lines()
            .filter(|l| !l.contains("\tvg_n\t"))
            .collect::<Vec<_>>()
            .join("\n");
        let err = FoodCard::parse("cut", &cut).unwrap_err();
        assert!(err.contains("proximate.vg_n"), "{err}");
        assert!(find_food_card(Path::new("."), "../etc").is_err());
        assert!(ClosureFamily::parse("fish").is_err());
    }

    #[test]
    fn g0_immersed_food_card_mixes_resistances_between_the_wiener_bounds() {
        let mut spec = FoodSpec {
            card: FoodCard::parse("potato-russet-fry-cut", POTATO).unwrap(),
            family: ClosureFamily::PlantTissue,
            geometry: FoodGeometry::Cylinder {
                radius_m: 0.003,
                length_m: 0.075,
            },
            n_cells: 8,
        };
        // Frozen tissue has no added intra-pore evaporation term. Vary only
        // the structural fraction and check its effect through the card path.
        let mut conductivity = |fraction| -> FoodResult<f64> {
            spec.card
                .params
                .insert(("proximate".into(), "krischer_anisotropy".into()), fraction);
            let mut body = FoodBody::new(&spec, 255.0, 0.68)?;
            let oil = Surface::Oil {
                t_k: 450.0,
                h_w_m2_k: 900.0,
            };
            let cell = body.state.cells[0];
            let mut boundary = Boundary::all(oil, STANDARD_ATMOSPHERE_PA);
            boundary.outer = Surface::Insulated;
            with_cx(|cx| body.step(0.1, boundary, cx))?;
            assert!(body.immersion_fraction.is_some(), "inner face is the axis");
            boundary.outer = oil;
            with_cx(|cx| body.step(0.1, boundary, cx))?;
            let k = body.solver.cell_thermal_conductivity_w_m_k(&cell, 255.0);
            let hold = Boundary::all(Surface::Insulated, STANDARD_ATMOSPHERE_PA);
            with_cx(|cx| body.step(0.1, hold, cx))?;
            assert_eq!(body.solver.cell_thermal_conductivity_w_m_k(&cell, 255.0), k);
            Ok(k)
        };
        let parallel = conductivity(0.0).unwrap();
        let series = conductivity(1.0).unwrap();
        let mixed = conductivity(0.25).unwrap();
        assert!(series < mixed && mixed < parallel);
        assert!((1.0 / mixed - 0.75 / parallel - 0.25 / series).abs() < 1e-12);
        for invalid in [-0.01, 1.01, f64::NAN] {
            let err = conductivity(invalid).unwrap_err();
            assert!(err.contains("krischer_anisotropy"), "{err}");
        }
    }

    /// Every card the build carries is its file byte for byte and parses; the list is in id
    /// order (the lookup bisects it); a card that is neither on disk nor in the build is refused
    /// with the list of the cards the build does carry.
    #[test]
    fn embedded_food_cards_are_their_files_byte_for_byte() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut bytes = 0;
        for (i, (id, text)) in EMBEDDED_FOOD_CARDS.iter().enumerate() {
            let path = root
                .join("data/matdb/kitchen-v1/foods")
                .join(id)
                .join("constitutive.tsv");
            let file = std::fs::read_to_string(&path).expect("card file");
            assert_eq!(
                *text,
                file,
                "{id}: the build's copy differs from {}",
                path.display()
            );
            FoodCard::parse(id, text).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(embedded_food_card(id), Some(*text), "{id}");
            if i > 0 {
                assert!(EMBEDDED_FOOD_CARDS[i - 1].0 < *id, "{id} is out of order");
            }
            bytes += text.len();
        }
        println!(
            "case=embedded-food-cards cards={} bytes={bytes}",
            EMBEDDED_FOOD_CARDS.len()
        );
        assert_eq!(embedded_food_card("no-such-food"), None);
        let err = find_food_card(Path::new("."), "no-such-food").unwrap_err();
        assert!(
            err.contains("this build carries only beef-brisket-flat, "),
            "{err}"
        );
    }

    /// Water-like constant-property slab, conduction only.
    fn conduction_material() -> PorousMaterialSpec {
        let mut mat = PorousMaterialSpec::potato_fry().expect("preset");
        mat.proximate = ProximateComposition::new(
            ProximateFractions {
                water: 0.99,
                protein: 0.01,
                fat: 0.0,
                carbohydrate: 0.0,
                fiber: 0.0,
                ash: 0.0,
            },
            0.0,
            273.15,
        )
        .expect("water");
        mat.initial_gas_volume_fraction = 0.01;
        mat.capillary = CapillaryClosureSpec::zero_transport();
        mat.ale = AleDeformationSpec::rigid();
        mat.kinetics = KineticsPack::inert();
        mat.constant_thermal_override = Some(ConstantThermalOverride {
            cp_liquid_j_kg_k: 4_000.0,
            cp_ice_j_kg_k: 2_000.0,
            cp_solid_j_kg_k: 4_000.0,
            k_liquid_w_m_k: 0.6,
            k_ice_w_m_k: 2.2,
            latent_fusion_j_kg: 0.0,
            t_freeze_k: 250.0,
            mushy_delta_t_k: 0.5,
        });
        mat
    }

    /// Centre of a slab of half-thickness L, insulated centre plane, convective face with Biot
    /// number Bi: theta(0, Fo) = sum C_n exp(-zeta_n^2 Fo), zeta tan zeta = Bi, C_n = 4 sin z /
    /// (2 z + sin 2 z) (Incropera eq. 5.39-5.40, all terms to 1e-15).
    fn slab_centre_theta(bi: f64, fo: f64) -> f64 {
        let mut sum = 0.0;
        for n in 0..60 {
            let (mut lo, mut hi) = (
                n as f64 * std::f64::consts::PI,
                (n as f64 + 0.5) * std::f64::consts::PI,
            );
            lo += 1e-12;
            hi -= 1e-12;
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid * mid.tan() < bi {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let z = 0.5 * (lo + hi);
            sum += 4.0 * z.sin() / (2.0 * z + (2.0 * z).sin()) * (-z * z * fo).exp();
        }
        sum
    }

    #[test]
    fn conduction_limit_matches_the_series_solution() {
        let l = 0.01; // half thickness
        let (t0, t_inf, h) = (290.0, 330.0, 120.0);
        let mut body = FoodBody::from_material(
            conduction_material(),
            FoodGeometry::Slab {
                thickness_m: 2.0 * l,
                area_m2: 1.0e-2,
                both_faces: true,
            },
            40,
            t0,
            1.0,
            Vec::new(),
        )
        .expect("body");
        let rho = body.state().initial_mass_kg / body.state().initial_volume_m3;
        let alpha = 0.6 / (rho * 4_000.0);
        let bi = h * l / 0.6;
        let t_end = 0.5 * l * l / alpha;
        let dt = t_end / 400.0;
        with_cx(|cx| {
            let mut t = 0.0;
            while t < t_end - 1e-9 {
                body.step(
                    dt,
                    Boundary::all(
                        Surface::Contact {
                            t_k: t_inf,
                            h_c_w_m2_k: h,
                        },
                        STANDARD_ATMOSPHERE_PA,
                    ),
                    cx,
                )
                .expect("step");
                t += dt;
            }
        });
        let fo = alpha * t_end / (l * l);
        let exact = t_inf + (t0 - t_inf) * slab_centre_theta(bi, fo);
        let err = (body.core_k() - exact).abs() / (t_inf - t0);
        assert!(
            err < 0.01,
            "centre {} K vs series {exact} K (Fo {fo}, Bi {bi}): {err}",
            body.core_k()
        );
    }

    /// A sphere of radius R heated through a face with Bi = hR/k (the face conductance over the
    /// interior's): the mean of theta over the ball r < `r1` (`r1` = 0 is the centre), theta =
    /// sum C_n exp(-z_n^2 Fo) 3 (sin x - x cos x) / x^3 with Fo = alpha t / R^2 and
    /// x = z_n r1 / R, where 1 - z cot z = Bi and C_n = 4 (sin z - z cos z) / (2 z - sin 2 z)
    /// (the classical series for a sphere with a convective face; the ball mean integrates
    /// sin(z r/R)/(z r/R) over the ball). Below x = 1e-3 the ball factor is its Taylor series,
    /// 1 - x^2/10 + x^4/280, where the closed form would lose digits to cancellation.
    fn sphere_ball_theta(bi: f64, fo: f64, r1_over_r: f64) -> f64 {
        let pi = std::f64::consts::PI;
        let mut sum = 0.0;
        for n in 1..=80 {
            let (mut lo, mut hi) = (f64::from(n - 1) * pi + 1e-12, f64::from(n) * pi - 1e-12);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if 1.0 - mid / mid.tan() < bi {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let z = 0.5 * (lo + hi);
            let x = z * r1_over_r;
            let ball = if x < 1e-3 {
                let x2 = x * x;
                1.0 - x2 / 10.0 + x2 * x2 / 280.0
            } else {
                3.0 * (x.sin() - x * x.cos()) / (x * x * x)
            };
            sum += 4.0 * (z.sin() - z * z.cos()) / (2.0 * z - (2.0 * z).sin())
                * (-z * z * fo).exp()
                * ball;
        }
        sum
    }

    /// The dimensionless time Fo = alpha t / R^2 at which the ball mean falls to `theta`.
    fn sphere_fo_at(bi: f64, theta: f64, r1_over_r: f64) -> f64 {
        let (mut lo, mut hi) = (1e-6, 10.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if sphere_ball_theta(bi, mid, r1_over_r) > theta {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }

    /// Steps `body` with every face at `surface` until its first cell reaches `target_k`; the
    /// crossing time [s], interpolated within the step.
    fn first_cell_crossing_s(
        body: &mut FoodBody,
        surface: Surface,
        p_pa: f64,
        dt: f64,
        target_k: f64,
    ) -> f64 {
        with_cx(|cx| {
            let (mut t, mut before) = (0.0, body.core_k());
            while t < 7_200.0 {
                body.step(dt, Boundary::all(surface, p_pa), cx)
                    .expect("step");
                t += dt;
                let now = body.core_k();
                if now >= target_k {
                    return t - dt * (now - target_k) / (now - before);
                }
                before = now;
            }
            panic!("the first cell did not reach {target_k} K in two hours");
        })
    }

    /// The first cell's outer radius over the piece's: the graded cells grow inward from the
    /// 0.25 mm surface cell, so the first cell is a ball, not a point.
    fn first_cell_radius_fraction(body: &FoodBody, radius_m: f64) -> f64 {
        let v = body.solver().initial_cell_volumes();
        let total: f64 = v.iter().sum();
        let sphere = 4.0 / 3.0 * std::f64::consts::PI * radius_m.powi(3);
        assert!(
            (total - sphere).abs() <= 1e-9 * sphere,
            "{total} vs {sphere}"
        );
        (v[0] / total).cbrt()
    }

    /// Thermal diffusivity [m^2/s] the solver itself evaluates for the body's first cell at
    /// `t_k`: k V / C_app (the cell's conductivity over its apparent heat capacity per volume).
    fn solver_alpha(body: &FoodBody, t_k: f64) -> f64 {
        let cell = &body.state().cells[0];
        let solver = body.solver();
        solver.cell_thermal_conductivity_w_m_k(cell, t_k) * cell.volume_m3
            / solver.cell_heat_capacity_j_k(cell, t_k)
    }

    // frankensim-jm0o9.1.12.1's sphere: the oven's yukon potato with its face held at the site's
    // saturation temperature. Inputs only (the F2861 steam heavy-load request's piece radius,
    // start temperature and site pressure); no measured outcome is read.
    const SPHERE_RADIUS_M: f64 = 0.025_061_172_493_451_026;
    const SPHERE_T0_K: f64 = 297.122_222_222_222_2;
    const SPHERE_P_SITE_PA: f64 = 99_559.670_796_832_81;
    const SPHERE_FACE_K: f64 = 372.63;
    const SPHERE_H_C: f64 = 1.0e5;

    /// Steps `body` with its face held at the site's saturation temperature until its first cell
    /// reaches 195 F, and returns that time over the analytic series' time for the mean over the
    /// same ball at diffusivity `alpha`. The true centre's series time is logged beside it.
    fn sphere_ratio(stage: &str, cells: usize, dt: f64, body: &mut FoodBody, alpha: f64) -> f64 {
        let target_k = (195.0 - 32.0) / 1.8 + 273.15;
        let theta = (target_k - SPHERE_FACE_K) / (SPHERE_T0_K - SPHERE_FACE_K);
        let face = Surface::Contact {
            t_k: SPHERE_FACE_K,
            h_c_w_m2_k: SPHERE_H_C,
        };
        // Bi from the solver's conductivity at the run's mean temperature; at Bi of a few
        // thousand the series barely depends on it.
        let k = body.solver().cell_thermal_conductivity_w_m_k(
            &body.state().cells[0],
            0.5 * (SPHERE_T0_K + SPHERE_FACE_K),
        );
        let bi = SPHERE_H_C * SPHERE_RADIUS_M / k;
        let r1 = first_cell_radius_fraction(body, SPHERE_RADIUS_M);
        let t_model = first_cell_crossing_s(body, face, SPHERE_P_SITE_PA, dt, target_k);
        let r2 = SPHERE_RADIUS_M * SPHERE_RADIUS_M;
        let t_ball = sphere_fo_at(bi, theta, r1) * r2 / alpha;
        let t_centre = sphere_fo_at(bi, theta, 0.0) * r2 / alpha;
        let ratio = t_model / t_ball;
        println!(
            "case=fixed-face-sphere stage={stage} cells={cells} dt_s={dt} \
             first_cell_r_mm={:.3} bi={bi:.0} alpha_m2_s={alpha:.6e} t_model={t_model:.1} \
             t_analytic={t_ball:.1} t_analytic_centre={t_centre:.1} ratio={ratio:.5}",
            r1 * SPHERE_RADIUS_M * 1e3
        );
        ratio
    }

    /// Step 1's run: constant properties (the conduction material) on `cells` cells, against the
    /// series at the solver's own alpha (k V / C_app at the start).
    fn constant_sphere_ratio(cells: usize, dt: f64) -> f64 {
        let mut body = FoodBody::from_material(
            conduction_material(),
            FoodGeometry::Sphere {
                radius_m: SPHERE_RADIUS_M,
            },
            cells,
            SPHERE_T0_K,
            1.0,
            Vec::new(),
        )
        .expect("body");
        let alpha = solver_alpha(&body, SPHERE_T0_K);
        sphere_ratio("constant", cells, dt, &mut body, alpha)
    }

    /// The yukon card's sphere as the oven runs it: 12 cells, at the start temperature.
    fn yukon_sphere_body() -> FoodBody {
        let yukon = FoodSpec {
            card: FoodCard::parse(
                "potato-yukon-gold",
                embedded_food_card("potato-yukon-gold").expect("embedded yukon card"),
            )
            .expect("card"),
            family: ClosureFamily::PlantTissue,
            geometry: FoodGeometry::Sphere {
                radius_m: SPHERE_RADIUS_M,
            },
            n_cells: 12,
        };
        FoodBody::new(&yukon, SPHERE_T0_K, 0.068_5).expect("yukon body")
    }

    /// Step 2's run: the yukon card as the oven runs it (12 cells, 1 s), against the series at
    /// alpha averaged over the run's temperatures from the solver's own properties.
    fn potato_sphere_ratio() -> f64 {
        let mut body = yukon_sphere_body();
        let temps: Vec<f64> = (0..=15)
            .map(|i| SPHERE_T0_K + (SPHERE_FACE_K - SPHERE_T0_K) * f64::from(i) / 15.0)
            .collect();
        let alphas: Vec<f64> = temps.iter().map(|&t| solver_alpha(&body, t)).collect();
        let mean = alphas.windows(2).map(|w| 0.5 * (w[0] + w[1])).sum::<f64>() / 15.0;
        println!(
            "case=fixed-face-sphere stage=potato-properties alpha_start={:.6e} alpha_face={:.6e} \
             alpha_mean={mean:.6e}",
            alphas[0], alphas[15]
        );
        sphere_ratio("potato", 12, 1.0, &mut body, mean)
    }

    /// frankensim-jm0o9.1.12.1, step 1 (a solver check): the food solver's first cell against
    /// the analytic series' mean over the same ball, at constant properties. Refined to 192
    /// cells at 0.1 s the solver is within 1 % of the series, and its error falls as the grid is
    /// refined from the oven's 12 cells through 48 to 192. The oven's own resolution is held to
    /// 1 % by the next test. Step 2 (the potato card) is the ignored test after it.
    #[test]
    fn fixed_face_sphere_converges_to_the_analytic_series() {
        let errors: Vec<f64> = [(12, 1.0), (48, 0.25), (192, 0.1)]
            .into_iter()
            .map(|(cells, dt)| (constant_sphere_ratio(cells, dt) - 1.0).abs())
            .collect();
        assert!(errors[2] < 0.01, "step 1 at 192 cells: errors {errors:?}");
        assert!(
            errors[0] > errors[1] && errors[1] > errors[2],
            "step 1 does not converge with the grid: errors {errors:?}"
        );
    }

    /// frankensim-jm0o9.1.12.1, step 1 at the oven's resolution (12 cells, 1 s): within 1 % of
    /// the series. With each node at its cell's face midpoint the oven's graded grid (a 6.6 mm
    /// centre ball) crossed about 4 % late; fs-porous now puts nodes at volume centroids.
    #[test]
    fn fixed_face_sphere_at_the_ovens_resolution_is_within_one_percent() {
        let ratio = constant_sphere_ratio(12, 1.0);
        assert!((ratio - 1.0).abs() < 0.01, "step 1 at 12 cells: {ratio}");
    }

    /// frankensim-jm0o9.1.12.1, step 2 (a constitutive sensitivity): the yukon card's
    /// temperature-dependent properties, within 3 % of the series at the run's averaged alpha.
    /// It misses: the potato reaches the end point about 8.4 % sooner than the series at its
    /// averaged alpha (0.9165 at 12 cells, 0.9159 at 48). Diagnosed by the next test: the solver
    /// is within about 0.2 % of a reference on its own properties, and the gap is the card's
    /// conductivity rising with temperature, which no single averaged alpha reproduces. Kept,
    /// ignored, as the record of what reading the potato at one alpha costs.
    #[test]
    #[ignore = "frankensim-jm0o9.1.12.1: step 2 misses by 8 %, from the card's k(T)"]
    fn fixed_face_potato_sphere_is_within_three_percent() {
        let ratio = potato_sphere_ratio();
        assert!((ratio - 1.0).abs() < 0.03, "step 2: {ratio}");
    }

    /// A sphere's constitutive law for step 2's reference (frankensim-jm0o9.1.12.1), tabulated
    /// every 0.05 K over 285-385 K: volumetric enthalpy e(T) [J/m^3] and conductivity k(T)
    /// [W/(m K)]. Between rows e is linear, so the heat capacity is its slope there.
    struct SphereLaw {
        t_k: Vec<f64>,
        e_j_m3: Vec<f64>,
        k_w_m_k: Vec<f64>,
    }

    impl SphereLaw {
        /// The solver's own law for the body's first cell at its starting composition: its
        /// enthalpy over its volume, and its conductivity.
        fn of_first_cell(body: &FoodBody) -> Self {
            let (cell, solver) = (&body.state().cells[0], body.solver());
            let t_k: Vec<f64> = (0..=2_000).map(|i| 285.0 + 0.05 * f64::from(i)).collect();
            let e_j_m3 = t_k
                .iter()
                .map(|&t| solver.cell_enthalpy_j(cell, t) / cell.volume_m3)
                .collect();
            let k_w_m_k = t_k
                .iter()
                .map(|&t| solver.cell_thermal_conductivity_w_m_k(cell, t))
                .collect();
            Self {
                t_k,
                e_j_m3,
                k_w_m_k,
            }
        }

        /// The row below `t_k` and the fraction of the way to the next.
        fn row(&self, t_k: f64) -> (usize, f64) {
            let last = self.t_k.len() - 1;
            let i = self.t_k.partition_point(|&t| t <= t_k).clamp(1, last) - 1;
            (i, (t_k - self.t_k[i]) / (self.t_k[i + 1] - self.t_k[i]))
        }

        fn e(&self, t_k: f64) -> f64 {
            let (i, f) = self.row(t_k);
            self.e_j_m3[i] + f * (self.e_j_m3[i + 1] - self.e_j_m3[i])
        }

        fn c(&self, t_k: f64) -> f64 {
            let (i, _) = self.row(t_k);
            (self.e_j_m3[i + 1] - self.e_j_m3[i]) / (self.t_k[i + 1] - self.t_k[i])
        }

        fn k(&self, t_k: f64) -> f64 {
            let (i, f) = self.row(t_k);
            self.k_w_m_k[i] + f * (self.k_w_m_k[i + 1] - self.k_w_m_k[i])
        }

        /// The temperature whose enthalpy is `e_j_m3` (e rises with T).
        fn t_of_e(&self, e_j_m3: f64) -> f64 {
            let (mut lo, mut hi) = (self.t_k[0], self.t_k[self.t_k.len() - 1]);
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if self.e(mid) < e_j_m3 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi)
        }

        /// The same law with the conductivity at its mean over `lo_k`-`hi_k` (the rows' mean).
        fn with_mean_k(&self, lo_k: f64, hi_k: f64) -> Self {
            let rows: Vec<f64> = self
                .t_k
                .iter()
                .zip(&self.k_w_m_k)
                .filter(|&(&t, _)| (lo_k..=hi_k).contains(&t))
                .map(|(_, &k)| k)
                .collect();
            let mean =
                rows.iter().sum::<f64>() / f64::from(u32::try_from(rows.len()).expect("rows"));
            Self {
                t_k: self.t_k.clone(),
                e_j_m3: self.e_j_m3.clone(),
                k_w_m_k: vec![mean; self.t_k.len()],
            }
        }

        /// The same law with the heat capacity at its mean over `lo_k`-`hi_k`: the enthalpy
        /// that crosses the range over its width, so the range holds the same heat.
        fn with_mean_c(&self, lo_k: f64, hi_k: f64) -> Self {
            let c = (self.e(hi_k) - self.e(lo_k)) / (hi_k - lo_k);
            let e0 = self.e(lo_k);
            Self {
                t_k: self.t_k.clone(),
                e_j_m3: self.t_k.iter().map(|&t| e0 + c * (t - lo_k)).collect(),
                k_w_m_k: self.k_w_m_k.clone(),
            }
        }
    }

    /// Step 2's reference, independent of fs-porous: the sphere of `SPHERE_RADIUS_M` under
    /// `law`, uniform at `SPHERE_T0_K`, its face held through `SPHERE_H_C` to `SPHERE_FACE_K`
    /// (with the outer half-cell's conduction in series). `cells` equal-width shells, each
    /// carrying its enthalpy; backward Euler with `dt` s steps, each solved by Newton on the
    /// energy residual with a tridiagonal Jacobian (conductances held within the iteration).
    /// Returns when the mean enthalpy over the ball r < `r1_m`, as a temperature, crosses
    /// `target_k` [s], interpolated within the step.
    fn reference_crossing_s(law: &SphereLaw, cells: u32, dt: f64, r1_m: f64, target_k: f64) -> f64 {
        let pi = std::f64::consts::PI;
        let count = usize::try_from(cells).expect("cells");
        let width = SPHERE_RADIUS_M / f64::from(cells);
        let radius_at = |i: usize| width * f64::from(u32::try_from(i).expect("cell index"));
        let shell = |inner: f64, outer: f64| 4.0 / 3.0 * pi * (outer.powi(3) - inner.powi(3));
        let volume: Vec<f64> = (0..count)
            .map(|i| shell(radius_at(i), radius_at(i + 1)))
            .collect();
        // Each cell's volume inside r1: the ball's mean is over these.
        let inside: Vec<f64> = (0..count)
            .map(|i| shell(radius_at(i), radius_at(i + 1).min(r1_m).max(radius_at(i))))
            .collect();
        let inside_total: f64 = inside.iter().sum();
        let ball_k = |temps: &[f64]| {
            let heat: f64 = temps.iter().zip(&inside).map(|(&x, &w)| w * law.e(x)).sum();
            law.t_of_e(heat / inside_total)
        };
        let mut temps = vec![SPHERE_T0_K; count];
        let (mut time, mut before) = (0.0, ball_k(&temps));
        // conductance[i]: through face i [W/K]. Face 0 is the centre (none); face `count` is
        // the surface, through the outer half-cell to the held face.
        let mut conductance = vec![0.0; count + 1];
        let (mut residual, mut lower, mut diag, mut upper) = (
            vec![0.0; count],
            vec![0.0; count],
            vec![0.0; count],
            vec![0.0; count],
        );
        while time < 7_200.0 {
            let e_old: Vec<f64> = temps.iter().map(|&x| law.e(x)).collect();
            let mut converged = false;
            for _ in 0..60 {
                for i in 1..count {
                    let k_face = law.k(0.5 * (temps[i - 1] + temps[i]));
                    conductance[i] = k_face * 4.0 * pi * radius_at(i).powi(2) / width;
                }
                conductance[count] = 4.0 * pi * SPHERE_RADIUS_M.powi(2)
                    / (0.5 * width / law.k(temps[count - 1]) + 1.0 / SPHERE_H_C);
                for i in 0..count {
                    let inner = if i > 0 { temps[i - 1] } else { temps[i] };
                    let outer = if i + 1 < count {
                        temps[i + 1]
                    } else {
                        SPHERE_FACE_K
                    };
                    let flow_in = conductance[i] * (inner - temps[i])
                        + conductance[i + 1] * (outer - temps[i]);
                    residual[i] = volume[i] * (law.e(temps[i]) - e_old[i]) / dt - flow_in;
                    lower[i] = -conductance[i];
                    upper[i] = if i + 1 < count {
                        -conductance[i + 1]
                    } else {
                        0.0
                    };
                    diag[i] =
                        volume[i] * law.c(temps[i]) / dt + conductance[i] + conductance[i + 1];
                }
                // The tridiagonal solve (Thomas) of J delta = -residual.
                let mut delta: Vec<f64> = residual.iter().map(|x| -x).collect();
                let mut sweep = upper.clone();
                sweep[0] /= diag[0];
                delta[0] /= diag[0];
                for i in 1..count {
                    let pivot = diag[i] - lower[i] * sweep[i - 1];
                    sweep[i] /= pivot;
                    delta[i] = (delta[i] - lower[i] * delta[i - 1]) / pivot;
                }
                for i in (0..count - 1).rev() {
                    delta[i] -= sweep[i] * delta[i + 1];
                }
                let worst = delta.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
                for (x, step) in temps.iter_mut().zip(&delta) {
                    *x += step;
                }
                if worst < 1.0e-9 {
                    converged = true;
                    break;
                }
            }
            assert!(
                converged,
                "the reference's Newton did not converge at {time} s"
            );
            time += dt;
            let now = ball_k(&temps);
            if now >= target_k {
                return time - dt * (now - target_k) / (now - before);
            }
            before = now;
        }
        panic!("the reference ball did not reach {target_k} K in two hours");
    }

    /// frankensim-jm0o9.1.12.1, step 2's diagnosis: the potato solver against a reference built
    /// on its own constitutive law (the first cell's enthalpy and conductivity, as the solver
    /// evaluates them, over the run's temperatures), not against a series at one averaged
    /// diffusivity. The reference must first agree with itself within 0.2 % at 200 and 400
    /// cells and two steps; then the solver's 12-cell first cell must cross 195 F within 3 % of
    /// the reference's mean over the same ball. Also logged: the reference over the series at
    /// the averaged diffusivity, the reference with only k or only the heat capacity varying,
    /// and, as a negative control, with both at their run means (a constant-diffusivity law like
    /// the series'), which must fall outside the 3 % band.
    #[test]
    fn fixed_face_potato_sphere_matches_a_reference_on_its_own_properties() {
        let target_k = (195.0 - 32.0) / 1.8 + 273.15;
        let (lo, hi) = (SPHERE_T0_K, SPHERE_FACE_K);
        let mut body = yukon_sphere_body();
        let law = SphereLaw::of_first_cell(&body);
        let r1 = first_cell_radius_fraction(&body, SPHERE_RADIUS_M) * SPHERE_RADIUS_M;
        // The series at the averaged diffusivity, as the ignored step-2 test reads it, from the
        // body before it is stepped.
        let alphas: Vec<f64> = (0..=15)
            .map(|i| solver_alpha(&body, lo + (hi - lo) * f64::from(i) / 15.0))
            .collect();
        let alpha_mean = alphas.windows(2).map(|w| 0.5 * (w[0] + w[1])).sum::<f64>() / 15.0;
        let bi = SPHERE_H_C * SPHERE_RADIUS_M / law.k(0.5 * (lo + hi));
        let theta = (target_k - SPHERE_FACE_K) / (SPHERE_T0_K - SPHERE_FACE_K);
        let t_series =
            sphere_fo_at(bi, theta, r1 / SPHERE_RADIUS_M) * SPHERE_RADIUS_M.powi(2) / alpha_mean;
        let face = Surface::Contact {
            t_k: SPHERE_FACE_K,
            h_c_w_m2_k: SPHERE_H_C,
        };
        let t_model = first_cell_crossing_s(&mut body, face, SPHERE_P_SITE_PA, 1.0, target_k);
        let reference = |law: &SphereLaw, cells: u32, dt: f64| {
            reference_crossing_s(law, cells, dt, r1, target_k)
        };
        let (coarse, fine, fine_half) = (
            reference(&law, 200, 0.2),
            reference(&law, 400, 0.2),
            reference(&law, 400, 0.1),
        );
        let (k_only, c_only, constant) = (
            reference(&law.with_mean_c(lo, hi), 200, 0.2),
            reference(&law.with_mean_k(lo, hi), 200, 0.2),
            reference(&law.with_mean_c(lo, hi).with_mean_k(lo, hi), 200, 0.2),
        );
        let ratio = t_model / fine_half;
        println!(
            "case=fixed-face-sphere stage=potato-reference first_cell_r_mm={:.3} \
             t_model={t_model:.1} t_ref_200={coarse:.2} t_ref_400={fine:.2} \
             t_ref_400_half_dt={fine_half:.2} t_series={t_series:.1} ref_over_series={:.5} \
             model_over_ref={ratio:.5} t_ref_k_only={k_only:.1} t_ref_c_only={c_only:.1} \
             t_ref_constant={constant:.1} model_over_constant={:.5}",
            r1 * 1e3,
            fine_half / t_series,
            t_model / constant
        );
        assert!(
            (coarse / fine_half - 1.0).abs() < 2.0e-3 && (fine / fine_half - 1.0).abs() < 2.0e-3,
            "the reference has not converged: {coarse}, {fine}, {fine_half}"
        );
        assert!(
            (ratio - 1.0).abs() < 0.03,
            "the solver is {ratio} of a reference on its own properties"
        );
        assert!(
            (t_model / constant - 1.0).abs() >= 0.03,
            "a constant-diffusivity law also lands within 3 %: the band does not discriminate"
        );
    }

    /// The volume mean is the cells' volume-weighted mean: the start temperature on a uniform
    /// body, between the coldest and warmest cell once one face is heated, and not the first
    /// cell or the mid-depth reading. It is checked against an independent route to the same
    /// number: one material at constant properties has a heat capacity proportional to volume,
    /// so the volume-weighted mean rises by the heat through the face over the body's heat
    /// capacity. Pore water evaporating into the 1 % gas fraction takes about 1e-4 of the heat,
    /// inside the 1e-3 tolerance.
    #[test]
    fn volume_mean_is_the_volume_weighted_cell_mean() {
        const LOAD_KG: f64 = 1.0;
        let mut body = FoodBody::from_material(
            conduction_material(),
            FoodGeometry::Slab {
                thickness_m: 0.02,
                area_m2: 1.0e-2,
                both_faces: false,
            },
            20,
            290.0,
            LOAD_KG,
            Vec::new(),
        )
        .expect("body");
        assert!((body.volume_mean_k() - 290.0).abs() < 1e-9);
        let heat_in_j = with_cx(|cx| {
            let mut heat_in_j = 0.0;
            for _ in 0..60 {
                let boundary = Boundary {
                    inner: Surface::Contact {
                        t_k: 350.0,
                        h_c_w_m2_k: 500.0,
                    },
                    outer: Surface::Insulated,
                    p_pa: STANDARD_ATMOSPHERE_PA,
                };
                heat_in_j += body.step(5.0, boundary, cx).expect("step").heat_in_j;
            }
            heat_in_j
        });
        let state = body.state();
        // The step's heat is the load's; the solver's cells are one representative body.
        let body_heat_j = heat_in_j * state.initial_mass_kg / LOAD_KG;
        let body_c_j_k: f64 = state
            .cells
            .iter()
            .map(|c| body.solver().cell_heat_capacity_j_k(c, c.temperature_k))
            .sum();
        let rise_from_heat_k = body_heat_j / body_c_j_k;
        let mean = body.volume_mean_k();
        println!(
            "case=volume-mean mean_k={mean:.3} rise_k={:.4} rise_from_heat_k={rise_from_heat_k:.4} \
             first_cell_k={:.3} mid_k={:.3} coldest_k={:.3}",
            mean - 290.0,
            body.core_k(),
            body.slab_temperature_at_k(0.5),
            body.coldest_k()
        );
        assert!(
            ((mean - 290.0) - rise_from_heat_k).abs() < 1e-3 * rise_from_heat_k,
            "volume mean rise {} K against {rise_from_heat_k} K from the heat in",
            mean - 290.0
        );
        assert!(body.coldest_k() < mean && mean < body.core_k());
    }

    fn potato_fry(n: usize) -> FoodSpec {
        FoodSpec {
            card: FoodCard::parse("potato-russet-fry-cut", POTATO).expect("card"),
            family: ClosureFamily::PlantTissue,
            geometry: FoodGeometry::Slab {
                thickness_m: 0.375 * 0.0254,
                area_m2: 0.375 * 0.0254 * 3.0 * 0.0254,
                both_faces: true,
            },
            n_cells: n,
        }
    }

    #[test]
    fn water_leaving_plus_water_held_is_the_water_at_the_start() {
        water_books_close(&potato_fry(10));
        // Four fifths of bread crumb is gas: 1 % of the weight of its water.
        let card = embedded_food_card("bread-white-crumb").expect("embedded");
        water_books_close(&FoodSpec {
            card: FoodCard::parse("bread-white-crumb", card).expect("card"),
            family: ClosureFamily::Dough,
            geometry: FoodGeometry::Slab {
                thickness_m: 0.012,
                area_m2: 0.01,
                both_faces: true,
            },
            n_cells: 10,
        });
    }

    fn water_books_close(spec: &FoodSpec) {
        let mut body = FoodBody::new(spec, 300.0, 0.5).expect("body");
        let w0 = body.initial_water_kg();
        // Kitchen air at 24 C and 50 % RH heated to 450 K: the same vapour at a far lower RH.
        let rh = 0.5 * saturation_vapor_pressure_water_pa(297.15)
            / saturation_vapor_pressure_water_pa(450.0);
        with_cx(|cx| {
            for _ in 0..120 {
                body.step(
                    1.0,
                    Boundary::all(
                        Surface::Air {
                            t_k: 450.0,
                            rh,
                            h_w_m2_k: 40.0,
                        },
                        STANDARD_ATMOSPHERE_PA,
                    ),
                    cx,
                )
                .expect("step");
            }
        });
        assert!(body.water_out_kg() > 0.0, "a hot oven dries it");
        let residual = (body.water_out_kg() + body.water_kg() - w0).abs() / w0;
        assert!(residual < 1e-9, "water books {residual}");
    }

    #[test]
    fn a_frozen_fry_passes_through_the_latent_plateau() {
        let spec = potato_fry(10);
        let t_f = spec.card.get("proximate", "t_f_k").unwrap();
        let trace = with_cx(|cx| {
            run_food_body(
                &spec,
                255.37,
                0.5,
                &[(
                    0.0,
                    Boundary::all(
                        Surface::Air {
                            t_k: 293.15,
                            rh: 0.5,
                            h_w_m2_k: 15.0,
                        },
                        STANDARD_ATMOSPHERE_PA,
                    ),
                )],
                3_600.0,
                4.0,
                cx,
            )
        })
        .expect("thaw");
        let time_in = |lo: f64, hi: f64| {
            trace.core_k.iter().filter(|&&t| t >= lo && t < hi).count() as f64 * 4.0
        };
        let plateau = time_in(t_f - 2.0, t_f + 0.1);
        let below = time_in(t_f - 10.1, t_f - 8.0);
        assert!(
            plateau > 3.0 * below,
            "the core must linger near {t_f} K ({plateau} s) against {below} s for 2 K further down"
        );
    }

    #[test]
    fn heat_into_a_body_in_a_bath_is_its_enthalpy_change() {
        let spec = potato_fry(8);
        let trace = with_cx(|cx| {
            run_food_body(
                &spec,
                278.0,
                0.25,
                &[(
                    0.0,
                    Boundary::all(
                        Surface::Contact {
                            t_k: 330.0,
                            h_c_w_m2_k: 300.0,
                        },
                        STANDARD_ATMOSPHERE_PA,
                    ),
                )],
                240.0,
                1.0,
                cx,
            )
        })
        .expect("bath");
        assert!(trace.heat_in_j > 0.0);
        let residual = (trace.enthalpy_change_j - trace.heat_in_j - trace.stream_enthalpy_in_j)
            .abs()
            / trace.heat_in_j;
        assert!(residual < 1e-9, "flux interface {residual}");
        assert!(
            trace.stream_enthalpy_in_j.abs() < 1e-2 * trace.heat_in_j,
            "contact moves heat, not matter: stream {} J against heat {} J",
            trace.stream_enthalpy_in_j,
            trace.heat_in_j
        );
    }

    #[test]
    fn a_closed_box_saturates_and_condenses() {
        let spec = potato_fry(8);
        let headspace = Surface::Headspace {
            volume_m3: 2.0e-3,
            t_k: 330.0,
            h_w_m2_k: 10.0,
            exchanges_per_h: 0.5,
            outside_t_k: 293.15,
            outside_rh: 0.5,
        };
        let trace = with_cx(|cx| {
            run_food_body(
                &spec,
                360.0,
                0.15,
                &[(0.0, Boundary::all(headspace, STANDARD_ATMOSPHERE_PA))],
                900.0,
                2.0,
                cx,
            )
        })
        .expect("box");
        assert!(trace.water_out_kg > 0.0);
        assert!(
            trace.condensate_kg > 0.0,
            "a hot fry in a small box fogs it"
        );
        assert!(trace.condensate_kg < trace.water_out_kg);
    }

    #[test]
    fn a_small_box_beside_a_large_wet_load_never_runs_out_of_vapour() {
        // Half a kilogram of hot fries in a 0.2 litre box: over a 2 s step their faces move far
        // more than twice the vapour that shifts the box's pressure by their excess, which an
        // explicit exchange cannot hold.
        let spec = potato_fry(8);
        let (box_k, volume_m3, dt) = (300.0, 2.0e-4, 2.0);
        let headspace = Surface::Headspace {
            volume_m3,
            t_k: box_k,
            h_w_m2_k: 20.0,
            exchanges_per_h: 0.0,
            outside_t_k: box_k,
            outside_rh: 0.5,
        };
        let boundary = Boundary::all(headspace, STANDARD_ATMOSPHERE_PA);
        let mut body = FoodBody::new(&spec, 350.0, 0.5).expect("body");
        let k = R_VAPOR_J_KG_K * box_k / volume_m3;
        let g: f64 = body
            .headspace_faces(dt, boundary, true)
            .expect("faces")
            .iter()
            .map(|&(g, _)| g)
            .sum();
        assert!(k * g > 2.0, "an explicitly unstable case: k g = {}", k * g);
        let p_food = saturation_vapor_pressure_water_pa(350.0);
        with_cx(|cx| {
            for _ in 0..150 {
                body.step(dt, boundary, cx).expect("step");
                let m = body.headspace_vapor_kg.expect("box vapour");
                assert!(m >= 0.0, "box vapour {m} kg");
                assert!(
                    m * k <= p_food,
                    "box vapour pressure {} Pa above the food's {p_food} Pa",
                    m * k
                );
            }
        });
    }
}
