//! Abaqus INP and Nastran BDF geometry, thermal, linear static and natural
//! frequency subset import and card census.
//!
//! Beads: `frankensim-extreal-program-f85xj.11.5` (both readers),
//! `frankensim-7wkb2` (the Abaqus reader's heat-transfer subset),
//! `frankensim-xsdyy` (its linear static and `*FREQUENCY` subset) and
//! `frankensim-extreal-program-f85xj.11.8` (the Nastran reader's `SOL 101` and
//! `SOL 103` subset).
//!
//! Provides bounded, hardened parsing of geometry, node/element sets, thermal
//! and isotropic elastic material properties, solid sections, thermal
//! boundary conditions and loads, displacement supports and mechanical loads,
//! and the eigenvalue request of a frequency step from Abaqus / CalculiX .inp
//! and Nastran .bdf / .dat input files.
//! Every card is counted: `supported_cards` holds the cards whose data the
//! reader keeps and `unsupported_cards` the rest; where only part of a card is
//! read, the key of the part that is not read says why (for example
//! `*BOUNDARY (rotation)`), counted once per data line. The readers
//! never claim external execution semantics.
//!
//! The Abaqus reader refuses a number it cannot read instead of putting a
//! default in its place, refuses a node or element number given twice, and
//! compares keywords, set labels, material names and load labels without
//! regard to case, as Abaqus does, storing them in upper case. A keyword is
//! matched whole, so `*NODE PRINT` is an output request and not node data.
//!
//! A deck as Abaqus/CAE writes it, its mesh in a `*PART` placed by an
//! `*INSTANCE` in the `*ASSEMBLY`, is read as one flat model
//! (`frankensim-extreal-program-f85xj.11.12`): each instance's nodes and
//! elements numbered after every one before it, its translation and rotation
//! applied, its part's sets, sections and surfaces named
//! `<instance>.<name>`, and a node or element named through its instance
//! (`PART-1-1.5`) given its number in the model. A load on an element-face
//! `*SURFACE` (`*DSLOAD` P, `*SFILM` F, `*DSFLUX` S) is the face load
//! `*DLOAD` Pn, `*FILM` Fn or `*DFLUX` Sn on each of its faces.
//!
//! The Nastran reader refuses a field it cannot read too. It puts in a blank
//! field only the default Nastran itself gives it, such as zero for a
//! coordinate. It turns the constraint, load and eigenvalue sets that the case
//! control selects into the same conditions the Abaqus reader gives, on sets
//! named for them (`SPC 1`, `PID 2`).

use crate::quarantine::{ImportReceipt, Quarantined};
use crate::{IoError, MAX_ELEMENTS};
use fs_blake3::{ContentHash, DomainHasher};
use std::collections::{BTreeMap, BTreeSet};

/// Extracted FE node.
#[derive(Debug, Clone, PartialEq)]
pub struct FeNode {
    /// Node identifier.
    pub id: u64,
    /// 3D coordinates.
    pub coords: [f64; 3],
}

/// Extracted FE solid/shell element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeElement {
    /// Element identifier.
    pub id: u64,
    /// Element topology type / name (e.g. "C3D4", "DC3D8", "CTETRA").
    pub element_type: String,
    /// Node connectivity list.
    pub node_ids: Vec<u64>,
}

/// Extracted material card.
#[derive(Debug, Clone, PartialEq)]
pub struct FeMaterial {
    /// Material name.
    pub name: String,
    /// Thermal conductivity, in the deck's units. `None` when the card is
    /// absent, or (Abaqus) when it is a temperature table, which the census
    /// then names.
    pub thermal_conductivity: Option<f64>,
    /// Specific heat capacity, in the deck's units.
    pub specific_heat: Option<f64>,
    /// Mass density, in the deck's units.
    pub density: Option<f64>,
    /// Young's modulus of an isotropic `*ELASTIC` card, in the deck's units.
    /// `None` when the card is absent, or when it is a temperature table or
    /// not isotropic, which the census then names.
    pub young_modulus: Option<f64>,
    /// Poisson's ratio of the same card.
    pub poisson_ratio: Option<f64>,
    /// Coefficient of thermal expansion of an isotropic `*EXPANSION` card (Abaqus), in the
    /// deck's units (`frankensim-extreal-program-f85xj.11.10`). `None` when the card is absent,
    /// or when it is a temperature table or not isotropic, which the census then names.
    pub expansion: Option<f64>,
}

/// A temperature at nodes (Abaqus): the initial one of `*INITIAL CONDITIONS, TYPE=TEMPERATURE`,
/// or the one a step's `*TEMPERATURE` gives, in the deck's own units
/// (`frankensim-extreal-program-f85xj.11.10`).
#[derive(Debug, Clone, PartialEq)]
pub struct FeTemperature {
    /// Node number or node-set label.
    pub set_name: String,
    /// Temperature.
    pub temperature: f64,
    /// The initial temperature, not the step's.
    pub initial: bool,
}

/// An Abaqus `*SOLID SECTION`: the material of an element set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeSection {
    /// Element-set label.
    pub element_set: String,
    /// Material name.
    pub material: String,
}

/// Extracted thermal boundary condition or load.
///
/// `set_name` is a node or element number, or a set label, as the deck
/// writes it. Values are in the deck's own units: Abaqus has none, so a
/// temperature field named `_k` holds whatever temperature unit the deck
/// uses. Fluxes count heat flowing INTO the body as positive, as Abaqus does.
#[derive(Debug, Clone, PartialEq)]
pub enum FeBoundaryCondition {
    /// Prescribed temperature (Abaqus `*BOUNDARY` on degree of freedom 11).
    PrescribedTemperature {
        /// Node number or node-set label.
        set_name: String,
        /// Prescribed temperature.
        temperature_k: f64,
    },
    /// Convective film on element faces (Abaqus `*FILM`, label `Fn`).
    ConvectiveFilm {
        /// Element number or element-set label.
        set_name: String,
        /// Face label, `F1` to `F6`.
        face: String,
        /// Film coefficient, power per area and degree.
        h_coeff: f64,
        /// Sink temperature.
        ambient_k: f64,
    },
    /// Heat flux per area into element faces (Abaqus `*DFLUX`, label `Sn`).
    SurfaceFlux {
        /// Element number or element-set label.
        set_name: String,
        /// Face label, `S1` to `S6`.
        face: String,
        /// Flux into the face, power per area.
        flux_w_m2: f64,
    },
    /// Heat generated per volume (Abaqus `*DFLUX`, label `BF`).
    BodyFlux {
        /// Element number or element-set label.
        set_name: String,
        /// Generation, power per volume.
        flux_w_m3: f64,
    },
    /// Heat into nodes (Abaqus `*CFLUX` on degree of freedom 11).
    ConcentratedFlux {
        /// Node number or node-set label.
        set_name: String,
        /// Power into each node.
        flux_w: f64,
    },
}

/// Extracted displacement support or mechanical load (Abaqus).
///
/// `set_name` is a node or element number, or a set label, as the deck
/// writes it, and `dof` is the Abaqus degree of freedom, 1 to 3 for the
/// displacements along x, y and z. Values are in the deck's own units.
#[derive(Debug, Clone, PartialEq)]
pub enum FeMechanicalCondition {
    /// Prescribed displacement (`*BOUNDARY` on degrees of freedom 1 to 3, or
    /// a boundary type such as `ENCASTRE`, which prescribes zero).
    Displacement {
        /// Node number or node-set label.
        set_name: String,
        /// Degree of freedom, 1 to 3.
        dof: u8,
        /// Prescribed displacement.
        value: f64,
    },
    /// Force at each node (`*CLOAD` on degrees of freedom 1 to 3).
    ConcentratedForce {
        /// Node number or node-set label.
        set_name: String,
        /// Degree of freedom, 1 to 3.
        dof: u8,
        /// Force on each node.
        value: f64,
    },
    /// Pressure on element faces (`*DLOAD`, label `Pn`); positive pressure
    /// pushes into the element, as Abaqus has it.
    Pressure {
        /// Element number or element-set label.
        set_name: String,
        /// Face label, `P1` to `P6`.
        face: String,
        /// Pressure, force per area.
        pressure: f64,
    },
    /// Gravity (`*DLOAD`, label `GRAV`): an acceleration of `magnitude` along
    /// `direction`, as the deck gives both.
    Gravity {
        /// Element number or element-set label.
        set_name: String,
        /// Acceleration.
        magnitude: f64,
        /// Direction, as written; Abaqus expects a unit vector.
        direction: [f64; 3],
    },
    /// Force per volume along one axis (`*DLOAD`, labels `BX`, `BY`, `BZ`).
    BodyForce {
        /// Element number or element-set label.
        set_name: String,
        /// Axis, 1 to 3.
        dof: u8,
        /// Force per volume.
        value: f64,
    },
    /// Steady rotation (`*DLOAD`, label `CENTRIF`): an acceleration of
    /// `speed_squared` times the distance from the axis, away from it.
    Centrifugal {
        /// Element number or element-set label.
        set_name: String,
        /// Square of the angular speed, in radians per unit time squared.
        speed_squared: f64,
        /// A point on the axis.
        point: [f64; 3],
        /// Direction of the axis, as written; the decks' programs expect a unit vector.
        axis: [f64; 3],
    },
}

/// The eigenvalue request of a `*FREQUENCY` step: how many modes, and the frequencies of
/// interest in cycles per unit time. A blank field is `None`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeFrequencyStep {
    /// Number of eigenvalues requested.
    pub modes: Option<u64>,
    /// Lowest frequency of interest.
    pub lowest: Option<f64>,
    /// Highest frequency of interest.
    pub highest: Option<f64>,
}

/// Extracted model structure from an INP or BDF file.
#[derive(Debug, Clone, PartialEq)]
pub struct FeModel {
    /// Source dialect ("Abaqus-INP" or "Nastran-BDF").
    pub dialect: String,
    /// Extracted nodes.
    pub nodes: Vec<FeNode>,
    /// Extracted elements.
    pub elements: Vec<FeElement>,
    /// Node sets.
    pub node_sets: BTreeMap<String, Vec<u64>>,
    /// Element sets.
    pub element_sets: BTreeMap<String, Vec<u64>>,
    /// Materials.
    pub materials: Vec<FeMaterial>,
    /// Solid sections (Abaqus), in deck order.
    pub sections: Vec<FeSection>,
    /// Thermal boundary conditions and loads, in deck order.
    pub boundary_conditions: Vec<FeBoundaryCondition>,
    /// Displacement supports and mechanical loads (Abaqus), in deck order.
    pub mechanical: Vec<FeMechanicalCondition>,
    /// The eigenvalue request of the deck's `*FREQUENCY` step (Abaqus), the last if several.
    pub frequency: Option<FeFrequencyStep>,
    /// Initial and step temperatures at nodes (Abaqus), in deck order.
    pub temperatures: Vec<FeTemperature>,
    /// Census of supported card occurrences.
    pub supported_cards: BTreeMap<String, usize>,
    /// Census of unsupported card occurrences.
    pub unsupported_cards: BTreeMap<String, usize>,
}

impl FeModel {
    /// Create a new empty FE model with declared dialect.
    #[must_use]
    pub fn new(dialect: impl Into<String>) -> Self {
        Self {
            dialect: dialect.into(),
            nodes: Vec::new(),
            elements: Vec::new(),
            node_sets: BTreeMap::new(),
            element_sets: BTreeMap::new(),
            materials: Vec::new(),
            sections: Vec::new(),
            boundary_conditions: Vec::new(),
            mechanical: Vec::new(),
            frequency: None,
            temperatures: Vec::new(),
            supported_cards: BTreeMap::new(),
            unsupported_cards: BTreeMap::new(),
        }
    }
}

fn hash_len(hasher: &mut DomainHasher, len: usize) {
    let wire_len = u64::try_from(len).expect("collection length must fit the u64 receipt format");
    hasher.update(&wire_len.to_le_bytes());
}

fn hash_str(hasher: &mut DomainHasher, value: &str) {
    hash_len(hasher, value.len());
    hasher.update(value.as_bytes());
}

fn hash_f64(hasher: &mut DomainHasher, value: f64) {
    hasher.update(&value.to_bits().to_le_bytes());
}

fn hash_optional_f64(hasher: &mut DomainHasher, value: Option<f64>) {
    match value {
        Some(value) => {
            hasher.update(&[1]);
            hash_f64(hasher, value);
        }
        None => hasher.update(&[0]),
    }
}

fn hash_fe_model(domain: &str, model: &FeModel) -> ContentHash {
    let mut hasher = DomainHasher::new(domain);
    hash_str(&mut hasher, &model.dialect);

    hash_len(&mut hasher, model.nodes.len());
    for node in &model.nodes {
        hasher.update(&node.id.to_le_bytes());
        for coordinate in node.coords {
            hash_f64(&mut hasher, coordinate);
        }
    }

    hash_len(&mut hasher, model.elements.len());
    for element in &model.elements {
        hasher.update(&element.id.to_le_bytes());
        hash_str(&mut hasher, &element.element_type);
        hash_len(&mut hasher, element.node_ids.len());
        for node_id in &element.node_ids {
            hasher.update(&node_id.to_le_bytes());
        }
    }

    for sets in [&model.node_sets, &model.element_sets] {
        hash_len(&mut hasher, sets.len());
        for (name, ids) in sets {
            hash_str(&mut hasher, name);
            hash_len(&mut hasher, ids.len());
            for id in ids {
                hasher.update(&id.to_le_bytes());
            }
        }
    }

    hash_len(&mut hasher, model.materials.len());
    for material in &model.materials {
        hash_str(&mut hasher, &material.name);
        hash_optional_f64(&mut hasher, material.thermal_conductivity);
        hash_optional_f64(&mut hasher, material.specific_heat);
        hash_optional_f64(&mut hasher, material.density);
        hash_optional_f64(&mut hasher, material.young_modulus);
        hash_optional_f64(&mut hasher, material.poisson_ratio);
        hash_optional_f64(&mut hasher, material.expansion);
    }

    hash_len(&mut hasher, model.sections.len());
    for section in &model.sections {
        hash_str(&mut hasher, &section.element_set);
        hash_str(&mut hasher, &section.material);
    }

    hash_len(&mut hasher, model.boundary_conditions.len());
    for condition in &model.boundary_conditions {
        match condition {
            FeBoundaryCondition::PrescribedTemperature {
                set_name,
                temperature_k,
            } => {
                hasher.update(&[0]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *temperature_k);
            }
            FeBoundaryCondition::ConvectiveFilm {
                set_name,
                face,
                h_coeff,
                ambient_k,
            } => {
                hasher.update(&[1]);
                hash_str(&mut hasher, set_name);
                hash_str(&mut hasher, face);
                hash_f64(&mut hasher, *h_coeff);
                hash_f64(&mut hasher, *ambient_k);
            }
            FeBoundaryCondition::SurfaceFlux {
                set_name,
                face,
                flux_w_m2,
            } => {
                hasher.update(&[2]);
                hash_str(&mut hasher, set_name);
                hash_str(&mut hasher, face);
                hash_f64(&mut hasher, *flux_w_m2);
            }
            FeBoundaryCondition::BodyFlux {
                set_name,
                flux_w_m3,
            } => {
                hasher.update(&[3]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *flux_w_m3);
            }
            FeBoundaryCondition::ConcentratedFlux { set_name, flux_w } => {
                hasher.update(&[4]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *flux_w);
            }
        }
    }

    hash_len(&mut hasher, model.mechanical.len());
    for condition in &model.mechanical {
        match condition {
            FeMechanicalCondition::Displacement {
                set_name,
                dof,
                value,
            } => {
                hasher.update(&[0, *dof]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *value);
            }
            FeMechanicalCondition::ConcentratedForce {
                set_name,
                dof,
                value,
            } => {
                hasher.update(&[1, *dof]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *value);
            }
            FeMechanicalCondition::Pressure {
                set_name,
                face,
                pressure,
            } => {
                hasher.update(&[2]);
                hash_str(&mut hasher, set_name);
                hash_str(&mut hasher, face);
                hash_f64(&mut hasher, *pressure);
            }
            FeMechanicalCondition::Gravity {
                set_name,
                magnitude,
                direction,
            } => {
                hasher.update(&[3]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *magnitude);
                for component in direction {
                    hash_f64(&mut hasher, *component);
                }
            }
            FeMechanicalCondition::BodyForce {
                set_name,
                dof,
                value,
            } => {
                hasher.update(&[4, *dof]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *value);
            }
            FeMechanicalCondition::Centrifugal {
                set_name,
                speed_squared,
                point,
                axis,
            } => {
                hasher.update(&[5]);
                hash_str(&mut hasher, set_name);
                hash_f64(&mut hasher, *speed_squared);
                for component in point.iter().chain(axis) {
                    hash_f64(&mut hasher, *component);
                }
            }
        }
    }

    match model.frequency {
        Some(step) => {
            hasher.update(&[1]);
            match step.modes {
                Some(modes) => {
                    hasher.update(&[1]);
                    hasher.update(&modes.to_le_bytes());
                }
                None => hasher.update(&[0]),
            }
            hash_optional_f64(&mut hasher, step.lowest);
            hash_optional_f64(&mut hasher, step.highest);
        }
        None => hasher.update(&[0]),
    }

    hash_len(&mut hasher, model.temperatures.len());
    for temperature in &model.temperatures {
        hasher.update(&[u8::from(temperature.initial)]);
        hash_str(&mut hasher, &temperature.set_name);
        hash_f64(&mut hasher, temperature.temperature);
    }

    for cards in [&model.supported_cards, &model.unsupported_cards] {
        hash_len(&mut hasher, cards.len());
        for (name, count) in cards {
            hash_str(&mut hasher, name);
            hash_len(&mut hasher, *count);
        }
    }

    hasher.finalize()
}

/// Verifiable cryptographic receipt for an admitted INP or BDF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InpBdfReceipt {
    /// Dialect name.
    pub dialect: String,
    /// Extracted node count.
    pub node_count: usize,
    /// Extracted element count.
    pub element_count: usize,
    /// Material count.
    pub material_count: usize,
    /// Supported card count.
    pub supported_card_count: usize,
    /// Unsupported card count.
    pub unsupported_card_count: usize,
    /// Content hash of the extracted model.
    pub content_hash: ContentHash,
}

/// Keywords that belong to the `*MATERIAL` above them. Any other keyword
/// ends the material.
const MATERIAL_OPTIONS: [&str; 9] = [
    "CONDUCTIVITY",
    "SPECIFIC HEAT",
    "DENSITY",
    "ELASTIC",
    "EXPANSION",
    "PLASTIC",
    "LATENT HEAT",
    "DAMPING",
    "HYPERELASTIC",
];

/// An Abaqus keyword line: the keyword in upper case with single spaces, and
/// its parameters, keys in upper case and values as written.
struct Keyword {
    name: String,
    params: Vec<(String, String)>,
}

impl Keyword {
    fn parse(line: &str) -> Keyword {
        let mut parts = line.trim_start_matches('*').split(',');
        let name = words(parts.next().unwrap_or(""));
        let params = parts
            .filter(|part| !part.trim().is_empty())
            .map(|part| match part.split_once('=') {
                Some((key, value)) => (words(key), value.trim().to_owned()),
                None => (words(part), String::new()),
            })
            .collect();
        Keyword { name, params }
    }

    /// The value of a parameter, upper case.
    fn label(&self, key: &str) -> Option<String> {
        self.params
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| words(value))
    }

    fn has(&self, key: &str) -> bool {
        self.params.iter().any(|(name, _)| name == key)
    }

    /// The first parameter not in `known`, as the census names it.
    fn unknown(&self, known: &[&str]) -> Option<String> {
        self.params
            .iter()
            .find(|(name, _)| !known.contains(&name.as_str()))
            .map(|(name, value)| {
                if value.is_empty() {
                    format!("*{}, {name}", self.name)
                } else {
                    format!("*{}, {name}={}", self.name, words(value))
                }
            })
    }
}

/// Upper case, with each run of white space as one space.
fn words(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_uppercase()
}

fn count(cards: &mut BTreeMap<String, usize>, card: impl Into<String>) {
    *cards.entry(card.into()).or_insert(0) += 1;
}

fn malformed(at: usize, what: impl Into<String>) -> IoError {
    IoError::Malformed {
        at,
        what: what.into(),
    }
}

/// A real number of field `what` on line `at`. Fortran `D` exponents are read.
fn real(field: &str, at: usize, what: &str) -> Result<f64, IoError> {
    let text = field.trim().replace(['D', 'd'], "E");
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(malformed(
            at,
            format!("{what}: `{}` is not a finite number", field.trim()),
        )),
    }
}

/// A node, element or degree-of-freedom number of field `what` on line `at`.
fn whole(field: &str, at: usize, what: &str) -> Result<u64, IoError> {
    field
        .trim()
        .parse::<u64>()
        .map_err(|_| malformed(at, format!("{what}: `{}` is not a number", field.trim())))
}

/// The comma-separated fields of a data line, trimmed.
fn fields(line: &str) -> Vec<&str> {
    line.split(',').map(str::trim).collect()
}

/// The field at `index`, or the error that names it as missing.
fn field<'a>(parts: &[&'a str], index: usize, at: usize, what: &str) -> Result<&'a str, IoError> {
    parts
        .get(index)
        .copied()
        .filter(|part| !part.is_empty())
        .ok_or_else(|| malformed(at, format!("{what} is missing")))
}

/// The face label `prefix1` .. `prefix6`, upper case.
fn face_label(label: &str, prefix: char) -> bool {
    let mut chars = label.chars();
    chars.next() == Some(prefix)
        && matches!(chars.next(), Some('1'..='6'))
        && chars.next().is_none()
}

/// What the data lines after the current keyword line hold.
enum Block {
    /// Lines the reader does not keep; the keyword is counted.
    Skip,
    Node {
        set: Option<String>,
    },
    Element {
        kind: String,
        set: Option<String>,
    },
    /// Members of a node set; with `instance`, numbers and set names of that instance.
    NodeSet {
        name: String,
        generate: bool,
        instance: Option<String>,
    },
    ElementSet {
        name: String,
        generate: bool,
        instance: Option<String>,
    },
    /// The translation and rotation lines of an `*INSTANCE`.
    Instance,
    /// The faces of an element-based `*SURFACE`.
    Surface {
        name: String,
    },
    /// `*DSLOAD`, `*SFILM` or `*DSFLUX`: a load on every face of a surface.
    SurfaceLoad {
        card: String,
    },
    Conductivity {
        lines: usize,
    },
    SpecificHeat,
    Density,
    Elastic {
        lines: usize,
    },
    Expansion {
        lines: usize,
    },
    /// Node temperatures: initial ones, or a step's.
    Temperature {
        initial: bool,
    },
    Boundary,
    Film,
    Dflux,
    Cflux,
    Cload,
    Dload,
    /// The one data line of `*FREQUENCY`. The subspace eigensolver puts the
    /// highest frequency of interest where the others put the lowest.
    Frequency {
        lines: usize,
        subspace: bool,
    },
}

impl Block {
    /// The kind of condition its data lines give, when they give one that a later card with
    /// OP=NEW would take away.
    fn condition(&self) -> Option<&'static str> {
        match self {
            Block::Boundary => Some("BOUNDARY"),
            Block::Temperature { initial: false } => Some("TEMPERATURE"),
            Block::Film => Some("FILM"),
            Block::Dflux => Some("DFLUX"),
            Block::Cflux => Some("CFLUX"),
            Block::Cload => Some("CLOAD"),
            Block::Dload => Some("DLOAD"),
            Block::SurfaceLoad { card } => Some(family(card)),
            _ => None,
        }
    }
}

/// The card whose OP=NEW takes a condition of `card` away: a load on a surface counts with the
/// loads on element faces, since the decks' programs differ on whether one removes the other.
fn family(card: &str) -> &'static str {
    match card {
        "TEMPERATURE" => "TEMPERATURE",
        "FILM" | "SFILM" => "FILM",
        "DFLUX" | "DSFLUX" => "DFLUX",
        "CFLUX" => "CFLUX",
        "CLOAD" => "CLOAD",
        "DLOAD" | "DSLOAD" => "DLOAD",
        _ => "BOUNDARY",
    }
}

/// The keywords a `*PART` or an `*INSTANCE` may hold: its mesh, sets, sections and surfaces.
/// Supports, loads, materials and steps belong to the model.
const IN_PART: [&str; 8] = [
    "NODE",
    "ELEMENT",
    "NSET",
    "ELSET",
    "SOLID SECTION",
    "SURFACE",
    "END PART",
    "END INSTANCE",
];

/// An element-based surface: element numbers or element sets, each with the number of one of
/// its faces, `S1` to `S6` as the deck names them.
#[derive(Clone, Default)]
struct Surface {
    faces: Vec<(String, u8)>,
    /// Why its faces are not all known, when they are not.
    left_out: Option<&'static str>,
}

/// What a part, or an instance of one, defines, numbered and named as the deck writes them
/// inside it.
#[derive(Clone, Default)]
struct Body {
    nodes: Vec<FeNode>,
    elements: Vec<FeElement>,
    node_sets: BTreeMap<String, Vec<u64>>,
    element_sets: BTreeMap<String, Vec<u64>>,
    sections: Vec<FeSection>,
    surfaces: BTreeMap<String, Surface>,
    node_ids: BTreeSet<u64>,
    element_ids: BTreeSet<u64>,
}

/// What a scope is: a part, or an instance of one with its translation and rotation lines. An
/// instance with a parameter the reader does not take is read and not placed.
enum Within {
    Part,
    Instance { motion: Vec<Vec<f64>>, placed: bool },
}

/// A `*PART` or `*INSTANCE` the reader is inside: its name, the line it begins on, and what the
/// model held outside it.
struct Scope {
    name: String,
    at: usize,
    outside: Body,
    within: Within,
}

impl Scope {
    fn keyword(&self) -> &'static str {
        match self.within {
            Within::Part => "PART",
            Within::Instance { .. } => "INSTANCE",
        }
    }
}

/// The state of one pass over an Abaqus deck.
struct AbaqusReader {
    model: FeModel,
    block: Block,
    material: Option<FeMaterial>,
    /// An element whose line ended with a comma: its first line and fields.
    element: Option<(usize, Vec<String>)>,
    node_ids: BTreeSet<u64>,
    element_ids: BTreeSet<u64>,
    /// The surfaces of the model, or of the part or instance being read.
    surfaces: BTreeMap<String, Surface>,
    parts: BTreeMap<String, Body>,
    /// Each placed instance's shift: what it adds to its part's node and element numbers.
    instances: BTreeMap<String, [u64; 2]>,
    scope: Option<Scope>,
    /// A `*DLOAD` GRAV with no element set, which loads every element.
    gravity_on_all: bool,
    /// The kinds of condition ([`family`]) with a data line so far, and those whose cards in
    /// this step began with OP=NEW.
    conditions: BTreeSet<&'static str>,
    renewed: BTreeSet<&'static str>,
}

/// The translation and then the rotation an instance's lines give its nodes.
struct Motion {
    translation: Option<[f64; 3]>,
    /// A point on the axis, the axis as a unit vector, and the cosine and sine of the angle.
    rotation: Option<([f64; 3], [f64; 3], f64, f64)>,
}

impl Motion {
    /// The first line translates; the second turns by its seventh value, in degrees, about the
    /// axis from its first point to its second, right-handed. Translation comes first, as the
    /// Abaqus keyword reference for `*INSTANCE` states. A blank value is zero.
    fn of(lines: &[Vec<f64>], instance: &str, at: usize) -> Result<Motion, IoError> {
        let value = |line: &[f64], index: usize| line.get(index).copied().unwrap_or(0.0);
        let translation = match lines.first() {
            Some(line) if line.len() > 3 => {
                return Err(malformed(
                    at,
                    format!("the translation of instance {instance} has more than three values"),
                ));
            }
            Some(line) => Some(std::array::from_fn(|c| value(line, c))),
            None => None,
        };
        let rotation = match lines.get(1) {
            Some(line) if line.len() > 7 => {
                return Err(malformed(
                    at,
                    format!("the rotation of instance {instance} has more than seven values"),
                ));
            }
            Some(line) => {
                let a: [f64; 3] = std::array::from_fn(|c| value(line, c));
                let axis: [f64; 3] = std::array::from_fn(|c| value(line, c + 3) - a[c]);
                let length = axis.iter().map(|c| c * c).sum::<f64>().sqrt();
                if length == 0.0 || !length.is_finite() {
                    return Err(malformed(
                        at,
                        format!("instance {instance} turns about an axis from a point to itself"),
                    ));
                }
                let angle = value(line, 6).to_radians();
                Some((a, axis.map(|c| c / length), angle.cos(), angle.sin()))
            }
            None => None,
        };
        Ok(Motion {
            translation,
            rotation,
        })
    }

    /// Rodrigues' formula about the axis through `a` along the unit vector `k`.
    fn apply(&self, point: [f64; 3]) -> [f64; 3] {
        let moved = match self.translation {
            Some(t) => std::array::from_fn(|c| point[c] + t[c]),
            None => point,
        };
        let Some((a, k, cos, sin)) = self.rotation else {
            return moved;
        };
        let v: [f64; 3] = std::array::from_fn(|c| moved[c] - a[c]);
        let along = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
        let cross = [
            k[1] * v[2] - k[2] * v[1],
            k[2] * v[0] - k[0] * v[2],
            k[0] * v[1] - k[1] * v[0],
        ];
        std::array::from_fn(|c| a[c] + v[c] * cos + cross[c] * sin + k[c] * along * (1.0 - cos))
    }
}

/// `id` plus an instance's `shift`, or the error that says it cannot be numbered.
fn shifted(id: u64, shift: u64, at: usize) -> Result<u64, IoError> {
    id.checked_add(shift).ok_or_else(|| {
        malformed(
            at,
            format!("number {id} cannot be placed after the {shift} before its instance"),
        )
    })
}

impl AbaqusReader {
    fn supported(&mut self, card: &str) {
        count(&mut self.model.supported_cards, card);
    }

    fn unsupported(&mut self, card: impl Into<String>) {
        count(&mut self.model.unsupported_cards, card);
    }

    /// Count `card`, or the first parameter outside `known`, which then
    /// leaves the card unread.
    fn admit(&mut self, keyword: &Keyword, known: &[&str]) -> bool {
        if let Some(card) = keyword.unknown(known) {
            self.unsupported(card);
            return false;
        }
        self.supported(&format!("*{}", keyword.name));
        true
    }

    /// Exchange the nodes, elements, sets, sections and surfaces the reader holds with `body`.
    fn exchange(&mut self, body: &mut Body) {
        std::mem::swap(&mut self.model.nodes, &mut body.nodes);
        std::mem::swap(&mut self.model.elements, &mut body.elements);
        std::mem::swap(&mut self.model.node_sets, &mut body.node_sets);
        std::mem::swap(&mut self.model.element_sets, &mut body.element_sets);
        std::mem::swap(&mut self.model.sections, &mut body.sections);
        std::mem::swap(&mut self.surfaces, &mut body.surfaces);
        std::mem::swap(&mut self.node_ids, &mut body.node_ids);
        std::mem::swap(&mut self.element_ids, &mut body.element_ids);
    }

    /// Read what follows into `body`, a part's definitions so far, until its `*END`.
    fn enter(&mut self, name: String, at: usize, body: Body, within: Within) {
        let mut outside = body;
        self.exchange(&mut outside);
        self.scope = Some(Scope {
            name,
            at,
            outside,
            within,
        });
    }

    /// Close a scope: keep a part's definitions for its instances, or place an instance.
    fn leave(&mut self, scope: Scope) -> Result<(), IoError> {
        let Scope {
            name,
            at,
            mut outside,
            within,
        } = scope;
        self.exchange(&mut outside);
        match within {
            Within::Part => {
                self.parts.insert(name, outside);
                Ok(())
            }
            Within::Instance { motion, placed } if placed => self.place(name, outside, &motion, at),
            Within::Instance { .. } => Ok(()),
        }
    }

    /// Put an instance in the model: its nodes translated and then turned by its lines, its
    /// nodes and elements numbered after every one before it (its part's number plus the largest
    /// before, so the first instance of a deck keeps its part's numbers), and its sets, sections
    /// and surfaces named `<instance>.<name>`.
    fn place(
        &mut self,
        name: String,
        body: Body,
        motion: &[Vec<f64>],
        at: usize,
    ) -> Result<(), IoError> {
        let shift = [
            self.node_ids.last().copied().unwrap_or(0),
            self.element_ids.last().copied().unwrap_or(0),
        ];
        let motion = Motion::of(motion, &name, at)?;
        if self.model.nodes.len() + body.nodes.len() > MAX_ELEMENTS
            || self.model.elements.len() + body.elements.len() > MAX_ELEMENTS
        {
            return Err(IoError::ResourceBound {
                what: format!("more than {MAX_ELEMENTS} nodes or elements with instance {name}"),
            });
        }
        for node in body.nodes {
            let id = shifted(node.id, shift[0], at)?;
            if !self.node_ids.insert(id) {
                return Err(malformed(at, format!("node {id} is defined twice")));
            }
            self.model.nodes.push(FeNode {
                id,
                coords: motion.apply(node.coords),
            });
        }
        for element in body.elements {
            let id = shifted(element.id, shift[1], at)?;
            if !self.element_ids.insert(id) {
                return Err(malformed(at, format!("element {id} is defined twice")));
            }
            let node_ids = element
                .node_ids
                .iter()
                .map(|node| shifted(*node, shift[0], at))
                .collect::<Result<Vec<_>, _>>()?;
            self.model.elements.push(FeElement {
                id,
                element_type: element.element_type,
                node_ids,
            });
        }
        let named = |set: &str| format!("{name}.{set}");
        for (sets, theirs, which) in [
            (&mut self.model.node_sets, body.node_sets, 0),
            (&mut self.model.element_sets, body.element_sets, 1),
        ] {
            for (set, members) in theirs {
                let members = members
                    .into_iter()
                    .map(|member| shifted(member, shift[which], at))
                    .collect::<Result<Vec<_>, _>>()?;
                sets.insert(named(&set), members);
            }
        }
        for section in body.sections {
            self.model.sections.push(FeSection {
                element_set: named(&section.element_set),
                material: section.material,
            });
        }
        for (surface, Surface { faces, left_out }) in body.surfaces {
            let faces = faces
                .into_iter()
                .map(|(target, face)| match target.parse::<u64>() {
                    Ok(id) => Ok((shifted(id, shift[1], at)?.to_string(), face)),
                    Err(_) => Ok((named(&target), face)),
                })
                .collect::<Result<Vec<_>, IoError>>()?;
            self.surfaces
                .insert(named(&surface), Surface { faces, left_out });
        }
        self.instances.insert(name, shift);
        Ok(())
    }

    /// The number the model gives a node, or an element, named through its instance
    /// (`PART-1-1.5`).
    fn through_instance(&self, name: &str, element: bool) -> Option<u64> {
        let (instance, local) = name.split_once('.')?;
        let shift = self.instances.get(instance)?[usize::from(element)];
        local.parse::<u64>().ok()?.checked_add(shift)
    }

    /// A node or element named through its instance as the model numbers it; any other name
    /// as it is.
    fn resolve(&self, name: String, element: bool) -> String {
        self.through_instance(&name, element)
            .map_or(name, |id| id.to_string())
    }

    /// Whether this card's OP takes away conditions given above it. OP=NEW takes away none when
    /// the deck gave none of its kind before, or when the step's cards of its kind began with
    /// OP=NEW: PrePoMax opens each kind with one such card, Abaqus/CAE marks every card with it.
    fn removes_earlier(&mut self, keyword: &Keyword) -> bool {
        let kind = family(&keyword.name);
        match keyword.label("OP").as_deref() {
            None | Some("MOD") => false,
            Some("NEW") if self.renewed.contains(kind) || !self.conditions.contains(kind) => {
                self.renewed.insert(kind);
                false
            }
            Some(_) => true,
        }
    }

    fn keyword(&mut self, line: &str, at: usize) -> Result<(), IoError> {
        if self.element.is_some() {
            return Err(malformed(
                at,
                "the element above ends with a comma, but a keyword follows instead of its remaining nodes",
            ));
        }
        let keyword = Keyword::parse(line);
        if !MATERIAL_OPTIONS.contains(&keyword.name.as_str())
            && let Some(done) = self.material.take()
        {
            self.model.materials.push(done);
        }
        if let Some(scope) = &self.scope {
            let (inside, name) = (scope.keyword(), scope.name.clone());
            if ["PART", "INSTANCE", "ASSEMBLY"].contains(&keyword.name.as_str()) {
                return Err(malformed(
                    at,
                    format!(
                        "*{} begins inside *{inside} {name}, which has no *END {inside} above it",
                        keyword.name
                    ),
                ));
            }
            if !IN_PART.contains(&keyword.name.as_str()) {
                let within = if inside == "PART" {
                    "in a part"
                } else {
                    "in an instance"
                };
                self.unsupported(format!("*{} ({within})", keyword.name));
                self.block = Block::Skip;
                return Ok(());
            }
        }
        self.block = match keyword.name.as_str() {
            "NODE" if self.admit(&keyword, &["NSET"]) => {
                let set = keyword.label("NSET");
                if let Some(name) = &set {
                    self.model.node_sets.entry(name.clone()).or_default();
                }
                Block::Node { set }
            }
            "ELEMENT" if self.admit(&keyword, &["TYPE", "ELSET"]) => {
                let kind = keyword
                    .label("TYPE")
                    .filter(|kind| !kind.is_empty())
                    .ok_or_else(|| malformed(at, "*ELEMENT does not say TYPE="))?;
                let set = keyword.label("ELSET");
                if let Some(name) = &set {
                    self.model.element_sets.entry(name.clone()).or_default();
                }
                Block::Element { kind, set }
            }
            "NSET" | "ELSET" => {
                let key = keyword.name.clone();
                if self.admit(
                    &keyword,
                    &[key.as_str(), "GENERATE", "INSTANCE", "INTERNAL", "UNSORTED"],
                ) {
                    let name = keyword
                        .label(&key)
                        .filter(|name| !name.is_empty())
                        .ok_or_else(|| malformed(at, format!("*{key} does not say {key}=")))?;
                    let generate = keyword.has("GENERATE");
                    let instance = keyword.label("INSTANCE");
                    if let Some(instance) = &instance
                        && !self.instances.contains_key(instance)
                    {
                        return Err(malformed(
                            at,
                            format!("*{key}, INSTANCE={instance} names no *INSTANCE above it"),
                        ));
                    }
                    if key == "NSET" {
                        self.model.node_sets.entry(name.clone()).or_default();
                        Block::NodeSet {
                            name,
                            generate,
                            instance,
                        }
                    } else {
                        self.model.element_sets.entry(name.clone()).or_default();
                        Block::ElementSet {
                            name,
                            generate,
                            instance,
                        }
                    }
                } else {
                    Block::Skip
                }
            }
            "MATERIAL" => {
                // Its other parameters do not bear on conduction.
                self.supported("*MATERIAL");
                let name = keyword
                    .label("NAME")
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| malformed(at, "*MATERIAL does not say NAME="))?;
                if self.model.materials.iter().any(|known| known.name == name) {
                    return Err(malformed(at, format!("material {name} is defined twice")));
                }
                self.material = Some(FeMaterial {
                    name,
                    thermal_conductivity: None,
                    specific_heat: None,
                    density: None,
                    young_modulus: None,
                    poisson_ratio: None,
                    expansion: None,
                });
                Block::Skip
            }
            "ELASTIC" => {
                if self.material.is_none() {
                    return Err(malformed(at, "*ELASTIC is not under a *MATERIAL"));
                }
                let kind = keyword.label("TYPE");
                if kind
                    .as_deref()
                    .is_some_and(|kind| kind != "ISO" && kind != "ISOTROPIC")
                {
                    self.unsupported(format!("*ELASTIC, TYPE={}", kind.unwrap_or_default()));
                    Block::Skip
                } else if self.admit(&keyword, &["TYPE"]) {
                    Block::Elastic { lines: 0 }
                } else {
                    Block::Skip
                }
            }
            "EXPANSION" => {
                if self.material.is_none() {
                    return Err(malformed(at, "*EXPANSION is not under a *MATERIAL"));
                }
                // ZERO is the temperature a coefficient that varies with temperature is measured
                // from; a constant one gives the strain alpha (T - T0) whatever it is.
                let kind = keyword.label("TYPE");
                if kind.as_deref().is_some_and(|kind| kind != "ISO") {
                    self.unsupported(format!("*EXPANSION, TYPE={}", kind.unwrap_or_default()));
                    Block::Skip
                } else if self.admit(&keyword, &["TYPE", "ZERO"]) {
                    Block::Expansion { lines: 0 }
                } else {
                    Block::Skip
                }
            }
            "INITIAL CONDITIONS" => match keyword.label("TYPE") {
                Some(kind) if kind == "TEMPERATURE" => {
                    if self.admit(&keyword, &["TYPE"]) {
                        Block::Temperature { initial: true }
                    } else {
                        Block::Skip
                    }
                }
                Some(kind) => {
                    self.unsupported(format!("*INITIAL CONDITIONS, TYPE={kind}"));
                    Block::Skip
                }
                None => {
                    self.unsupported("*INITIAL CONDITIONS");
                    Block::Skip
                }
            },
            "TEMPERATURE" => {
                if self.removes_earlier(&keyword) {
                    self.unsupported("*TEMPERATURE, OP=NEW");
                    Block::Skip
                } else if self.admit(&keyword, &["OP"]) {
                    Block::Temperature { initial: false }
                } else {
                    Block::Skip
                }
            }
            "CONDUCTIVITY" | "SPECIFIC HEAT" | "DENSITY" => {
                if self.material.is_none() {
                    return Err(malformed(
                        at,
                        format!("*{} is not under a *MATERIAL", keyword.name),
                    ));
                }
                let isotropic = keyword.label("TYPE").is_none_or(|kind| kind == "ISO");
                if keyword.name == "CONDUCTIVITY" && !isotropic {
                    self.unsupported(format!(
                        "*CONDUCTIVITY, TYPE={}",
                        keyword.label("TYPE").unwrap_or_default()
                    ));
                    Block::Skip
                } else if !self.admit(&keyword, &["TYPE"]) {
                    Block::Skip
                } else {
                    match keyword.name.as_str() {
                        "CONDUCTIVITY" => Block::Conductivity { lines: 0 },
                        "SPECIFIC HEAT" => Block::SpecificHeat,
                        _ => Block::Density,
                    }
                }
            }
            "SOLID SECTION" if self.admit(&keyword, &["ELSET", "MATERIAL", "ORIENTATION"]) => {
                let element_set = keyword.label("ELSET").filter(|name| !name.is_empty());
                let material = keyword.label("MATERIAL").filter(|name| !name.is_empty());
                let (Some(element_set), Some(material)) = (element_set, material) else {
                    return Err(malformed(at, "*SOLID SECTION needs ELSET= and MATERIAL="));
                };
                self.model.sections.push(FeSection {
                    element_set,
                    material,
                });
                Block::Skip
            }
            "BOUNDARY" => {
                if self.removes_earlier(&keyword) {
                    self.unsupported("*BOUNDARY, OP=NEW");
                    Block::Skip
                } else if keyword
                    .label("TYPE")
                    .is_some_and(|kind| kind != "DISPLACEMENT")
                {
                    self.unsupported(format!(
                        "*BOUNDARY, TYPE={}",
                        keyword.label("TYPE").unwrap_or_default()
                    ));
                    Block::Skip
                } else if self.admit(&keyword, &["OP", "TYPE"]) {
                    Block::Boundary
                } else {
                    Block::Skip
                }
            }
            "FILM" | "DFLUX" | "CFLUX" | "CLOAD" | "DLOAD" => {
                if self.removes_earlier(&keyword) {
                    self.unsupported(format!("*{}, OP=NEW", keyword.name));
                    Block::Skip
                } else if self.admit(&keyword, &["OP"]) {
                    match keyword.name.as_str() {
                        "FILM" => Block::Film,
                        "DFLUX" => Block::Dflux,
                        "CFLUX" => Block::Cflux,
                        "CLOAD" => Block::Cload,
                        _ => Block::Dload,
                    }
                } else {
                    Block::Skip
                }
            }
            "STEP" | "END STEP" => {
                self.supported(&format!("*{}", keyword.name));
                if keyword.name == "STEP" {
                    self.renewed.clear();
                }
                // NLGEOM with no value, or with any value but NO, asks for
                // large displacements; a linear static solve cannot honour it.
                if keyword.name == "STEP"
                    && keyword.label("NLGEOM").is_some_and(|value| value != "NO")
                {
                    self.supported("*STEP, NLGEOM");
                }
                Block::Skip
            }
            "STATIC" => {
                // These choose time increments, which a linear step does not
                // have; RIKS and the like are counted under their own name.
                // Either way its data line, the increments, is not kept.
                self.admit(&keyword, &["DIRECT", "SOLVER", "TIME RESET", "TOTAL TIME"]);
                Block::Skip
            }
            "FREQUENCY" => {
                // The eigensolver, the scaling of the mode shapes and the
                // storage of the matrices do not change the eigenvalues.
                if self.admit(
                    &keyword,
                    &["EIGENSOLVER", "NORMALIZATION", "SOLVER", "STORAGE"],
                ) {
                    self.model.frequency = Some(FeFrequencyStep {
                        modes: None,
                        lowest: None,
                        highest: None,
                    });
                    Block::Frequency {
                        lines: 0,
                        subspace: keyword.label("EIGENSOLVER").as_deref() == Some("SUBSPACE"),
                    }
                } else {
                    Block::Skip
                }
            }
            "HEAT TRANSFER" => {
                if keyword.has("STEADY STATE") {
                    self.supported("*HEAT TRANSFER, STEADY STATE");
                } else {
                    self.unsupported("*HEAT TRANSFER (transient)");
                }
                Block::Skip
            }
            // CalculiX's uncoupled step solves the temperatures first and the displacements after;
            // Abaqus and CalculiX solve both together in a coupled one.
            "COUPLED TEMPERATURE-DISPLACEMENT" | "UNCOUPLED TEMPERATURE-DISPLACEMENT" => {
                if keyword.has("STEADY STATE") {
                    self.supported(&format!("*{}, STEADY STATE", keyword.name));
                } else {
                    self.unsupported(&format!("*{} (transient)", keyword.name));
                }
                Block::Skip
            }
            "PART" => {
                let name = keyword
                    .label("NAME")
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| malformed(at, "*PART does not say NAME="))?;
                if self.parts.contains_key(&name) {
                    return Err(malformed(at, format!("part {name} is defined twice")));
                }
                self.admit(&keyword, &["NAME"]);
                self.enter(name, at, Body::default(), Within::Part);
                Block::Skip
            }
            "INSTANCE" => {
                let name = keyword.label("NAME").filter(|name| !name.is_empty());
                let part = keyword.label("PART").filter(|part| !part.is_empty());
                let (Some(name), Some(part)) = (name, part) else {
                    return Err(malformed(at, "*INSTANCE needs NAME= and PART="));
                };
                if self.instances.contains_key(&name) {
                    return Err(malformed(at, format!("instance {name} is defined twice")));
                }
                let body = self.parts.get(&part).cloned().ok_or_else(|| {
                    malformed(
                        at,
                        format!("*INSTANCE {name} names part {part}, which no *PART above defines"),
                    )
                })?;
                let placed = self.admit(&keyword, &["NAME", "PART"]);
                self.enter(
                    name,
                    at,
                    body,
                    Within::Instance {
                        motion: Vec::new(),
                        placed,
                    },
                );
                Block::Instance
            }
            "END PART" | "END INSTANCE" => {
                let kind = &keyword.name[4..];
                match self.scope.take() {
                    Some(scope) if scope.keyword() == kind => self.leave(scope)?,
                    other => {
                        self.scope = other;
                        return Err(malformed(
                            at,
                            format!("*{} without a *{kind} above it", keyword.name),
                        ));
                    }
                }
                self.supported(&format!("*{}", keyword.name));
                Block::Skip
            }
            // An assembly holds the instances and the sets and surfaces made of them; what it
            // holds is read as the model's.
            "ASSEMBLY" | "END ASSEMBLY" => {
                self.admit(&keyword, &["NAME"]);
                Block::Skip
            }
            "SURFACE" => {
                let name = keyword
                    .label("NAME")
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| malformed(at, "*SURFACE does not say NAME="))?;
                if self.surfaces.contains_key(&name) {
                    return Err(malformed(at, format!("surface {name} is defined twice")));
                }
                let mut left_out = match keyword.label("TYPE").as_deref() {
                    None | Some("ELEMENT") => None,
                    Some("NODE") => Some("a node-based surface"),
                    Some(_) => Some("a surface that is not made of element faces"),
                };
                if !self.admit(&keyword, &["NAME", "TYPE", "INTERNAL"]) {
                    left_out = left_out.or(Some("a surface with a parameter not read"));
                }
                self.surfaces.insert(
                    name.clone(),
                    Surface {
                        faces: Vec::new(),
                        left_out,
                    },
                );
                Block::Surface { name }
            }
            "DSLOAD" | "SFILM" | "DSFLUX" => {
                if self.removes_earlier(&keyword) {
                    self.unsupported(format!("*{}, OP=NEW", keyword.name));
                    Block::Skip
                } else if self.admit(&keyword, &["OP"]) {
                    Block::SurfaceLoad {
                        card: keyword.name.clone(),
                    }
                } else {
                    Block::Skip
                }
            }
            // An unknown keyword, or a known one with a parameter the reader
            // does not take: `admit` has already counted the latter.
            name => {
                if !["NODE", "ELEMENT", "SOLID SECTION"].contains(&name) {
                    self.unsupported(format!("*{name}"));
                }
                Block::Skip
            }
        };
        Ok(())
    }

    /// Read one data line into the block it belongs to.
    fn data(&mut self, line: &str, at: usize) -> Result<(), IoError> {
        let mut block = std::mem::replace(&mut self.block, Block::Skip);
        self.conditions.extend(block.condition());
        let read = self.read(&mut block, line, at);
        self.block = block;
        read
    }

    #[allow(clippy::too_many_lines)]
    fn read(&mut self, block: &mut Block, line: &str, at: usize) -> Result<(), IoError> {
        match block {
            Block::Skip => {}
            Block::Node { set } => {
                let parts = fields(line);
                let id = whole(field(&parts, 0, at, "node number")?, at, "node number")?;
                let mut coords = [0.0; 3];
                // Abaqus reads an omitted coordinate as zero.
                for (axis, coordinate) in coords.iter_mut().enumerate() {
                    if let Some(text) = parts.get(axis + 1).filter(|text| !text.is_empty()) {
                        *coordinate =
                            real(text, at, &format!("node {id} coordinate {}", axis + 1))?;
                    }
                }
                if !self.node_ids.insert(id) {
                    return Err(malformed(at, format!("node {id} is defined twice")));
                }
                if self.model.nodes.len() >= MAX_ELEMENTS {
                    return Err(IoError::ResourceBound {
                        what: format!("more than {MAX_ELEMENTS} nodes"),
                    });
                }
                self.model.nodes.push(FeNode { id, coords });
                if let Some(name) = set {
                    self.model
                        .node_sets
                        .entry(name.clone())
                        .or_default()
                        .push(id);
                }
            }
            Block::Element { kind, set } => {
                let (first, mut parts) = self.element.take().unwrap_or((at, Vec::new()));
                let continued = line.ends_with(',');
                parts.extend(
                    fields(line)
                        .into_iter()
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned),
                );
                if continued {
                    self.element = Some((first, parts));
                    return Ok(());
                }
                let id = whole(&parts[0], first, "element number")?;
                let node_ids = parts[1..]
                    .iter()
                    .map(|part| whole(part, first, &format!("element {id} node")))
                    .collect::<Result<Vec<_>, _>>()?;
                if node_ids.is_empty() {
                    return Err(malformed(first, format!("element {id} has no nodes")));
                }
                if !self.element_ids.insert(id) {
                    return Err(malformed(first, format!("element {id} is defined twice")));
                }
                if self.model.elements.len() >= MAX_ELEMENTS {
                    return Err(IoError::ResourceBound {
                        what: format!("more than {MAX_ELEMENTS} elements"),
                    });
                }
                self.model.elements.push(FeElement {
                    id,
                    element_type: kind.clone(),
                    node_ids,
                });
                if let Some(name) = set {
                    self.model
                        .element_sets
                        .entry(name.clone())
                        .or_default()
                        .push(id);
                }
            }
            Block::NodeSet {
                name,
                generate,
                instance,
            } => {
                let members = self.members(line, at, true, *generate, instance.as_deref())?;
                self.model
                    .node_sets
                    .entry(name.clone())
                    .or_default()
                    .extend(members);
            }
            Block::ElementSet {
                name,
                generate,
                instance,
            } => {
                let members = self.members(line, at, false, *generate, instance.as_deref())?;
                self.model
                    .element_sets
                    .entry(name.clone())
                    .or_default()
                    .extend(members);
            }
            Block::Instance => {
                let Some(Scope {
                    name,
                    within: Within::Instance { motion, .. },
                    ..
                }) = self.scope.as_mut()
                else {
                    return Ok(());
                };
                let values = fields(line)
                    .iter()
                    .enumerate()
                    .map(|(index, text)| {
                        if text.is_empty() {
                            Ok(0.0)
                        } else {
                            real(
                                text,
                                at,
                                &format!("instance {name} motion value {}", index + 1),
                            )
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                motion.push(values);
                if motion.len() > 2 {
                    return Err(malformed(
                        at,
                        format!(
                            "*INSTANCE {name} has more than two lines of translation and rotation"
                        ),
                    ));
                }
            }
            Block::Surface { name } => {
                if self
                    .surfaces
                    .get(name.as_str())
                    .is_none_or(|surface| surface.left_out.is_some())
                {
                    return Ok(());
                }
                let parts = fields(line);
                let target = words(field(&parts, 0, at, "*SURFACE element or set")?);
                let target = self.resolve(target, true);
                let face = parts.get(1).map(|face| words(face)).unwrap_or_default();
                let Some(surface) = self.surfaces.get_mut(name.as_str()) else {
                    return Ok(());
                };
                if face_label(&face, 'S') {
                    surface.faces.push((target, face.as_bytes()[1] - b'0'));
                } else if face.is_empty() {
                    surface.left_out = Some("a surface whose faces are not named");
                } else {
                    surface.left_out = Some("faces other than S1 to S6");
                }
            }
            Block::SurfaceLoad { card } => {
                let parts = fields(line);
                let name = words(field(&parts, 0, at, &format!("*{card} surface"))?);
                let label = words(field(&parts, 1, at, &format!("*{card} label"))?);
                let Some(surface) = self.surfaces.get(&name) else {
                    return Err(malformed(
                        at,
                        format!("*{card} names surface {name}, which no *SURFACE above defines"),
                    ));
                };
                let faces = surface.faces.clone();
                let left_out = surface
                    .left_out
                    .or_else(|| faces.is_empty().then_some("a surface without faces"));
                let (expected, prefix) = match card.as_str() {
                    "DSLOAD" => ("P", 'P'),
                    "SFILM" => ("F", 'F'),
                    _ => ("S", 'S'),
                };
                if label != expected {
                    self.unsupported(format!("*{card}, {label}"));
                    return Ok(());
                }
                if let Some(why) = left_out {
                    self.unsupported(format!("*{card} (on {why})"));
                    return Ok(());
                }
                let number = |index: usize, what: &str| -> Result<f64, IoError> {
                    real(field(&parts, index, at, what)?, at, what)
                };
                // Each face carries the load *DLOAD Pn, *FILM Fn or *DFLUX Sn gives it.
                if card.as_str() == "DSLOAD" {
                    let pressure = number(2, "*DSLOAD pressure")?;
                    for (set_name, face) in faces {
                        self.model.mechanical.push(FeMechanicalCondition::Pressure {
                            set_name,
                            face: format!("{prefix}{face}"),
                            pressure,
                        });
                    }
                } else if card.as_str() == "SFILM" {
                    let ambient_k = number(2, "*SFILM sink temperature")?;
                    let h_coeff = number(3, "*SFILM film coefficient")?;
                    for (set_name, face) in faces {
                        self.model
                            .boundary_conditions
                            .push(FeBoundaryCondition::ConvectiveFilm {
                                set_name,
                                face: format!("{prefix}{face}"),
                                h_coeff,
                                ambient_k,
                            });
                    }
                } else {
                    let flux_w_m2 = number(2, "*DSFLUX magnitude")?;
                    for (set_name, face) in faces {
                        self.model
                            .boundary_conditions
                            .push(FeBoundaryCondition::SurfaceFlux {
                                set_name,
                                face: format!("{prefix}{face}"),
                                flux_w_m2,
                            });
                    }
                }
            }
            Block::Conductivity { lines } => {
                *lines += 1;
                let value = real(
                    field(&fields(line), 0, at, "conductivity")?,
                    at,
                    "conductivity",
                )?;
                let table = *lines == 2;
                if let Some(material) = self.material.as_mut() {
                    material.thermal_conductivity = (*lines == 1).then_some(value);
                }
                if table {
                    self.unsupported("*CONDUCTIVITY (temperature table)");
                }
            }
            Block::SpecificHeat | Block::Density => {
                let density = matches!(block, Block::Density);
                let what = if density { "density" } else { "specific heat" };
                let value = real(field(&fields(line), 0, at, what)?, at, what)?;
                if let Some(material) = self.material.as_mut() {
                    if density {
                        material.density = Some(value);
                    } else {
                        material.specific_heat = Some(value);
                    }
                }
            }
            Block::Elastic { lines } => {
                *lines += 1;
                let parts = fields(line);
                let modulus = real(
                    field(&parts, 0, at, "Young's modulus")?,
                    at,
                    "Young's modulus",
                )?;
                let ratio = real(
                    field(&parts, 1, at, "Poisson's ratio")?,
                    at,
                    "Poisson's ratio",
                )?;
                let first = *lines == 1;
                if let Some(material) = self.material.as_mut() {
                    material.young_modulus = first.then_some(modulus);
                    material.poisson_ratio = first.then_some(ratio);
                }
                if *lines == 2 {
                    self.unsupported("*ELASTIC (temperature table)");
                }
            }
            Block::Expansion { lines } => {
                *lines += 1;
                let parts = fields(line);
                let what = "coefficient of thermal expansion";
                let alpha = real(field(&parts, 0, at, what)?, at, what)?;
                if let Some(material) = self.material.as_mut() {
                    material.expansion = (*lines == 1).then_some(alpha);
                }
                if *lines == 2 {
                    self.unsupported("*EXPANSION (temperature table)");
                }
            }
            Block::Temperature { initial } => {
                let card = if *initial {
                    "*INITIAL CONDITIONS"
                } else {
                    "*TEMPERATURE"
                };
                let parts = fields(line);
                let target = words(field(&parts, 0, at, &format!("{card} node or set"))?);
                let target = self.resolve(target, false);
                let what = format!("{card} temperature");
                let temperature = real(field(&parts, 1, at, &what)?, at, &what)?;
                // Further values are temperatures through the section of a beam or a shell.
                if parts.iter().skip(2).any(|part| !part.is_empty()) {
                    self.unsupported(format!("{card} (values through a section)"));
                } else {
                    self.model.temperatures.push(FeTemperature {
                        set_name: target,
                        temperature,
                        initial: *initial,
                    });
                }
            }
            Block::Boundary => {
                let parts = fields(line);
                let target = words(field(&parts, 0, at, "*BOUNDARY node or set")?);
                let target = self.resolve(target, false);
                let first = field(&parts, 1, at, "*BOUNDARY degree of freedom")?;
                // A word here is a boundary type, which holds its degrees of
                // freedom at zero.
                let Ok(first) = first.parse::<u64>() else {
                    let dofs: &[u8] = match words(first).as_str() {
                        "ENCASTRE" => &[1, 2, 3, 4, 5, 6],
                        "PINNED" => &[1, 2, 3],
                        "XSYMM" => &[1, 5, 6],
                        "YSYMM" => &[2, 4, 6],
                        "ZSYMM" => &[3, 4, 5],
                        other => {
                            self.unsupported(format!("*BOUNDARY, {other}"));
                            return Ok(());
                        }
                    };
                    self.displacements(&target, dofs.iter().copied(), 0.0);
                    return Ok(());
                };
                let last = match parts.get(2).filter(|text| !text.is_empty()) {
                    Some(text) => whole(text, at, "*BOUNDARY last degree of freedom")?,
                    None => first,
                };
                if last < first {
                    return Err(malformed(
                        at,
                        format!("*BOUNDARY degrees of freedom {first} to {last} run backwards"),
                    ));
                }
                // Abaqus reads an omitted magnitude as zero.
                let value = match parts.get(3).filter(|text| !text.is_empty()) {
                    Some(text) => real(text, at, "*BOUNDARY magnitude")?,
                    None => 0.0,
                };
                if (first..=last).contains(&11) {
                    self.model.boundary_conditions.push(
                        FeBoundaryCondition::PrescribedTemperature {
                            set_name: target.clone(),
                            temperature_k: value,
                        },
                    );
                }
                self.displacements(
                    &target,
                    (first.max(1)..=last.min(6)).filter_map(|dof| u8::try_from(dof).ok()),
                    value,
                );
                if (first..=last).any(|dof| (7..=10).contains(&dof) || dof > 11) {
                    self.unsupported("*BOUNDARY (not displacement or temperature)");
                }
            }
            Block::Film => {
                let parts = fields(line);
                let set_name = words(field(&parts, 0, at, "*FILM element or set")?);
                let set_name = self.resolve(set_name, true);
                let face = words(field(&parts, 1, at, "*FILM label")?);
                if !face_label(&face, 'F') {
                    self.unsupported(format!("*FILM, {face}"));
                    return Ok(());
                }
                let ambient_k = real(
                    field(&parts, 2, at, "*FILM sink temperature")?,
                    at,
                    "*FILM sink temperature",
                )?;
                let h_coeff = real(
                    field(&parts, 3, at, "*FILM film coefficient")?,
                    at,
                    "*FILM film coefficient",
                )?;
                self.model
                    .boundary_conditions
                    .push(FeBoundaryCondition::ConvectiveFilm {
                        set_name,
                        face,
                        h_coeff,
                        ambient_k,
                    });
            }
            Block::Dflux => {
                let parts = fields(line);
                let set_name = words(field(&parts, 0, at, "*DFLUX element or set")?);
                let set_name = self.resolve(set_name, true);
                let label = words(field(&parts, 1, at, "*DFLUX label")?);
                let body = label == "BF";
                if !body && !face_label(&label, 'S') {
                    self.unsupported(format!("*DFLUX, {label}"));
                    return Ok(());
                }
                let value = real(
                    field(&parts, 2, at, "*DFLUX magnitude")?,
                    at,
                    "*DFLUX magnitude",
                )?;
                self.model.boundary_conditions.push(if body {
                    FeBoundaryCondition::BodyFlux {
                        set_name,
                        flux_w_m3: value,
                    }
                } else {
                    FeBoundaryCondition::SurfaceFlux {
                        set_name,
                        face: label,
                        flux_w_m2: value,
                    }
                });
            }
            Block::Cflux => {
                let parts = fields(line);
                let set_name = words(field(&parts, 0, at, "*CFLUX node or set")?);
                let set_name = self.resolve(set_name, false);
                let dof = whole(
                    field(&parts, 1, at, "*CFLUX degree of freedom")?,
                    at,
                    "*CFLUX degree of freedom",
                )?;
                if dof != 11 {
                    self.unsupported("*CFLUX (not degree of freedom 11)");
                    return Ok(());
                }
                let flux_w = real(
                    field(&parts, 2, at, "*CFLUX magnitude")?,
                    at,
                    "*CFLUX magnitude",
                )?;
                self.model
                    .boundary_conditions
                    .push(FeBoundaryCondition::ConcentratedFlux { set_name, flux_w });
            }
            Block::Cload => {
                let parts = fields(line);
                let set_name = words(field(&parts, 0, at, "*CLOAD node or set")?);
                let set_name = self.resolve(set_name, false);
                let dof = whole(
                    field(&parts, 1, at, "*CLOAD degree of freedom")?,
                    at,
                    "*CLOAD degree of freedom",
                )?;
                let Some(dof) = u8::try_from(dof).ok().filter(|dof| (1..=3).contains(dof)) else {
                    self.unsupported(if (4..=6).contains(&dof) {
                        "*CLOAD (moment)"
                    } else {
                        "*CLOAD (not a force)"
                    });
                    return Ok(());
                };
                let value = real(
                    field(&parts, 2, at, "*CLOAD magnitude")?,
                    at,
                    "*CLOAD magnitude",
                )?;
                self.model
                    .mechanical
                    .push(FeMechanicalCondition::ConcentratedForce {
                        set_name,
                        dof,
                        value,
                    });
            }
            Block::Dload => {
                let parts = fields(line);
                let label = words(field(&parts, 1, at, "*DLOAD label")?);
                // Gravity with no element set acts on the whole model, as Abaqus/CAE writes it.
                let set_name = match parts.first().filter(|text| !text.is_empty()) {
                    Some(text) => self.resolve(words(text), true),
                    None if label == "GRAV" => {
                        self.gravity_on_all = true;
                        NASTRAN_ALL_ELEMENTS.to_owned()
                    }
                    None => return Err(malformed(at, "*DLOAD element or set is missing")),
                };
                let number = |index: usize, what: &str| -> Result<f64, IoError> {
                    real(field(&parts, index, at, what)?, at, what)
                };
                let condition = match label.as_str() {
                    "GRAV" => FeMechanicalCondition::Gravity {
                        set_name,
                        magnitude: number(2, "*DLOAD GRAV magnitude")?,
                        direction: [
                            number(3, "*DLOAD GRAV direction x")?,
                            number(4, "*DLOAD GRAV direction y")?,
                            number(5, "*DLOAD GRAV direction z")?,
                        ],
                    },
                    "CENTRIF" => FeMechanicalCondition::Centrifugal {
                        set_name,
                        speed_squared: number(2, "*DLOAD CENTRIF square of the angular speed")?,
                        point: [
                            number(3, "*DLOAD CENTRIF axis point x")?,
                            number(4, "*DLOAD CENTRIF axis point y")?,
                            number(5, "*DLOAD CENTRIF axis point z")?,
                        ],
                        axis: [
                            number(6, "*DLOAD CENTRIF axis direction x")?,
                            number(7, "*DLOAD CENTRIF axis direction y")?,
                            number(8, "*DLOAD CENTRIF axis direction z")?,
                        ],
                    },
                    "BX" | "BY" | "BZ" => FeMechanicalCondition::BodyForce {
                        set_name,
                        dof: match label.as_str() {
                            "BX" => 1,
                            "BY" => 2,
                            _ => 3,
                        },
                        value: number(2, "*DLOAD magnitude")?,
                    },
                    _ if face_label(&label, 'P') => FeMechanicalCondition::Pressure {
                        set_name,
                        pressure: number(2, "*DLOAD pressure")?,
                        face: label,
                    },
                    _ => {
                        self.unsupported(format!("*DLOAD, {label}"));
                        return Ok(());
                    }
                };
                self.model.mechanical.push(condition);
            }
            Block::Frequency { lines, subspace } => {
                *lines += 1;
                if *lines > 1 {
                    return Err(malformed(at, "*FREQUENCY has more than one data line"));
                }
                let parts = fields(line);
                let given =
                    |index: usize| parts.get(index).copied().filter(|part| !part.is_empty());
                let number =
                    |index: usize, what: &str| given(index).map(|part| real(part, at, what));
                let modes = given(0)
                    .map(|part| whole(part, at, "*FREQUENCY number of eigenvalues"))
                    .transpose()?;
                // Lanczos, AMS and CalculiX: number, lowest, highest, shift,
                // controls. Subspace: number, highest, shift, controls.
                let (lowest, highest, shift) = if *subspace {
                    (
                        None,
                        number(1, "*FREQUENCY highest frequency").transpose()?,
                        2,
                    )
                } else {
                    (
                        number(1, "*FREQUENCY lowest frequency").transpose()?,
                        number(2, "*FREQUENCY highest frequency").transpose()?,
                        3,
                    )
                };
                // The shift point and the solver controls steer the
                // eigensolver, not the eigenvalues: counted, not kept.
                if given(shift).is_some() {
                    self.supported("*FREQUENCY (shift)");
                }
                if (shift + 1..parts.len()).any(|index| given(index).is_some()) {
                    self.supported("*FREQUENCY (solver controls)");
                }
                self.model.frequency = Some(FeFrequencyStep {
                    modes,
                    lowest,
                    highest,
                });
            }
        }
        Ok(())
    }

    /// Record prescribed displacements on degrees of freedom 1 to 3. The
    /// rotations 4 to 6, which solid elements do not have, are counted once
    /// for the line and not kept.
    fn displacements(&mut self, target: &str, dofs: impl IntoIterator<Item = u8>, value: f64) {
        let mut rotation = false;
        for dof in dofs {
            if (1..=3).contains(&dof) {
                self.model
                    .mechanical
                    .push(FeMechanicalCondition::Displacement {
                        set_name: target.to_owned(),
                        dof,
                        value,
                    });
            } else if (4..=6).contains(&dof) {
                rotation = true;
            }
        }
        if rotation {
            self.unsupported("*BOUNDARY (rotation)");
        }
    }

    /// The members one set line adds: numbers, the members of a set named
    /// earlier, or with GENERATE a first, last and step. With `instance`
    /// the numbers and set names are that instance's; without, a node or
    /// element may be named through its instance (`PART-1-1.5`).
    fn members(
        &self,
        line: &str,
        at: usize,
        nodes: bool,
        generate: bool,
        instance: Option<&str>,
    ) -> Result<Vec<u64>, IoError> {
        let parts: Vec<&str> = fields(line)
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect();
        let shift = instance
            .and_then(|instance| self.instances.get(instance))
            .map_or(0, |shift| shift[usize::from(!nodes)]);
        if generate {
            let first = whole(
                field(&parts, 0, at, "GENERATE first")?,
                at,
                "GENERATE first",
            )?;
            let last = whole(field(&parts, 1, at, "GENERATE last")?, at, "GENERATE last")?;
            let step = match parts.get(2) {
                Some(text) => whole(text, at, "GENERATE step")?,
                None => 1,
            };
            if step == 0 || last < first {
                return Err(malformed(
                    at,
                    format!("GENERATE {first}, {last}, {step} lists no members"),
                ));
            }
            let span = (last - first) / step + 1;
            if usize::try_from(span).map_or(true, |span| span > MAX_ELEMENTS) {
                return Err(IoError::ResourceBound {
                    what: format!(
                        "GENERATE {first}, {last}, {step} lists more than {MAX_ELEMENTS} members"
                    ),
                });
            }
            return (0..span)
                .map(|k| shifted(first + k * step, shift, at))
                .collect();
        }
        let sets = if nodes {
            &self.model.node_sets
        } else {
            &self.model.element_sets
        };
        let mut out = Vec::new();
        for part in parts {
            if let Ok(id) = part.parse::<u64>() {
                out.push(shifted(id, shift, at)?);
            } else {
                let name = match instance {
                    Some(instance) => format!("{instance}.{}", words(part)),
                    None => words(part),
                };
                if let Some(id) = self.through_instance(&name, !nodes) {
                    out.push(id);
                    continue;
                }
                let members = sets.get(&name).ok_or_else(|| {
                    malformed(
                        at,
                        format!(
                            "`{part}` is neither a number nor a {} set defined above",
                            if nodes { "node" } else { "element" }
                        ),
                    )
                })?;
                out.extend(members.iter().copied());
            }
        }
        Ok(out)
    }
}

/// Parse an Abaqus or CalculiX INP file, keeping its geometry, sets,
/// materials, solid sections, thermal boundary conditions and loads, and
/// displacement supports and mechanical loads.
///
/// An isotropic, constant `*EXPANSION` gives its material's coefficient,
/// and `*INITIAL CONDITIONS, TYPE=TEMPERATURE` and a step's `*TEMPERATURE`
/// give temperatures at nodes, one value each
/// (`frankensim-extreal-program-f85xj.11.10`). A temperature table, another
/// TYPE, a FILE, an AMPLITUDE, OP=NEW or values through a section are
/// counted by name and not kept.
///
/// Parts and instances (`frankensim-extreal-program-f85xj.11.12`): a
/// `*PART` holds a mesh, its sets, solid sections and surfaces, and puts
/// nothing in the model by itself. Each `*INSTANCE` of it, which may add its
/// own mesh, places a copy: its nodes and elements numbered after every one
/// before it (its part's number plus the largest before, so the first instance
/// in a deck keeps its part's numbers), its nodes translated by its first data
/// line and then turned by its second (two points on the axis and an angle in
/// degrees, right-handed), and its sets, sections and surfaces named
/// `<instance>.<name>`. `*NSET` and `*ELSET` with `INSTANCE=` take that
/// instance's numbers and set names. Supports, loads and materials inside a
/// part or instance are counted as not read. An element-based `*SURFACE`
/// keeps its faces S1 to S6, and `*DSLOAD` P, `*SFILM` F and `*DSFLUX` S put
/// the face load `*DLOAD` Pn, `*FILM` Fn or `*DFLUX` Sn on each; on a
/// node-based surface, or one whose faces are not named, they are counted as
/// not read.
///
/// Line numbers in errors count from 1. A keyword line ending with a comma
/// continues on the next line, and so does an element line, as in Abaqus.
///
/// # Errors
/// [`IoError::Malformed`] for a number that cannot be read, a node or element
/// number or a material given twice, a set member that is neither a number
/// nor a set defined above it, a material option outside a `*MATERIAL`, a
/// required parameter left out, a part, instance or surface given twice or
/// named without being defined above, an `*END PART` or `*END INSTANCE`
/// without its beginning, a deck that ends inside one, or an instance rotation
/// about an axis of no length; [`IoError::ResourceBound`] past
/// [`MAX_ELEMENTS`] nodes, elements or generated set members.
pub fn parse_abaqus_inp(input: &str) -> Result<(Quarantined<FeModel>, InpBdfReceipt), IoError> {
    let mut reader = AbaqusReader {
        model: FeModel::new("Abaqus-INP"),
        block: Block::Skip,
        material: None,
        element: None,
        node_ids: BTreeSet::new(),
        element_ids: BTreeSet::new(),
        surfaces: BTreeMap::new(),
        parts: BTreeMap::new(),
        instances: BTreeMap::new(),
        scope: None,
        gravity_on_all: false,
        conditions: BTreeSet::new(),
        renewed: BTreeSet::new(),
    };
    let mut keyword: Option<(usize, String)> = None;
    for (index, raw_line) in input.lines().enumerate() {
        let at = index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("**") {
            continue;
        }
        if let Some((start, mut text)) = keyword.take() {
            text.push_str(line);
            if line.ends_with(',') {
                keyword = Some((start, text));
            } else {
                reader.keyword(&text, start)?;
            }
            continue;
        }
        if line.starts_with('*') {
            if line.ends_with(',') {
                keyword = Some((at, line.to_owned()));
            } else {
                reader.keyword(line, at)?;
            }
            continue;
        }
        reader.data(line, at)?;
    }
    if let Some((start, _)) = keyword {
        return Err(malformed(start, "the deck ends inside a keyword line"));
    }
    if let Some((start, _)) = reader.element {
        return Err(malformed(
            start,
            "the deck ends inside an element's node list",
        ));
    }
    if let Some(scope) = &reader.scope {
        return Err(malformed(
            scope.at,
            format!(
                "the deck ends inside *{} {}, which has no *END {}",
                scope.keyword(),
                scope.name,
                scope.keyword()
            ),
        ));
    }
    let mut model = reader.model;
    if let Some(material) = reader.material {
        model.materials.push(material);
    }
    if reader.gravity_on_all {
        let all: Vec<u64> = model.elements.iter().map(|element| element.id).collect();
        model
            .element_sets
            .insert(NASTRAN_ALL_ELEMENTS.to_owned(), all);
    }

    // Build receipt
    let supported_total: usize = model.supported_cards.values().sum();
    let unsupported_total: usize = model.unsupported_cards.values().sum();

    let content_hash = hash_fe_model("org.frankensim.inp.receipt.v3", &model);

    let receipt = InpBdfReceipt {
        dialect: model.dialect.clone(),
        node_count: model.nodes.len(),
        element_count: model.elements.len(),
        material_count: model.materials.len(),
        supported_card_count: supported_total,
        unsupported_card_count: unsupported_total,
        content_hash,
    };

    let source_receipt = ImportReceipt {
        format: "abaqus-inp",
        source_hash: fs_obs::fnv1a64(input.as_bytes()),
        parser_version: crate::VERSION,
        parsed: (model.nodes.len(), model.elements.len()),
    };

    Ok((Quarantined::new(model, source_receipt, Vec::new()), receipt))
}

/// Data fields on one physical line of small-field or free-field bulk data: fields 2 to 9.
const SMALL_FIELDS: usize = 8;
/// Data fields on one physical line of large-field bulk data: fields 2 to 5, sixteen columns each.
const LARGE_FIELDS: usize = 4;

/// The key under which executive and case control statements that cannot change a linear static
/// or normal modes answer are counted: run controls, titles and output requests.
pub const NASTRAN_QUIET_CONTROL: &str = "case control (titles and output)";
/// The key under which `PARAM` entries that cannot change such an answer are counted.
pub const NASTRAN_QUIET_PARAM: &str = "PARAM (output and checks)";
/// The key under which coordinate system definitions are counted. A grid or load that uses one
/// is counted under its own key, so a definition alone changes nothing.
pub const NASTRAN_COORDINATE_SYSTEMS: &str = "CORD (coordinate systems)";
/// The key under which constraints on rotations are counted: solid elements have none.
pub const NASTRAN_ROTATION: &str = "rotation constraint (SPC, SPC1 or GRID PS)";
/// The key under which a temperature load is counted when the materials that expand have
/// different `TREF`s and no `TEMPERATURE(INITIAL)` gives the reference: each material's strain
/// would then start from its own temperature, which one initial temperature per grid point cannot
/// hold.
const NASTRAN_REFERENCES: &str =
    "MAT1 (TREF that differs between materials, without TEMPERATURE(INITIAL))";
/// The element set that holds every element, which Nastran's `GRAV` loads, and so does an Abaqus
/// `*DLOAD` GRAV that names no element set. Abaqus names are stored in upper case, so no set a
/// deck names is this one.
pub const NASTRAN_ALL_ELEMENTS: &str = "all elements";

const QUIET_CONTROL: &[&str] = &[
    "ID",
    "TIME",
    "CEND",
    "DIAG",
    "ECHOON",
    "ECHOOFF",
    "APP",
    "TITLE",
    "SUBTITLE",
    "LABEL",
    "ECHO",
    "LINE",
    "MAXLINES",
    "DISPLACEMENT",
    "DISP",
    "STRESS",
    "ELSTRESS",
    "STRAIN",
    "ELSTRAIN",
    "FORCE",
    "ELFORCE",
    "SPCFORCES",
    "SPCF",
    "MPCFORCES",
    "OLOAD",
    "GPFORCE",
    "GPSTRESS",
    "ESE",
    "EKE",
    "GPKE",
    "SET",
    "MEFFMASS",
    "GROUNDCHECK",
    "WEIGHTCHECK",
];
const QUIET_PARAMS: &[&str] = &[
    "POST", "AUTOSPC", "GRDPNT", "PRTMAXIM", "OGEOM", "MAXRATIO", "BAILOUT", "NOCOMPS", "PATVER",
    "SRCOMPS", "OUGCORD",
];

/// `$` to the end of a line is a comment.
fn strip_comment(line: &str) -> &str {
    line.split('$').next().unwrap_or("")
}

fn is_begin_bulk(line: &str) -> bool {
    let mut words = strip_comment(line).split_whitespace();
    words
        .next()
        .is_some_and(|word| word.eq_ignore_ascii_case("BEGIN"))
        && words
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("BULK"))
}

/// One physical line of bulk data: its first field, which is a card name or a continuation mark
/// (blank, or beginning with `+` or `*`), and its data fields, padded to the line's width.
struct BulkLine {
    head: String,
    data: Vec<String>,
}

/// A field's text, trimmed and in upper case. A blank inside a field is refused.
fn field_text(raw: &str, at: usize) -> Result<String, IoError> {
    let text = raw.trim();
    if text.contains(char::is_whitespace) {
        return Err(malformed(at, format!("the field `{text}` holds a blank")));
    }
    Ok(text.to_ascii_uppercase())
}

/// Split a line of bulk data. A line with a comma is free field; otherwise field 1 is columns 1
/// to 8 and the data fields follow in eight columns each, or sixteen when field 1 ends or begins
/// with `*`. Columns 73 to 80 hold the continuation mark, which is not kept, and text beyond
/// column 80 is refused. A tab moves to the next multiple of eight columns.
fn bulk_line(text: &str, at: usize) -> Result<BulkLine, IoError> {
    let width_of = |head: &str| {
        if head.ends_with('*') || head.starts_with('*') {
            LARGE_FIELDS
        } else {
            SMALL_FIELDS
        }
    };
    if text.contains(',') {
        let parts: Vec<&str> = text.split(',').collect();
        let head = field_text(parts[0], at)?;
        let width = width_of(&head);
        if parts.len() > width + 2 {
            return Err(malformed(
                at,
                format!(
                    "{} fields on one free-field line; it holds at most {}",
                    parts.len(),
                    width + 2
                ),
            ));
        }
        let data = (0..width)
            .map(|k| field_text(parts.get(k + 1).copied().unwrap_or(""), at))
            .collect::<Result<_, _>>()?;
        return Ok(BulkLine { head, data });
    }
    let mut columns: Vec<char> = Vec::with_capacity(80);
    for c in text.chars() {
        if c == '\t' {
            let stop = (columns.len() / 8 + 1) * 8;
            columns.resize(stop, ' ');
        } else {
            columns.push(c);
        }
    }
    if columns.iter().skip(80).any(|c| !c.is_whitespace()) {
        return Err(malformed(at, "text beyond column 80 of a fixed-field line"));
    }
    let span = |from: usize, to: usize| -> String {
        columns
            .get(from.min(columns.len())..to.min(columns.len()))
            .map_or_else(String::new, |chars| chars.iter().collect())
    };
    let head = field_text(&span(0, 8), at)?;
    let width = width_of(&head);
    let size = if width == LARGE_FIELDS { 16 } else { 8 };
    let data = (0..width)
        .map(|k| field_text(&span(8 + k * size, 8 + (k + 1) * size), at))
        .collect::<Result<_, _>>()?;
    Ok(BulkLine { head, data })
}

/// A Nastran real: a Fortran `E` or `D` exponent, or Nastran's short form, in which a sign after
/// the first character begins the exponent (`7.85-9`, `2.1+11`). A whole number is read as real.
fn nastran_real(text: &str) -> Option<f64> {
    let text = text.replace('D', "E");
    let value = text.parse::<f64>().ok().or_else(|| {
        let bytes = text.as_bytes();
        let at = (1..bytes.len())
            .rev()
            .find(|&i| matches!(bytes[i], b'+' | b'-') && bytes[i - 1] != b'E')?;
        format!("{}E{}", &text[..at], &text[at..])
            .parse::<f64>()
            .ok()
    })?;
    value.is_finite().then_some(value)
}

/// One bulk data card: its name, the line it begins on, and its data fields from field 2 on, the
/// fields of its continuation lines joined in order.
struct BulkCard {
    name: String,
    at: usize,
    data: Vec<String>,
}

impl BulkCard {
    fn text(&self, k: usize) -> &str {
        self.data.get(k).map_or("", String::as_str)
    }

    /// Data field `k` (0 is field 2) as a whole number, or `None` when blank.
    fn int(&self, k: usize, what: &str) -> Result<Option<i64>, IoError> {
        let text = self.text(k);
        if text.is_empty() {
            return Ok(None);
        }
        text.parse::<i64>().map(Some).map_err(|_| {
            malformed(
                self.at,
                format!("{} {what}: `{text}` is not a whole number", self.name),
            )
        })
    }

    /// Data field `k` as an identification number above zero.
    fn id(&self, k: usize, what: &str) -> Result<u64, IoError> {
        match self.int(k, what)? {
            Some(value) if value > 0 => Ok(value.unsigned_abs()),
            Some(value) => Err(malformed(
                self.at,
                format!("{} {what}: {value} is not above zero", self.name),
            )),
            None => Err(malformed(
                self.at,
                format!("{} {what} is missing", self.name),
            )),
        }
    }

    /// Data field `k` as a real number, or `None` when blank.
    fn real(&self, k: usize, what: &str) -> Result<Option<f64>, IoError> {
        let text = self.text(k);
        if text.is_empty() {
            return Ok(None);
        }
        nastran_real(text).map(Some).ok_or_else(|| {
            malformed(
                self.at,
                format!("{} {what}: `{text}` is not a finite number", self.name),
            )
        })
    }

    /// Data field `k` as a real number that the card must give.
    fn required(&self, k: usize, what: &str) -> Result<f64, IoError> {
        self.real(k, what)?
            .ok_or_else(|| malformed(self.at, format!("{} {what} is missing", self.name)))
    }

    /// Data field `k` as components: distinct digits 1 to 6.
    fn components(&self, k: usize, what: &str) -> Result<Vec<u8>, IoError> {
        let text = self.text(k);
        let mut digits = Vec::new();
        for c in text.chars() {
            match c {
                '1'..='6' if !digits.contains(&(c as u8 - b'0')) => digits.push(c as u8 - b'0'),
                _ => {
                    return Err(malformed(
                        self.at,
                        format!(
                            "{} {what}: `{text}` is not distinct digits 1 to 6",
                            self.name
                        ),
                    ));
                }
            }
        }
        if digits.is_empty() {
            return Err(malformed(
                self.at,
                format!("{} {what} is missing", self.name),
            ));
        }
        digits.sort_unstable();
        Ok(digits)
    }

    /// True when every data field from `k` on is blank.
    fn blank_from(&self, k: usize) -> bool {
        self.data.iter().skip(k).all(String::is_empty)
    }
}

/// Grid points named one by one, or every defined grid point from the first to the second.
enum Grids {
    List(Vec<u64>),
    Through(u64, u64),
}

struct Spc1 {
    components: Vec<u8>,
    grids: Grids,
}

struct Pload4 {
    at: usize,
    element: u64,
    pressure: f64,
    corner: u64,
    opposite: Option<u64>,
    left_out: Option<&'static str>,
}

/// The corners of the faces S1 to S6 of a hexahedron in Abaqus's order, each going round its face.
const HEX_FACE_CORNERS: [[usize; 4]; 6] = [
    [0, 1, 2, 3],
    [4, 7, 6, 5],
    [0, 4, 5, 1],
    [1, 5, 6, 2],
    [2, 6, 7, 3],
    [3, 7, 4, 0],
];

#[derive(Default)]
struct LoadSets {
    force: Vec<(u64, bool, f64, [f64; 3])>,
    gravity: Vec<(bool, f64, [f64; 3])>,
    pressure: Vec<Pload4>,
}

/// What the bulk data defines and the case control selects, before it becomes the model.
struct NastranReader {
    model: FeModel,
    node_ids: BTreeSet<u64>,
    element_ids: BTreeSet<u64>,
    elastic: BTreeSet<String>,
    properties: BTreeSet<u64>,
    permanent: Vec<(u64, Vec<u8>)>,
    spc1: BTreeMap<u64, Vec<Spc1>>,
    spc: BTreeMap<u64, Vec<(u64, Vec<u8>, f64)>>,
    spcadd: BTreeMap<u64, Vec<u64>>,
    loads: BTreeMap<u64, LoadSets>,
    combinations: BTreeMap<u64, (f64, Vec<(f64, u64)>)>,
    eigrl: BTreeMap<u64, (FeFrequencyStep, Vec<&'static str>)>,
    wtmass: Option<f64>,
    /// `TEMP` and `TEMPD` in deck order: the set, the grid point (`None` for a `TEMPD`, the
    /// set's default), the temperature and the line.
    temperatures: Vec<(u64, Option<u64>, f64, usize)>,
    /// Each `MAT1` that expands: its A and its TREF, zero where blank.
    expansions: BTreeMap<String, (f64, f64)>,
    select_spc: Option<u64>,
    select_load: Option<u64>,
    select_method: Option<u64>,
    select_temperature: Option<u64>,
    select_initial: Option<u64>,
}

/// Each temperature set: the `TEMP` of each grid point it names, and its `TEMPD`.
type TemperatureSets = BTreeMap<u64, (BTreeMap<u64, f64>, Option<f64>)>;

impl NastranReader {
    fn new() -> Self {
        Self {
            model: FeModel::new("Nastran-BDF"),
            node_ids: BTreeSet::new(),
            element_ids: BTreeSet::new(),
            elastic: BTreeSet::new(),
            properties: BTreeSet::new(),
            permanent: Vec::new(),
            spc1: BTreeMap::new(),
            spc: BTreeMap::new(),
            spcadd: BTreeMap::new(),
            loads: BTreeMap::new(),
            combinations: BTreeMap::new(),
            eigrl: BTreeMap::new(),
            wtmass: None,
            temperatures: Vec::new(),
            expansions: BTreeMap::new(),
            select_spc: None,
            select_load: None,
            select_method: None,
            select_temperature: None,
            select_initial: None,
        }
    }

    fn supported(&mut self, card: &str) {
        count(&mut self.model.supported_cards, card);
    }

    fn unsupported(&mut self, card: impl Into<String>) {
        count(&mut self.model.unsupported_cards, card);
    }

    fn material(&mut self, name: String) -> &mut FeMaterial {
        let slot = match self.model.materials.iter().position(|m| m.name == name) {
            Some(slot) => slot,
            None => {
                self.model.materials.push(FeMaterial {
                    name,
                    thermal_conductivity: None,
                    specific_heat: None,
                    density: None,
                    young_modulus: None,
                    poisson_ratio: None,
                    expansion: None,
                });
                self.model.materials.len() - 1
            }
        };
        &mut self.model.materials[slot]
    }

    /// The executive and case control: `SOL`, the `SPC`, `LOAD` and `METHOD` selections, and
    /// `PARAM`. Statements that cannot change the answer are counted under one key, a list
    /// continued past a trailing comma belongs to the statement above, and `OUTPUT(PLOT)` and
    /// what follows it are plot requests.
    fn control(&mut self, lines: &[(usize, &str)]) -> Result<(), IoError> {
        let mut continued = false;
        let mut plotting = false;
        let mut subcases = 0_usize;
        for (at, raw) in lines {
            let line = strip_comment(raw).trim();
            if line.is_empty() {
                continue;
            }
            let was_continued = std::mem::replace(&mut continued, line.ends_with(','));
            if was_continued {
                continue;
            }
            if plotting {
                self.unsupported(NASTRAN_QUIET_CONTROL);
                continue;
            }
            let upper = line.to_ascii_uppercase();
            let word: String = upper
                .chars()
                .take_while(char::is_ascii_alphanumeric)
                .collect();
            let rest = upper[word.len()..].trim_start();
            match word.as_str() {
                "SOL" => {
                    let value = rest.split([' ', ',']).next().unwrap_or("");
                    match value {
                        "101" | "SESTATIC" => self.supported("SOL 101"),
                        "103" | "SEMODES" => self.supported("SOL 103"),
                        other => self.unsupported(format!("SOL {other}")),
                    }
                }
                "SUBCASE" => subcases += 1,
                "SPC" | "LOAD" | "METHOD" | "TEMP" | "TEMPERATURE" => {
                    let (qualifier, value) = match rest.strip_prefix('(') {
                        Some(inner) => match inner.split_once(')') {
                            Some((qualifier, after)) => {
                                (Some(qualifier.trim()), after.trim_start())
                            }
                            None => (None, rest),
                        },
                        None => (None, rest),
                    };
                    let set = value
                        .strip_prefix('=')
                        .map(str::trim)
                        .and_then(|set| set.parse::<u64>().ok())
                        .filter(|set| *set > 0)
                        .ok_or_else(|| {
                            malformed(*at, format!("`{line}` is not `{word} = <set number>`"))
                        })?;
                    // A temperature set without a qualifier is BOTH: the load, and the
                    // temperature of materials whose properties vary with it, which no card read
                    // here gives.
                    let key = match (word.as_str(), qualifier) {
                        ("METHOD", None | Some("STRUCTURE")) => {
                            self.select_method = Some(set);
                            "METHOD ="
                        }
                        ("SPC", None) => {
                            self.select_spc = Some(set);
                            "SPC ="
                        }
                        ("LOAD", None) => {
                            self.select_load = Some(set);
                            "LOAD ="
                        }
                        ("TEMP" | "TEMPERATURE", None | Some("LOAD" | "BOTH")) => {
                            self.select_temperature = Some(set);
                            "TEMPERATURE(LOAD) ="
                        }
                        ("TEMP" | "TEMPERATURE", Some("INIT" | "INITIAL")) => {
                            self.select_initial = Some(set);
                            "TEMPERATURE(INITIAL) ="
                        }
                        (_, qualifier) => {
                            let qualifier = qualifier.unwrap_or_default();
                            self.unsupported(format!("case control {word}({qualifier})"));
                            continue;
                        }
                    };
                    self.supported(key);
                }
                "PARAM" => {
                    let mut parts = rest
                        .trim_start_matches(',')
                        .split([',', ' '])
                        .filter(|part| !part.is_empty());
                    let name = parts.next().unwrap_or("");
                    let value = parts.next().unwrap_or("");
                    self.param(name, value, *at)?;
                }
                "OUTPUT" => {
                    plotting = rest.starts_with('(') && !rest.starts_with("(PRINT");
                    self.unsupported(NASTRAN_QUIET_CONTROL);
                }
                quiet if QUIET_CONTROL.contains(&quiet) => self.unsupported(NASTRAN_QUIET_CONTROL),
                "" => self.unsupported(format!("case control `{line}`")),
                other => self.unsupported(format!("case control {other}")),
            }
        }
        if subcases > 1 {
            for _ in 0..subcases {
                self.unsupported("SUBCASE (more than one)");
            }
        } else if subcases == 1 {
            self.supported("SUBCASE");
        }
        Ok(())
    }

    /// `PARAM,WTMASS` scales every density, as Nastran scales its mass matrix by it, and
    /// `PARAM,COUPMASS` is kept as the mass it asks for. Parameters for output and checks are
    /// counted together; every other is counted by name.
    fn param(&mut self, name: &str, value: &str, at: usize) -> Result<(), IoError> {
        match name {
            "WTMASS" => {
                let scale = nastran_real(value)
                    .filter(|scale| *scale > 0.0)
                    .ok_or_else(|| {
                        malformed(
                            at,
                            format!("PARAM,WTMASS: `{value}` is not a number above zero"),
                        )
                    })?;
                self.wtmass = Some(scale);
                self.supported("PARAM,WTMASS");
            }
            "COUPMASS" => {
                let flag = value.parse::<i64>().map_err(|_| {
                    malformed(
                        at,
                        format!("PARAM,COUPMASS: `{value}` is not a whole number"),
                    )
                })?;
                if flag > 0 {
                    self.supported("PARAM,COUPMASS (coupled mass)");
                } else {
                    self.supported("PARAM,COUPMASS (lumped mass)");
                }
            }
            quiet if QUIET_PARAMS.contains(&quiet) => self.unsupported(NASTRAN_QUIET_PARAM),
            other => self.unsupported(format!("PARAM,{other}")),
        }
        Ok(())
    }

    /// The bulk data, card by card, to `ENDDATA` or the end of the file.
    fn bulk(&mut self, lines: &[(usize, &str)]) -> Result<(), IoError> {
        let mut current: Option<BulkCard> = None;
        for (at, raw) in lines {
            let text = strip_comment(raw);
            if text.trim().is_empty() {
                continue;
            }
            if text
                .trim_start()
                .to_ascii_uppercase()
                .starts_with("INCLUDE")
            {
                if let Some(card) = current.take() {
                    self.card(&card)?;
                }
                self.unsupported("INCLUDE");
                continue;
            }
            let line = bulk_line(text, *at)?;
            if line.head.is_empty() || line.head.starts_with('+') || line.head.starts_with('*') {
                let Some(card) = current.as_mut() else {
                    return Err(malformed(*at, "a continuation line comes before any card"));
                };
                card.data.extend(line.data);
                continue;
            }
            if let Some(card) = current.take() {
                self.card(&card)?;
            }
            let name = line.head.trim_end_matches('*').to_owned();
            if name == "ENDDATA" {
                return Ok(());
            }
            current = Some(BulkCard {
                name,
                at: *at,
                data: line.data,
            });
        }
        if let Some(card) = current.take() {
            self.card(&card)?;
        }
        Ok(())
    }

    fn card(&mut self, card: &BulkCard) -> Result<(), IoError> {
        match card.name.as_str() {
            "GRID" => self.grid(card),
            "CTETRA" | "CHEXA" | "CPENTA" | "CPYRAM" | "CTRIA3" | "CQUAD4" => self.element(card),
            "MAT1" => self.mat1(card),
            "MAT4" => self.mat4(card),
            "MAT5" => self.mat5(card),
            "PSOLID" => self.psolid(card),
            "SPC1" => self.spc1(card),
            "SPC" => self.spc(card),
            "SPCADD" => self.spcadd(card),
            "FORCE" => self.force(card),
            "GRAV" => self.grav(card),
            "PLOAD4" => self.pload4(card),
            "LOAD" => self.load(card),
            "EIGRL" => self.eigrl(card),
            "PARAM" => self.param(card.text(0), card.text(1), card.at),
            "TEMP" => self.temp(card),
            "TEMPD" => self.tempd(card),
            "CORD1R" | "CORD2R" | "CORD1C" | "CORD2C" | "CORD1S" | "CORD2S" => {
                self.unsupported(NASTRAN_COORDINATE_SYSTEMS);
                Ok(())
            }
            other => {
                self.unsupported(other);
                Ok(())
            }
        }
    }

    /// `GRID ID CP X1 X2 X3 CD PS`. Blank coordinates are zero, as in Nastran. A grid placed or
    /// moved in a coordinate system other than the basic one is kept, and counted under a key
    /// that names what was left out.
    fn grid(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let id = card.id(0, "ID")?;
        let placed = card.int(1, "CP")?.unwrap_or(0);
        let mut coords = [0.0; 3];
        for (axis, value) in coords.iter_mut().enumerate() {
            *value = card
                .real(2 + axis, ["X1", "X2", "X3"][axis])?
                .unwrap_or(0.0);
        }
        let moved = card.int(5, "CD")?.unwrap_or(0);
        if placed != 0 {
            self.unsupported("GRID (coordinate system)");
        }
        if moved != 0 {
            self.unsupported("GRID (displacement coordinate system)");
        }
        if !self.node_ids.insert(id) {
            return Err(malformed(card.at, format!("GRID {id} is defined twice")));
        }
        if self.model.nodes.len() >= MAX_ELEMENTS {
            return Err(IoError::ResourceBound {
                what: format!("more than {MAX_ELEMENTS} grid points"),
            });
        }
        self.model.nodes.push(FeNode { id, coords });
        if !card.text(6).is_empty() {
            let held = card.components(6, "PS")?;
            self.permanent.push((id, held));
        }
        self.supported("GRID");
        Ok(())
    }

    /// An element card: `EID PID G1 G2 ...`. A blank property number is the element's own, and a
    /// blank or zero grid point of a `CTETRA` past its fourth is an edge node it does not have.
    fn element(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let id = card.id(0, "EID")?;
        let property = match card.int(1, "PID")? {
            None => id,
            Some(_) => card.id(1, "PID")?,
        };
        let tetrahedron = card.name == "CTETRA";
        if tetrahedron && !card.blank_from(12) {
            return Err(malformed(
                card.at,
                format!("CTETRA {id} has more than ten grid points"),
            ));
        }
        let mut node_ids = Vec::new();
        for k in 2..card.data.len() {
            match card.int(k, "grid point")? {
                None | Some(0) if !tetrahedron || k >= 6 => {}
                Some(node) if node > 0 => node_ids.push(node.unsigned_abs()),
                _ => {
                    return Err(malformed(
                        card.at,
                        format!(
                            "{} {id}: grid point {} is missing or below zero",
                            card.name,
                            k - 1
                        ),
                    ));
                }
            }
        }
        if !self.element_ids.insert(id) {
            return Err(malformed(card.at, format!("element {id} is defined twice")));
        }
        if self.model.elements.len() >= MAX_ELEMENTS {
            return Err(IoError::ResourceBound {
                what: format!("more than {MAX_ELEMENTS} elements"),
            });
        }
        self.model.elements.push(FeElement {
            id,
            element_type: card.name.clone(),
            node_ids,
        });
        self.model
            .element_sets
            .entry(format!("PID {property}"))
            .or_default()
            .push(id);
        self.supported(&card.name);
        Ok(())
    }

    /// `MAT1 MID E G NU RHO A TREF GE ST SC SS MCSID`. Two of E, G and NU give the third; three
    /// must agree. The thermal expansion A and its reference TREF are kept when the case control
    /// selects a temperature load, and counted otherwise; damping and stress limits are counted,
    /// not kept.
    fn mat1(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let mid = card.id(0, "MID")?;
        let modulus = card.real(1, "E")?;
        let shear = card.real(2, "G")?;
        let ratio = card.real(3, "NU")?;
        let density = card.real(4, "RHO")?;
        let expansion = card.real(5, "A")?;
        let reference = card.real(6, "TREF")?;
        let damping = card.real(7, "GE")?;
        let mut limits = false;
        for (k, what) in [(8, "ST"), (9, "SC"), (10, "SS")] {
            limits |= card.real(k, what)?.is_some();
        }
        limits |= card.int(11, "MCSID")?.is_some();
        let name = mid.to_string();
        if !self.elastic.insert(name.clone()) {
            return Err(malformed(card.at, format!("MAT1 {mid} is defined twice")));
        }
        let elastic = match (modulus, shear, ratio) {
            (Some(e), None, Some(nu)) => Some((e, nu)),
            (Some(e), Some(g), None) if g != 0.0 => Some((e, e / (2.0 * g) - 1.0)),
            (None, Some(g), Some(nu)) => Some((2.0 * (1.0 + nu) * g, nu)),
            (Some(e), Some(g), Some(nu)) if (e - 2.0 * (1.0 + nu) * g).abs() <= 1e-6 * e.abs() => {
                Some((e, nu))
            }
            (Some(_), Some(_), Some(_)) => {
                self.unsupported("MAT1 (E, G and NU that disagree)");
                None
            }
            _ => {
                self.unsupported("MAT1 (fewer than two of E, G and NU)");
                None
            }
        };
        if let Some(alpha) = expansion.filter(|alpha| *alpha != 0.0) {
            self.expansions
                .insert(name.clone(), (alpha, reference.unwrap_or(0.0)));
        }
        if damping.is_some_and(|ge| ge != 0.0) {
            self.unsupported("MAT1 (damping)");
        }
        if limits {
            self.unsupported("MAT1 (stress limits)");
        }
        let material = self.material(name);
        if let Some((e, nu)) = elastic {
            material.young_modulus = Some(e);
            material.poisson_ratio = Some(nu);
        }
        material.density = density;
        self.supported("MAT1");
        Ok(())
    }

    /// `MAT4 MID K CP RHO`: the heat properties. Its density fills a material's only where no
    /// `MAT1` of the same number gives one.
    fn mat4(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let mid = card.id(0, "MID")?;
        let conductivity = card.real(1, "K")?;
        let capacity = card.real(2, "CP")?;
        let density = card.real(3, "RHO")?;
        self.thermal(mid, conductivity, capacity, density);
        self.supported("MAT4");
        Ok(())
    }

    /// `MAT5 MID KXX KXY KXZ KYY KYZ KZZ CP RHO`: read when it is isotropic.
    fn mat5(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let mid = card.id(0, "MID")?;
        let mut k = [0.0; 6];
        for (slot, what) in ["KXX", "KXY", "KXZ", "KYY", "KYZ", "KZZ"]
            .iter()
            .enumerate()
        {
            k[slot] = card.real(1 + slot, what)?.unwrap_or(0.0);
        }
        let capacity = card.real(7, "CP")?;
        let density = card.real(8, "RHO")?;
        if k[1] != 0.0 || k[2] != 0.0 || k[4] != 0.0 || k[3] != k[0] || k[5] != k[0] {
            self.unsupported("MAT5 (anisotropic)");
            return Ok(());
        }
        self.thermal(mid, Some(k[0]), capacity, density);
        self.supported("MAT5");
        Ok(())
    }

    fn thermal(&mut self, mid: u64, k: Option<f64>, cp: Option<f64>, rho: Option<f64>) {
        let name = mid.to_string();
        let structural = self.elastic.contains(&name);
        let material = self.material(name);
        material.thermal_conductivity = k;
        material.specific_heat = cp.filter(|cp| *cp > 0.0);
        if !structural {
            material.density = rho.filter(|rho| *rho > 0.0);
        }
    }

    /// `PSOLID PID MID CORDM IN STRESS ISOP FCTN`: the section of the elements with this property.
    fn psolid(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let pid = card.id(0, "PID")?;
        let mid = card.id(1, "MID")?;
        card.int(2, "CORDM")?;
        if !matches!(card.text(6), "" | "SMECH") {
            self.unsupported("PSOLID (fluid)");
        }
        if !card.text(3).is_empty() || !card.text(5).is_empty() {
            self.unsupported("PSOLID (integration)");
        }
        if !card.text(2).is_empty() || !card.text(4).is_empty() {
            self.unsupported("PSOLID (material axes and stress output)");
        }
        if !self.properties.insert(pid) {
            return Err(malformed(card.at, format!("PSOLID {pid} is defined twice")));
        }
        let set = format!("PID {pid}");
        self.model.element_sets.entry(set.clone()).or_default();
        self.model.sections.push(FeSection {
            element_set: set,
            material: mid.to_string(),
        });
        self.supported("PSOLID");
        Ok(())
    }

    /// `SPC1 SID C G1 G2 ...`, or `SPC1 SID C G1 THRU G2`.
    fn spc1(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let components = card.components(1, "C")?;
        let grids = if card.text(3) == "THRU" {
            let (first, last) = (card.id(2, "G1")?, card.id(4, "G2")?);
            if last < first || !card.blank_from(5) {
                return Err(malformed(
                    card.at,
                    format!("SPC1 {sid}: `{first} THRU {last}` is not a range"),
                ));
            }
            Grids::Through(first, last)
        } else {
            let mut grids = Vec::new();
            for k in 2..card.data.len() {
                if !card.text(k).is_empty() {
                    grids.push(card.id(k, "grid point")?);
                }
            }
            Grids::List(grids)
        };
        self.spc1
            .entry(sid)
            .or_default()
            .push(Spc1 { components, grids });
        Ok(())
    }

    /// `SPC SID G1 C1 D1 G2 C2 D2`: grid points held at the displacements given.
    fn spc(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        for first in [1, 4] {
            if card.text(first).is_empty() {
                continue;
            }
            let grid = card.id(first, "G")?;
            let components = card.components(first + 1, "C")?;
            let value = card.real(first + 2, "D")?.unwrap_or(0.0);
            self.spc
                .entry(sid)
                .or_default()
                .push((grid, components, value));
        }
        Ok(())
    }

    /// `SPCADD SID S1 S2 ...`: a union of constraint sets.
    fn spcadd(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let mut members = Vec::new();
        for k in 1..card.data.len() {
            if !card.text(k).is_empty() {
                members.push(card.id(k, "S")?);
            }
        }
        if self.spcadd.insert(sid, members).is_some() {
            return Err(malformed(card.at, format!("SPCADD {sid} is defined twice")));
        }
        Ok(())
    }

    /// `FORCE SID G CID F N1 N2 N3`: the force F times the vector N on a grid point.
    fn force(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let grid = card.id(1, "G")?;
        let basic = card.int(2, "CID")?.unwrap_or(0) == 0;
        let scale = card.required(3, "F")?;
        let mut along = [0.0; 3];
        for (axis, value) in along.iter_mut().enumerate() {
            *value = card
                .real(4 + axis, ["N1", "N2", "N3"][axis])?
                .unwrap_or(0.0);
        }
        let set = self.loads.entry(sid).or_default();
        set.force.push((grid, basic, scale, along));
        Ok(())
    }

    /// `GRAV SID CID A N1 N2 N3`: an acceleration of A times the vector N on every element, so of
    /// A times the length of N, along N. N need not be a unit vector; it must not be zero.
    fn grav(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let basic = card.int(1, "CID")?.unwrap_or(0) == 0;
        let magnitude = card.required(2, "A")?;
        let mut along = [0.0; 3];
        for (axis, value) in along.iter_mut().enumerate() {
            *value = card
                .real(3 + axis, ["N1", "N2", "N3"][axis])?
                .unwrap_or(0.0);
        }
        let size = (along[0] * along[0] + along[1] * along[1] + along[2] * along[2]).sqrt();
        if !(size > 0.0 && size.is_finite()) {
            return Err(malformed(
                card.at,
                format!("GRAV {sid}: N1, N2 and N3 give no direction"),
            ));
        }
        let set = self.loads.entry(sid).or_default();
        set.gravity
            .push((basic, magnitude * size, along.map(|n| n / size)));
        Ok(())
    }

    /// `PLOAD4 SID EID P1 P2 P3 P4 G1 G34`: a pressure on the face of a solid element that holds
    /// corner G1 and not corner G34. A pressure that varies over the face, a direction other than
    /// the face's normal and the `THRU` form, which loads shell elements, are not read.
    fn pload4(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let element = card.id(1, "EID")?;
        let pressure = card.required(2, "P1")?;
        let mut left_out = None;
        for (k, what) in [(3, "P2"), (4, "P3"), (5, "P4")] {
            if card.real(k, what)?.is_some_and(|p| p != pressure) {
                left_out = Some("PLOAD4 (varying pressure)");
            }
        }
        let (mut corner, mut opposite) = (0, None);
        if card.text(6) == "THRU" {
            left_out = Some("PLOAD4 (THRU)");
        } else if card.text(6).is_empty() {
            left_out = Some("PLOAD4 (shell face)");
        } else {
            corner = card.id(6, "G1")?;
            opposite = card.int(7, "G34")?.and_then(|g| u64::try_from(g).ok());
        }
        let mut direction = card.int(8, "CID")?.is_some_and(|cid| cid != 0);
        for (k, what) in [(9, "N1"), (10, "N2"), (11, "N3")] {
            direction |= card.real(k, what)?.is_some_and(|n| n != 0.0);
        }
        if direction || !card.blank_from(12) {
            left_out = Some("PLOAD4 (direction)");
        }
        let set = self.loads.entry(sid).or_default();
        set.pressure.push(Pload4 {
            at: card.at,
            element,
            pressure,
            corner,
            opposite,
            left_out,
        });
        Ok(())
    }

    /// `LOAD SID S S1 L1 S2 L2 ...`: the sum of load sets Li scaled by S times Si.
    fn load(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let overall = card.required(1, "S")?;
        let mut terms = Vec::new();
        let mut k = 2;
        while k < card.data.len() {
            if !card.text(k).is_empty() || !card.text(k + 1).is_empty() {
                let scale = card.required(k, "Si")?;
                terms.push((scale, card.id(k + 1, "Li")?));
            }
            k += 2;
        }
        if self.combinations.insert(sid, (overall, terms)).is_some() {
            return Err(malformed(card.at, format!("LOAD {sid} is defined twice")));
        }
        Ok(())
    }

    /// `EIGRL SID V1 V2 ND MSGLVL MAXSET SHFSCL NORM`: the number of modes and the frequencies of
    /// interest.
    fn eigrl(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        let lowest = card.real(1, "V1")?;
        let highest = card.real(2, "V2")?;
        let modes = match card.int(3, "ND")? {
            Some(nd) if nd < 0 => {
                return Err(malformed(
                    card.at,
                    format!("EIGRL {sid} ND: {nd} is below zero"),
                ));
            }
            nd => nd.map(i64::unsigned_abs),
        };
        let mut left_out = Vec::new();
        let mut controls = false;
        for (k, what) in [(4, "MSGLVL"), (5, "MAXSET")] {
            controls |= card.int(k, what)?.is_some();
        }
        controls |= card.real(6, "SHFSCL")?.is_some() || !card.blank_from(8);
        if controls {
            left_out.push("EIGRL (solver controls)");
        }
        match card.text(7) {
            "" | "MASS" => {}
            "MAX" => left_out.push("EIGRL (NORM=MAX)"),
            _ => left_out.push("EIGRL (normalization)"),
        }
        let step = FeFrequencyStep {
            modes,
            lowest,
            highest,
        };
        if self.eigrl.insert(sid, (step, left_out)).is_some() {
            return Err(malformed(card.at, format!("EIGRL {sid} is defined twice")));
        }
        Ok(())
    }

    /// `TEMP SID G1 T1 G2 T2 G3 T3`: a temperature at each grid point named.
    fn temp(&mut self, card: &BulkCard) -> Result<(), IoError> {
        let sid = card.id(0, "SID")?;
        for first in [1, 3, 5] {
            if card.text(first).is_empty() {
                continue;
            }
            let grid = card.id(first, "G")?;
            let temperature = card.real(first + 1, "T")?.ok_or_else(|| {
                malformed(
                    card.at,
                    format!("TEMP: the temperature of grid point {grid} is missing"),
                )
            })?;
            self.temperatures
                .push((sid, Some(grid), temperature, card.at));
        }
        self.supported("TEMP");
        Ok(())
    }

    /// `TEMPD SID1 T1 SID2 T2 ...`: the temperature of every grid point in a temperature set.
    fn tempd(&mut self, card: &BulkCard) -> Result<(), IoError> {
        for first in (0..card.data.len()).step_by(2) {
            if card.text(first).is_empty() {
                continue;
            }
            let sid = card.id(first, "SID")?;
            let temperature = card.real(first + 1, "T")?.ok_or_else(|| {
                malformed(
                    card.at,
                    format!("TEMPD: the temperature of set {sid} is missing"),
                )
            })?;
            self.temperatures.push((sid, None, temperature, card.at));
        }
        self.supported("TEMPD");
        Ok(())
    }

    /// Turn the tetrahedra and hexahedra that the reader cannot use as written, put a CHEXA's
    /// grid points in Abaqus's order, scale the densities, and add the constraints, loads and
    /// eigenvalue request that the case control selects.
    fn finish(&mut self) -> Result<(), IoError> {
        let place: BTreeMap<u64, [f64; 3]> = self
            .model
            .nodes
            .iter()
            .map(|node| (node.id, node.coords))
            .collect();
        let mut turned = 0;
        for element in &mut self.model.elements {
            if element.element_type != "CTETRA" || !matches!(element.node_ids.len(), 4 | 10) {
                continue;
            }
            let corners: Option<Vec<[f64; 3]>> = element.node_ids[..4]
                .iter()
                .map(|node| place.get(node).copied())
                .collect();
            let Some(p) = corners else { continue };
            let edge = |k: usize| [p[k][0] - p[0][0], p[k][1] - p[0][1], p[k][2] - p[0][2]];
            let (a, b, c) = (edge(1), edge(2), edge(3));
            let turn = (a[1] * b[2] - a[2] * b[1]) * c[0]
                + (a[2] * b[0] - a[0] * b[2]) * c[1]
                + (a[0] * b[1] - a[1] * b[0]) * c[2];
            if turn < 0.0 {
                let n = element.node_ids.clone();
                element.node_ids.swap(1, 2);
                if n.len() == 10 {
                    // The edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4 of the turned element are the edges
                    // 3-1, 2-3, 1-2, 1-4, 3-4, 2-4 of the element as written.
                    element.node_ids[4..].copy_from_slice(&[n[6], n[5], n[4], n[7], n[9], n[8]]);
                }
                turned += 1;
            }
        }
        for _ in 0..turned {
            self.supported("CTETRA (corners reordered)");
        }
        let mut mirrored = 0;
        for element in &mut self.model.elements {
            if element.element_type != "CHEXA" || !matches!(element.node_ids.len(), 8 | 20) {
                continue;
            }
            if element.node_ids.len() == 20 {
                // Nastran numbers the edges of the first face (G9-G12), then the edges from it to
                // the opposite face (G13-G16), then the edges of that face (G17-G20). Abaqus's
                // C3D20 numbers the edges of the opposite face before the edges between the two.
                let n = element.node_ids.clone();
                element.node_ids[12..16].copy_from_slice(&n[16..20]);
                element.node_ids[16..20].copy_from_slice(&n[12..16]);
            }
            let corners: Option<Vec<[f64; 3]>> = [0, 1, 3, 4]
                .iter()
                .map(|k| place.get(&element.node_ids[*k]).copied())
                .collect();
            let Some(p) = corners else { continue };
            let edge = |k: usize| [p[k][0] - p[0][0], p[k][1] - p[0][1], p[k][2] - p[0][2]];
            let (a, b, c) = (edge(1), edge(2), edge(3));
            let turn = (a[1] * b[2] - a[2] * b[1]) * c[0]
                + (a[2] * b[0] - a[0] * b[2]) * c[1]
                + (a[0] * b[1] - a[1] * b[0]) * c[2];
            if turn < 0.0 {
                // Seen from G5, G1 to G4 turn clockwise. The mirror image across the middle of
                // the two faces turns the other way: the faces' corners and edges change places,
                // and the edges between the faces stay.
                let n = element.node_ids.clone();
                element.node_ids[..4].copy_from_slice(&n[4..8]);
                element.node_ids[4..8].copy_from_slice(&n[..4]);
                if n.len() == 20 {
                    element.node_ids[8..12].copy_from_slice(&n[12..16]);
                    element.node_ids[12..16].copy_from_slice(&n[8..12]);
                }
                mirrored += 1;
            }
        }
        for _ in 0..mirrored {
            self.supported("CHEXA (faces reordered)");
        }
        if let Some(scale) = self.wtmass {
            for material in &mut self.model.materials {
                if let Some(density) = material.density.as_mut() {
                    *density *= scale;
                }
            }
        }
        self.constraints();
        self.selected_loads()?;
        self.selected_temperatures()?;
        match self.select_method {
            Some(sid) => match self.eigrl.remove(&sid) {
                Some((step, left_out)) => {
                    self.model.frequency = Some(step);
                    self.supported("EIGRL");
                    for key in left_out {
                        self.unsupported(key);
                    }
                }
                None => self.unsupported(format!("METHOD = {sid} (no EIGRL {sid})")),
            },
            None => {}
        }
        for _ in 0..self.eigrl.len() {
            self.unsupported("EIGRL (set not selected)");
        }
        Ok(())
    }

    /// Supports from `GRID PS`, and from the constraint set that `SPC =` selects, as
    /// `Displacement` conditions on node sets named for the set and its components.
    fn constraints(&mut self) {
        let mut groups: BTreeMap<String, (BTreeSet<u64>, Vec<u8>, f64)> = BTreeMap::new();
        let mut rotations = 0;
        for (grid, held) in std::mem::take(&mut self.permanent) {
            let (on, off): (Vec<u8>, Vec<u8>) = held.iter().partition(|c| **c <= 3);
            rotations += usize::from(!off.is_empty());
            if !on.is_empty() {
                let digits: String = on.iter().map(|c| char::from(b'0' + c)).collect();
                let entry = groups
                    .entry(format!("PS {digits}"))
                    .or_insert_with(|| (BTreeSet::new(), on.clone(), 0.0));
                entry.0.insert(grid);
            }
        }
        let members = match self.select_spc {
            Some(sid) => {
                if let Some(members) = self.spcadd.remove(&sid) {
                    self.supported("SPCADD");
                    let mut seen = BTreeSet::new();
                    members.into_iter().filter(|m| seen.insert(*m)).collect()
                } else {
                    vec![sid]
                }
            }
            None => Vec::new(),
        };
        let mut singles: Vec<(u64, u8, f64)> = Vec::new();
        for member in members {
            let lines = self.spc1.remove(&member).unwrap_or_default();
            let points = self.spc.remove(&member).unwrap_or_default();
            if lines.is_empty() && points.is_empty() {
                let sid = self.select_spc.unwrap_or(member);
                self.unsupported(format!("SPC = {sid} (no SPC or SPC1 set {member})"));
                continue;
            }
            let patterns: BTreeSet<Vec<u8>> = lines
                .iter()
                .map(|line| {
                    line.components
                        .iter()
                        .copied()
                        .filter(|c| *c <= 3)
                        .collect()
                })
                .filter(|on: &Vec<u8>| !on.is_empty())
                .collect();
            for line in lines {
                self.supported("SPC1");
                let (on, off): (Vec<u8>, Vec<u8>) = line.components.iter().partition(|c| **c <= 3);
                rotations += usize::from(!off.is_empty());
                if on.is_empty() {
                    continue;
                }
                let digits: String = on.iter().map(|c| char::from(b'0' + c)).collect();
                let name = if patterns.len() == 1 {
                    format!("SPC {member}")
                } else {
                    format!("SPC {member}, components {digits}")
                };
                let grids: Vec<u64> = match line.grids {
                    Grids::List(grids) => grids,
                    Grids::Through(first, last) => {
                        self.node_ids.range(first..=last).copied().collect()
                    }
                };
                let entry = groups
                    .entry(name)
                    .or_insert_with(|| (BTreeSet::new(), on.clone(), 0.0));
                entry.0.extend(grids);
            }
            for (grid, components, value) in points {
                self.supported("SPC");
                let (on, off): (Vec<u8>, Vec<u8>) = components.iter().partition(|c| **c <= 3);
                rotations += usize::from(!off.is_empty());
                singles.extend(on.into_iter().map(|c| (grid, c, value)));
            }
        }
        for _ in 0..rotations {
            self.unsupported(NASTRAN_ROTATION);
        }
        for (name, (grids, components, value)) in groups {
            self.model
                .node_sets
                .insert(name.clone(), grids.into_iter().collect());
            for dof in components {
                self.model
                    .mechanical
                    .push(FeMechanicalCondition::Displacement {
                        set_name: name.clone(),
                        dof,
                        value,
                    });
            }
        }
        for (grid, dof, value) in singles {
            self.model
                .mechanical
                .push(FeMechanicalCondition::Displacement {
                    set_name: grid.to_string(),
                    dof,
                    value,
                });
        }
        let unselected: Vec<usize> = vec![
            self.spc1.values().map(Vec::len).sum(),
            self.spc.values().map(Vec::len).sum(),
            self.spcadd.len(),
        ];
        for (key, n) in [
            "SPC1 (set not selected)",
            "SPC (set not selected)",
            "SPCADD (set not selected)",
        ]
        .into_iter()
        .zip(unselected)
        {
            for _ in 0..n {
                self.unsupported(key);
            }
        }
    }

    /// The forces, gravity and pressures of the load set that `LOAD =` selects, directly or as
    /// a `LOAD` combination.
    fn selected_loads(&mut self) -> Result<(), IoError> {
        let terms = match self.select_load {
            Some(sid) => match self.combinations.remove(&sid) {
                Some((overall, terms)) => {
                    self.supported("LOAD");
                    terms
                        .into_iter()
                        .map(|(scale, set)| (overall * scale, set))
                        .collect()
                }
                None => vec![(1.0, sid)],
            },
            None => Vec::new(),
        };
        let corners: BTreeMap<u64, (String, Vec<u64>)> = self
            .model
            .elements
            .iter()
            .map(|e| (e.id, (e.element_type.clone(), e.node_ids.clone())))
            .collect();
        let mut gravity = false;
        for (scale, set) in terms {
            let Some(loads) = self.loads.remove(&set) else {
                let sid = self.select_load.unwrap_or(set);
                self.unsupported(format!("LOAD = {sid} (no FORCE, GRAV or PLOAD4 set {set})"));
                continue;
            };
            for (grid, basic, force, along) in loads.force {
                self.supported("FORCE");
                if !basic {
                    self.unsupported("FORCE (coordinate system)");
                    continue;
                }
                for (axis, n) in along.iter().enumerate() {
                    if *n != 0.0 {
                        self.model
                            .mechanical
                            .push(FeMechanicalCondition::ConcentratedForce {
                                set_name: grid.to_string(),
                                dof: [1, 2, 3][axis],
                                value: scale * force * n,
                            });
                    }
                }
            }
            for (basic, magnitude, direction) in loads.gravity {
                self.supported("GRAV");
                if !basic {
                    self.unsupported("GRAV (coordinate system)");
                    continue;
                }
                gravity = true;
                self.model.mechanical.push(FeMechanicalCondition::Gravity {
                    set_name: NASTRAN_ALL_ELEMENTS.to_owned(),
                    magnitude: scale * magnitude,
                    direction,
                });
            }
            for load in loads.pressure {
                self.supported("PLOAD4");
                if let Some(key) = load.left_out {
                    self.unsupported(key);
                    continue;
                }
                let Some((kind, nodes)) = corners.get(&load.element) else {
                    return Err(malformed(
                        load.at,
                        format!(
                            "PLOAD4 names element {}, which the deck does not define",
                            load.element
                        ),
                    ));
                };
                let hexahedron = kind == "CHEXA" && matches!(nodes.len(), 8 | 20);
                if !hexahedron && (kind != "CTETRA" || nodes.len() < 4) {
                    self.unsupported(format!("PLOAD4 (on {kind})"));
                    continue;
                }
                let corners = if hexahedron { 8 } else { 4 };
                let at = |grid: u64| nodes[..corners].iter().position(|node| *node == grid);
                let face = match (at(load.corner), load.opposite.and_then(at)) {
                    // The face on which G1 and G34 are opposite corners, by its Abaqus label: S1
                    // (1-2-3-4), S2 (5-8-7-6), S3 (1-5-6-2), S4 (2-6-7-3), S5 (3-7-8-4), S6
                    // (4-8-5-1). The CHEXA is in Abaqus's order by now.
                    (Some(corner), Some(opposite)) if hexahedron => HEX_FACE_CORNERS
                        .iter()
                        .position(|face| {
                            (0..4).any(|k| face[k] == corner && face[(k + 2) % 4] == opposite)
                        })
                        .map(|side| ["P1", "P2", "P3", "P4", "P5", "P6"][side]),
                    // The face that holds G1 and not G34, by the Abaqus label of the face opposite
                    // each corner: S1 (1-2-3), S2 (1-4-2), S3 (2-4-3), S4 (3-4-1).
                    (Some(corner), Some(opposite)) if corner != opposite => {
                        Some(["P3", "P4", "P2", "P1"][opposite])
                    }
                    _ => None,
                };
                let Some(face) = face else {
                    let rule = if hexahedron {
                        "opposite corners of one of its faces"
                    } else {
                        "two of its corners"
                    };
                    return Err(malformed(
                        load.at,
                        format!(
                            "PLOAD4 on element {}: G1 and G34 must be {rule}",
                            load.element
                        ),
                    ));
                };
                self.model.mechanical.push(FeMechanicalCondition::Pressure {
                    set_name: load.element.to_string(),
                    face: face.to_owned(),
                    pressure: scale * load.pressure,
                });
            }
        }
        if gravity {
            let all: Vec<u64> = self.model.elements.iter().map(|e| e.id).collect();
            self.model
                .element_sets
                .insert(NASTRAN_ALL_ELEMENTS.to_owned(), all);
        }
        let mut unselected = [0_usize; 3];
        for loads in self.loads.values() {
            unselected[0] += loads.force.len();
            unselected[1] += loads.gravity.len();
            unselected[2] += loads.pressure.len();
        }
        for (key, n) in [
            "FORCE (set not selected)",
            "GRAV (set not selected)",
            "PLOAD4 (set not selected)",
        ]
        .into_iter()
        .zip(unselected)
        {
            for _ in 0..n {
                self.unsupported(key);
            }
        }
        for _ in 0..self.combinations.len() {
            self.unsupported("LOAD (set not selected)");
        }
        Ok(())
    }

    /// The temperatures that `TEMPERATURE(LOAD) =` selects
    /// (`frankensim-extreal-program-f85xj.11.11`): each grid point's `TEMP` in the set, or else the
    /// set's `TEMPD`, as the load's temperature, and as the initial one the same of the set that
    /// `TEMPERATURE(INITIAL) =` selects, or else the `TREF` of the materials that expand, which
    /// must then all be the same. Each such material keeps its `A`, so its thermal strain is A
    /// times the change. A deck that selects no temperature load keeps every `TEMP` and `TEMPD`
    /// as a `PrescribedTemperature`, as it always has, and counts each A as not read.
    fn selected_temperatures(&mut self) -> Result<(), IoError> {
        let cards = std::mem::take(&mut self.temperatures);
        let expansions = std::mem::take(&mut self.expansions);
        let Some(load) = self.select_temperature else {
            for (sid, grid, temperature, _) in cards {
                self.model
                    .boundary_conditions
                    .push(FeBoundaryCondition::PrescribedTemperature {
                        set_name: grid.unwrap_or(sid).to_string(),
                        temperature_k: temperature,
                    });
            }
            for _ in 0..expansions.len() {
                self.unsupported("MAT1 (thermal expansion)");
            }
            if self.select_initial.is_some() {
                self.unsupported("TEMPERATURE(INITIAL) (no TEMPERATURE(LOAD))");
            }
            return Ok(());
        };
        let mut sets = TemperatureSets::new();
        for (sid, grid, temperature, at) in cards {
            let set = sets.entry(sid).or_default();
            let twice = match grid {
                Some(grid) => set.0.insert(grid, temperature).is_some(),
                None => set.1.replace(temperature).is_some(),
            };
            if twice {
                let what = grid.map_or_else(|| "TEMPD".to_owned(), |g| format!("grid point {g}"));
                return Err(malformed(
                    at,
                    format!("temperature set {sid} gives {what} a second temperature"),
                ));
            }
        }
        let now = self.temperature_set(&mut sets, load, "TEMPERATURE(LOAD)");
        let initial = match self.select_initial {
            Some(sid) => self.temperature_set(&mut sets, sid, "TEMPERATURE(INITIAL)"),
            None => {
                let mut references = expansions.values().map(|(_, reference)| *reference);
                let first = references.next();
                if references.any(|reference| Some(reference) != first) {
                    self.unsupported(NASTRAN_REFERENCES);
                    None
                } else {
                    first
                        .filter(|reference| *reference != 0.0)
                        .map(|reference| {
                            self.node_ids
                                .iter()
                                .map(|grid| (*grid, reference))
                                .collect()
                        })
                }
            }
        };
        for (values, initial) in [(initial, true), (now, false)] {
            for (grid, temperature) in values.into_iter().flatten() {
                self.model.temperatures.push(FeTemperature {
                    set_name: grid.to_string(),
                    temperature,
                    initial,
                });
            }
        }
        for (mid, (alpha, _)) in expansions {
            self.material(mid).expansion = Some(alpha);
        }
        for (points, default) in sets.into_values() {
            for _ in 0..points.len() {
                self.unsupported("TEMP (set not selected)");
            }
            if default.is_some() {
                self.unsupported("TEMPD (set not selected)");
            }
        }
        Ok(())
    }

    /// Every grid point's temperature in set `sid`: its `TEMP`, or else the set's `TEMPD`. A grid
    /// point with neither, and a `TEMP` of a grid point the deck does not define, are counted
    /// under `statement`, and so is a set that does not exist.
    fn temperature_set(
        &mut self,
        sets: &mut TemperatureSets,
        sid: u64,
        statement: &str,
    ) -> Option<Vec<(u64, f64)>> {
        let Some((points, default)) = sets.remove(&sid) else {
            self.unsupported(format!("{statement} = {sid} (no TEMP or TEMPD set {sid})"));
            return None;
        };
        let mut values = Vec::with_capacity(self.node_ids.len());
        let mut missing = 0_usize;
        for grid in &self.node_ids {
            match points.get(grid).copied().or(default) {
                Some(temperature) => values.push((*grid, temperature)),
                None => missing += 1,
            }
        }
        let strays = points
            .keys()
            .filter(|grid| !self.node_ids.contains(grid))
            .count();
        for _ in 0..missing {
            self.unsupported(format!("{statement} (a grid point without a temperature)"));
        }
        for _ in 0..strays {
            self.unsupported(format!("{statement} (TEMP of a grid point not defined)"));
        }
        Some(values)
    }
}

/// Parse a Nastran bulk data file (`.bdf`, `.dat`, `.nas`): its geometry, the linear static and
/// normal modes subset of the executive and case control, and the heat properties and
/// temperatures it holds.
///
/// Small-field, large-field (`GRID*`) and free-field (comma) lines are read, with continuation
/// lines that begin with `+`, `*`, a comma or a blank first field, as are Nastran's reals with a
/// short exponent (`7.85-9`). Lines before `BEGIN BULK` are the executive and case control; a
/// file without `BEGIN BULK` is all bulk data, and selects nothing. The reader keeps:
///
/// - `GRID`, and `CTETRA`, `CHEXA`, `CPENTA`, `CPYRAM`, `CTRIA3` and `CQUAD4` elements, each in
///   the element set `PID n` of its property. A `CTETRA` whose first three corners do not turn
///   anticlockwise seen from the fourth is turned, with its edge nodes, since Nastran takes either
///   order and FrankenSim's readers keep the Abaqus one. For the same reason
///   (`frankensim-extreal-program-f85xj.11.9`) a `CHEXA` of 20 grid points has its edge nodes in
///   the order of an Abaqus `C3D20` (the edges of the second face before those between the
///   faces), and a `CHEXA` of 8 or 20 whose first face does not turn anticlockwise seen from G5
///   is mirrored, its two faces changing places;
/// - `MAT1` (two of E, G and NU give the third; three must agree), scaled by `PARAM,WTMASS` in
///   its density, `MAT4` and isotropic `MAT5`, as the material named by its number, and `PSOLID`
///   as the section of its property's elements;
/// - from `SOL 101` (`SESTATIC`) or `SOL 103` (`SEMODES`) and one subcase, the constraint set of
///   `SPC =` (`SPC1`, `SPC`, `SPCADD`) and the `GRID` PS constraints as `Displacement`
///   conditions, the load set of `LOAD =` (`FORCE`, `GRAV`, `PLOAD4` on the faces of tetrahedra
///   and hexahedra, `LOAD` combinations) as forces, gravity and pressures, and the `EIGRL` of
///   `METHOD =` as the eigenvalue request;
/// - with `TEMPERATURE(LOAD) =` (or `TEMP`, `LOAD` or `BOTH`, the default), each grid point's
///   temperature in the selected set (its `TEMP`, or else the set's `TEMPD`) as a step
///   temperature, and as the initial one that of the set `TEMPERATURE(INITIAL) =` selects, or
///   else the `TREF` that every expanding `MAT1` gives, and each `MAT1`'s A as its expansion
///   (`frankensim-extreal-program-f85xj.11.11`); without it, `TEMP` and `TEMPD` as prescribed
///   temperatures.
///
/// Every card and statement is counted, and a set the case control does not select is counted
/// as not selected. Line numbers in errors count from 1.
///
/// # Errors
/// [`IoError::Malformed`] for a field that cannot be read (never a default in its place), a grid
/// point, element, material, property or set defined twice, a continuation line before any card,
/// a free-field line with too many fields or a fixed-field line past column 80, a `PLOAD4` that
/// names no element or no face of it, and, when a temperature load is selected, a temperature set
/// that gives a grid point, or its `TEMPD`, twice; [`IoError::ResourceBound`] past
/// [`MAX_ELEMENTS`] grid points or elements.
pub fn parse_nastran_bdf(input: &str) -> Result<(Quarantined<FeModel>, InpBdfReceipt), IoError> {
    let lines: Vec<(usize, &str)> = input.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    let (control, bulk) = match lines.iter().position(|(_, line)| is_begin_bulk(line)) {
        Some(k) => (&lines[..k], &lines[k + 1..]),
        None => (&lines[..0], &lines[..]),
    };
    let mut reader = NastranReader::new();
    reader.control(control)?;
    reader.bulk(bulk)?;
    reader.finish()?;
    let model = reader.model;

    let supported_total: usize = model.supported_cards.values().sum();
    let unsupported_total: usize = model.unsupported_cards.values().sum();

    let content_hash = hash_fe_model("org.frankensim.bdf.receipt.v3", &model);

    let receipt = InpBdfReceipt {
        dialect: model.dialect.clone(),
        node_count: model.nodes.len(),
        element_count: model.elements.len(),
        material_count: model.materials.len(),
        supported_card_count: supported_total,
        unsupported_card_count: unsupported_total,
        content_hash,
    };

    let source_receipt = ImportReceipt {
        format: "nastran-bdf",
        source_hash: fs_obs::fnv1a64(input.as_bytes()),
        parser_version: crate::VERSION,
        parsed: (model.nodes.len(), model.elements.len()),
    };

    Ok((Quarantined::new(model, source_receipt, Vec::new()), receipt))
}

#[cfg(test)]
mod tests {
    use super::FeBoundaryCondition::{
        BodyFlux, ConcentratedFlux, ConvectiveFilm, PrescribedTemperature, SurfaceFlux,
    };
    use super::*;

    fn model(deck: &str) -> FeModel {
        parse_abaqus_inp(deck)
            .expect("the deck reads")
            .0
            .into_inner()
    }

    fn refused(deck: &str) -> String {
        parse_abaqus_inp(deck)
            .expect_err("the deck is refused")
            .to_string()
    }

    /// Loads keep their labels and values, set lines may continue, name
    /// other sets or generate members, and output requests that begin like
    /// data keywords are counted, not read as data.
    #[test]
    fn abaqus_loads_sections_and_sets_are_read() {
        let deck = "\
*Heading
two tets
*Node, nset=all
1, 0., 0., 0.
2, 1., 0., 0.
3, 0., 1., 0.
4, 0., 0., 1.
5, 1.0D0, 1., 1.
*Element, type=DC3D4, elset=body
1, 1, 2, 3,
4
2, 2, 3, 4, 5
*Nset, nset=base
1, 2,
3
*Elset, elset=both, generate
1, 2
*Elset, elset=again
body
*Material, name=Al
*Conductivity
167., 20.
*Density
2700.
*Solid Section, elset=BODY, material=al
*Boundary
base, 11, 11, 20.
4, 11
5, 1, 3
*Step
*Heat Transfer, steady state
1., 1.
*Film
1, F2, 25., 10.
*Dflux
body, BF, 1000.
2, S3, 50.
*Cflux
5, 11, 2.5
*Node Print, nset=all
NT
*End Step
";
        let model = model(deck);
        assert_eq!(model.nodes.len(), 5);
        assert_eq!(model.nodes[4].coords, [1.0, 1.0, 1.0]);
        assert_eq!(model.elements[0].node_ids, vec![1, 2, 3, 4]);
        assert_eq!(model.elements[1].element_type, "DC3D4");
        assert_eq!(model.node_sets["ALL"], vec![1, 2, 3, 4, 5]);
        assert_eq!(model.node_sets["BASE"], vec![1, 2, 3]);
        for set in ["BODY", "BOTH", "AGAIN"] {
            assert_eq!(model.element_sets[set], vec![1, 2], "{set}");
        }
        assert_eq!(model.materials[0].name, "AL");
        assert_eq!(model.materials[0].thermal_conductivity, Some(167.0));
        assert_eq!(model.materials[0].density, Some(2700.0));
        assert_eq!(
            model.sections,
            vec![FeSection {
                element_set: "BODY".into(),
                material: "AL".into()
            }]
        );
        assert_eq!(
            model.boundary_conditions,
            vec![
                PrescribedTemperature {
                    set_name: "BASE".into(),
                    temperature_k: 20.0
                },
                PrescribedTemperature {
                    set_name: "4".into(),
                    temperature_k: 0.0
                },
                ConvectiveFilm {
                    set_name: "1".into(),
                    face: "F2".into(),
                    h_coeff: 10.0,
                    ambient_k: 25.0
                },
                BodyFlux {
                    set_name: "BODY".into(),
                    flux_w_m3: 1000.0
                },
                SurfaceFlux {
                    set_name: "2".into(),
                    face: "S3".into(),
                    flux_w_m2: 50.0
                },
                ConcentratedFlux {
                    set_name: "5".into(),
                    flux_w: 2.5
                },
            ]
        );
        assert_eq!(model.supported_cards["*HEAT TRANSFER, STEADY STATE"], 1);
        assert_eq!(model.supported_cards["*STEP"], 1);
        assert_eq!(
            model.mechanical,
            (1..=3)
                .map(|dof| FeMechanicalCondition::Displacement {
                    set_name: "5".into(),
                    dof,
                    value: 0.0
                })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            model.unsupported_cards,
            BTreeMap::from([("*HEADING".to_owned(), 1), ("*NODE PRINT".to_owned(), 1),])
        );
    }

    /// The `*FREQUENCY` data line: number of modes, lowest and highest
    /// frequency of interest, blank fields left out; the subspace
    /// eigensolver's line has no lowest. A shift and solver controls are
    /// counted and not kept, a parameter that changes the problem is
    /// counted as not read, and the request is part of the model's hash.
    #[test]
    fn abaqus_frequency_requests_are_read_in_both_layouts() {
        let lanczos = model(
            "*STEP\n*FREQUENCY, EIGENSOLVER=LANCZOS, NORMALIZATION=MASS\n\
             10, 5., 2000., -100., 7\n*END STEP\n",
        );
        let step = |modes, lowest, highest| {
            Some(FeFrequencyStep {
                modes,
                lowest,
                highest,
            })
        };
        assert_eq!(lanczos.frequency, step(Some(10), Some(5.0), Some(2000.0)));
        for card in [
            "*FREQUENCY",
            "*FREQUENCY (shift)",
            "*FREQUENCY (solver controls)",
        ] {
            assert_eq!(lanczos.supported_cards.get(card), Some(&1), "{card}");
        }
        let subspace = model("*FREQUENCY, EIGENSOLVER=SUBSPACE\n4, 300.\n");
        assert_eq!(subspace.frequency, step(Some(4), None, Some(300.0)));
        assert_eq!(
            model("*FREQUENCY\n6\n").frequency,
            step(Some(6), None, None)
        );
        assert_eq!(
            model("*FREQUENCY\n, , 50.\n").frequency,
            step(None, None, Some(50.0))
        );
        assert_eq!(model("*FREQUENCY\n").frequency, step(None, None, None));
        let coupled = model("*FREQUENCY, ACOUSTIC COUPLING=ON\n6\n");
        assert_eq!(coupled.frequency, None);
        assert_eq!(
            coupled
                .unsupported_cards
                .get("*FREQUENCY, ACOUSTIC COUPLING=ON"),
            Some(&1)
        );
        let hash = |deck: &str| {
            parse_abaqus_inp(deck)
                .expect("the deck reads")
                .1
                .content_hash
        };
        assert_ne!(hash("*FREQUENCY\n6\n"), hash("*FREQUENCY\n7\n"));
        assert_ne!(hash("*FREQUENCY\n6\n"), hash("*FREQUENCY\n6, 1.\n"));
    }

    /// Thermal expansion and temperatures (`frankensim-extreal-program-f85xj.11.10`): an
    /// isotropic constant `*EXPANSION` is its material's coefficient, initial and step
    /// temperatures are kept in deck order with their targets, and a temperature table, another
    /// TYPE, a FILE, OP=NEW and values through a section are named and not kept. The hash sees
    /// every one of them.
    #[test]
    fn abaqus_expansion_and_temperatures_are_read() {
        let model = model(
            "*NODE, NSET=ALL\n1, 0., 0., 0.\n2, 1., 0., 0.\n\
             *MATERIAL, NAME=STEEL\n*ELASTIC\n2.1E11, 0.3\n*EXPANSION, ZERO=20.\n1.2E-5\n\
             *MATERIAL, NAME=WARM\n*EXPANSION\n1.2E-5, 20.\n1.4E-5, 400.\n\
             *MATERIAL, NAME=WOOD\n*EXPANSION, TYPE=ORTHO\n3.E-6, 3.E-5, 3.E-5\n\
             *INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL, 20.\n2, 25.\n\
             *INITIAL CONDITIONS, TYPE=STRESS\n1, 1.E6, 0., 0., 0., 0., 0.\n\
             *STEP\n*STATIC\n*TEMPERATURE\nALL, 120.\n1, 100., 90.\n\
             *TEMPERATURE, FILE=heat.odb\n*TEMPERATURE, OP=NEW\n2, 50.\n*END STEP\n",
        );
        let expansion: Vec<Option<f64>> = model.materials.iter().map(|m| m.expansion).collect();
        assert_eq!(expansion, vec![Some(1.2e-5), None, None]);
        let at = |set: &str, temperature, initial| FeTemperature {
            set_name: set.into(),
            temperature,
            initial,
        };
        assert_eq!(
            model.temperatures,
            vec![
                at("ALL", 20.0, true),
                at("2", 25.0, true),
                at("ALL", 120.0, false)
            ]
        );
        assert_eq!(model.supported_cards.get("*EXPANSION"), Some(&2));
        assert_eq!(model.supported_cards.get("*INITIAL CONDITIONS"), Some(&1));
        assert_eq!(model.supported_cards.get("*TEMPERATURE"), Some(&1));
        for card in [
            "*EXPANSION (temperature table)",
            "*EXPANSION, TYPE=ORTHO",
            "*INITIAL CONDITIONS, TYPE=STRESS",
            "*TEMPERATURE (values through a section)",
            "*TEMPERATURE, FILE=HEAT.ODB",
            "*TEMPERATURE, OP=NEW",
        ] {
            assert_eq!(model.unsupported_cards.get(card), Some(&1), "{card}");
        }
        let hash = |deck: &str| {
            parse_abaqus_inp(deck)
                .expect("the deck reads")
                .1
                .content_hash
        };
        let heated = "*NODE\n1, 0., 0., 0.\n*MATERIAL, NAME=A\n*EXPANSION\n1.E-5\n\
                      *STEP\n*STATIC\n*TEMPERATURE\n1, 100.\n*END STEP\n";
        assert_ne!(hash(heated), hash(&heated.replace("1.E-5", "2.E-5")));
        assert_ne!(hash(heated), hash(&heated.replace("1, 100.", "1, 101.")));
        let initial = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n1, 100.\n*STEP\n";
        assert_ne!(hash(heated), hash(&heated.replace("*STEP\n", initial)));
    }

    /// OP=NEW takes away what earlier steps gave. In the one step of a deck there is nothing to
    /// take away, so its cards read as without it: each kind opened with an empty card, as
    /// PrePoMax writes it, or every card marked, as Abaqus/CAE does. Where something of the kind
    /// stands above it, the card is named and not read.
    #[test]
    fn op_new_reads_as_op_mod_where_nothing_stands_before_it() {
        let deck = |step: &str| {
            model(&format!(
                "*NODE, NSET=ALL\n1, 0., 0., 0.\n2, 1., 0., 0.\n3, 0., 1., 0.\n4, 0., 0., 1.\n\
                 *ELEMENT, TYPE=C3D4, ELSET=BODY\n1, 1, 2, 3, 4\n{step}*END STEP\n"
            ))
        };
        let plain = deck(
            "*STEP\n*STATIC\n*BOUNDARY\n1, 1, 3\n*BOUNDARY\n2, 2\n*CLOAD\n4, 3, -1.\n\
             *DLOAD\nBODY, P2, 5.\n*TEMPERATURE\nALL, 50.\n",
        );
        let opened = deck(
            "*STEP\n*STATIC\n*Boundary, op=New\n*BOUNDARY\n1, 1, 3\n*BOUNDARY\n2, 2\n\
             *Cload, op=New\n*Dload, op=New\n*CLOAD\n4, 3, -1.\n*DLOAD\nBODY, P2, 5.\n\
             *Temperature, op=New\n*TEMPERATURE\nALL, 50.\n",
        );
        let marked = deck(
            "*STEP\n*STATIC\n*BOUNDARY, OP=NEW\n1, 1, 3\n*BOUNDARY, OP=NEW\n2, 2\n\
             *CLOAD, OP=NEW\n4, 3, -1.\n*DLOAD, OP=NEW\nBODY, P2, 5.\n\
             *TEMPERATURE, OP=NEW\nALL, 50.\n",
        );
        for new in [&opened, &marked] {
            assert_eq!(new.mechanical, plain.mechanical);
            assert_eq!(new.temperatures, plain.temperatures);
            assert!(
                new.unsupported_cards.is_empty(),
                "{:?}",
                new.unsupported_cards
            );
        }
        assert_eq!(plain.mechanical.len(), 6);
        // A support given with the model, a load of an earlier step, and one of this step under
        // a card without OP=NEW.
        for (card, step) in [
            (
                "*BOUNDARY, OP=NEW",
                "*BOUNDARY\n1, 1, 3\n*STEP\n*STATIC\n*BOUNDARY, OP=NEW\n2, 2\n",
            ),
            (
                "*DLOAD, OP=NEW",
                "*STEP\n*STATIC\n*DLOAD, OP=NEW\nBODY, P2, 5.\n*END STEP\n\
                 *STEP\n*STATIC\n*DLOAD, OP=NEW\nBODY, P1, 5.\n",
            ),
            (
                "*CLOAD, OP=NEW",
                "*STEP\n*STATIC\n*CLOAD\n4, 3, -1.\n*CLOAD, OP=NEW\n4, 2, -1.\n",
            ),
        ] {
            let model = deck(step);
            assert_eq!(model.unsupported_cards.get(card), Some(&1), "{card}");
            assert_eq!(
                model.mechanical.len(),
                if card.starts_with("*B") { 3 } else { 1 }
            );
        }
    }

    /// The linear static subset: isotropic elasticity, supports by degree of
    /// freedom or by type, forces, pressures on faces, gravity, rotation and body
    /// forces, and the step's procedure; rotations, moments and the parts of
    /// cards it does not take are named in the census.
    #[test]
    fn abaqus_static_supports_and_loads_are_read() {
        use FeMechanicalCondition::{
            BodyForce, Centrifugal, ConcentratedForce, Displacement, Gravity, Pressure,
        };
        let model = model(
            "*NODE, NSET=ALL\n1, 0., 0., 0.\n2, 1., 0., 0.\n3, 0., 1., 0.\n4, 0., 0., 1.\n\
             *ELEMENT, TYPE=C3D4, ELSET=BODY\n1, 1, 2, 3, 4\n\
             *MATERIAL, NAME=STEEL\n*ELASTIC\n2.1E11, 0.3\n*DENSITY\n7850.\n\
             *MATERIAL, NAME=WARM\n*ELASTIC, TYPE=ISOTROPIC\n2.0E11, 0.3, 20.\n1.8E11, 0.31, 400.\n\
             *SOLID SECTION, ELSET=BODY, MATERIAL=STEEL\n\
             *BOUNDARY\n1, ENCASTRE\n2, 2, 3, 0.001\n3, YSYMM\n4, 1, 11, 5.\n\
             *STEP, NLGEOM\n*STATIC\n0.1, 1.\n\
             *CLOAD\n4, 3, -100.\n4, 5, 2.\n\
             *DLOAD\nBODY, P2, 1.5E6\nBODY, GRAV, 9.81, 0., 0., -1.\n1, BY, 3.\n\
             BODY, CENTRIF, 10., 1., 2., 3., 0., 0., 1.\n\
             BODY, CORIO, 10., 0., 0., 0., 0., 0., 1.\n\
             *END STEP\n",
        );
        assert_eq!(model.materials[0].young_modulus, Some(2.1e11));
        assert_eq!(model.materials[0].poisson_ratio, Some(0.3));
        assert_eq!(model.materials[1].young_modulus, None);
        let held = |set: &str, dof, value| Displacement {
            set_name: set.into(),
            dof,
            value,
        };
        assert_eq!(
            model.mechanical,
            vec![
                held("1", 1, 0.0),
                held("1", 2, 0.0),
                held("1", 3, 0.0),
                held("2", 2, 0.001),
                held("2", 3, 0.001),
                held("3", 2, 0.0),
                held("4", 1, 5.0),
                held("4", 2, 5.0),
                held("4", 3, 5.0),
                ConcentratedForce {
                    set_name: "4".into(),
                    dof: 3,
                    value: -100.0
                },
                Pressure {
                    set_name: "BODY".into(),
                    face: "P2".into(),
                    pressure: 1.5e6
                },
                Gravity {
                    set_name: "BODY".into(),
                    magnitude: 9.81,
                    direction: [0.0, 0.0, -1.0]
                },
                BodyForce {
                    set_name: "1".into(),
                    dof: 2,
                    value: 3.0
                },
                Centrifugal {
                    set_name: "BODY".into(),
                    speed_squared: 10.0,
                    point: [1.0, 2.0, 3.0],
                    axis: [0.0, 0.0, 1.0]
                },
            ]
        );
        // Degree of freedom 11 on the same line is a temperature.
        assert_eq!(
            model.boundary_conditions,
            vec![PrescribedTemperature {
                set_name: "4".into(),
                temperature_k: 5.0
            }]
        );
        for card in [
            "*STEP",
            "*STATIC",
            "*STEP, NLGEOM",
            "*ELASTIC",
            "*CLOAD",
            "*DLOAD",
        ] {
            assert!(model.supported_cards.contains_key(card), "{card}");
        }
        assert_eq!(
            model.unsupported_cards,
            BTreeMap::from([
                ("*BOUNDARY (not displacement or temperature)".to_owned(), 1),
                ("*BOUNDARY (rotation)".to_owned(), 3),
                ("*CLOAD (moment)".to_owned(), 1),
                ("*DLOAD, CORIO".to_owned(), 1),
                ("*ELASTIC (temperature table)".to_owned(), 1),
            ])
        );
    }

    /// A number that cannot be read, a repeated definition or a missing
    /// field is refused with its line, never replaced by a default.
    #[test]
    fn abaqus_lines_that_cannot_be_read_are_refused_with_their_line() {
        for (deck, expected) in [
            (
                "*NODE\n1, 0., x, 0.\n",
                "malformed input at 2: node 1 coordinate 2: `x` is not a finite number",
            ),
            ("*NODE\n1, 0, 0, 0\n1, 1, 0, 0\n", "node 1 is defined twice"),
            ("*ELEMENT\n1, 1, 2, 3, 4\n", "does not say TYPE="),
            (
                "*NODE\n1,0,0,0\n*ELEMENT, TYPE=DC3D4\n1, 1, 2, 3,\n*STEP\n",
                "ends with a comma",
            ),
            ("*CONDUCTIVITY\n1.\n", "is not under a *MATERIAL"),
            ("*NSET, NSET=A\nB\n", "neither a number nor a node set"),
            (
                "*BOUNDARY\nA, 11, 11, hot\n",
                "*BOUNDARY magnitude: `hot` is not a finite number",
            ),
            (
                "*BOUNDARY\nA, 3, 1\n",
                "degrees of freedom 3 to 1 run backwards",
            ),
            ("*ELASTIC\n2E11, 0.3\n", "*ELASTIC is not under a *MATERIAL"),
            (
                "*MATERIAL, NAME=A\n*ELASTIC\n2E11\n",
                "Poisson's ratio is missing",
            ),
            ("*CLOAD\n1, 2\n", "*CLOAD magnitude is missing"),
            (
                "*DLOAD\nE, GRAV, 9.81, 0., 0.\n",
                "*DLOAD GRAV direction z is missing",
            ),
            ("*FILM\n1, F1, 20.\n", "film coefficient is missing"),
            (
                "*FREQUENCY\n6\n8\n",
                "*FREQUENCY has more than one data line",
            ),
            (
                "*FREQUENCY\n6, low\n",
                "*FREQUENCY lowest frequency: `low` is not a finite number",
            ),
            (
                "*MATERIAL, NAME=A\n*MATERIAL, NAME=a\n",
                "material A is defined twice",
            ),
        ] {
            let why = refused(deck);
            assert!(why.contains(expected), "{deck:?}: {why}");
        }
    }

    /// Cards and parts of cards the reader does not take are counted under a
    /// name that says what was left out, and their data is not kept.
    #[test]
    fn abaqus_cards_not_read_are_named_in_the_census() {
        let model = model(
            "*MATERIAL, NAME=A\n*CONDUCTIVITY\n10., 0.\n20., 100.\n\
             *CONDUCTIVITY, TYPE=ORTHO\n1., 2., 3.\n*BOUNDARY, AMPLITUDE=RAMP\nA, 11, 11, 5.\n\
             *FILM\n1, FNU\n*DFLUX\n1, S2NU, 4.\n*CFLUX\n1, 1, 2.\n*HEAT TRANSFER\n0.1, 1.\n\
             *RADIATE\n1, R1, 20., 0.8\n*COUPLED TEMPERATURE-DISPLACEMENT\n0.1, 1.\n\
             *UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE, SOLVER=SPOOLES\n",
        );
        assert_eq!(model.materials[0].thermal_conductivity, None);
        assert!(model.boundary_conditions.is_empty());
        for card in [
            "*CONDUCTIVITY (temperature table)",
            "*CONDUCTIVITY, TYPE=ORTHO",
            "*BOUNDARY, AMPLITUDE=RAMP",
            "*FILM, FNU",
            "*DFLUX, S2NU",
            "*CFLUX (not degree of freedom 11)",
            "*HEAT TRANSFER (transient)",
            "*RADIATE",
            "*COUPLED TEMPERATURE-DISPLACEMENT (transient)",
        ] {
            assert_eq!(
                model.unsupported_cards.get(card),
                Some(&1),
                "{card}: {:?}",
                model.unsupported_cards
            );
        }
        let steady = "*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE";
        assert_eq!(model.supported_cards.get(steady), Some(&1));
    }

    /// The part of the decks below as Abaqus/CAE writes it: two tetrahedra, a node set, an
    /// element set made by GENERATE and a solid section.
    const BLOCK: &str = "\
*Part, name=Block
*Node
      1,           0.,           0.,           0.
      2,           1.,           0.,           0.
      3,           0.,           1.,           0.
      4,           0.,           0.,           1.
      5,           1.,           1.,           1.
*Element, type=C3D4
1, 1, 2, 3, 4
2, 2, 3, 4, 5
*Nset, nset=Base
 1, 2, 3
*Elset, elset=All, generate
 1,  2,  1
** Section: Section-1
*Solid Section, elset=All, material=Steel
,
*End Part
";

    /// A deck as Abaqus/CAE writes it. With one instance and no motion the nodes and elements
    /// keep their numbers, the part's sets and sections are named through the instance, sets
    /// with INSTANCE= take its numbers, a node named through the instance is its number, and a
    /// *DSLOAD on a surface is the *DLOAD Pn on each of its faces; *SFILM and *DSFLUX are the
    /// *FILM and *DFLUX on the same faces (G3).
    #[test]
    fn abaqus_cae_parts_instances_and_surfaces_are_read() {
        let deck = format!(
            "*Heading\n** Job name: Job-1 Model name: Model-1\n\
             *Preprint, echo=NO, model=NO, history=NO, contact=NO\n{BLOCK}\
             *Assembly, name=Assembly\n*Instance, name=Block-1, part=Block\n*End Instance\n\
             *Nset, nset=Tip, instance=Block-1\n 5,\n*Nset, nset=Both\n Block-1.4, Block-1.Base\n\
             *Elset, elset=_Top_S2, internal, instance=Block-1\n 2,\n\
             *Surface, type=ELEMENT, name=Top\n_Top_S2, S2\nBlock-1.1, S3\n*End Assembly\n\
             *Material, name=Steel\n*Elastic\n2e11, 0.3\n*Step, name=Step-1, nlgeom=NO\n\
             *Static\n1., 1., 1e-05, 1.\n*Boundary\nBlock-1.Base, ENCASTRE\n\
             *Cload\nBlock-1.5, 2, -10.\n*Dsload\nTop, P, 1000.\n\
             *Dload\n, GRAV, 9.81, 0., 0., -1.\n\
             *Restart, write, frequency=0\n*Output, field, variable=PRESELECT\n*End Step\n"
        );
        let model = model(&deck);
        assert_eq!(
            model.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5]
        );
        assert_eq!(model.nodes[4].coords, [1.0, 1.0, 1.0]);
        assert_eq!(model.elements[1].id, 2);
        assert_eq!(model.elements[1].node_ids, vec![2, 3, 4, 5]);
        assert_eq!(model.node_sets["BLOCK-1.BASE"], vec![1, 2, 3]);
        assert_eq!(model.node_sets["TIP"], vec![5]);
        assert_eq!(model.node_sets["BOTH"], vec![4, 1, 2, 3]);
        assert_eq!(model.element_sets["BLOCK-1.ALL"], vec![1, 2]);
        assert_eq!(model.element_sets["_TOP_S2"], vec![2]);
        assert_eq!(
            model.sections,
            vec![FeSection {
                element_set: "BLOCK-1.ALL".into(),
                material: "STEEL".into()
            }]
        );
        let mut expected: Vec<FeMechanicalCondition> = (1..=3)
            .map(|dof| FeMechanicalCondition::Displacement {
                set_name: "BLOCK-1.BASE".into(),
                dof,
                value: 0.0,
            })
            .collect();
        expected.push(FeMechanicalCondition::ConcentratedForce {
            set_name: "5".into(),
            dof: 2,
            value: -10.0,
        });
        for (set_name, face) in [("_TOP_S2", "P2"), ("1", "P3")] {
            expected.push(FeMechanicalCondition::Pressure {
                set_name: set_name.into(),
                face: face.into(),
                pressure: 1000.0,
            });
        }
        // Gravity with no element set loads every element.
        expected.push(FeMechanicalCondition::Gravity {
            set_name: NASTRAN_ALL_ELEMENTS.into(),
            magnitude: 9.81,
            direction: [0.0, 0.0, -1.0],
        });
        assert_eq!(model.mechanical, expected);
        assert_eq!(model.element_sets[NASTRAN_ALL_ELEMENTS], vec![1, 2]);
        for card in [
            "*PART",
            "*END PART",
            "*ASSEMBLY",
            "*END ASSEMBLY",
            "*INSTANCE",
            "*END INSTANCE",
            "*SURFACE",
            "*DSLOAD",
        ] {
            assert_eq!(model.supported_cards.get(card), Some(&1), "{card}");
        }
        assert_eq!(
            model.unsupported_cards,
            BTreeMap::from([
                ("*BOUNDARY (rotation)".to_owned(), 1),
                ("*HEADING".to_owned(), 1),
                ("*OUTPUT".to_owned(), 1),
                ("*PREPRINT".to_owned(), 1),
                ("*RESTART".to_owned(), 1),
            ])
        );

        let heat = |loads: &str| {
            parse_abaqus_inp(&format!(
                "{BLOCK}*Assembly, name=A\n*Instance, name=B, part=Block\n*End Instance\n\
                 *Surface, name=Skin\nB.1, S1\nB.2, S4\n*End Assembly\n\
                 *Step\n*Heat Transfer, steady state\n{loads}*End Step\n"
            ))
            .expect("the heat deck reads")
            .0
            .into_inner()
            .boundary_conditions
        };
        let surface = heat("*Sfilm\nSkin, F, 20., 5.\n*Dsflux\nSkin, S, 300.\n");
        assert_eq!(surface.len(), 4);
        assert_eq!(
            surface,
            heat("*Film\n1, F1, 20., 5.\n2, F4, 20., 5.\n*Dflux\n1, S1, 300.\n2, S4, 300.\n")
        );
    }

    /// Two instances of one part: the second is numbered after the first, and its nodes are
    /// translated and then turned about the axis its second line gives. A quarter turn about z
    /// through (2, 0, 0) after a translation by (2, 0, 0) puts the part's node (1, 0, 0) at
    /// (2, 1, 0) and its node (0, 1, 0) at (1, 0, 0), and leaves (0, 0, 1) at (2, 0, 1).
    #[test]
    fn abaqus_instances_are_moved_and_numbered_after_each_other() {
        let model = model(&format!(
            "{BLOCK}*Assembly, name=A\n*Instance, name=A, part=Block\n*End Instance\n\
             *Instance, name=B, part=Block\n2., 0., 0.\n2., 0., 0., 2., 0., 1., 90.\n\
             *End Instance\n*Nset, nset=Ends, instance=B\n1, Base\n\
             *Nset, nset=Gen, instance=B, generate\n2, 4, 2\n*End Assembly\n\
             *Boundary\nB.2, 1, 3\nA.2, 1, 3\n"
        ));
        assert_eq!(
            model.nodes.iter().map(|node| node.id).collect::<Vec<_>>(),
            (1..=10).collect::<Vec<u64>>()
        );
        for (id, want) in [
            (6, [2.0, 0.0, 0.0]),
            (7, [2.0, 1.0, 0.0]),
            (8, [1.0, 0.0, 0.0]),
            (9, [2.0, 0.0, 1.0]),
            (10, [1.0, 1.0, 1.0]),
        ] {
            let got = model.nodes[id - 1].coords;
            for c in 0..3 {
                assert!((got[c] - want[c]).abs() < 1e-15, "node {id}: {got:?}");
            }
        }
        assert_eq!(model.nodes[1].coords, [1.0, 0.0, 0.0]);
        assert_eq!(
            model
                .elements
                .iter()
                .map(|element| (element.id, element.node_ids.clone()))
                .collect::<Vec<_>>(),
            vec![
                (1, vec![1, 2, 3, 4]),
                (2, vec![2, 3, 4, 5]),
                (3, vec![6, 7, 8, 9]),
                (4, vec![7, 8, 9, 10]),
            ]
        );
        assert_eq!(model.node_sets["A.BASE"], vec![1, 2, 3]);
        assert_eq!(model.node_sets["B.BASE"], vec![6, 7, 8]);
        assert_eq!(model.element_sets["B.ALL"], vec![3, 4]);
        assert_eq!(model.node_sets["ENDS"], vec![6, 6, 7, 8]);
        assert_eq!(model.node_sets["GEN"], vec![7, 9]);
        assert_eq!(
            model
                .sections
                .iter()
                .map(|section| section.element_set.as_str())
                .collect::<Vec<_>>(),
            vec!["A.ALL", "B.ALL"]
        );
        let targets: Vec<&str> = model
            .mechanical
            .iter()
            .map(|condition| match condition {
                FeMechanicalCondition::Displacement { set_name, .. } => set_name.as_str(),
                _ => "",
            })
            .collect();
        assert_eq!(targets, vec!["7", "7", "7", "2", "2", "2"]);
        assert_eq!(model.supported_cards["*INSTANCE"], 2);
    }

    /// A part, instance or surface named before it is defined, or defined twice, an *END
    /// without its beginning, a deck that ends inside a part, a third motion line or a
    /// rotation about no axis is refused with its line; a surface load the reader cannot place,
    /// and supports inside a part, are named in the census and not kept.
    #[test]
    fn abaqus_parts_and_surfaces_that_cannot_be_read() {
        let part = "*PART, NAME=P\n*NODE\n1, 0., 0., 0.\n*END PART\n";
        for (deck, expected) in [
            (
                "*INSTANCE, NAME=A, PART=Q\n*END INSTANCE\n".to_owned(),
                "malformed input at 1: *INSTANCE A names part Q, which no *PART above defines",
            ),
            (format!("{part}*PART, NAME=p\n"), "part P is defined twice"),
            (
                "*END PART\n".to_owned(),
                "*END PART without a *PART above it",
            ),
            (
                "*PART, NAME=P\n*NODE\n1, 0., 0., 0.\n".to_owned(),
                "malformed input at 1: the deck ends inside *PART P, which has no *END PART",
            ),
            (
                "*PART, NAME=P\n*PART, NAME=Q\n".to_owned(),
                "*PART begins inside *PART P, which has no *END PART above it",
            ),
            (
                format!("{part}*INSTANCE, NAME=A, PART=P\n1.\n2., 2., 2., 3., 3., 3., 4.\n0.\n"),
                "*INSTANCE A has more than two lines of translation and rotation",
            ),
            (
                format!(
                    "{part}*INSTANCE, NAME=A, PART=P\n0., 0., 0.\n1., 1., 1., 1., 1., 1., 30.\n\
                     *END INSTANCE\n"
                ),
                "instance A turns about an axis from a point to itself",
            ),
            (
                format!(
                    "{part}*INSTANCE, NAME=A, PART=P\n*END INSTANCE\n\
                     *INSTANCE, NAME=a, PART=P\n*END INSTANCE\n"
                ),
                "instance A is defined twice",
            ),
            (
                "*DSLOAD\nTop, P, 1.\n".to_owned(),
                "*DSLOAD names surface TOP, which no *SURFACE above defines",
            ),
            (
                "*NSET, NSET=S, INSTANCE=NONE\n1\n".to_owned(),
                "*NSET, INSTANCE=NONE names no *INSTANCE above it",
            ),
            (
                "*SURFACE, NAME=S\n1, S1\n*SURFACE, NAME=s\n".to_owned(),
                "surface S is defined twice",
            ),
            (
                "*SURFACE, NAME=S\n1, S1\n*DSLOAD\nS, P\n".to_owned(),
                "*DSLOAD pressure is missing",
            ),
            (
                "*DLOAD\n, P1, 5.\n".to_owned(),
                "*DLOAD element or set is missing",
            ),
        ] {
            let why = refused(&deck);
            assert!(why.contains(expected), "{deck:?}: {why}");
        }
        let model = model(
            "*SURFACE, TYPE=NODE, NAME=N\n1\n*SURFACE, NAME=E\n1\n*SURFACE, NAME=F\n1, S1\n\
             *SURFACE, NAME=G\n1, SPOS\n*DSLOAD\nN, P, 1.\nE, P, 1.\nF, TRVEC, 1., 0., 0., 1.\n\
             G, P, 1.\n*SFILM\nF, FNU\n*PART, NAME=P\n*BOUNDARY\n1, 1\n*MATERIAL, NAME=M\n\
             *END PART\n",
        );
        assert!(model.mechanical.is_empty() && model.boundary_conditions.is_empty());
        assert!(model.materials.is_empty());
        for card in [
            "*DSLOAD (on a node-based surface)",
            "*DSLOAD (on a surface whose faces are not named)",
            "*DSLOAD, TRVEC",
            "*DSLOAD (on faces other than S1 to S6)",
            "*SFILM, FNU",
            "*BOUNDARY (in a part)",
            "*MATERIAL (in a part)",
        ] {
            assert_eq!(
                model.unsupported_cards.get(card),
                Some(&1),
                "{card}: {:?}",
                model.unsupported_cards
            );
        }
    }

    fn nastran(deck: &str) -> FeModel {
        parse_nastran_bdf(deck)
            .expect("the deck reads")
            .0
            .into_inner()
    }

    fn nastran_refused(deck: &str) -> String {
        parse_nastran_bdf(deck)
            .expect_err("the deck is refused")
            .to_string()
    }

    /// One grid point written in small field, large field with a continuation, free field and
    /// with a tab reads to the same bits, Nastran's short exponents included, and a ten-node
    /// tetrahedron continues on its next line in each form.
    #[test]
    fn nastran_fields_are_read_in_small_large_and_free_form() {
        let small = |fields: &[&str]| -> String {
            let mut line = format!("{:<8}", fields[0]);
            for field in &fields[1..] {
                line.push_str(&format!("{field:>8}"));
            }
            line + "\n"
        };
        let deck = [
            "$ the same point four times\n".to_owned(),
            small(&["GRID", "1", "0", "1.5-3", "2.0", "-.5+1"]),
            format!(
                "{:<8}{:>16}{:>16}{:>16}{:>16}{:<8}\n",
                "GRID*", 2, 0, "1.5E-3", "2.0", "*G2"
            ),
            format!("{:<8}{:>16}\n", "*G2", "-5.0"),
            "GRID,3,,1.5D-3,2.,-5.\n".to_owned(),
            "GRID\t4\t\t1.5-3\t2.\t-5.0\n".to_owned(),
            small(&["CTETRA", "10", "1", "1", "2", "3", "4", "5", "6", "+C10"]),
            small(&["+C10", "7", "8", "9", "11"]),
            "CTETRA,11,1,1,2,3,4,5,6\n,7,8,9,11\n".to_owned(),
        ]
        .concat();
        let model = nastran(&deck);
        assert_eq!(model.dialect, "Nastran-BDF");
        assert_eq!(model.nodes.len(), 4);
        for node in &model.nodes {
            assert_eq!(
                node.coords.map(f64::to_bits),
                [1.5e-3, 2.0, -5.0].map(f64::to_bits)
            );
        }
        for element in &model.elements {
            assert_eq!(element.node_ids, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 11]);
            assert_eq!(element.element_type, "CTETRA");
        }
        assert_eq!(model.element_sets.get("PID 1"), Some(&vec![10, 11]));
        assert_eq!(model.supported_cards.get("GRID"), Some(&4));
        assert_eq!(nastran_real("7.85-9"), Some(7.85e-9));
        assert_eq!(nastran_real("2.1+11"), Some(2.1e11));
        assert_eq!(nastran_real("-.5-2"), Some(-0.5e-2));
        assert_eq!(nastran_real("7"), Some(7.0));
        assert_eq!(nastran_real("1.0E"), None);
        assert_eq!(nastran_real("INF"), None);
    }

    /// A SOL 101 deck: the case control selects one constraint set and one load combination,
    /// which become the conditions the Abaqus reader gives, and the sets it does not select are
    /// counted as not selected. A tetrahedron written turning the other way is turned, and the
    /// face of a pressure is found from its corners. Cards after ENDDATA are not read.
    #[test]
    fn nastran_static_deck_selects_its_sets() {
        let deck = "\
SOL 101
CEND
TITLE = one tetrahedron
SPC = 1
LOAD = 10
DISPLACEMENT = ALL
BEGIN BULK
PARAM,POST,-1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,0.,1.,0.
GRID,4,,0.,0.,1.,,3
CTETRA,7,3,1,3,2,4
PSOLID,3,5
MAT1,5,2.1+11,,0.3,7850.
SPC1,1,123456,1,THRU,3
SPC1,2,3,4
FORCE,20,4,0,10.,0.,0.,-1.
LOAD,10,2.,0.5,20,1.,30
PLOAD4,30,7,1000.,,,,1,4
GRAV,40,,9.81,0.,0.,-1.
EIGRL,9,,,6
ENDDATA
GRID,99,,abc
";
        let model = nastran(deck);
        assert_eq!(model.supported_cards.get("SOL 101"), Some(&1));
        assert_eq!(model.nodes.len(), 4);
        assert_eq!(model.elements[0].node_ids, vec![1, 2, 3, 4]);
        assert_eq!(
            model.supported_cards.get("CTETRA (corners reordered)"),
            Some(&1)
        );
        assert_eq!(
            model.sections,
            vec![FeSection {
                element_set: "PID 3".to_owned(),
                material: "5".to_owned(),
            }]
        );
        let steel = &model.materials[0];
        assert_eq!(steel.name, "5");
        assert_eq!(steel.young_modulus, Some(2.1e11));
        assert_eq!(steel.poisson_ratio, Some(0.3));
        assert_eq!(steel.density, Some(7850.0));
        assert_eq!(model.node_sets.get("SPC 1"), Some(&vec![1, 2, 3]));
        assert_eq!(model.node_sets.get("PS 3"), Some(&vec![4]));
        let held = |name: &str| -> Vec<u8> {
            model
                .mechanical
                .iter()
                .filter_map(|condition| match condition {
                    FeMechanicalCondition::Displacement {
                        set_name,
                        dof,
                        value,
                    } if set_name == name && *value == 0.0 => Some(*dof),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(held("SPC 1"), vec![1, 2, 3]);
        assert_eq!(held("PS 3"), vec![3]);
        assert!(
            model
                .mechanical
                .contains(&FeMechanicalCondition::ConcentratedForce {
                    set_name: "4".to_owned(),
                    dof: 3,
                    value: -10.0,
                })
        );
        assert!(model.mechanical.contains(&FeMechanicalCondition::Pressure {
            set_name: "7".to_owned(),
            face: "P1".to_owned(),
            pressure: 2000.0,
        }));
        assert_eq!(model.mechanical.len(), 6);
        assert_eq!(model.frequency, None);
        for (key, n) in [
            (NASTRAN_ROTATION, 1),
            ("SPC1 (set not selected)", 1),
            ("GRAV (set not selected)", 1),
            ("EIGRL (set not selected)", 1),
            (NASTRAN_QUIET_CONTROL, 3),
            (NASTRAN_QUIET_PARAM, 1),
        ] {
            assert_eq!(
                model.unsupported_cards.get(key),
                Some(&n),
                "{key}: {:?}",
                model.unsupported_cards
            );
        }
        assert_eq!(
            model.unsupported_cards.len(),
            6,
            "{:?}",
            model.unsupported_cards
        );

        let heavier = deck.replace("FORCE,20,4,0,10.", "FORCE,20,4,0,11.");
        assert_ne!(
            parse_nastran_bdf(deck).expect("reads").1.content_hash,
            parse_nastran_bdf(&heavier).expect("reads").1.content_hash
        );
    }

    /// A SOL 103 deck: METHOD selects the EIGRL, PARAM,WTMASS scales the density as Nastran scales
    /// the mass, and E with G gives Poisson's ratio. Gravity, selected, loads every element, with
    /// an acceleration of A times the length of N, which need not be a unit vector.
    #[test]
    fn nastran_modes_deck_reads_its_eigenvalue_request() {
        let deck = "\
SOL SEMODES
CEND
SUBCASE 1
  METHOD(STRUCTURE) = 3
  LOAD = 4
BEGIN BULK
PARAM,WTMASS,0.00259
PARAM,COUPMASS,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,0.,1.,0.
GRID,4,,0.,0.,1.
CTETRA,1,,1,2,3,4
PSOLID,1,2
MAT1,2,3.0+7,1.2+7,,0.283
GRAV,4,,193.05,0.,0.,-2.
EIGRL,3,0.,500.,4,,,,MASS
EIGRL,8,,,2,1
";
        let model = nastran(deck);
        assert_eq!(model.supported_cards.get("SOL 103"), Some(&1));
        assert_eq!(model.supported_cards.get("SUBCASE"), Some(&1));
        assert_eq!(
            model.frequency,
            Some(FeFrequencyStep {
                modes: Some(4),
                lowest: Some(0.0),
                highest: Some(500.0),
            })
        );
        let material = &model.materials[0];
        assert_eq!(material.poisson_ratio, Some(3.0e7 / (2.0 * 1.2e7) - 1.0));
        assert_eq!(material.density, Some(0.283 * 0.00259));
        assert_eq!(model.element_sets.get("PID 1"), Some(&vec![1]));
        assert_eq!(model.element_sets.get(NASTRAN_ALL_ELEMENTS), Some(&vec![1]));
        assert!(model.mechanical.contains(&FeMechanicalCondition::Gravity {
            set_name: NASTRAN_ALL_ELEMENTS.to_owned(),
            magnitude: 386.1,
            direction: [0.0, 0.0, -1.0],
        }));
        assert_eq!(
            model.supported_cards.get("PARAM,COUPMASS (coupled mass)"),
            Some(&1)
        );
        assert_eq!(
            model.unsupported_cards.get("EIGRL (set not selected)"),
            Some(&1)
        );
        assert_eq!(model.unsupported_cards.get("EIGRL (solver controls)"), None);
    }

    /// A CHEXA of 20 grid points is put in the order of an Abaqus C3D20; one written with its
    /// first face clockwise seen from G5 is mirrored as well, and so comes out in the order of the
    /// same cube written the other way. A PLOAD4 names a hexahedron's face by two opposite corners
    /// of it, and two corners on one edge name none.
    #[test]
    fn nastran_hexahedra_are_put_in_abaqus_order() {
        // Grid points 1-8 are the corners of the unit cube, the first four at z = 0, and 9-20
        // the middles of its edges in Abaqus's order: the z = 0 face, the z = 1 face, then the
        // edges between them.
        let mut place: Vec<[f64; 3]> = Vec::new();
        for z in [0.0, 1.0] {
            for [x, y] in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
                place.push([x, y, z]);
            }
        }
        for [a, b] in [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ] {
            let middle: [f64; 3] = std::array::from_fn(|c| (place[a][c] + place[b][c]) / 2.0);
            place.push(middle);
        }
        let mut deck = String::from("SOL 101\nCEND\nLOAD = 30\nBEGIN BULK\n");
        for (k, p) in place.iter().enumerate() {
            deck.push_str(&format!(
                "GRID,{},,{:?},{:?},{:?}\n",
                k + 1,
                p[0],
                p[1],
                p[2]
            ));
        }
        // Element 1 starts from the z = 1 face, so seen from G5 (grid point 1) its first face
        // turns clockwise. In Nastran's order its edges are those of that face, then those
        // between the faces, then those of the z = 0 face.
        deck.push_str(
            "CHEXA,1,2,5,6,7,8,1,2\n,3,4,13,14,15,16,17,18\n,19,20,9,10,11,12\n\
             CHEXA,2,2,1,2,3,4,5,6\n,7,8\nPLOAD4,30,1,5.,,,,2,7\nPLOAD4,30,2,6.,,,,5,7\nENDDATA\n",
        );
        let model = nastran(&deck);
        assert_eq!(model.elements[0].node_ids, (1..=20).collect::<Vec<u64>>());
        assert_eq!(model.elements[1].node_ids, (1..=8).collect::<Vec<u64>>());
        assert_eq!(model.supported_cards.get("CHEXA"), Some(&2));
        assert_eq!(
            model.supported_cards.get("CHEXA (faces reordered)"),
            Some(&1)
        );
        assert_eq!(
            model.mechanical,
            vec![
                FeMechanicalCondition::Pressure {
                    set_name: "1".to_owned(),
                    face: "P4".to_owned(),
                    pressure: 5.0,
                },
                FeMechanicalCondition::Pressure {
                    set_name: "2".to_owned(),
                    face: "P2".to_owned(),
                    pressure: 6.0,
                },
            ]
        );
        let why = nastran_refused(&deck.replace("PLOAD4,30,2,6.,,,,5,7", "PLOAD4,30,2,6.,,,,5,6"));
        assert!(
            why.contains("PLOAD4 on element 2: G1 and G34 must be opposite corners of one of its"),
            "{why}"
        );
    }

    /// What the reader cannot read is refused with its line, and never read as a default.
    #[test]
    fn nastran_lines_that_cannot_be_read_are_refused_with_their_line() {
        let bulk = "GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,0.,1.,0.\nGRID,4,,0.,0.,1.\n\
                    CTETRA,7,1,1,2,3,4\n";
        for (deck, line, says) in [
            (
                "GRID,1,,0.,abc,0.\n",
                1,
                "GRID X2: `ABC` is not a finite number",
            ),
            (
                "GRID,1,,0.,0.,0.\nGRID,1,,1.,0.,0.\n",
                2,
                "GRID 1 is defined twice",
            ),
            ("+,1,2\n", 1, "a continuation line comes before any card"),
            ("GRID,1,,0.,0.,0.,,,,,,\n", 1, "on one free-field line"),
            (
                &format!(
                    "GRID    1               0.0     0.0     0.0{}x\n",
                    " ".repeat(40)
                ),
                1,
                "beyond column 80",
            ),
            ("LOAD,10,,0.5,20\n", 1, "LOAD S is missing"),
            ("FORCE,1,4,0,,0.,0.,1.\n", 1, "FORCE F is missing"),
            (
                "GRAV,1,,9.81,0.,0.,0.\n",
                1,
                "GRAV 1: N1, N2 and N3 give no direction",
            ),
            ("SPC1,1,127,1\n", 1, "`127` is not distinct digits 1 to 6"),
            ("CTETRA,1,1,1,2,,4\n", 1, "grid point 3 is missing"),
            ("GRID,1,,0.,0.,0.,,,\nGRID,2,,0 .5\n", 2, "holds a blank"),
        ] {
            let why = nastran_refused(deck);
            assert!(
                why.contains(&format!("at {line}:")) && why.contains(says),
                "{deck}: {why}"
            );
        }
        let why = nastran_refused("SOL 101\nSPC = one\nBEGIN BULK\n");
        assert!(
            why.contains("at 2:") && why.contains("is not `SPC = <set number>`"),
            "{why}"
        );
        let why = nastran_refused(&format!(
            "LOAD = 1\nBEGIN BULK\n{bulk}PLOAD4,1,8,5.,,,,1,4\n"
        ));
        assert!(why.contains("PLOAD4 names element 8"), "{why}");
        let why = nastran_refused(&format!(
            "LOAD = 1\nBEGIN BULK\n{bulk}PLOAD4,1,7,5.,,,,4,4\n"
        ));
        assert!(
            why.contains("G1 and G34 must be two of its corners"),
            "{why}"
        );
    }

    /// What the reader does not take is counted under a key that says what was left out.
    #[test]
    fn nastran_cards_not_read_are_named_in_the_census() {
        let model = nastran(
            "SOL 106\nSUBCASE 1\nSUBCASE 2\nMETHOD = 7\nMPC = 2\nSPC = 5\nBEGIN BULK\n\
             GRID,1,2,0.,0.,0.\nMAT1,1,2.e11\nMAT1,2,2.e11,1.e11,0.3\n\
             MAT1,3,2.e11,,0.3,,1.2-5,,0.02\nPARAM,LGDISP,1\nCONM2,1,1,,5.\n\
             CORD2R,2,,0.,0.,0.,0.,0.,1.\n+,1.,0.,0.\nPSOLID,1,1,,2\n",
        );
        for (key, n) in [
            ("SOL 106", 1),
            ("SUBCASE (more than one)", 2),
            ("METHOD = 7 (no EIGRL 7)", 1),
            ("case control MPC", 1),
            ("SPC = 5 (no SPC or SPC1 set 5)", 1),
            ("GRID (coordinate system)", 1),
            ("MAT1 (fewer than two of E, G and NU)", 1),
            ("MAT1 (E, G and NU that disagree)", 1),
            ("MAT1 (thermal expansion)", 1),
            ("MAT1 (damping)", 1),
            ("PARAM,LGDISP", 1),
            ("CONM2", 1),
            (NASTRAN_COORDINATE_SYSTEMS, 1),
            ("PSOLID (integration)", 1),
        ] {
            assert_eq!(
                model.unsupported_cards.get(key),
                Some(&n),
                "{key}: {:?}",
                model.unsupported_cards
            );
        }
        assert_eq!(model.materials[0].young_modulus, None);
        assert_eq!(model.materials[1].young_modulus, None);
        assert_eq!(model.materials[2].young_modulus, Some(2.0e11));
    }

    /// Temperature loads (`frankensim-extreal-program-f85xj.11.11`): the set that
    /// `TEMPERATURE(LOAD) =` selects gives each grid point its `TEMP`, or else the set's `TEMPD`;
    /// the initial temperature is that of the `TEMPERATURE(INITIAL)` set, or else the `TREF` of
    /// the expanding materials; MAT1's A is kept; other sets are counted as not selected. A deck
    /// that selects no temperature load reads as before.
    #[test]
    fn nastran_temperature_loads_are_read_as_the_case_control_selects() {
        let deck = "SOL 101\nTEMPERATURE(LOAD) = 3\nTEMP(INIT) = 4\nBEGIN BULK\n\
                    GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,0.,1.,0.\nGRID,4,,0.,0.,1.\n\
                    CTETRA,1,1,1,2,3,4\nPSOLID,1,1\nMAT1,1,2.+11,,0.3,7800.,1.2-5,20.\n\
                    TEMP,3,1,100.,2,110.\nTEMPD,3,90.\nTEMPD,4,25.\nTEMP,4,4,30.\n\
                    TEMP,9,1,500.\nTEMPD,9,7.\nENDDATA\n";
        let temperatures = |initial: &[f64], now: &[f64]| -> Vec<FeTemperature> {
            let entries = |values: &[f64], initial: bool| {
                values
                    .iter()
                    .enumerate()
                    .map(move |(k, temperature)| FeTemperature {
                        set_name: (k + 1).to_string(),
                        temperature: *temperature,
                        initial,
                    })
                    .collect::<Vec<_>>()
            };
            [entries(initial, true), entries(now, false)].concat()
        };
        let now = [100.0, 110.0, 90.0, 90.0];
        let model = nastran(deck);
        assert_eq!(
            model.temperatures,
            temperatures(&[25.0, 25.0, 25.0, 30.0], &now)
        );
        assert_eq!(model.materials[0].expansion, Some(1.2e-5));
        assert!(model.boundary_conditions.is_empty());
        for key in [
            "TEMPERATURE(LOAD) =",
            "TEMPERATURE(INITIAL) =",
            "TEMP",
            "TEMPD",
        ] {
            assert!(model.supported_cards.contains_key(key), "{key}");
        }
        let census = |model: &FeModel| -> Vec<(String, usize)> {
            model
                .unsupported_cards
                .iter()
                .map(|(key, n)| (key.clone(), *n))
                .collect()
        };
        let unselected = |n: usize| {
            vec![
                ("TEMP (set not selected)".to_owned(), n),
                ("TEMPD (set not selected)".to_owned(), n),
            ]
        };
        assert_eq!(census(&model), unselected(1));
        // Without TEMPERATURE(INITIAL), the materials' TREF; written as TEMP, LOAD or BOTH.
        for statement in ["TEMP = 3", "TEMPERATURE(LOAD) = 3", "TEMPERATURE (BOTH)=3"] {
            let model = nastran(
                &deck
                    .replace("TEMP(INIT) = 4\n", "")
                    .replace("TEMPERATURE(LOAD) = 3", statement),
            );
            assert_eq!(
                model.temperatures,
                temperatures(&[20.0; 4], &now),
                "{statement}"
            );
            assert_eq!(census(&model), unselected(2), "{statement}");
        }
        let blank = nastran(
            &deck
                .replace("TEMP(INIT) = 4\n", "")
                .replace("1.2-5,20.", "1.2-5"),
        );
        assert_eq!(blank.temperatures, temperatures(&[], &now));
        let values = |model: &FeModel| -> Vec<f64> {
            model.temperatures.iter().map(|t| t.temperature).collect()
        };
        let hash = |deck: &str| parse_nastran_bdf(deck).expect("reads").1.content_hash;
        assert_ne!(
            hash(deck),
            hash(&deck.replace("TEMPD,3,90.", "TEMPD,3,91."))
        );
        assert_ne!(hash(deck), hash(&deck.replace("1.2-5,20.", "1.3-5,20.")));
        // Two materials that expand from different TREFs, with no TEMPERATURE(INITIAL).
        let two = nastran(
            &deck
                .replace("TEMP(INIT) = 4\n", "")
                .replace("ENDDATA", "MAT1,2,2.+11,,0.3,7800.,1.2-5,30.\nENDDATA"),
        );
        assert_eq!(two.unsupported_cards.get(NASTRAN_REFERENCES), Some(&1));
        assert_eq!(values(&two), now.to_vec());
        // A grid point the set leaves without a temperature, a TEMP of a grid point not defined,
        // and a set that does not exist.
        let partial = nastran(&deck.replace("TEMPD,3,90.", "TEMP,3,7,1."));
        for key in [
            "TEMPERATURE(LOAD) (a grid point without a temperature)",
            "TEMPERATURE(LOAD) (TEMP of a grid point not defined)",
        ] {
            assert!(partial.unsupported_cards.contains_key(key), "{key}");
        }
        assert_eq!(
            partial
                .unsupported_cards
                .get("TEMPERATURE(LOAD) (a grid point without a temperature)"),
            Some(&2)
        );
        let absent = nastran(&deck.replace("TEMPERATURE(LOAD) = 3", "TEMPERATURE(LOAD) = 8"));
        assert_eq!(
            absent
                .unsupported_cards
                .get("TEMPERATURE(LOAD) = 8 (no TEMP or TEMPD set 8)"),
            Some(&1)
        );
        // No temperature load: TEMP and TEMPD are prescribed temperatures, as before, and A is
        // counted as not read; a TEMPERATURE(INITIAL) alone acts on nothing.
        for (statement, key) in [
            (
                "TEMPERATURE(MATERIAL) = 3",
                "case control TEMPERATURE(MATERIAL)",
            ),
            (
                "TEMP(INIT) = 4",
                "TEMPERATURE(INITIAL) (no TEMPERATURE(LOAD))",
            ),
        ] {
            let model = nastran(
                &deck
                    .replace("TEMP(INIT) = 4\n", "")
                    .replace("TEMPERATURE(LOAD) = 3", statement),
            );
            assert!(model.temperatures.is_empty(), "{statement}");
            assert_eq!(model.boundary_conditions.len(), 7, "{statement}");
            assert_eq!(model.materials[0].expansion, None, "{statement}");
            for key in [key, "MAT1 (thermal expansion)"] {
                assert_eq!(model.unsupported_cards.get(key), Some(&1), "{key}");
            }
        }
        for (change, says) in [
            (
                deck.replace("TEMP,3,1,100.,2,110.", "TEMP,3,1,100.,1,110."),
                "malformed input at 12: temperature set 3 gives grid point 1 a second temperature",
            ),
            (
                deck.replace("TEMPD,3,90.", "TEMPD,3,90.,3,91."),
                "malformed input at 13: temperature set 3 gives TEMPD a second temperature",
            ),
        ] {
            let why = nastran_refused(&change);
            assert!(why.contains(says), "{why}");
        }
    }
}
