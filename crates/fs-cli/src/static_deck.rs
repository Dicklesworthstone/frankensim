//! `frankensim static-deck <deck.inp|deck.bdf>`: displacements, stresses and support forces of a
//! part under steady loads, from an Abaqus or CalculiX linear static deck (`frankensim-xsdyy`) or
//! a Nastran `SOL 101` deck (`frankensim-extreal-program-f85xj.11.8`).
//!
//! [`fs_io::parse_abaqus_inp`] or [`fs_io::parse_nastran_bdf`] reads the deck, as its extension
//! says ([`Dialect`]). This module turns its linear or quadratic tetrahedra (C3D4 and C3D10, or
//! CTETRA of 4 or 10 grid points) or hexahedra (C3D8, C3D20 and C3D20R, or CHEXA of 8 or 20,
//! `frankensim-extreal-program-f85xj.11.9`), isotropic elastic materials, supports, forces,
//! pressures, gravity and body forces into one linear static solve by [`fs_solid::linear3`]: a
//! C3D8 is its selectively reduced brick (B-bar), and a C3D20 or C3D20R is integrated on 3 x 3 x 3
//! points, as Abaqus integrates a C3D20. A rotation about an axis (CENTRIF) pulls on the mass of
//! the undeformed part. It reports the
//! displacement of every node, the mean stress of every element, the force each support carries,
//! and the balance of loads and support forces. Pressures, gravity and body forces become nodal
//! forces by quadrature exact for the element's own shape functions, curved quadratic elements
//! included. Every card the reader does not take refuses the deck by name, except those in
//! [`NO_EFFECT`] and [`NO_EFFECT_NASTRAN`]. A steady coupled temperature-displacement step gets its
//! temperatures from [`crate::heat_deck`] first; its small displacements do not change them.
//!
//! Neither Abaqus nor Nastran has a unit system: the answer is in the deck's own units, which must
//! agree with one another.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, DomainHasher};
use fs_io::{
    FeElement, FeMechanicalCondition, FeModel, NASTRAN_QUIET_CONTROL, NASTRAN_QUIET_PARAM,
    NASTRAN_ROTATION, parse_abaqus_inp, parse_nastran_bdf,
};
use fs_math::det;
use fs_math::quadrature::gauss_legendre;
use fs_solid::Formulation;
use fs_solid::linear3::hex::{
    HEX20_REFERENCE_NODES, HexConnectivity, HexElasticProblem, HexFamily, HexQuadrature,
    hex8_shapes, hex20_shapes,
};
use fs_solid::linear3::hex8::Hex8ElasticProblem;
use fs_solid::linear3::tet10::{QuadraticTetProblem, TetQuadrature, tet10_shapes};
use fs_solid::linear3::{
    QuadraticThermalStrainField, TetAssemblyBudget, TetElasticError, TetElasticMaterial,
    TetLinearElasticProblem, TetMaterialField, TetStaticSolveConfig, TetThermalStrainField,
    TetThermalStrainState,
};
use fs_viz::vtu::{CellType, DataArray, DataAssociation, DataValues, UnstructuredGrid, VtuWriter};

use crate::heat_deck::{self, TET_FACES};
use crate::kitchen_appliance::with_cx;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) mod frequency;

pub(crate) const SCHEMA: &str = "frankensim.static-deck.v1";
pub(crate) const USAGE: &str =
    "frankensim static-deck <deck.inp|deck.bdf> [--vtu=<result.vtu>] [--ledger <ledger.db>]";
const MAX_DECK_BYTES: u64 = 256 * 1024 * 1024;
const UNITS: &str = "The deck's numbers are used as they stand, in its own units, since neither \
                     Abaqus nor Nastran has units of its own: lengths, forces and moduli must \
                     agree, as metres, newtons and pascals do, or millimetres, newtons and \
                     megapascals.";
const NO_CLAIM: &str = "FrankenSim's own linear static solve of the deck, for small displacements \
                        of linear elastic materials, not the answer of the program the deck was \
                        written for. Element stresses are averages over each element, and the \
                        error of the mesh is not estimated.";
const FIX: &str = "see `frankensim static-deck --help`; examples/static-deck/cantilever.inp and \
                   cantilever.bdf are decks it reads";
/// The largest strain the solve admits. Beyond it a small-strain answer is not one to give.
const MAX_STRAIN: f64 = 0.05;
/// fs-solid records a thermal state's temperatures in kelvin, and a deck's have no unit. The
/// strain alpha (T - T0) is what acts, so each state records the deck's change from this.
const REFERENCE_K: f64 = 293.15;
/// Gauss-Legendre points per direction of the stiffness rules: the collapsed (Duffy) rule of a
/// quadratic tetrahedron, HEX20's and the B-bar HEX8's. A temperature that varies within an
/// element is sampled at these same points.
const TET10_POINTS: usize = 4;
const HEX20_POINTS: usize = 3;
const HEX8_POINTS: usize = 2;
/// The true relative residual the solve must reach. fs-solid's default, 1e-10, sits at the
/// rounding floor of a part that bends: in the example cantilever the internal forces are a
/// million times the applied ones, so eps times them bounds the residual of b - Ax at 1.4e-10 of
/// the load, and the best double-precision answer reaches 4.4e-11. Stopped at 1e-8, Jacobi CG
/// gives there the displacements of a dense solve to 5e-11 (measured in numpy, ~700 iterations).
/// On the fine mesh of a thin plate that floor lies above 1e-8 too; fs-solid then accepts what
/// rounding alone explains, and the answer states the residual it has.
const SOLVE: TetStaticSolveConfig = TetStaticSolveConfig {
    relative_residual_tolerance: 1.0e-8,
    maximum_iterations: 40_000,
};
/// The edges of a quadratic tetrahedron, nodes 5 to 10, as Abaqus and fs-solid both order them.
const EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]];
/// The edge nodes of each face of a quadratic tetrahedron, in the order of the face's corners in
/// [`TET_FACES`]: between its first and second corner, second and third, third and first.
const FACE_MIDS: [[usize; 3]; 4] = [[4, 5, 6], [7, 8, 4], [8, 9, 5], [9, 7, 6]];
/// The faces P1 to P6 of a hexahedron, as the reference coordinate (0 for xi, 1 for eta, 2 for
/// zeta) that is constant on the face and its value there. Abaqus numbers the corners of C3D8 and
/// C3D20 as fs-solid does, four round zeta = -1 and then the four above them, so its faces S1
/// (1-2-3-4), S2 (5-8-7-6), S3 (1-5-6-2), S4 (2-6-7-3), S5 (3-7-8-4) and S6 (4-8-5-1) lie at
/// zeta = -1, zeta = 1, eta = -1, xi = 1, eta = 1 and xi = -1.
const HEX_FACES: [(usize, i8); 6] = [(2, -1), (2, 1), (1, -1), (0, 1), (1, 1), (0, -1)];
/// Said of an answer the deck's own program would integrate otherwise.
const REDUCED: &str = "C3D20R asks for reduced integration, 2 x 2 x 2 points; this solve \
                       integrates fully, 3 x 3 x 3 as C3D20 does, which is somewhat stiffer on a \
                       coarse mesh.";
const NASTRAN_BRICK: &str = "These are B-bar bricks, the element Abaqus calls C3D8. Nastran's own \
                             CHEXA of 8 grid points is integrated otherwise and is less stiff in \
                             bending on a coarse mesh.";
const AXES: [&str; 3] = ["x", "y", "z"];

/// Cards that cannot change a linear static answer: a title, output requests, physical constants,
/// and rotations, which solid elements do not have.
pub(crate) const NO_EFFECT: [&str; 15] = [
    "*HEADING",
    "*SECTION PRINT",
    "*NODE PRINT",
    "*EL PRINT",
    "*NODE FILE",
    "*EL FILE",
    "*NODE OUTPUT",
    "*ELEMENT OUTPUT",
    "*OUTPUT",
    "*PREPRINT",
    "*RESTART",
    "*FILE FORMAT",
    "*MONITOR",
    "*PHYSICAL CONSTANTS",
    "*BOUNDARY (rotation)",
];

/// Nastran's cards that cannot change a linear answer: titles, output requests and checks,
/// rotations, a thermal expansion with no temperature to act on, damping, stress limits, the
/// material axes of an isotropic material, every set the case control does not select, and an
/// initial temperature with no temperature load.
pub(crate) const NO_EFFECT_NASTRAN: [&str; 18] = [
    NASTRAN_QUIET_CONTROL,
    NASTRAN_QUIET_PARAM,
    NASTRAN_ROTATION,
    "MAT1 (thermal expansion)",
    "MAT1 (damping)",
    "MAT1 (stress limits)",
    "PSOLID (material axes and stress output)",
    "SPC1 (set not selected)",
    "SPC (set not selected)",
    "SPCADD (set not selected)",
    "FORCE (set not selected)",
    "GRAV (set not selected)",
    "PLOAD4 (set not selected)",
    "LOAD (set not selected)",
    "EIGRL (set not selected)",
    "TEMP (set not selected)",
    "TEMPD (set not selected)",
    "TEMPERATURE(INITIAL) (no TEMPERATURE(LOAD))",
];

/// The two formats a deck may be in, told apart by its file's extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// Abaqus or CalculiX input: `.inp`, or any extension that is not Nastran's.
    Abaqus,
    /// Nastran bulk data behind its executive and case control: `.bdf`, `.dat`, `.nas`, `.blk` or
    /// `.bulk`.
    Nastran,
}

impl Dialect {
    pub(crate) fn of(path: &Path) -> Self {
        let nastran = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                ["bdf", "dat", "nas", "blk", "bulk"]
                    .iter()
                    .any(|known| extension.eq_ignore_ascii_case(known))
            });
        if nastran { Self::Nastran } else { Self::Abaqus }
    }

    /// The model the dialect's reader makes of the deck.
    pub(crate) fn read(self, deck_text: &str) -> Result<FeModel, String> {
        let read = match self {
            Self::Abaqus => parse_abaqus_inp(deck_text),
            Self::Nastran => parse_nastran_bdf(deck_text),
        };
        read.map(|(model, _)| model.into_inner())
            .map_err(|error| format!("it cannot be read: {error}"))
    }
}

/// What a deck asks for, which decides the command that solves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Procedure {
    Static,
    Frequency,
    Heat,
}

impl Procedure {
    /// What the deck at `path` asks for, the files it includes read too: its first `*FREQUENCY` or
    /// `*HEAT TRANSFER`, or Nastran's `SOL 103`. Every other deck, one that cannot be read
    /// included, is `static-deck`'s, which says what it lacks.
    pub(crate) fn of(path: &Path) -> Self {
        let dialect = Dialect::of(path);
        let Ok(deck) = read_deck(path, dialect) else {
            return Self::Static;
        };
        let asks = |line: &str| match dialect {
            Dialect::Abaqus => {
                let keyword = line.trim_start().strip_prefix('*')?.split(',').next()?;
                let mut words = keyword.split_whitespace();
                let (first, second) = (words.next()?, words.next());
                if first.eq_ignore_ascii_case("FREQUENCY") {
                    Some(Self::Frequency)
                } else {
                    (first.eq_ignore_ascii_case("HEAT")
                        && second.is_some_and(|word| word.eq_ignore_ascii_case("TRANSFER")))
                    .then_some(Self::Heat)
                }
            }
            Dialect::Nastran => {
                let mut words = line.split([' ', '\t', ',']).filter(|word| !word.is_empty());
                (words.next()?.eq_ignore_ascii_case("SOL")
                    && words
                        .next()
                        .is_some_and(|word| word == "103" || word.eq_ignore_ascii_case("SEMODES")))
                .then_some(Self::Frequency)
            }
        };
        deck.text.lines().find_map(asks).unwrap_or(Self::Static)
    }
}

/// What the messages call the deck's cards, in the deck's own dialect.
pub(crate) struct Words {
    pub(crate) dialect: Dialect,
    /// The elements a solve reads.
    elements: &'static str,
    /// What holds a node.
    support: &'static str,
    /// The card of a force on a node.
    force: &'static str,
    /// The cards of loads on elements.
    distributed: &'static str,
    /// The card that gives elements their material.
    section: &'static str,
    /// What a material must have to be read.
    elastic: &'static str,
    /// The density of a material.
    pub(crate) density: &'static str,
    /// The key of a support held at a displacement that is not zero, where that is not read.
    pub(crate) moved: &'static str,
    /// The thermal expansion of a material.
    expansion: &'static str,
}

const ABAQUS: Words = Words {
    dialect: Dialect::Abaqus,
    elements: "C3D4 and C3D10 tetrahedra and C3D8, C3D20 and C3D20R hexahedra",
    support: "*BOUNDARY",
    force: "*CLOAD",
    distributed: "*DLOAD",
    section: "*SOLID SECTION",
    elastic: "isotropic, constant *ELASTIC",
    density: "*DENSITY",
    moved: "*BOUNDARY (displacement value)",
    expansion: "*EXPANSION",
};

const NASTRAN: Words = Words {
    dialect: Dialect::Nastran,
    elements: "CTETRA of 4 or 10 grid points and CHEXA of 8 or 20",
    support: "constraint",
    force: "FORCE",
    distributed: "PLOAD4 or GRAV",
    section: "PSOLID",
    elastic: "MAT1 with two of E, G and NU",
    density: "RHO on its MAT1",
    moved: "SPC (displacement value)",
    expansion: "A on its MAT1",
};

impl Words {
    /// The words of the dialect whose reader made the model.
    pub(crate) fn of(deck: &FeModel) -> &'static Self {
        if deck.dialect == "Nastran-BDF" {
            &NASTRAN
        } else {
            &ABAQUS
        }
    }
}

/// The deck's elements, all of one kind.
pub(crate) struct Mesh {
    /// What the messages call the deck's cards.
    words: &'static Words,
    /// Nodes per element: 4 or 10 for a tetrahedron, 8 or 20 for a hexahedron.
    pub(crate) width: usize,
    pub(crate) kind: String,
    /// "tetrahedra" or "hexahedra".
    pub(crate) shape: &'static str,
    /// Deck number of each node any element uses, increasing.
    pub(crate) nodes: Vec<u64>,
    pub(crate) index: BTreeMap<u64, usize>,
    pub(crate) positions: Vec<[f64; 3]>,
    /// Nodes of each element, in the deck's node order.
    pub(crate) elements: Vec<Vec<usize>>,
    /// Deck number of each element.
    pub(crate) ids: Vec<u64>,
    pub(crate) element: BTreeMap<u64, usize>,
}

struct Material {
    name: String,
    modulus: f64,
    ratio: f64,
    density: Option<f64>,
    /// Coefficient of thermal expansion; a material without one does not expand.
    expansion: Option<f64>,
    elements: usize,
}

/// The temperature change the deck's step gives its nodes.
struct Heating {
    /// Nodes whose temperature changes.
    nodes: usize,
    lowest: f64,
    highest: f64,
    /// What the deck calls a material's thermal expansion.
    expansion: &'static str,
}

/// A node that two lines of a deck hold at different values. The later line holds, as in CalculiX.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Overruled {
    pub(crate) node: u64,
    /// What both lines give: `temperature`, or a displacement along one axis.
    pub(crate) what: &'static str,
    pub(crate) earlier: f64,
    pub(crate) held: f64,
}

/// The member of a JSON object that lists them.
pub(crate) fn overruled_json(out: &mut String, rows: &[Overruled]) {
    out.push_str(",\"overruled\":[");
    for (index, row) in rows.iter().enumerate() {
        let _ = write!(
            out,
            "{}{{\"node\":{},\"what\":\"{}\",\"earlier\":{},\"held\":{}}}",
            if index > 0 { "," } else { "" },
            row.node,
            row.what,
            row.earlier,
            row.held
        );
    }
    out.push(']');
}

/// The line on them that the terminal shows.
pub(crate) fn overruled_line(out: &mut String, rows: &[Overruled]) {
    let Some(first) = rows.first() else {
        return;
    };
    let more = match rows.len() - 1 {
        0 => String::new(),
        more => format!("; and {more} more"),
    };
    let _ = writeln!(
        out,
        "  given twice, and the deck's later line holds, as in CalculiX: the {} of node {} is {}, \
         not {}{more}",
        first.what, first.node, first.held, first.earlier
    );
}

/// The nodes one `*BOUNDARY` target holds, and the force the support puts on the part there.
struct Support {
    name: String,
    axes: BTreeSet<usize>,
    nodes: BTreeSet<usize>,
    dofs: BTreeSet<usize>,
    /// Some displacement is not zero.
    moved: bool,
    force: [f64; 3],
}

/// One load line and the force it puts on the part.
struct Load {
    kind: &'static str,
    target: String,
    detail: String,
    force: [f64; 3],
}

struct Answer {
    kind: String,
    shape: &'static str,
    /// How this solve's element differs from the one the deck names, where it does.
    note: Option<&'static str>,
    nodes: Vec<u64>,
    /// Where each node is, in the order of `nodes`.
    positions: Vec<[f64; 3]>,
    displacement: Vec<[f64; 3]>,
    elements: Vec<u64>,
    /// Nodes of each element as places in `nodes`, in the deck's node order.
    connectivity: Vec<Vec<usize>>,
    /// Mean stress of each element: xx, yy, zz, xy, yz, zx.
    stress: Vec<[f64; 6]>,
    materials: Vec<Material>,
    supports: Vec<Support>,
    overruled: Vec<Overruled>,
    loads: Vec<Load>,
    heating: Option<Heating>,
    /// The temperatures and the heat of a coupled step.
    heat: Option<heat_deck::Answer>,
    applied: [f64; 3],
    reaction: [f64; 3],
    /// The force the loads and supports leave unbalanced, as a share of the largest of them, or
    /// of the force a heated part would put on supports that held it fully, if that is larger.
    imbalance: f64,
    energy: f64,
    /// The work of the loads and of the supports' forces on the displacements: twice the energy.
    work: f64,
    iterations: usize,
    residual: f64,
    ignored: Vec<(String, usize)>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(a: [f64; 3]) -> f64 {
    det::sqrt(dot(a, a))
}

/// The cards the reader did not take: those `no_effect` admits are returned to be reported, and
/// any other refuses the deck by name, with what the command does read.
pub(crate) fn unread(
    deck: &FeModel,
    no_effect: impl Fn(&str) -> bool,
    reads: &str,
) -> Result<Vec<(String, usize)>, String> {
    let (ignored, refused): (Vec<_>, Vec<_>) = deck
        .unsupported_cards
        .iter()
        .map(|(card, count)| (card.clone(), *count))
        .partition(|(card, _)| no_effect(card));
    if refused.is_empty() {
        return Ok(ignored);
    }
    let list: Vec<String> = refused
        .iter()
        .map(|(card, count)| format!("{card} ({count})"))
        .collect();
    Err(format!(
        "it uses what this command does not read: {}. It reads {reads}",
        list.join(", ")
    ))
}

/// The steps that ask for the temperatures and the displacements they cause.
const COUPLED: [&str; 2] = [
    "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE",
    "*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE",
];

/// How many such steps the deck holds.
fn coupled(deck: &FeModel) -> usize {
    COUPLED
        .iter()
        .filter_map(|card| deck.supported_cards.get(*card))
        .sum()
}

/// The cards the command does not read refuse the deck; those without effect are returned to be
/// reported, with the thermal properties the reader kept.
fn census(deck: &FeModel) -> Result<Vec<(String, usize)>, String> {
    if Words::of(deck).dialect == Dialect::Nastran {
        return nastran_census(deck);
    }
    let coupled = coupled(deck);
    // A thermal expansion the reader does not take acts on nothing when no temperature changes.
    let given = deck
        .temperatures
        .iter()
        .filter(|temperature| !temperature.initial)
        .count();
    let heated = given != 0 || coupled != 0;
    let mut ignored = unread(
        deck,
        |card| NO_EFFECT.contains(&card) || (!heated && card.starts_with("*EXPANSION")),
        "C3D4 or C3D10 tetrahedra or C3D8, C3D20 or C3D20R hexahedra, *SOLID SECTION, an \
         isotropic constant *ELASTIC, *DENSITY for gravity and rotation, *EXPANSION for \
         temperatures, \
         *BOUNDARY on degrees of freedom 1 to 3 or as ENCASTRE, PINNED, XSYMM, YSYMM or ZSYMM, \
         *CLOAD forces, *DLOAD pressures on faces P1 to P4 of a tetrahedron or P1 to P6 of a \
         hexahedron, GRAV, CENTRIF, BX, BY and BZ, and temperatures at nodes by *INITIAL \
         CONDITIONS, \
         TYPE=TEMPERATURE and *TEMPERATURE, in one *STATIC step, or the temperatures and heat \
         loads `frankensim heat-deck` reads, in one steady *COUPLED TEMPERATURE-DISPLACEMENT step",
    )?;
    if coupled == 0 && !deck.boundary_conditions.is_empty() {
        return Err(format!(
            "it holds {} temperatures or heat loads, which a static solve does not take; \
             `frankensim heat-deck` reads heat-transfer decks",
            deck.boundary_conditions.len()
        ));
    }
    if coupled != 0 && given != 0 {
        return Err(format!(
            "its step gives {given} node temperatures by *TEMPERATURE, which a coupled step solves \
             for; prescribe temperatures by *BOUNDARY on degree of freedom 11"
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    if card("*FREQUENCY") != 0 {
        return Err(
            "it holds a *FREQUENCY step; `frankensim frequency-deck` reads frequency decks"
                .to_owned(),
        );
    }
    let (steps, statics) = (card("*STEP"), card("*STATIC"));
    if steps != 1 || statics + coupled != 1 || card("*HEAT TRANSFER, STEADY STATE") != 0 {
        return Err(format!(
            "it must hold exactly one *STEP with *STATIC or a steady *COUPLED \
             TEMPERATURE-DISPLACEMENT; it holds {steps} *STEP, {statics} *STATIC and {coupled} \
             coupled"
        ));
    }
    if card("*STEP, NLGEOM") != 0 {
        return Err(
            "its step asks for NLGEOM, large displacements, which a linear solve does not give; \
             take NLGEOM out, or write NLGEOM=NO, for the linear answer"
                .to_owned(),
        );
    }
    // An expansion and initial temperatures act only on the change a step's *TEMPERATURE makes.
    let thermal: &[&str] = if heated {
        &[]
    } else {
        &["*EXPANSION", "*INITIAL CONDITIONS"]
    };
    // A steady field stores no heat, and only a coupled step conducts any.
    let conduction: &[&str] = if coupled == 0 {
        &["*CONDUCTIVITY"]
    } else {
        &[]
    };
    for name in (conduction.iter())
        .chain(&["*SPECIFIC HEAT"])
        .chain(thermal)
    {
        if card(name) != 0 {
            ignored.push(((*name).to_owned(), card(name)));
        }
    }
    Ok(ignored)
}

/// A Nastran deck must be one `SOL 101` subcase of what the command reads. An eigenvalue request
/// and heat properties are reported, as they act on nothing here.
fn nastran_census(deck: &FeModel) -> Result<Vec<(String, usize)>, String> {
    let mut ignored = unread(
        deck,
        |card| {
            NO_EFFECT_NASTRAN.contains(&card)
                || card.starts_with("EIGRL (")
                || card.starts_with("METHOD = ")
        },
        "GRID, CTETRA of 4 or 10 grid points or CHEXA of 8 or 20, PSOLID, MAT1 with its A and \
         TREF, SPC1, SPC and SPCADD, FORCE, GRAV and PLOAD4 on their faces, combined by LOAD, and \
         TEMP and TEMPD, as SPC =, LOAD =, TEMPERATURE(LOAD) = and TEMPERATURE(INITIAL) = select \
         them in one subcase of SOL 101",
    )?;
    if !deck.boundary_conditions.is_empty() {
        return Err(format!(
            "it holds {} grid point temperatures (TEMP or TEMPD), and no TEMPERATURE(LOAD) = \
             selects a set of them as the load",
            deck.boundary_conditions.len()
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    if card("SOL 103") != 0 {
        return Err(
            "it asks for SOL 103, natural frequencies; `frankensim frequency-deck` reads those \
             decks"
                .to_owned(),
        );
    }
    if card("SOL 101") == 0 {
        return Err(
            "its executive control has no SOL 101 line, which a linear static deck gives"
                .to_owned(),
        );
    }
    for name in ["EIGRL", "MAT4", "MAT5"] {
        if card(name) != 0 {
            ignored.push((name.to_owned(), card(name)));
        }
    }
    Ok(ignored)
}

/// Nodes per element and the element's shape, for each kind a static solve reads.
fn static_kind(kind: &str) -> Option<(usize, &'static str)> {
    match kind {
        "C3D4" | "CTETRA4" => Some((4, "tetrahedra")),
        "C3D10" | "CTETRA10" => Some((10, "tetrahedra")),
        "C3D8" | "CHEXA8" => Some((8, "hexahedra")),
        "C3D20" | "C3D20R" | "CHEXA20" => Some((20, "hexahedra")),
        _ => None,
    }
}

fn mesh(deck: &FeModel) -> Result<Mesh, String> {
    let words = Words::of(deck);
    let bare = ["C3D8R", "C3D8I"].map(|kind| {
        let of_kind = |element: &&FeElement| element.element_type == kind;
        (kind, deck.elements.iter().filter(of_kind).count())
    });
    let bare: Vec<String> = bare
        .iter()
        .filter(|(_, count)| *count > 0)
        .map(|(kind, count)| format!("{kind} ({count})"))
        .collect();
    if !bare.is_empty() {
        return Err(format!(
            "it has {}; C3D8R and C3D8I are not read, since this solve has no hourglass control \
             and no incompatible modes, without which a brick of eight nodes is far stiffer in \
             bending than the deck's program makes it. It reads {}",
            bare.join(", "),
            words.elements
        ));
    }
    mesh_of(deck, words.elements, static_kind)
}

/// The deck's elements, all of one kind that `read` knows by its nodes and its shape. `elements` says
/// in a refusal which kinds those are.
pub(crate) fn mesh_of(
    deck: &FeModel,
    elements: &str,
    read: impl Fn(&str) -> Option<(usize, &'static str)>,
) -> Result<Mesh, String> {
    let words = Words::of(deck);
    // An Abaqus element's type gives its nodes; a Nastran element's count of grid points does.
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for element in &deck.elements {
        let kind = match element.element_type.as_str() {
            "CTETRA" | "CHEXA" => format!("{}{}", element.element_type, element.node_ids.len()),
            other => other.to_owned(),
        };
        *kinds.entry(kind).or_insert(0) += 1;
    }
    let list = || {
        kinds
            .iter()
            .map(|(kind, count)| format!("{kind} ({count})"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if kinds.keys().any(|kind| read(kind).is_none()) {
        return Err(format!("only {elements} are read; the deck has {}", list()));
    }
    if kinds.len() > 1 {
        return Err(format!(
            "it mixes {}; one solve takes elements of one kind",
            list()
        ));
    }
    let Some(kind) = kinds.keys().next().cloned() else {
        return Err("it has no elements".to_owned());
    };
    let Some((width, shape)) = read(&kind) else {
        return Err(format!("only {elements} are read"));
    };
    let defined: BTreeMap<u64, [f64; 3]> = deck
        .nodes
        .iter()
        .map(|node| (node.id, node.coords))
        .collect();
    let mut used = BTreeSet::new();
    for element in &deck.elements {
        if element.node_ids.len() != width {
            return Err(format!(
                "element {} has {} nodes; a {kind} has {width}",
                element.id,
                element.node_ids.len()
            ));
        }
        for node in &element.node_ids {
            if !defined.contains_key(node) {
                return Err(format!(
                    "element {} names node {node}, which the deck does not define",
                    element.id
                ));
            }
            used.insert(*node);
        }
    }
    let nodes: Vec<u64> = used.into_iter().collect();
    let index: BTreeMap<u64, usize> = nodes
        .iter()
        .enumerate()
        .map(|(at, node)| (*node, at))
        .collect();
    let positions: Vec<[f64; 3]> = nodes.iter().map(|node| defined[node]).collect();
    let mut elements = Vec::with_capacity(deck.elements.len());
    for element in &deck.elements {
        let local: Vec<usize> = element.node_ids.iter().map(|node| index[node]).collect();
        let corner = |k: usize| positions[local[k]];
        // A tetrahedron's corners 2 to 4, and a hexahedron's 2, 4 and 5, seen from its first.
        let hexahedron = shape == "hexahedra";
        let others = if hexahedron { [1, 3, 4] } else { [1, 2, 3] };
        let edges = others.map(|k| sub(corner(k), corner(0)));
        let volume = dot(cross(edges[0], edges[1]), edges[2]);
        let longest = edges.iter().map(|edge| length(*edge)).fold(0.0, f64::max);
        if volume.abs() <= 1e-12 * longest * longest * longest {
            return Err(if hexahedron {
                format!(
                    "element {} is flat at its first corner: its corners 1, 2, 4 and 5 lie in one \
                     plane",
                    element.id
                )
            } else {
                format!(
                    "element {} is flat: its four corners lie in one plane",
                    element.id
                )
            });
        }
        if volume < 0.0 {
            return Err(if hexahedron {
                format!(
                    "element {} is inside out: seen from its fifth corner, its first four turn \
                     clockwise, so its volume comes out below zero",
                    element.id
                )
            } else {
                format!(
                    "element {} is inside out: seen from its fourth corner, its first three do \
                     not turn anticlockwise, as Abaqus requires",
                    element.id
                )
            });
        }
        elements.push(local);
    }
    let ids: Vec<u64> = deck.elements.iter().map(|element| element.id).collect();
    let element = ids.iter().enumerate().map(|(at, id)| (*id, at)).collect();
    Ok(Mesh {
        words,
        width,
        kind,
        shape,
        nodes,
        index,
        positions,
        elements,
        ids,
        element,
    })
}

/// The nodes a `*BOUNDARY` or `*CLOAD` target names, one node or a node set, as mesh indices.
pub(crate) fn nodes_of(
    deck: &FeModel,
    mesh: &Mesh,
    card: &str,
    target: &str,
) -> Result<Vec<usize>, String> {
    let numbers = if let Ok(node) = target.parse::<u64>() {
        vec![node]
    } else {
        deck.node_sets
            .get(target)
            .cloned()
            .ok_or_else(|| format!("{card} names {target}, and there is no node set {target}"))?
    };
    numbers
        .iter()
        .map(|node| {
            mesh.index
                .get(node)
                .copied()
                .ok_or_else(|| format!("{card} {target} names node {node}, which no element uses"))
        })
        .collect()
}

/// The elements a target of `card` names, one element or an element set, as mesh indices.
pub(crate) fn elements_of(
    deck: &FeModel,
    mesh: &Mesh,
    card: &str,
    target: &str,
) -> Result<Vec<usize>, String> {
    let numbers = if let Ok(element) = target.parse::<u64>() {
        vec![element]
    } else {
        deck.element_sets
            .get(target)
            .cloned()
            .ok_or_else(|| format!("{card} names {target}, and there is no element set {target}"))?
    };
    numbers
        .iter()
        .map(|id| {
            mesh.element.get(id).copied().ok_or_else(|| {
                format!("{card} {target} names element {id}, which the deck does not define")
            })
        })
        .collect()
}

/// The materials the solid sections give, and the material of each element.
fn materials(deck: &FeModel, mesh: &Mesh) -> Result<(Vec<Material>, Vec<usize>), String> {
    let words = mesh.words;
    let mut of_element: Vec<Option<usize>> = vec![None; mesh.ids.len()];
    let mut used: Vec<Material> = Vec::new();
    for section in &deck.sections {
        let members = deck.element_sets.get(&section.element_set).ok_or_else(|| {
            format!(
                "{} names element set {}, which the deck does not define",
                words.section, section.element_set
            )
        })?;
        // A section no element has, such as a Nastran property no element names, gives no
        // element a material.
        if members.is_empty() {
            continue;
        }
        let material = deck
            .materials
            .iter()
            .find(|material| material.name == section.material)
            .ok_or_else(|| {
                format!(
                    "{} names material {}, which the deck does not define",
                    words.section, section.material
                )
            })?;
        let (Some(modulus), Some(ratio)) = (material.young_modulus, material.poisson_ratio) else {
            return Err(format!(
                "material {} has no {}",
                material.name, words.elastic
            ));
        };
        if !(modulus.is_finite() && modulus > 0.0) {
            return Err(format!(
                "material {}: Young's modulus {modulus} is not above zero",
                material.name
            ));
        }
        if !(ratio > -1.0 && ratio < 0.5) {
            return Err(format!(
                "material {}: Poisson's ratio {ratio} is outside (-1, 0.5)",
                material.name
            ));
        }
        let slot = match used.iter().position(|known| known.name == material.name) {
            Some(slot) => slot,
            None => {
                used.push(Material {
                    name: material.name.clone(),
                    modulus,
                    ratio,
                    density: material.density,
                    expansion: material.expansion,
                    elements: 0,
                });
                used.len() - 1
            }
        };
        for id in members {
            let element = *mesh.element.get(id).ok_or_else(|| {
                format!(
                    "element set {} names element {id}, which the deck does not define",
                    section.element_set
                )
            })?;
            if let Some(earlier) = of_element[element].replace(slot)
                && earlier != slot
            {
                return Err(format!(
                    "element {id} is in two solid sections, of {} and of {}",
                    used[earlier].name, used[slot].name
                ));
            }
        }
    }
    let mut slots = Vec::with_capacity(of_element.len());
    for (element, slot) in of_element.iter().enumerate() {
        let slot = slot.ok_or_else(|| {
            format!(
                "element {} is in no {}, so it has no material",
                mesh.ids[element], words.section
            )
        })?;
        used[slot].elements += 1;
        slots.push(slot);
    }
    Ok((used, slots))
}

/// The temperature change of each node (`frankensim-extreal-program-f85xj.11.10`): the step's
/// `*TEMPERATURE` less the initial temperature of `*INITIAL CONDITIONS`, which is zero where the
/// deck gives none, as in Abaqus. A node the step gives no temperature keeps its initial one, and
/// a node no element uses takes no part. A coupled step's temperatures are `solved`, one a node.
/// `None` when nothing changes.
fn temperature_change(
    deck: &FeModel,
    mesh: &Mesh,
    solved: Option<&[f64]>,
) -> Result<Option<Vec<f64>>, String> {
    let mut initial = vec![0.0; mesh.nodes.len()];
    let mut now: Vec<Option<f64>> = vec![None; mesh.nodes.len()];
    for entry in &deck.temperatures {
        let card = if entry.initial {
            "*INITIAL CONDITIONS"
        } else {
            "*TEMPERATURE"
        };
        let target = &entry.set_name;
        let numbers = if let Ok(node) = target.parse::<u64>() {
            vec![node]
        } else {
            deck.node_sets.get(target).cloned().ok_or_else(|| {
                format!("{card} names {target}, and there is no node set {target}")
            })?
        };
        for node in numbers.iter().filter_map(|node| mesh.index.get(node)) {
            if entry.initial {
                initial[*node] = entry.temperature;
            } else {
                now[*node] = Some(entry.temperature);
            }
        }
    }
    if let Some(solved) = solved {
        now = solved.iter().copied().map(Some).collect();
    }
    let change: Vec<f64> = now
        .iter()
        .zip(&initial)
        .map(|(now, initial)| now.map_or(0.0, |now| now - initial))
        .collect();
    if let Some(drop) = change
        .iter()
        .copied()
        .find(|change| *change <= -REFERENCE_K)
    {
        return Err(format!(
            "a node's temperature falls {} below its initial one, which this solve does not take: \
             it reads changes above -{REFERENCE_K}",
            -drop
        ));
    }
    Ok(change.iter().any(|change| *change != 0.0).then_some(change))
}

/// The displacement each held degree of freedom is given, the supports as the deck names them, and
/// the nodes that a later line holds elsewhere than an earlier one.
type Held = (BTreeMap<usize, f64>, Vec<Support>, Vec<Overruled>);

fn supports(deck: &FeModel, mesh: &Mesh) -> Result<Held, String> {
    let mut held: BTreeMap<usize, f64> = BTreeMap::new();
    let mut before: BTreeMap<usize, f64> = BTreeMap::new();
    let mut sets: Vec<Support> = Vec::new();
    for condition in &deck.mechanical {
        let FeMechanicalCondition::Displacement {
            set_name,
            dof,
            value,
        } = condition
        else {
            continue;
        };
        let axis = usize::from(*dof) - 1;
        let slot = match sets.iter().position(|set| set.name == *set_name) {
            Some(slot) => slot,
            None => {
                sets.push(Support {
                    name: set_name.clone(),
                    axes: BTreeSet::new(),
                    nodes: BTreeSet::new(),
                    dofs: BTreeSet::new(),
                    moved: false,
                    force: [0.0; 3],
                });
                sets.len() - 1
            }
        };
        for at in nodes_of(deck, mesh, mesh.words.support, set_name)? {
            let dof = 3 * at + axis;
            if let Some(earlier) = held.insert(dof, *value)
                && earlier != *value
            {
                if mesh.words.dialect == Dialect::Nastran {
                    return Err(format!(
                        "node {} is held at two displacements along {}: {earlier} and {value}",
                        mesh.nodes[at], AXES[axis]
                    ));
                }
                // The force on the part there is the later support's.
                for set in &mut sets {
                    set.dofs.remove(&dof);
                }
                before.insert(dof, earlier);
            }
            let set = &mut sets[slot];
            set.axes.insert(axis);
            set.nodes.insert(at);
            set.dofs.insert(dof);
            set.moved |= *value != 0.0;
        }
    }
    let overruled = before
        .into_iter()
        .filter(|(dof, earlier)| held[dof] != *earlier)
        .map(|(dof, earlier)| Overruled {
            node: mesh.nodes[dof / 3],
            what: [
                "displacement along x",
                "displacement along y",
                "displacement along z",
            ][dof % 3],
            earlier,
            held: held[&dof],
        })
        .collect();
    Ok((held, sets, overruled))
}

/// Four-point Gauss-Legendre nodes and weights on [0, 1].
fn gauss4() -> [(f64, f64); 4] {
    let root = det::sqrt(6.0 / 5.0);
    let inner = det::sqrt(3.0 / 7.0 - 2.0 / 7.0 * root);
    let outer = det::sqrt(3.0 / 7.0 + 2.0 / 7.0 * root);
    let thirty = det::sqrt(30.0);
    let (near, far) = ((18.0 + thirty) / 72.0, (18.0 - thirty) / 72.0);
    [
        ((1.0 - outer) / 2.0, far),
        ((1.0 - inner) / 2.0, near),
        ((1.0 + inner) / 2.0, near),
        ((1.0 + outer) / 2.0, far),
    ]
}

/// The collapsed 4 x 4 x 4 Gauss rule on the reference tetrahedron, as barycentric points and
/// weights. The weights sum to 1/6, its volume, and the rule is exact for polynomials of degree 5,
/// the degree of a quadratic shape function times the Jacobian of a curved quadratic element.
fn tet_rule() -> Vec<([f64; 4], f64)> {
    let gauss = gauss4();
    let mut rule = Vec::with_capacity(64);
    for (u, wu) in gauss {
        for (v, wv) in gauss {
            for (w, ww) in gauss {
                let xi = [u, v * (1.0 - u), w * (1.0 - u) * (1.0 - v)];
                let weight = wu * wv * ww * (1.0 - u) * (1.0 - u) * (1.0 - v);
                rule.push(([1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]], weight));
            }
        }
    }
    rule
}

/// Dunavant's six-point rule on the reference triangle, as barycentric points and weights summing
/// to 1/2, its area. It is exact for polynomials of degree 4, the degree of a quadratic shape
/// function times the area element of a curved quadratic face.
fn triangle_rule() -> [([f64; 3], f64); 6] {
    let (a, wa) = (0.445_948_490_915_965, 0.223_381_589_678_011 / 2.0);
    let (b, wb) = (0.091_576_213_509_771, 0.109_951_743_655_322 / 2.0);
    [
        ([1.0 - 2.0 * a, a, a], wa),
        ([a, 1.0 - 2.0 * a, a], wa),
        ([a, a, 1.0 - 2.0 * a], wa),
        ([1.0 - 2.0 * b, b, b], wb),
        ([b, 1.0 - 2.0 * b, b], wb),
        ([b, b, 1.0 - 2.0 * b], wb),
    ]
}

/// Shape functions of a tetrahedron with `width` nodes at barycentric point `l`, and their
/// derivatives along the reference coordinates l1, l2 and l3 (with l0 = 1 - l1 - l2 - l3).
pub(crate) fn tet_shapes(width: usize, l: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    const GRAD: [[f64; 3]; 4] = [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut n = [0.0; 10];
    let mut dn = [[0.0; 3]; 10];
    if width == 4 {
        n[..4].copy_from_slice(&l);
        dn[..4].copy_from_slice(&GRAD);
        return (n, dn);
    }
    for i in 0..4 {
        n[i] = l[i] * (2.0 * l[i] - 1.0);
        dn[i] = GRAD[i].map(|g| (4.0 * l[i] - 1.0) * g);
    }
    for (k, [i, j]) in EDGES.iter().enumerate() {
        n[4 + k] = 4.0 * l[*i] * l[*j];
        for c in 0..3 {
            dn[4 + k][c] = 4.0 * (l[*i] * GRAD[*j][c] + l[*j] * GRAD[*i][c]);
        }
    }
    (n, dn)
}

/// Shape functions of a triangle with `width` nodes (corners, then the edge nodes between corners
/// 1 and 2, 2 and 3, 3 and 1) at barycentric point `m`, and their derivatives along m1 and m2.
fn triangle_shapes(width: usize, m: [f64; 3]) -> ([f64; 6], [[f64; 2]; 6]) {
    const GRAD: [[f64; 2]; 3] = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
    let mut n = [0.0; 6];
    let mut dn = [[0.0; 2]; 6];
    if width == 3 {
        n[..3].copy_from_slice(&m);
        dn[..3].copy_from_slice(&GRAD);
        return (n, dn);
    }
    for i in 0..3 {
        n[i] = m[i] * (2.0 * m[i] - 1.0);
        dn[i] = GRAD[i].map(|g| (4.0 * m[i] - 1.0) * g);
    }
    for (k, [i, j]) in [[0, 1], [1, 2], [2, 0]].iter().enumerate() {
        n[3 + k] = 4.0 * m[*i] * m[*j];
        for c in 0..2 {
            dn[3 + k][c] = 4.0 * (m[*i] * GRAD[*j][c] + m[*j] * GRAD[*i][c]);
        }
    }
    (n, dn)
}

/// Shape functions of a hexahedron with `width` nodes (8 or 20, in Abaqus's order) at the point
/// `p` of the reference cube [-1, 1]^3, and their derivatives along its three coordinates.
pub(crate) fn hex_shapes(width: usize, p: [f64; 3]) -> ([f64; 20], [[f64; 3]; 20]) {
    if width == 20 {
        return hex20_shapes(p);
    }
    let (corners, gradients) = hex8_shapes(p);
    let mut n = [0.0; 20];
    let mut dn = [[0.0; 3]; 20];
    n[..8].copy_from_slice(&corners);
    dn[..8].copy_from_slice(&gradients);
    (n, dn)
}

fn determinant(j: [[f64; 3]; 3]) -> f64 {
    dot(j[0], cross(j[1], j[2]))
}

/// One point of a rule over an element: the shape functions there, their derivatives along the
/// reference coordinates, and the point's weight.
pub(crate) type Sample = (Vec<f64>, Vec<[f64; 3]>, f64);

/// The rule that integrates a force per volume exactly over an element of `width` nodes, whatever
/// the shape of its edges: the collapsed 4 x 4 x 4 Gauss rule on a tetrahedron, and the 4 x 4 x 4
/// Gauss rule on a hexahedron, exact to degree 7 along each reference coordinate, the degree of a
/// HEX20 shape function (2) times its Jacobian (5).
pub(crate) fn volume_samples(width: usize) -> Vec<Sample> {
    if !matches!(width, 8 | 20) {
        return tet_rule()
            .into_iter()
            .map(|(l, weight)| {
                let (n, dn) = tet_shapes(width, l);
                (n[..width].to_vec(), dn[..width].to_vec(), weight)
            })
            .collect();
    }
    let gauss = gauss4();
    let mut samples = Vec::with_capacity(64);
    for (u, wu) in gauss {
        for (v, wv) in gauss {
            for (w, ww) in gauss {
                let (n, dn) = hex_shapes(width, [2.0 * u - 1.0, 2.0 * v - 1.0, 2.0 * w - 1.0]);
                samples.push((
                    n[..width].to_vec(),
                    dn[..width].to_vec(),
                    8.0 * wu * wv * ww,
                ));
            }
        }
    }
    samples
}

/// The shape functions of a quadratic tetrahedron, HEX20 or HEX8 at each point of fs-solid's
/// stiffness rule for it, in that rule's order, as `QuadraticThermalStrainField::AtQuadrature`
/// takes its samples: the collapsed (Duffy) rule of `fs_feec::highorder::simplex`, whose
/// barycentric coordinate `k` belongs to corner `k`, and the tensor Gauss rules of
/// [`HexQuadrature::points`] and HEX8, the last coordinate fastest. All three are built from
/// fs-math's Gauss-Legendre points, as fs-solid builds them.
fn stiffness_shapes(width: usize) -> Result<Vec<Vec<f64>>, String> {
    let collapse = |x: f64| f64::midpoint(1.0, x);
    match width {
        10 => {
            let (x, _) = gauss_legendre(TET10_POINTS);
            let mut out = Vec::with_capacity(x.len().pow(3));
            for xu in &x {
                let u = collapse(*xu);
                for xv in &x {
                    let v = collapse(*xv);
                    for xw in &x {
                        let w = collapse(*xw);
                        let l1 = u;
                        let l2 = v * (1.0 - u);
                        let l3 = w * (1.0 - u) * (1.0 - v);
                        let l0 = 1.0 - l1 - l2 - l3;
                        out.push(tet10_shapes([l0, l1, l2, l3]).0.to_vec());
                    }
                }
            }
            Ok(out)
        }
        20 => Ok(HexQuadrature {
            points_per_dir: HEX20_POINTS,
        }
        .points()
        .map_err(|error| solver_error(&error))?
        .iter()
        .map(|(p, _)| hex20_shapes(*p).0.to_vec())
        .collect()),
        _ => {
            let (x, _) = gauss_legendre(HEX8_POINTS);
            let mut out = Vec::with_capacity(x.len().pow(3));
            for a in &x {
                for b in &x {
                    for c in &x {
                        out.push(hex8_shapes([*a, *b, *c]).0.to_vec());
                    }
                }
            }
            Ok(out)
        }
    }
}

/// The nodal forces of a force per volume on one element with nodes at `points`: the integral
/// over the element of each shape function times `body`, the force per volume at a position. The
/// rule is exact for a uniform force on any element, and for one that grows linearly with
/// position on an element with straight edges.
fn volume_forces(
    points: &[[f64; 3]],
    body: impl Fn([f64; 3]) -> [f64; 3],
    samples: &[Sample],
) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0; 3]; points.len()];
    for (n, dn, weight) in samples {
        let volume = determinant(sample_jacobian(points, dn)) * weight;
        let mut at = [0.0; 3];
        for (point, shape) in points.iter().zip(n) {
            for c in 0..3 {
                at[c] += shape * point[c];
            }
        }
        let body = body(at);
        for (force, shape) in out.iter_mut().zip(n) {
            for c in 0..3 {
                force[c] += shape * body[c] * volume;
            }
        }
    }
    out
}

/// Rows of the transposed Jacobian at one point of a rule: the derivative of position along each
/// reference coordinate, from the nodes at `points` and the shape functions' derivatives there.
fn sample_jacobian(points: &[[f64; 3]], gradients: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut jacobian = [[0.0; 3]; 3];
    for (point, gradient) in points.iter().zip(gradients) {
        for (row, along) in jacobian.iter_mut().zip(gradient) {
            for c in 0..3 {
                row[c] += along * point[c];
            }
        }
    }
    jacobian
}

/// The mean over one element with nodes at `points` of the field its shape functions give from
/// `values` at those nodes: the field's integral over the element divided by its volume.
fn volume_mean(points: &[[f64; 3]], values: &[f64], samples: &[Sample]) -> f64 {
    let (mut integral, mut volume) = (0.0, 0.0);
    for (n, dn, weight) in samples {
        let size = determinant(sample_jacobian(points, dn)) * weight;
        let value: f64 = n
            .iter()
            .zip(values)
            .map(|(shape, value)| shape * value)
            .sum();
        integral += value * size;
        volume += size;
    }
    integral / volume
}

/// One point of a rule over a face: the shape functions of the face's nodes there, their derivatives
/// along the face's two coordinates, and the point's weight.
pub(crate) type FaceSample = (Vec<f64>, Vec<[f64; 2]>, f64);

/// A rule over one face of an element.
pub(crate) struct FaceRule {
    /// The element-local nodes of the face, its corners first.
    pub(crate) slots: Vec<usize>,
    pub(crate) samples: Vec<FaceSample>,
    /// 1 or -1: the factor that makes the cross product of the face's two tangents point into the
    /// element.
    inward: f64,
}

/// The rule over face `side` (0 to 3 of a tetrahedron, 0 to 5, for P1 to P6, of a hexahedron) of an
/// element with `width` nodes.
///
/// A tetrahedron's face's corners run anticlockwise seen from outside a positively turned element, so
/// the cross product of the face's two tangents points into it. On the face of a hexahedron where
/// reference coordinate k is v, the derivatives of position along coordinates k + 1 and k + 2 (counted
/// round from x to z) cross to v times the outward area element, and the shape functions of the nodes
/// off the face are zero all over it. The 3 x 3 Gauss rule there is exact to degree 5 along each
/// coordinate, the degree of a HEX20 shape function (2) times that area element (3).
pub(crate) fn face_rule(width: usize, side: usize) -> FaceRule {
    if !matches!(width, 8 | 20) {
        let mut slots: Vec<usize> = TET_FACES[side].to_vec();
        if width == 10 {
            slots.extend(FACE_MIDS[side]);
        }
        let samples = triangle_rule()
            .into_iter()
            .map(|(m, weight)| {
                let (n, dn) = triangle_shapes(slots.len(), m);
                (
                    n[..slots.len()].to_vec(),
                    dn[..slots.len()].to_vec(),
                    weight,
                )
            })
            .collect();
        return FaceRule {
            slots,
            samples,
            inward: 1.0,
        };
    }
    let (axis, value) = HEX_FACES[side];
    let (s_axis, t_axis) = ((axis + 1) % 3, (axis + 2) % 3);
    let slots: Vec<usize> = (0..width)
        .filter(|slot| HEX20_REFERENCE_NODES[*slot][axis] == value)
        .collect();
    let root = det::sqrt(3.0 / 5.0);
    let gauss = [(-root, 5.0 / 9.0), (0.0, 8.0 / 9.0), (root, 5.0 / 9.0)];
    let mut samples = Vec::with_capacity(9);
    for (s, ws) in gauss {
        for (t, wt) in gauss {
            let mut p = [0.0; 3];
            p[axis] = f64::from(value);
            p[s_axis] = s;
            p[t_axis] = t;
            let (n, dn) = hex_shapes(width, p);
            samples.push((
                slots.iter().map(|slot| n[*slot]).collect(),
                slots
                    .iter()
                    .map(|slot| [dn[*slot][s_axis], dn[*slot][t_axis]])
                    .collect(),
                ws * wt,
            ));
        }
    }
    FaceRule {
        slots,
        samples,
        inward: -f64::from(value),
    }
}

/// The nodal forces of `pressure` on face `side` (0 to 3 of a tetrahedron, 0 to 5 of a
/// hexahedron) of one element with nodes at `points`, pushing into the element, as element-local
/// node and force.
fn face_forces(points: &[[f64; 3]], side: usize, pressure: f64) -> Vec<(usize, [f64; 3])> {
    let rule = face_rule(points.len(), side);
    let mut out: Vec<(usize, [f64; 3])> = rule.slots.iter().map(|slot| (*slot, [0.0; 3])).collect();
    for (n, dn, weight) in &rule.samples {
        let (mut along_s, mut along_t) = ([0.0; 3], [0.0; 3]);
        for (slot, gradient) in rule.slots.iter().zip(dn) {
            for c in 0..3 {
                along_s[c] += points[*slot][c] * gradient[0];
                along_t[c] += points[*slot][c] * gradient[1];
            }
        }
        let inward = cross(along_s, along_t).map(|c| rule.inward * c);
        for ((_, force), shape) in out.iter_mut().zip(n) {
            for c in 0..3 {
                force[c] += pressure * shape * inward[c] * weight;
            }
        }
    }
    out
}

/// The nodal forces of every load line, and each line's resultant.
fn loads(
    deck: &FeModel,
    mesh: &Mesh,
    materials: &[Material],
    of_element: &[usize],
) -> Result<(Vec<f64>, Vec<Load>), String> {
    let rule = volume_samples(mesh.width);
    let mut forces = vec![0.0; 3 * mesh.nodes.len()];
    let mut rows = Vec::new();
    let points = |element: usize| -> Vec<[f64; 3]> {
        mesh.elements[element]
            .iter()
            .map(|at| mesh.positions[*at])
            .collect()
    };
    for condition in &deck.mechanical {
        let mut total = [0.0; 3];
        let mut add = |forces: &mut Vec<f64>, at: usize, force: [f64; 3]| {
            for c in 0..3 {
                forces[3 * at + c] += force[c];
                total[c] += force[c];
            }
        };
        let (kind, target, detail) = match condition {
            FeMechanicalCondition::Displacement { .. } => continue,
            FeMechanicalCondition::ConcentratedForce {
                set_name,
                dof,
                value,
            } => {
                let axis = usize::from(*dof) - 1;
                let nodes = nodes_of(deck, mesh, mesh.words.force, set_name)?;
                for at in &nodes {
                    let mut force = [0.0; 3];
                    force[axis] = *value;
                    add(&mut forces, *at, force);
                }
                let detail = format!("{value} along {} at {} nodes", AXES[axis], nodes.len());
                ("force", set_name, detail)
            }
            FeMechanicalCondition::Pressure {
                set_name,
                face,
                pressure,
            } => {
                let (faces, solid) = if mesh.shape == "hexahedra" {
                    (6, "hexahedron")
                } else {
                    (4, "tetrahedron")
                };
                let side = face
                    .get(1..)
                    .and_then(|digit| digit.parse::<usize>().ok())
                    .filter(|side| (1..=faces).contains(side))
                    .ok_or_else(|| {
                        format!("*DLOAD {set_name}, {face}: a {solid} has faces P1 to P{faces}")
                    })?
                    - 1;
                let elements = elements_of(deck, mesh, mesh.words.distributed, set_name)?;
                for element in &elements {
                    for (slot, force) in face_forces(&points(*element), side, *pressure) {
                        add(&mut forces, mesh.elements[*element][slot], force);
                    }
                }
                let detail = format!("{pressure} on face {face} of {} elements", elements.len());
                ("pressure", set_name, detail)
            }
            FeMechanicalCondition::Gravity {
                set_name,
                magnitude,
                direction,
            } => {
                if (length(*direction) - 1.0).abs() > 1e-6 {
                    return Err(format!(
                        "*DLOAD {set_name}, GRAV: its direction ({}, {}, {}) is not a unit \
                         vector, as Abaqus requires",
                        direction[0], direction[1], direction[2]
                    ));
                }
                let elements = elements_of(deck, mesh, mesh.words.distributed, set_name)?;
                for element in &elements {
                    let material = &materials[of_element[*element]];
                    let density = material.density.ok_or_else(|| {
                        format!(
                            "material {} has no {}, which gravity needs",
                            material.name, mesh.words.density
                        )
                    })?;
                    let body = direction.map(|d| density * magnitude * d);
                    for (slot, force) in volume_forces(&points(*element), |_| body, &rule)
                        .into_iter()
                        .enumerate()
                    {
                        add(&mut forces, mesh.elements[*element][slot], force);
                    }
                }
                let detail = format!(
                    "{magnitude} along ({}, {}, {}) on {} elements",
                    direction[0],
                    direction[1],
                    direction[2],
                    elements.len()
                );
                ("gravity", set_name, detail)
            }
            FeMechanicalCondition::Centrifugal {
                set_name,
                speed_squared,
                point,
                axis,
            } => {
                if (length(*axis) - 1.0).abs() > 1e-6 {
                    return Err(format!(
                        "*DLOAD {set_name}, CENTRIF: its axis ({}, {}, {}) is not a unit vector, \
                         as Abaqus and CalculiX require",
                        axis[0], axis[1], axis[2]
                    ));
                }
                if *speed_squared < 0.0 {
                    return Err(format!(
                        "*DLOAD {set_name}, CENTRIF: {speed_squared} is the square of an angular \
                         speed, which cannot be negative"
                    ));
                }
                let elements = elements_of(deck, mesh, mesh.words.distributed, set_name)?;
                for element in &elements {
                    let material = &materials[of_element[*element]];
                    let density = material.density.ok_or_else(|| {
                        format!(
                            "material {} has no {}, which a rotation needs",
                            material.name, mesh.words.density
                        )
                    })?;
                    // Away from the axis, by the part of the arm across it.
                    let pull = |at: [f64; 3]| {
                        let arm = sub(at, *point);
                        let along = dot(arm, *axis);
                        std::array::from_fn(|c| {
                            density * speed_squared * (arm[c] - along * axis[c])
                        })
                    };
                    for (slot, force) in volume_forces(&points(*element), pull, &rule)
                        .into_iter()
                        .enumerate()
                    {
                        add(&mut forces, mesh.elements[*element][slot], force);
                    }
                }
                let detail = format!(
                    "{speed_squared} = square of the angular speed, {} turns per unit of time, \
                     about the axis along ({}, {}, {}) through ({}, {}, {}), on {} elements",
                    speed_squared.sqrt() / std::f64::consts::TAU,
                    axis[0],
                    axis[1],
                    axis[2],
                    point[0],
                    point[1],
                    point[2],
                    elements.len()
                );
                ("rotation", set_name, detail)
            }
            FeMechanicalCondition::BodyForce {
                set_name,
                dof,
                value,
            } => {
                let axis = usize::from(*dof) - 1;
                let mut body = [0.0; 3];
                body[axis] = *value;
                let elements = elements_of(deck, mesh, mesh.words.distributed, set_name)?;
                for element in &elements {
                    for (slot, force) in volume_forces(&points(*element), |_| body, &rule)
                        .into_iter()
                        .enumerate()
                    {
                        add(&mut forces, mesh.elements[*element][slot], force);
                    }
                }
                let detail = format!(
                    "{value} per volume along {} in {} elements",
                    AXES[axis],
                    elements.len()
                );
                ("body force", set_name, detail)
            }
        };
        rows.push(Load {
            kind,
            target: target.clone(),
            detail,
            force: total,
        });
    }
    Ok((forces, rows))
}

/// The solver's answer in one form for both element orders.
struct Solution {
    displacement: Vec<[f64; 3]>,
    /// Mean stress of each element, in fs-solid's Mandel order.
    stress_mandel: Vec<[f64; 6]>,
    /// Internal minus applied force at each node: the supports' force on the part where it is held.
    balance: Vec<[f64; 3]>,
    energy: f64,
    iterations: usize,
    residual: f64,
}

fn solver_error(error: &TetElasticError) -> String {
    match error {
        TetElasticError::UnconstrainedRigidModes {
            constrained_rank, ..
        } => format!(
            "its supports leave the part free to move: they hold {constrained_rank} of the 6 ways \
             a rigid body can move; hold more degrees of freedom with *BOUNDARY"
        ),
        other => format!("the solver refused it: {other}"),
    }
}

/// One linear static solve of the deck's elements with fs-solid, with the thermal strain alpha dT
/// of the nodes' temperature change `change` where there is one.
fn solve(
    deck_text: &str,
    mesh: &Mesh,
    materials: &[Material],
    of_element: &[usize],
    held: &BTreeMap<usize, f64>,
    forces: &[f64],
    change: Option<&[f64]>,
) -> Result<Solution, String> {
    let mut states = Vec::with_capacity(materials.len());
    for material in materials {
        let mut identity = DomainHasher::new("org.frankensim.static-deck.material.v1");
        identity.update(material.name.as_bytes());
        for value in [
            material.modulus,
            material.ratio,
            material.density.unwrap_or(0.0),
        ] {
            identity.update(&value.to_bits().to_le_bytes());
        }
        // Statics never uses the mass; a deck without *DENSITY is given a stand-in one.
        let state = TetElasticMaterial::try_new(
            material.density.unwrap_or(1.0),
            material.modulus,
            material.ratio,
            identity.finalize().0,
        )
        .map_err(|error| format!("material {}: {error}", material.name))?;
        states.push(state);
    }
    let per_element: Vec<TetElasticMaterial> = of_element
        .iter()
        .map(|slot| states[*slot].clone())
        .collect();
    let no_thermal_law = DomainHasher::new("org.frankensim.static-deck.no-thermal-strain.v1");
    let no_thermal_law = no_thermal_law.finalize();
    // The free strain of an element's material at a temperature change, the same along x, y and
    // z, and none in shear.
    let strained = |element: usize, change: f64| {
        let material = &materials[of_element[element]];
        let alpha = material.expansion.unwrap_or(0.0);
        let strain = alpha * change;
        if strain.abs() > MAX_STRAIN {
            return Err(format!(
                "material {}: a temperature change of {change} gives a thermal strain of \
                 {strain:e}, beyond the small strains (up to {MAX_STRAIN}) this solve takes",
                material.name
            ));
        }
        let law = if strain == 0.0 {
            no_thermal_law
        } else {
            let mut law = DomainHasher::new("org.frankensim.static-deck.thermal-expansion.v1");
            law.update(&alpha.to_bits().to_le_bytes());
            law.finalize()
        };
        TetThermalStrainState::try_new(
            REFERENCE_K + change,
            REFERENCE_K,
            [strain, strain, strain, 0.0, 0.0, 0.0],
            per_element[element].material_state_identity,
            law,
            MAX_STRAIN,
        )
        .map_err(|error| solver_error(&error))
    };
    // A linear tetrahedron's strain is constant, so the mean of its corners' changes is exact
    // for the linear temperature its nodes give. HEX8 is solved in the B-bar formulation, which
    // takes only an element's mean dilatation, and fs-solid takes one state an element for it. A
    // free strain the same along x, y and z is all dilatation, so with an isotropic material its
    // load is that of its mean over the element: each HEX8 takes the mean of its change over its
    // volume. The other elements take the change their own shape functions give at each
    // stiffness point, one state a point, unless no element's nodes differ, when one state an
    // element holds the same field.
    let varies = change.is_some_and(|change| {
        mesh.elements
            .iter()
            .any(|nodes| nodes.iter().any(|node| change[*node] != change[nodes[0]]))
    });
    let shapes = if varies && !matches!(mesh.width, 4 | 8) {
        stiffness_shapes(mesh.width)?
    } else {
        Vec::new()
    };
    let hexahedron = if varies && mesh.width == 8 {
        volume_samples(8)
    } else {
        Vec::new()
    };
    let mut element_states = Vec::new();
    let mut point_states = Vec::new();
    for (element, nodes) in mesh.elements.iter().enumerate() {
        match change {
            None => element_states.push(strained(element, 0.0)?),
            Some(change) if shapes.is_empty() => {
                let first = change[nodes[0]];
                let at = if nodes.iter().all(|node| change[*node] == first) {
                    first
                } else if hexahedron.is_empty() {
                    nodes.iter().map(|node| change[*node]).sum::<f64>() / nodes.len() as f64
                } else {
                    let points: Vec<[f64; 3]> =
                        nodes.iter().map(|node| mesh.positions[*node]).collect();
                    let values: Vec<f64> = nodes.iter().map(|node| change[*node]).collect();
                    volume_mean(&points, &values, &hexahedron)
                };
                element_states.push(strained(element, at)?);
            }
            Some(change) => {
                for weights in &shapes {
                    let at: f64 = weights
                        .iter()
                        .zip(nodes)
                        .map(|(weight, node)| weight * change[*node])
                        .sum();
                    point_states.push(strained(element, at)?);
                }
            }
        }
    }
    let thermal = TetThermalStrainField::PerElement(&element_states);
    let quadratic = if point_states.is_empty() {
        QuadraticThermalStrainField::from(thermal)
    } else {
        QuadraticThermalStrainField::AtQuadrature {
            states: &point_states,
            points_per_element: shapes.len(),
        }
    };
    let materials = TetMaterialField::PerElement(&per_element);
    let fixed: Vec<usize> = held.keys().copied().collect();
    let prescribed: Vec<(usize, f64)> = held
        .iter()
        .filter(|(_, value)| **value != 0.0)
        .map(|(dof, value)| (*dof, *value))
        .collect();
    let largest = prescribed
        .iter()
        .map(|(_, value)| value.abs())
        .fold(0.0, f64::max);
    let bound = if largest > 0.0 { 2.0 * largest } else { 1.0 };
    let nodal: Vec<(usize, f64)> = forces
        .iter()
        .enumerate()
        .filter(|(_, force)| **force != 0.0)
        .map(|(dof, force)| (dof, *force))
        .collect();
    let mut frame = DomainHasher::new("org.frankensim.static-deck.frame.v1");
    frame.update(deck_text.as_bytes());
    let frame: ContentHash = frame.finalize();
    let budget = TetAssemblyBudget::standard();
    let config = SOLVE;
    with_cx(2_806, |cx| {
        if mesh.width == 4 {
            let tetrahedra: Vec<[usize; 4]> = mesh
                .elements
                .iter()
                .map(|nodes| [nodes[0], nodes[1], nodes[2], nodes[3]])
                .collect();
            let problem = TetLinearElasticProblem {
                nodes_m: &mesh.positions,
                tetrahedra: &tetrahedra,
                materials,
                fixed_dofs: &fixed,
                budget,
            };
            let solution = problem
                .solve_thermal_displacement_with_prescribed_dofs(
                    thermal,
                    &nodal,
                    &prescribed,
                    bound,
                    config,
                    cx,
                )
                .map_err(|error| solver_error(&error))?;
            let report = problem
                .recover_thermal_stress_with_prescribed_dofs(
                    &solution,
                    thermal,
                    &nodal,
                    &prescribed,
                    bound,
                    frame,
                    MAX_STRAIN,
                    cx,
                )
                .map_err(|error| solver_error(&error))?;
            let mut balance = report.nodal_internal_force_n().to_vec();
            for (dof, force) in &nodal {
                balance[dof / 3][dof % 3] -= force;
            }
            Ok(Solution {
                displacement: solution.displacement_m().to_vec(),
                stress_mandel: report
                    .elements()
                    .iter()
                    .map(|element| *element.stress_mandel_pa())
                    .collect(),
                balance,
                energy: report.elastic_energy_j(),
                iterations: solution.iterations(),
                residual: solution.true_relative_residual(),
            })
        } else {
            let response = match mesh.width {
                8 => {
                    let hexahedra: Vec<[usize; 8]> = mesh
                        .elements
                        .iter()
                        .map(|nodes| std::array::from_fn(|k| nodes[k]))
                        .collect();
                    // Full 2 x 2 x 2 integration of the deviatoric strain and the element's mean
                    // dilatation: Abaqus's selectively reduced C3D8.
                    Hex8ElasticProblem {
                        nodes_m: &mesh.positions,
                        hexahedra: &hexahedra,
                        materials,
                        formulation: Formulation::BBar,
                        fixed_dofs: &fixed,
                        budget,
                        stiffness_points_per_dir: HEX8_POINTS,
                    }
                    .solve_thermal_response_with_prescribed_dofs(
                        quadratic,
                        &nodal,
                        &prescribed,
                        bound,
                        config,
                        frame,
                        MAX_STRAIN,
                        cx,
                    )
                }
                20 => {
                    let elements: Vec<[usize; 20]> = mesh
                        .elements
                        .iter()
                        .map(|nodes| std::array::from_fn(|k| nodes[k]))
                        .collect();
                    HexElasticProblem {
                        nodes_m: &mesh.positions,
                        family: HexFamily::Serendipity20,
                        elements: HexConnectivity::Hex20(&elements),
                        materials,
                        fixed_dofs: &fixed,
                        budget,
                        quadrature: HexQuadrature {
                            points_per_dir: HEX20_POINTS,
                        },
                    }
                    .solve_thermal_response_with_prescribed_dofs(
                        quadratic,
                        &nodal,
                        &prescribed,
                        bound,
                        config,
                        frame,
                        MAX_STRAIN,
                        cx,
                    )
                }
                _ => {
                    let elements: Vec<[usize; 10]> = mesh
                        .elements
                        .iter()
                        .map(|nodes| std::array::from_fn(|k| nodes[k]))
                        .collect();
                    QuadraticTetProblem {
                        nodes_m: &mesh.positions,
                        elements: &elements,
                        materials,
                        fixed_dofs: &fixed,
                        budget,
                        quadrature: TetQuadrature {
                            stiffness_points_per_dir: TET10_POINTS,
                            mass_points_per_dir: 4,
                        },
                    }
                    .solve_thermal_response_with_prescribed_dofs(
                        quadratic,
                        &nodal,
                        &prescribed,
                        bound,
                        config,
                        frame,
                        MAX_STRAIN,
                        cx,
                    )
                }
            }
            .map_err(|error| solver_error(&error))?;
            Ok(Solution {
                displacement: response.displacement_m().to_vec(),
                stress_mandel: response
                    .elements()
                    .iter()
                    .map(|element| *element.mean_stress_mandel_pa())
                    .collect(),
                balance: response.nodal_force_balance_n().to_vec(),
                energy: response.elastic_energy_j(),
                iterations: response.iterations(),
                residual: response.true_relative_residual(),
            })
        }
    })
}

/// Ordinary stress components xx, yy, zz, xy, yz, zx from fs-solid's Mandel order, whose shear
/// entries carry a factor of the square root of two.
fn ordinary(mandel: [f64; 6]) -> [f64; 6] {
    let root = det::sqrt(2.0);
    [
        mandel[0],
        mandel[1],
        mandel[2],
        mandel[3] / root,
        mandel[4] / root,
        mandel[5] / root,
    ]
}

fn von_mises(s: [f64; 6]) -> f64 {
    let normal = (s[0] - s[1]) * (s[0] - s[1])
        + (s[1] - s[2]) * (s[1] - s[2])
        + (s[2] - s[0]) * (s[2] - s[0]);
    det::sqrt(0.5 * normal + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
}

/// The principal stresses, largest first, by the closed form for a symmetric 3 x 3 matrix.
fn principal(s: [f64; 6]) -> [f64; 3] {
    let shear = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    if shear == 0.0 {
        let mut values = [s[0], s[1], s[2]];
        values.sort_by(|a, b| b.total_cmp(a));
        return values;
    }
    let mean = (s[0] + s[1] + s[2]) / 3.0;
    let spread = (s[0] - mean) * (s[0] - mean)
        + (s[1] - mean) * (s[1] - mean)
        + (s[2] - mean) * (s[2] - mean)
        + 2.0 * shear;
    let p = det::sqrt(spread / 6.0);
    let b = [
        [(s[0] - mean) / p, s[3] / p, s[5] / p],
        [s[3] / p, (s[1] - mean) / p, s[4] / p],
        [s[5] / p, s[4] / p, (s[2] - mean) / p],
    ];
    let r = (determinant(b) / 2.0).clamp(-1.0, 1.0);
    let phi = det::acos(r) / 3.0;
    let largest = mean + 2.0 * p * det::cos(phi);
    let smallest = mean + 2.0 * p * det::cos(phi + 2.0 * std::f64::consts::PI / 3.0);
    [largest, 3.0 * mean - largest - smallest, smallest]
}

/// What the answer says of an element this solve integrates otherwise than the deck's program.
fn element_note(kind: &str) -> Option<&'static str> {
    match kind {
        "C3D20R" => Some(REDUCED),
        "CHEXA8" => Some(NASTRAN_BRICK),
        _ => None,
    }
}

fn analyse(deck_text: &str, dialect: Dialect) -> Result<Answer, String> {
    let deck = dialect.read(deck_text)?;
    let ignored = census(&deck)?;
    let mesh = mesh(&deck)?;
    let (materials, of_element) = materials(&deck, &mesh)?;
    let (held, mut supports, overruled) = supports(&deck, &mesh)?;
    let (forces, loads) = loads(&deck, &mesh, &materials, &of_element)?;
    let heat = (coupled(&deck) != 0)
        .then(|| heat_deck::solve(&deck))
        .transpose()?;
    let solved = heat.as_ref().map(|heat| heat.temperature.as_slice());
    let change = temperature_change(&deck, &mesh, solved)?;
    let solution = solve(
        deck_text,
        &mesh,
        &materials,
        &of_element,
        &held,
        &forces,
        change.as_deref(),
    )?;
    let heating = change.as_ref().map(|change| Heating {
        nodes: change.iter().filter(|change| **change != 0.0).count(),
        lowest: change.iter().copied().fold(f64::INFINITY, f64::min),
        highest: change.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        expansion: mesh.words.expansion,
    });
    for support in &mut supports {
        for dof in &support.dofs {
            support.force[dof % 3] += solution.balance[dof / 3][dof % 3];
        }
    }
    let mut applied = [0.0; 3];
    for (dof, force) in forces.iter().enumerate() {
        applied[dof % 3] += force;
    }
    let mut reaction = [0.0; 3];
    let mut largest = length(applied);
    for dof in held.keys() {
        reaction[dof % 3] += solution.balance[dof / 3][dof % 3];
    }
    for support in &supports {
        largest = largest.max(length(support.force));
    }
    // A heated part free to expand puts nothing on its supports, so the unbalanced force is also
    // measured against the one its thermal strain would put on supports that held it fully:
    // E alpha dT over the largest section of the box that bounds it.
    if let Some(heating) = &heating {
        let (low, high) = mesh.positions.iter().fold(
            ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(low, high), p| {
                (
                    std::array::from_fn(|c| low[c].min(p[c])),
                    std::array::from_fn(|c| high[c].max(p[c])),
                )
            },
        );
        let side: [f64; 3] = std::array::from_fn(|c| high[c] - low[c]);
        let section = (side[0] * side[1])
            .max(side[1] * side[2])
            .max(side[2] * side[0]);
        let stress_per_kelvin = materials
            .iter()
            .map(|material| material.modulus * material.expansion.unwrap_or(0.0).abs())
            .fold(0.0, f64::max);
        let change = heating.lowest.abs().max(heating.highest.abs());
        largest = largest.max(stress_per_kelvin * change * section);
    }
    let unbalanced = length([
        applied[0] + reaction[0],
        applied[1] + reaction[1],
        applied[2] + reaction[2],
    ]);
    let imbalance = if largest > 0.0 {
        unbalanced / largest
    } else {
        0.0
    };
    // The work of the loads and of the supports' forces: twice the energy, by Clapeyron, unless
    // the part is heated, when the work of its free thermal strain enters too.
    let mut work = 0.0;
    for (at, u) in solution.displacement.iter().enumerate() {
        for c in 0..3 {
            let dof = 3 * at + c;
            let support = if held.contains_key(&dof) {
                solution.balance[at][c]
            } else {
                0.0
            };
            work += (forces[dof] + support) * u[c];
        }
    }
    let note = element_note(&mesh.kind);
    Ok(Answer {
        kind: mesh.kind,
        shape: mesh.shape,
        note,
        nodes: mesh.nodes,
        positions: mesh.positions,
        displacement: solution.displacement,
        elements: mesh.ids,
        connectivity: mesh.elements,
        stress: solution.stress_mandel.into_iter().map(ordinary).collect(),
        materials,
        supports,
        overruled,
        loads,
        heating,
        heat,
        applied,
        reaction,
        imbalance,
        energy: solution.energy,
        work,
        iterations: solution.iterations,
        residual: solution.residual,
        ignored,
    })
}

/// The node that moves most, and how far.
fn farthest(answer: &Answer) -> (u64, f64, [f64; 3]) {
    let mut best = (answer.nodes[0], -1.0, [0.0; 3]);
    for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
        let size = length(*u);
        if size > best.1 {
            best = (*node, size, *u);
        }
    }
    best
}

/// The element of the largest von Mises stress, and those of the largest and smallest principal
/// stress, with their values.
fn stress_extremes(answer: &Answer) -> [(u64, f64); 3] {
    let mut out = [
        (answer.elements[0], f64::NEG_INFINITY),
        (answer.elements[0], f64::NEG_INFINITY),
        (answer.elements[0], f64::INFINITY),
    ];
    for (element, s) in answer.elements.iter().zip(&answer.stress) {
        let equivalent = von_mises(*s);
        let [high, _, low] = principal(*s);
        if equivalent > out[0].1 {
            out[0] = (*element, equivalent);
        }
        if high > out[1].1 {
            out[1] = (*element, high);
        }
        if low < out[2].1 {
            out[2] = (*element, low);
        }
    }
    out
}

fn axes(set: &BTreeSet<usize>) -> String {
    set.iter()
        .map(|axis| AXES[*axis])
        .collect::<Vec<_>>()
        .join(", ")
}

fn vector(out: &mut String, value: [f64; 3]) {
    let _ = write!(out, "[{},{},{}]", value[0], value[1], value[2]);
}

/// The JSON document the ledger keeps.
#[allow(clippy::too_many_lines)] // one field after another, in the order the text answer gives them
fn document(deck: &str, answer: &Answer) -> String {
    let mut out = String::from("{");
    push_json_string(&mut out, "schema");
    out.push(':');
    push_json_string(&mut out, SCHEMA);
    out.push_str(",\"deck\":");
    push_json_string(&mut out, deck);
    out.push_str(",\"element_type\":");
    push_json_string(&mut out, &answer.kind);
    out.push_str(",\"element_note\":");
    match answer.note {
        Some(note) => push_json_string(&mut out, note),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"nodes\":{},\"elements\":{},\"materials\":[",
        answer.nodes.len(),
        answer.elements.len()
    );
    for (index, material) in answer.materials.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &material.name);
        let _ = write!(
            out,
            ",\"youngs_modulus\":{},\"poissons_ratio\":{},\"density\":",
            material.modulus, material.ratio
        );
        let number = |out: &mut String, value: Option<f64>| match value {
            Some(value) => {
                let _ = write!(out, "{value}");
            }
            None => out.push_str("null"),
        };
        number(&mut out, material.density);
        out.push_str(",\"expansion\":");
        number(&mut out, material.expansion);
        let _ = write!(out, ",\"elements\":{}}}", material.elements);
    }
    let (node, size, along) = farthest(answer);
    let _ = write!(
        out,
        "],\"largest_displacement\":{{\"node\":{node},\"magnitude\":{size},\"vector\":"
    );
    vector(&mut out, along);
    let [mises, high, low] = stress_extremes(answer);
    let _ = write!(
        out,
        "}},\"largest_von_mises\":{{\"element\":{},\"stress\":{}}},\
         \"largest_principal\":{{\"element\":{},\"stress\":{}}},\
         \"smallest_principal\":{{\"element\":{},\"stress\":{}}},\"supports\":[",
        mises.0, mises.1, high.0, high.1, low.0, low.1
    );
    for (index, support) in answer.supports.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &support.name);
        out.push_str(",\"axes\":");
        push_json_string(&mut out, &axes(&support.axes));
        let _ = write!(
            out,
            ",\"nodes\":{},\"moved\":{},\"force_on_part\":",
            support.nodes.len(),
            support.moved
        );
        vector(&mut out, support.force);
        out.push('}');
    }
    out.push(']');
    overruled_json(&mut out, &answer.overruled);
    out.push_str(",\"loads\":[");
    for (index, load) in answer.loads.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"kind\":");
        push_json_string(&mut out, load.kind);
        out.push_str(",\"target\":");
        push_json_string(&mut out, &load.target);
        out.push_str(",\"detail\":");
        push_json_string(&mut out, &load.detail);
        out.push_str(",\"force\":");
        vector(&mut out, load.force);
        out.push('}');
    }
    out.push_str("],\"temperature_change\":");
    match &answer.heating {
        Some(heating) => {
            let _ = write!(
                out,
                "{{\"nodes\":{},\"lowest\":{},\"highest\":{}}}",
                heating.nodes, heating.lowest, heating.highest
            );
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"heat\":");
    match &answer.heat {
        Some(heat) => out.push_str(heat_deck::document(deck, heat).trim_end()),
        None => out.push_str("null"),
    }
    out.push_str(",\"balance\":{\"loads\":");
    vector(&mut out, answer.applied);
    out.push_str(",\"supports\":");
    vector(&mut out, answer.reaction);
    let _ = write!(
        out,
        ",\"imbalance_share\":{}}},\"energy\":{{\"strain_energy\":{},\
         \"work_of_loads_and_supports\":{}}},\"solver\":{{\"iterations\":{},\"residual\":{}}},\
         \"no_effect\":[",
        answer.imbalance, answer.energy, answer.work, answer.iterations, answer.residual
    );
    for (index, (card, count)) in answer.ignored.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"card\":");
        push_json_string(&mut out, card);
        let _ = write!(out, ",\"count\":{count}}}");
    }
    out.push_str("],\"displacements\":[");
    for (index, (node, u)) in answer.nodes.iter().zip(&answer.displacement).enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{node},{},{},{}]", u[0], u[1], u[2]);
    }
    out.push_str("],\"element_stresses\":[");
    for (index, (element, s)) in answer.elements.iter().zip(&answer.stress).enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "[{element},{},{},{},{},{},{},{}]",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            von_mises(*s)
        );
    }
    out.push_str("],\"units\":");
    push_json_string(&mut out, UNITS);
    out.push_str(",\"no_claim\":");
    push_json_string(&mut out, NO_CLAIM);
    out.push_str("}\n");
    out
}

fn triple(value: [f64; 3]) -> String {
    format!("({:.6e}, {:.6e}, {:.6e})", value[0], value[1], value[2])
}

/// The few lines the terminal shows.
fn display(deck: &str, answer: &Answer) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Linear static solve of {deck} by FrankenSim, on its {} nodes and {} {} {}",
        answer.nodes.len(),
        answer.elements.len(),
        answer.kind,
        answer.shape
    );
    if let Some(note) = answer.note {
        let _ = writeln!(out, "  {note}");
    }
    for material in &answer.materials {
        let expansion = material
            .expansion
            .map(|alpha| format!(", thermal expansion {alpha}"))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "  material {}: Young's modulus {}, Poisson's ratio {}{expansion}, in {} elements",
            material.name, material.modulus, material.ratio, material.elements
        );
    }
    if let Some(heat) = &answer.heat {
        heat_deck::rows(&mut out, heat);
    }
    if let Some(heating) = &answer.heating {
        let still = if answer.materials.iter().any(|m| m.expansion.is_none()) {
            format!("; a material without {} does not expand", heating.expansion)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "  temperature change at {} nodes, from {} to {}{still}",
            heating.nodes, heating.lowest, heating.highest
        );
    }
    let (node, size, along) = farthest(answer);
    let _ = writeln!(
        out,
        "  largest displacement {size:.6e} at node {node}: {}",
        triple(along)
    );
    let [mises, high, low] = stress_extremes(answer);
    let _ = writeln!(
        out,
        "  largest von Mises stress {:.6e} in element {}; principal stress from {:.6e} in \
         element {} to {:.6e} in element {} (element means)",
        mises.1, mises.0, low.1, low.0, high.1, high.0
    );
    for support in &answer.supports {
        let _ = writeln!(
            out,
            "  support {} ({} nodes {} along {}): force on the part {}",
            support.name,
            support.nodes.len(),
            if support.moved { "moved" } else { "held" },
            axes(&support.axes),
            triple(support.force)
        );
    }
    overruled_line(&mut out, &answer.overruled);
    for load in &answer.loads {
        let _ = writeln!(
            out,
            "  {} on {}, {}: {}",
            load.kind,
            load.target,
            load.detail,
            triple(load.force)
        );
    }
    let _ = writeln!(
        out,
        "  loads {} and support forces {} balance to {:.1e} of the largest",
        triple(answer.applied),
        triple(answer.reaction),
        answer.imbalance
    );
    let heated = if answer.heating.is_some() {
        "; with temperature changes the two differ, as the free thermal strain does work too"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "  strain energy {:.6e}; half the work of the loads and supports {:.6e}{heated}",
        answer.energy,
        answer.work / 2.0
    );
    if !answer.ignored.is_empty() {
        let cards: Vec<&str> = answer
            .ignored
            .iter()
            .map(|(card, _)| card.as_str())
            .collect();
        let _ = writeln!(
            out,
            "  not read, without effect on a linear static answer: {}",
            cards.join(", ")
        );
    }
    let _ = writeln!(out, "  {UNITS}");
    let _ = writeln!(out, "  {NO_CLAIM}");
    out
}

/// How deep includes may nest.
const MAX_INCLUDE_DEPTH: usize = 16;

/// A deck as read from its file, with the files it includes in place of the lines that include
/// them.
pub(crate) struct Deck {
    pub(crate) text: String,
    /// Where each run of `text`'s lines comes from: the run's first line in `text`, its file and
    /// that line's number there, all counted from 1. Empty when the deck includes nothing, and
    /// `text` is then the file's bytes as they stand.
    pieces: Vec<(usize, String, usize)>,
    /// Each included file, in the order it was put in place: its path from the deck's own folder
    /// and the BLAKE3 hash of its bytes.
    included: Vec<(String, ContentHash)>,
}

impl Deck {
    /// The command's JSON `document`, one object and a line end, with the files the deck
    /// includes named and hashed, since the ledger keeps only the bytes of the file the command
    /// was given. A deck that includes nothing leaves the document as it stands.
    pub(crate) fn annotate(&self, document: String) -> String {
        if self.included.is_empty() {
            return document;
        }
        let mut field = String::from("\"included_files\":[");
        for (index, (file, hash)) in self.included.iter().enumerate() {
            if index > 0 {
                field.push(',');
            }
            field.push_str("{\"file\":");
            push_json_string(&mut field, file);
            let _ = write!(field, ",\"blake3\":\"{}\"}}", hash.to_hex());
        }
        field.push(']');
        append(document, &field)
    }
}

/// `document`, one JSON object and a line end, with `field` (`"key":value`) added at its end.
fn append(document: String, field: &str) -> String {
    match document.strip_suffix("}\n") {
        Some(body) => format!("{body},{field}}}\n"),
        None => document,
    }
}

/// The deck a deck verb's arguments name, and the file a `--vtu=<file>` among them names. The
/// option is written with an equals sign so that the ledger, which keeps the bytes of every
/// argument that names a file, does not take an earlier result for an input.
pub(crate) fn split_arguments(args: &[OsString]) -> Result<(&OsString, Option<PathBuf>), String> {
    let mut deck = None;
    let mut vtu = None;
    for argument in args {
        if let Some(file) = argument
            .to_str()
            .and_then(|text| text.strip_prefix("--vtu="))
        {
            if file.is_empty() {
                return Err("`--vtu=` names no file".to_owned());
            }
            if vtu.replace(PathBuf::from(file)).is_some() {
                return Err("`--vtu=` is given twice".to_owned());
            }
        } else if argument.as_os_str() == "--vtu" {
            return Err("the VTU file follows an equals sign: `--vtu=<file.vtu>`".to_owned());
        } else if deck.replace(argument).is_some() {
            return Err("it takes one input deck".to_owned());
        }
    }
    let deck = deck.ok_or_else(|| "it takes one input deck".to_owned())?;
    Ok((deck, vtu))
}

/// Write `grid` to `path` as VTK XML, and name the file and the BLAKE3 hash of its bytes at the
/// end of the command's JSON `document`.
pub(crate) fn write_vtu(
    path: &Path,
    grid: &UnstructuredGrid,
    document: String,
) -> Result<String, String> {
    let text = VtuWriter::write_ascii(grid)
        .map_err(|error| format!("the VTU file cannot be made: {error}"))?;
    std::fs::write(path, &text)
        .map_err(|error| format!("cannot write `{}`: {error}", path.display()))?;
    let mut field = String::from("\"vtu\":{\"file\":");
    push_json_string(&mut field, &path.display().to_string());
    let _ = write!(
        field,
        ",\"blake3\":\"{}\"}}",
        fs_blake3::hash_bytes(text.as_bytes()).to_hex()
    );
    Ok(append(document, &field))
}

/// The cell of VTK that holds an element of `width` nodes in the deck's order.
pub(crate) fn cell_of(width: usize) -> Result<CellType, String> {
    match width {
        4 => Ok(CellType::Tetra),
        10 => Ok(CellType::QuadraticTetra),
        8 => Ok(CellType::Hexahedron),
        20 => Ok(CellType::QuadraticHexahedron),
        other => Err(format!("an element of {other} nodes has no VTK cell here")),
    }
}

/// The deck's mesh as a VTK grid: its nodes where they are and its elements, with each
/// element's deck number as cell data.
pub(crate) fn mesh_grid(
    positions: &[[f64; 3]],
    connectivity: &[Vec<usize>],
    elements: &[u64],
) -> Result<UnstructuredGrid, String> {
    let mut grid = UnstructuredGrid::new();
    for p in positions {
        grid.add_point(p[0], p[1], p[2]);
    }
    for element in connectivity {
        grid.add_cell(cell_of(element.len())?, element);
    }
    let numbers = elements
        .iter()
        .map(|&id| i64::try_from(id).map_err(|_| format!("element {id} is too large for VTK")))
        .collect::<Result<Vec<_>, _>>()?;
    grid.add_array(DataArray {
        name: "element".to_owned(),
        association: DataAssociation::CellData,
        components: 1,
        unit: None,
        values: DataValues::Int64(numbers),
    });
    Ok(grid)
}

impl Answer {
    /// The solved part for a viewer: the mesh, each node's displacement, and each element's mean
    /// stress (xx, yy, zz, xy, yz, zx, the order of VTK's symmetric tensors) and von Mises stress.
    fn grid(&self) -> Result<UnstructuredGrid, String> {
        let mut grid = mesh_grid(&self.positions, &self.connectivity, &self.elements)?;
        grid.add_array(DataArray::new_point_vector(
            "displacement",
            &self.displacement,
        ));
        if let Some(heat) = &self.heat {
            grid.add_array(DataArray::new_point_scalar(
                "temperature",
                heat.temperature.clone(),
            ));
        }
        grid.add_array(DataArray {
            name: "stress".to_owned(),
            association: DataAssociation::CellData,
            components: 6,
            unit: None,
            values: DataValues::Float64(self.stress.iter().flatten().copied().collect()),
        });
        grid.add_array(DataArray::new_cell_scalar(
            "von_mises",
            self.stress.iter().map(|&s| von_mises(s)).collect(),
        ));
        Ok(grid)
    }
}

impl Deck {
    /// `why`, with a reader's "malformed input at N" naming the file and line that line N of
    /// the joined text came from.
    pub(crate) fn place(&self, why: &str) -> String {
        const AT: &str = "malformed input at ";
        let Some(start) = why.find(AT).map(|start| start + AT.len()) else {
            return why.to_owned();
        };
        let digits = why[start..]
            .find(|c: char| !c.is_ascii_digit())
            .map_or(why.len(), |end| start + end);
        let Ok(line) = why[start..digits].parse::<usize>() else {
            return why.to_owned();
        };
        let Some((first, file, there)) =
            self.pieces.iter().rev().find(|(first, ..)| *first <= line)
        else {
            return why.to_owned();
        };
        format!(
            "{}`{file}` line {}{}",
            &why[..start],
            there + (line - first),
            &why[digits..]
        )
    }
}

/// The file an include line names, and the lines the statement takes: Abaqus's
/// `*INCLUDE, INPUT=<file>`, or Nastran's `INCLUDE '<file>'`, whose quoted name may run on over
/// several lines. `None` for any other line.
fn include(dialect: Dialect, lines: &[&str], at: usize) -> Option<Result<(String, usize), String>> {
    let line = lines[at].trim_start();
    match dialect {
        Dialect::Abaqus => {
            let rest = line
                .strip_prefix('*')
                .filter(|rest| !rest.starts_with('*'))?;
            let (keyword, parameters) = rest.split_once(',').unwrap_or((rest, ""));
            if !keyword.trim().eq_ignore_ascii_case("INCLUDE") {
                return None;
            }
            let file = parameters.split(',').find_map(|parameter| {
                let (key, value) = parameter.split_once('=')?;
                key.trim()
                    .eq_ignore_ascii_case("INPUT")
                    .then(|| value.trim().trim_matches(['"', '\'']).to_owned())
            });
            Some(match file {
                Some(file) if !file.is_empty() => Ok((file, 1)),
                _ => Err("*INCLUDE names no INPUT= file".to_owned()),
            })
        }
        Dialect::Nastran => {
            let head = line.get(..7)?;
            let rest = &line[7..];
            if !head.eq_ignore_ascii_case("INCLUDE")
                || !(rest.is_empty() || rest.starts_with([' ', '\t', '\'']))
            {
                return None;
            }
            let rest = rest.trim_start();
            let Some(quoted) = rest.strip_prefix('\'') else {
                let file = rest.split_whitespace().next().unwrap_or("");
                return Some(if file.is_empty() || file.starts_with('$') {
                    Err("INCLUDE names no file".to_owned())
                } else {
                    Ok((file.to_owned(), 1))
                });
            };
            let mut file = String::new();
            let mut piece = quoted;
            for used in 1..=lines.len() - at {
                if let Some((last, _)) = piece.split_once('\'') {
                    file.push_str(last.trim());
                    return Some(Ok((file, used)));
                }
                file.push_str(piece.trim());
                match lines.get(at + used) {
                    Some(next) => piece = next,
                    None => break,
                }
            }
            Some(Err("INCLUDE's quoted file name is not closed".to_owned()))
        }
    }
}

/// Read one file within what is left of the size budget.
fn read_text(path: &Path, left: &mut u64, top: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open `{}`: {error}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(*left + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("cannot read `{}`: {error}", path.display()))?;
    if bytes.len() as u64 > *left {
        let with = if path == top {
            ""
        } else {
            " with the files it includes"
        };
        return Err(format!(
            "`{}`{with} is larger than {} MiB",
            top.display(),
            MAX_DECK_BYTES / (1024 * 1024)
        ));
    }
    *left -= bytes.len() as u64;
    String::from_utf8(bytes).map_err(|_| format!("`{}` is not UTF-8 text", path.display()))
}

/// Read the deck at `path`, with the files its include statements name put in their place: each
/// named from the folder of the file that includes it, nested up to [`MAX_INCLUDE_DEPTH`] deep,
/// all of them within [`MAX_DECK_BYTES`]. A file that includes itself, directly or through
/// others, is refused. A deck that includes nothing is returned as it stands, to the byte.
pub(crate) fn read_deck(path: &Path, dialect: Dialect) -> Result<Deck, String> {
    let mut left = MAX_DECK_BYTES;
    let text = read_text(path, &mut left, path)?;
    let lines: Vec<&str> = text.lines().collect();
    if !(0..lines.len()).any(|at| include(dialect, &lines, at).is_some()) {
        return Ok(Deck {
            text,
            pieces: Vec::new(),
            included: Vec::new(),
        });
    }
    let mut splicer = Splicer {
        dialect,
        top: path,
        open: vec![path.canonicalize().unwrap_or_else(|_| path.to_path_buf())],
        left,
        deck: Deck {
            text: String::new(),
            pieces: Vec::new(),
            included: Vec::new(),
        },
        written: 0,
    };
    splicer.splice(path, &lines)?;
    Ok(splicer.deck)
}

/// The state of [`read_deck`] while it puts included files in place.
struct Splicer<'a> {
    dialect: Dialect,
    /// The deck the command was given.
    top: &'a Path,
    /// The files being read, outermost first.
    open: Vec<PathBuf>,
    /// Bytes still allowed.
    left: u64,
    deck: Deck,
    /// Lines written to the deck's text so far.
    written: usize,
}

impl Splicer<'_> {
    /// Write `lines`, the text of `path`, into the deck, each include statement replaced by its
    /// file's lines.
    fn splice(&mut self, path: &Path, lines: &[&str]) -> Result<(), String> {
        let name = path.display().to_string();
        let mut at = 0;
        let mut running = false;
        while at < lines.len() {
            let Some(statement) = include(self.dialect, lines, at) else {
                if !running {
                    self.deck
                        .pieces
                        .push((self.written + 1, name.clone(), at + 1));
                    running = true;
                }
                self.deck.text.push_str(lines[at]);
                self.deck.text.push('\n');
                self.written += 1;
                at += 1;
                continue;
            };
            let line = at + 1;
            let (file, used) = statement.map_err(|why| format!("`{name}` line {line}: {why}"))?;
            let target = path.parent().unwrap_or(Path::new("")).join(&file);
            if self.open.len() >= MAX_INCLUDE_DEPTH {
                return Err(format!(
                    "`{name}` line {line}: includes nest deeper than {MAX_INCLUDE_DEPTH}"
                ));
            }
            let canonical = target.canonicalize().map_err(|error| {
                format!(
                    "`{name}` line {line} includes `{}`, which cannot be opened: {error}",
                    target.display()
                )
            })?;
            if self.open.contains(&canonical) {
                return Err(format!(
                    "`{name}` line {line} includes `{}`, which is already being read: a file \
                     cannot include itself",
                    target.display()
                ));
            }
            let text = read_text(&target, &mut self.left, self.top)?;
            let folder = self.top.parent().unwrap_or(Path::new(""));
            let from_deck = target.strip_prefix(folder).unwrap_or(&target);
            self.deck.included.push((
                from_deck.display().to_string(),
                fs_blake3::hash_bytes(text.as_bytes()),
            ));
            let inner: Vec<&str> = text.lines().collect();
            self.open.push(canonical);
            self.splice(&target, &inner)?;
            self.open.pop();
            running = false;
            at += used;
        }
        Ok(())
    }
}

/// Solve the deck the one argument names. The JSON document goes to stdout for the ledger; in text
/// mode `display_text` receives the short answer the terminal shows.
pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display_text: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("static-deck", "cli-static-deck", what, fix),
            None,
        )
    };
    let (file, vtu) = match split_arguments(args) {
        Ok(split) => split,
        Err(why) => return refused(exit::USAGE, why, USAGE),
    };
    let path = Path::new(file);
    let dialect = Dialect::of(path);
    let deck = match read_deck(path, dialect) {
        Ok(deck) => deck,
        Err(why) => return refused(exit::INPUT, why, USAGE),
    };
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    let answer = match analyse(&deck.text, dialect) {
        Ok(answer) => answer,
        Err(why) => {
            return refused(
                exit::INPUT,
                format!("`{}`: {}", path.display(), deck.place(&why)),
                FIX,
            );
        }
    };
    let mut stdout = deck.annotate(document(&name, &answer));
    let mut text = (mode == OutputMode::Text).then(|| display(&name, &answer));
    if let Some(vtu) = vtu {
        let written = answer
            .grid()
            .and_then(|grid| write_vtu(&vtu, &grid, stdout));
        stdout = match written {
            Ok(stdout) => stdout,
            Err(why) => return refused(exit::INPUT, why, USAGE),
        };
        if let Some(text) = text.as_mut() {
            let _ = writeln!(
                text,
                "  The mesh, its displacements and its elements' stresses are in {}, for a \
                 viewer such as ParaView.",
                vtu.display()
            );
        }
    }
    *display_text = text;
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    const E: f64 = 2.0e11;
    const NU: f64 = 0.3;

    /// The answer to an Abaqus deck.
    fn solve_deck(deck_text: &str) -> Result<Answer, String> {
        analyse(deck_text, Dialect::Abaqus)
    }

    /// The six tetrahedra of a cube cut along its diagonal from corner 0 to corner 7, as corner
    /// numbers whose bits are the x, y and z steps.
    const KUHN: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];

    /// A box of elements: node positions by number, and each element's nodes in Abaqus order.
    pub(super) struct Grid {
        width: usize,
        nodes: BTreeMap<u64, [f64; 3]>,
        elements: Vec<Vec<u64>>,
    }

    /// The faces S1 to S6 of C3D8 and C3D20, by their corners as the Abaqus manual numbers them.
    const ABAQUS_HEX_FACES: [[usize; 4]; 6] = [
        [1, 2, 3, 4],
        [5, 8, 7, 6],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 8, 4],
        [4, 8, 5, 1],
    ];

    /// The box [0, size] cut into `cells` cubes, each six positively turned tetrahedra of
    /// `width` = 4 or 10 nodes, or one hexahedron of `width` = 8 or 20 in Abaqus's order: the
    /// corners round z = 0 anticlockwise seen from above, those above them, then the middles of
    /// the edges round z = 0, round the top, and from bottom to top.
    pub(super) fn grid(width: usize, size: [f64; 3], cells: [usize; 3]) -> Grid {
        let r = if matches!(width, 10 | 20) { 2 } else { 1 };
        let g = cells.map(|n| n * r + 1);
        let id = |at: [usize; 3]| (1 + at[0] + g[0] * (at[1] + g[1] * at[2])) as u64;
        let position =
            |at: [usize; 3]| std::array::from_fn(|c| size[c] * at[c] as f64 / (g[c] - 1) as f64);
        let mut nodes = BTreeMap::new();
        let mut elements = Vec::new();
        for k in 0..cells[2] {
            for j in 0..cells[1] {
                for i in 0..cells[0] {
                    if matches!(width, 8 | 20) {
                        let fine: Vec<[usize; 3]> = [[0, 0], [1, 0], [1, 1], [0, 1]]
                            .iter()
                            .cycle()
                            .take(8)
                            .enumerate()
                            .map(|(n, [di, dj])| [(i + di) * r, (j + dj) * r, (k + n / 4) * r])
                            .collect();
                        let mut points = fine.clone();
                        if width == 20 {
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
                                points.push(std::array::from_fn(|c| (fine[a][c] + fine[b][c]) / 2));
                            }
                        }
                        for at in &points {
                            nodes.insert(id(*at), position(*at));
                        }
                        elements.push(points.iter().map(|at| id(*at)).collect());
                        continue;
                    }
                    for tet in KUHN {
                        let mut corners: Vec<[usize; 3]> = tet
                            .iter()
                            .map(|c| [i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)])
                            .collect();
                        let p: Vec<[f64; 3]> =
                            corners.iter().map(|at| at.map(|v| v as f64)).collect();
                        let turn = dot(cross(sub(p[1], p[0]), sub(p[2], p[0])), sub(p[3], p[0]));
                        if turn < 0.0 {
                            corners.swap(1, 2);
                        }
                        let fine: Vec<[usize; 3]> =
                            corners.iter().map(|at| at.map(|v| v * r)).collect();
                        let mut ids: Vec<u64> = fine.iter().map(|at| id(*at)).collect();
                        if width == 10 {
                            for [a, b] in EDGES {
                                let mid = std::array::from_fn(|c| (fine[a][c] + fine[b][c]) / 2);
                                ids.push(id(mid));
                                nodes.insert(id(mid), position(mid));
                            }
                        }
                        for at in &fine {
                            nodes.insert(id(*at), position(*at));
                        }
                        elements.push(ids);
                    }
                }
            }
        }
        Grid {
            width,
            nodes,
            elements,
        }
    }

    impl Grid {
        /// `element, Pn` lines for every element face on the plane where coordinate `axis` is
        /// `value`, with `pressure`.
        fn pressure_on(&self, axis: usize, value: f64, pressure: f64) -> String {
            let mut lines = String::new();
            for (index, element) in self.elements.iter().enumerate() {
                for (face, corners) in self.faces().iter().enumerate() {
                    if corners
                        .iter()
                        .all(|c| (self.nodes[&element[*c]][axis] - value).abs() < 1e-12)
                    {
                        let _ = writeln!(lines, "{}, P{}, {pressure}", index + 1, face + 1);
                    }
                }
            }
            lines
        }

        /// The corners of each face of an element, counted from 0, in the order of its label.
        fn faces(&self) -> Vec<Vec<usize>> {
            if matches!(self.width, 8 | 20) {
                ABAQUS_HEX_FACES
                    .iter()
                    .map(|face| face.iter().map(|corner| corner - 1).collect())
                    .collect()
            } else {
                TET_FACES.iter().map(|face| face.to_vec()).collect()
            }
        }

        /// The Abaqus name of the elements.
        fn kind(&self) -> &'static str {
            match self.width {
                4 => "C3D4",
                8 => "C3D8",
                20 => "C3D20",
                _ => "C3D10",
            }
        }

        /// The node numbers on the plane where coordinate `axis` is `value`.
        fn on(&self, axis: usize, value: f64) -> Vec<u64> {
            self.nodes
                .iter()
                .filter(|(_, p)| (p[axis] - value).abs() < 1e-12)
                .map(|(id, _)| *id)
                .collect()
        }

        /// The deck: the mesh, node sets X0, Y0 and Z0 on the faces at zero, one steel of
        /// density 7800, `model` lines before the step and `step` lines in it.
        pub(super) fn deck(&self, model: &str, step: &str) -> String {
            let mut deck = String::from("*HEADING\nA box of elements\n*NODE, NSET=NALL\n");
            for (id, p) in &self.nodes {
                let _ = writeln!(deck, "{id}, {}, {}, {}", p[0], p[1], p[2]);
            }
            let _ = writeln!(deck, "*ELEMENT, TYPE={}, ELSET=EALL", self.kind());
            self.element_lines(&mut deck);
            for (axis, name) in ["X0", "Y0", "Z0"].iter().enumerate() {
                let ids: Vec<String> = self.on(axis, 0.0).iter().map(u64::to_string).collect();
                let _ = writeln!(deck, "*NSET, NSET={name}\n{}", ids.join(",\n"));
            }
            let _ = write!(
                deck,
                "*MATERIAL, NAME=STEEL\n*ELASTIC\n{E}, {NU}\n*DENSITY\n7800.\n\
                 *SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n{model}*STEP\n*STATIC\n{step}\
                 *NODE FILE\nU\n*END STEP\n"
            );
            deck
        }

        /// The same deck as Abaqus/CAE writes it: the mesh, its sets X0, Y0 and Z0 and its
        /// elements EALL in the part BAR, placed by the instance BAR-1 with `motion` lines,
        /// `assembly` lines after the instance, and `step` lines in the step.
        fn cae(&self, motion: &str, assembly: &str, step: &str) -> String {
            let mut deck = String::from(
                "*Heading\n** Job name: bar Model name: Model-1\n\
                 *Preprint, echo=NO, model=NO, history=NO, contact=NO\n**\n** PARTS\n**\n\
                 *Part, name=Bar\n*Node\n",
            );
            for (id, p) in &self.nodes {
                let _ = writeln!(deck, "{id:7}, {:12}, {:12}, {:12}", p[0], p[1], p[2]);
            }
            let _ = writeln!(deck, "*Element, type={}", self.kind());
            self.element_lines(&mut deck);
            for (axis, name) in ["X0", "Y0", "Z0"].iter().enumerate() {
                let ids: Vec<String> = self.on(axis, 0.0).iter().map(u64::to_string).collect();
                let _ = writeln!(deck, "*Nset, nset={name}\n {}", ids.join(", "));
            }
            let _ = write!(
                deck,
                "*Elset, elset=EALL, generate\n 1, {}, 1\n** Section: Section-1\n\
                 *Solid Section, elset=EALL, material=STEEL\n,\n*End Part\n**\n** ASSEMBLY\n**\n\
                 *Assembly, name=Assembly\n*Instance, name=Bar-1, part=Bar\n{motion}\
                 *End Instance\n{assembly}*End Assembly\n*Material, name=STEEL\n*Elastic\n\
                 {E}, {NU}\n*Density\n7800.\n** STEP: Step-1\n*Step, name=Step-1, nlgeom=NO\n\
                 *Static\n1., 1., 1e-05, 1.\n{step}*Restart, write, frequency=0\n\
                 *Output, field, variable=PRESELECT\n*Output, history, variable=PRESELECT\n\
                 *End Step\n",
                self.elements.len()
            );
            deck
        }

        /// Each element's line, as Abaqus writes them: at most 16 numbers on a line, which ends
        /// in a comma when the element continues on the next.
        fn element_lines(&self, deck: &mut String) {
            for (index, ids) in self.elements.iter().enumerate() {
                let ids: Vec<String> = ids.iter().map(u64::to_string).collect();
                let (first, rest) = ids.split_at(ids.len().min(15));
                let _ = write!(deck, "{}, {}", index + 1, first.join(", "));
                if rest.is_empty() {
                    deck.push('\n');
                } else {
                    let _ = writeln!(deck, ",\n{}", rest.join(", "));
                }
            }
        }
    }

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!(
            (got - want).abs() <= tolerance,
            "{what}: {got} against {want}, beyond {tolerance}"
        );
    }

    /// G1: a bar pulled by a pressure of -1 MPa on its end, held only on its three planes of
    /// symmetry, has the exact field u = (s x, -nu s y, -nu s z) / E and the uniform stress s along
    /// x, which linear and quadratic tetrahedra and hexahedra all contain, the B-bar brick
    /// included, so each reproduces it to the solver's tolerance. The pressure's nodal forces sum
    /// to s A, and the support at x = 0 returns it. A C3D20R deck is solved as its C3D20 twin, to
    /// the bit, and says so.
    #[test]
    fn a_bar_in_tension_is_exact_on_linear_and_quadratic_tetrahedra_and_hexahedra() {
        let sigma = 1.0e6;
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let deck = grid.deck(
                "*BOUNDARY\nX0, 1\nY0, 2\nZ0, 3\n",
                &format!("*DLOAD\n{}", grid.pressure_on(0, 1.0, -sigma)),
            );
            assert_eq!(
                grid.pressure_on(0, 1.0, -sigma).lines().count(),
                if matches!(width, 8 | 20) { 1 } else { 2 },
                "the end of the bar is one face of a hexahedron, two of tetrahedra"
            );
            let answer = solve_deck(&deck).expect("the tension deck solves");
            assert_eq!(answer.kind, grid.kind());
            assert_eq!(answer.note, None);
            if width == 20 {
                let reduced = solve_deck(&deck.replace("TYPE=C3D20", "TYPE=C3D20R"))
                    .expect("the C3D20R deck solves");
                assert_eq!(reduced.note, Some(REDUCED));
                assert_eq!(reduced.displacement, answer.displacement);
                let json = document("bar.inp", &reduced);
                assert!(json.contains(",\"element_note\":\"C3D20R asks for reduced"));
                assert!(document("bar.inp", &answer).contains(",\"element_note\":null,"));
                let text = display("bar.inp", &reduced);
                assert!(
                    text.contains("on its 56 nodes and 4 C3D20R hexahedra\n  C3D20R asks for"),
                    "{text}"
                );
            }
            let scale = sigma / E;
            for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                let p = grid.nodes[node];
                let exact = [scale * p[0], -NU * scale * p[1], -NU * scale * p[2]];
                for c in 0..3 {
                    close(
                        u[c],
                        exact[c],
                        1e-6 * scale,
                        &format!("node {node} axis {c}"),
                    );
                }
            }
            for s in &answer.stress {
                for (c, want) in [sigma, 0.0, 0.0, 0.0, 0.0, 0.0].iter().enumerate() {
                    close(s[c], *want, 1e-6 * sigma, "stress");
                }
            }
            let area = 0.2 * 0.2;
            close(
                answer.applied[0],
                sigma * area,
                1e-12 * sigma * area,
                "load",
            );
            let x0 = answer
                .supports
                .iter()
                .find(|support| support.name == "X0")
                .expect("support X0");
            close(x0.force[0], -sigma * area, 1e-6 * sigma * area, "support");
            assert!(answer.imbalance < 1e-6, "{}", answer.imbalance);
            close(
                answer.work,
                2.0 * answer.energy,
                1e-6 * answer.work,
                "energy",
            );
        }
    }

    /// G3: the tension bar written as Abaqus/CAE writes it, its mesh in a part placed by an
    /// instance, held through the instance's sets and pulled by a *DSLOAD on a surface of the
    /// same faces, has the flat deck's answer to the bit on all four elements. Moved by
    /// (0.5, -2, 3) and turned a quarter about z through that point, and clamped at its end, its
    /// displacements, load and reaction are the clamped flat bar's turned the same way, to the
    /// solver's tolerance (frankensim-extreal-program-f85xj.11.12).
    #[test]
    fn a_deck_in_abaqus_cae_layout_has_the_flat_decks_answer() {
        let sigma = 1.0e6;
        let force = sigma * 0.2 * 0.2;
        let quarter = |v: [f64; 3]| [-v[1], v[0], v[2]];
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let kind = grid.kind();
            let pressure = grid.pressure_on(0, 1.0, -sigma);
            let mut surface = String::from("*Surface, type=ELEMENT, name=End\n");
            for line in pressure.lines() {
                let parts: Vec<&str> = line.split(", ").collect();
                let _ = writeln!(surface, "Bar-1.{}, S{}", parts[0], &parts[1][1..]);
            }
            let dsload = format!("*Dsload\nEnd, P, {}\n", -sigma);
            let flat = solve_deck(&grid.deck(
                "*BOUNDARY\nX0, 1\nY0, 2\nZ0, 3\n",
                &format!("*DLOAD\n{pressure}"),
            ))
            .expect("the flat deck solves");
            let cae = solve_deck(&grid.cae(
                "",
                &surface,
                &format!("*Boundary\nBar-1.X0, 1\nBar-1.Y0, 2\nBar-1.Z0, 3\n{dsload}"),
            ))
            .expect("the deck in CAE layout solves");
            assert_eq!(cae.kind, flat.kind);
            assert_eq!(cae.nodes, flat.nodes, "{kind}");
            assert_eq!(cae.displacement, flat.displacement, "{kind}");
            assert_eq!(cae.stress, flat.stress, "{kind}");
            assert_eq!(cae.applied, flat.applied, "{kind}");
            assert_eq!(cae.energy.to_bits(), flat.energy.to_bits(), "{kind}");
            let reactions = |answer: &Answer| {
                answer
                    .supports
                    .iter()
                    .map(|support| {
                        let name = support.name.trim_start_matches("BAR-1.").to_owned();
                        (name, support.force)
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(reactions(&cae), reactions(&flat), "{kind}");
            // Gravity written with no element set, as Abaqus/CAE writes it, loads every element.
            let held = "*BOUNDARY\nX0, 1\nY0, 2\nZ0, 3\n";
            let weighed = solve_deck(&grid.deck(held, "*DLOAD\nEALL, GRAV, 9.81, 1., 0., 0.\n"))
                .expect("the flat gravity deck solves");
            let everywhere = solve_deck(&grid.cae(
                "",
                "",
                "*Boundary\nBar-1.X0, 1\nBar-1.Y0, 2\nBar-1.Z0, 3\n\
                 *Dload\n, GRAV, 9.81, 1., 0., 0.\n",
            ))
            .expect("the CAE gravity deck solves");
            assert_eq!(everywhere.displacement, weighed.displacement, "{kind}");
            assert_eq!(everywhere.applied, weighed.applied, "{kind}");

            let clamped =
                solve_deck(&grid.deck("*BOUNDARY\nX0, ENCASTRE\n", &format!("*DLOAD\n{pressure}")))
                    .expect("the clamped flat deck solves");
            let turned = solve_deck(&grid.cae(
                "0.5, -2., 3.\n0.5, -2., 3., 0.5, -2., 4., 90.\n",
                &surface,
                &format!("*Boundary\nBar-1.X0, ENCASTRE\n{dsload}"),
            ))
            .expect("the moved and turned deck solves");
            assert_eq!(turned.nodes, clamped.nodes);
            let scale = clamped
                .displacement
                .iter()
                .flatten()
                .fold(0.0_f64, |most, u| most.max(u.abs()));
            assert!(scale > 0.0);
            for (node, (u, v)) in clamped
                .nodes
                .iter()
                .zip(clamped.displacement.iter().zip(&turned.displacement))
            {
                let want = quarter(*u);
                for c in 0..3 {
                    close(
                        v[c],
                        want[c],
                        1e-6 * scale,
                        &format!("{kind} node {node} axis {c}"),
                    );
                }
            }
            let (applied, reaction) =
                (quarter(clamped.applied), quarter(clamped.supports[0].force));
            for c in 0..3 {
                close(turned.applied[c], applied[c], 1e-9 * force, "load");
                close(
                    turned.supports[0].force[c],
                    reaction[c],
                    1e-6 * force,
                    "reaction",
                );
            }
            close(
                turned.applied[1],
                force,
                1e-9 * force,
                "the load is turned to y",
            );
            assert!(turned.imbalance < 1e-6, "{kind}: {}", turned.imbalance);
        }
    }

    /// A bar spinning about the z axis at its foot, in a material that does not narrow (nu = 0),
    /// on three planes of symmetry. Along x and along y it is one-dimensional: E u'' = -rho
    /// omega^2 x with no stress at the far end, so u = k (L^2 x / 2 - x^3 / 6), k = rho omega^2 /
    /// E. Loads integrated exactly put the corners of a chain of quadratic elements on that curve.
    /// The supports carry rho omega^2 times the integral of x, and of y, over the bar.
    #[test]
    fn a_spinning_bar_stretches_as_its_one_dimensional_equation_says() {
        let (rho, speed_squared, long, wide) = (7800.0, 250_000.0, 1.0, 0.2);
        let k = rho * speed_squared / E;
        let held = "*BOUNDARY\nX0, 1\nY0, 2\nZ0, 3\n";
        let spun = |grid: &Grid, line: &str| {
            let deck = grid.deck(held, &format!("*DLOAD\nEALL, CENTRIF, {line}\n"));
            solve_deck(&deck.replace(&format!("{E}, {NU}"), &format!("{E}, 0.")))
        };
        let about_z = "250000., 0., 0., 0., 0., 0., 1.";
        let stretch = |x: f64, end: f64| k * (end * end * x / 2.0 - x * x * x / 6.0);
        let volume = long * wide * wide;
        let force = [
            rho * speed_squared * volume * long / 2.0,
            rho * speed_squared * volume * wide / 2.0,
        ];
        let scale = stretch(long, long);

        let bricks = grid(20, [long, wide, wide], [3, 1, 1]);
        let answer = spun(&bricks, about_z).expect("the spinning bar of bricks solves");
        let corners: BTreeSet<u64> = bricks
            .elements
            .iter()
            .flat_map(|element| element[..8].iter().copied())
            .collect();
        for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
            let p = bricks.nodes[node];
            if corners.contains(node) {
                close(u[0], stretch(p[0], long), 1e-6 * scale, "stretch along x");
                close(u[1], stretch(p[1], wide), 1e-6 * scale, "stretch along y");
                close(u[2], 0.0, 1e-6 * scale, "along the axis");
            }
        }
        for c in 0..2 {
            close(answer.applied[c], force[c], 1e-12 * force[0], "pull");
            close(answer.reaction[c], -force[c], 1e-6 * force[0], "support");
        }

        // The axis is a line without a sense: any point of it and either direction will do.
        let turned = spun(&bricks, "250000., 0., 0., 7., 0., 0., -1.").expect("it solves");
        for (a, b) in turned.displacement.iter().zip(&answer.displacement) {
            for c in 0..3 {
                close(a[c], b[c], 1e-6 * scale, "another point of the axis");
            }
        }

        // Tetrahedra carry the same pull, and quadratic ones come close to the same stretch.
        for width in [4, 10] {
            let tets = grid(width, [long, wide, wide], [6, 1, 1]);
            let answer = spun(&tets, about_z).expect("the spinning bar of tetrahedra solves");
            close(
                answer.applied[0],
                force[0],
                1e-12 * force[0],
                "pull on tetrahedra",
            );
            close(
                answer.reaction[0],
                -force[0],
                1e-6 * force[0],
                "support of tetrahedra",
            );
            if width == 10 {
                for node in tets.on(0, long) {
                    let at = answer.nodes.iter().position(|id| *id == node);
                    let u = answer.displacement[at.expect("the node is in the answer")];
                    close(u[0], scale, 0.01 * scale, "tip of quadratic tetrahedra");
                }
            }
        }

        for (line, said) in [
            ("250000., 0., 0., 0., 0., 0., 2.", "not a unit vector"),
            ("-1., 0., 0., 0., 0., 0., 1.", "cannot be negative"),
        ] {
            let refused = spun(&bricks, line).err().expect("it is refused");
            assert!(refused.contains(said), "{refused}");
        }
        let light = bricks
            .deck(held, &format!("*DLOAD\nEALL, CENTRIF, {about_z}\n"))
            .replace("*DENSITY\n7800.\n", "");
        let refused = solve_deck(&light).err().expect("no density");
        assert!(refused.contains("which a rotation needs"), "{refused}");
    }

    /// PrePoMax opens each kind of condition with an empty OP=NEW card, and FreeCAD asks for the
    /// forces through a surface with *SECTION PRINT. Neither changes a one-step deck's answer.
    #[test]
    fn decks_as_prepomax_and_freecad_write_them_have_the_plain_decks_answer() {
        let bar = grid(10, [1.0, 0.2, 0.2], [2, 1, 1]);
        let pressure = bar.pressure_on(2, 0.2, 1.0e5);
        let plain =
            solve_deck(&bar.deck("", &format!("*BOUNDARY\nX0, 1, 3, 0.\n*DLOAD\n{pressure}")))
                .expect("the plain deck solves");
        let written = solve_deck(&bar.deck(
            "*Surface, Name=Cut, Type=Element\n1, S1\n",
            &format!(
                "*Output, Frequency=1\n*Boundary, op=New\n** Name: Fixed-1\n*Boundary\n\
                 X0, 1, 3, 0.\n*Cload, op=New\n*Dload, op=New\n** Name: Pressure-1\n*Dload\n\
                 {pressure}*Section print, Surface=Cut, Name=Cut\nSOF, SOM\n"
            ),
        ))
        .expect("the deck as those programs write it solves");
        assert_eq!(written.displacement, plain.displacement);
        assert_eq!(written.reaction, plain.reaction);
        let ignored: Vec<&str> = written
            .ignored
            .iter()
            .map(|(card, _)| card.as_str())
            .collect();
        assert!(ignored.contains(&"*SECTION PRINT"), "{ignored:?}");
    }

    /// G1: a quadratic bar hanging under its own weight has the exact quadratic field
    /// u = (k (L x - x^2 / 2) - nu k (y^2 + z^2) / 2, -nu k (L - x) y, -nu k (L - x) z),
    /// k = rho g / E, with stress rho g (L - x) along x and none else. Given that field on its
    /// supported end, quadratic tetrahedra and hexahedra reproduce it, and the support carries the
    /// weight. On linear tetrahedra and bricks the support still carries the weight exactly.
    #[test]
    fn a_bar_hanging_under_its_own_weight() {
        let (rho, g, length_m) = (7800.0, 9.81, 1.0);
        let k = rho * g / E;
        let exact = |p: [f64; 3]| {
            [
                k * (length_m * p[0] - p[0] * p[0] / 2.0)
                    - NU * k / 2.0 * (p[1] * p[1] + p[2] * p[2]),
                -NU * k * (length_m - p[0]) * p[1],
                -NU * k * (length_m - p[0]) * p[2],
            ]
        };
        let weight = rho * g * length_m * 0.2 * 0.2;
        let gravity = "*DLOAD\nEALL, GRAV, 9.81, 1., 0., 0.\n";
        // C3D10 and C3D20 both contain every quadratic field, the HEX20 serendipity brick too.
        for width in [10, 20] {
            let quadratic = grid(width, [length_m, 0.2, 0.2], [3, 1, 1]);
            let mut held = String::from("*BOUNDARY\n");
            for node in quadratic.on(0, 0.0) {
                let u = exact(quadratic.nodes[&node]);
                for (c, value) in u.iter().enumerate() {
                    let _ = writeln!(held, "{node}, {}, {}, {value}", c + 1, c + 1);
                }
            }
            let answer =
                solve_deck(&quadratic.deck(&held, gravity)).expect("the hanging bar solves");
            assert_eq!(answer.kind, quadratic.kind());
            let scale = k * length_m * length_m / 2.0;
            for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                let want = exact(quadratic.nodes[node]);
                for c in 0..3 {
                    close(
                        u[c],
                        want[c],
                        1e-6 * scale,
                        &format!("{} node {node} axis {c}", answer.kind),
                    );
                }
            }
            let corners = if width == 20 { 8 } else { 4 };
            for (element, s) in quadratic.elements.iter().zip(&answer.stress) {
                let centroid: f64 = element[..corners]
                    .iter()
                    .map(|node| quadratic.nodes[node][0])
                    .sum::<f64>()
                    / corners as f64;
                close(
                    s[0],
                    rho * g * (length_m - centroid),
                    1e-6 * rho * g * length_m,
                    "stress xx",
                );
                for value in &s[1..] {
                    close(*value, 0.0, 1e-6 * rho * g * length_m, "other stress");
                }
            }
            close(answer.applied[0], weight, 1e-12 * weight, "weight");
            close(answer.reaction[0], -weight, 1e-6 * weight, "support");
        }
        for width in [8, 4] {
            let linear = grid(width, [length_m, 0.2, 0.2], [3, 1, 1]);
            let answer = solve_deck(&linear.deck("*BOUNDARY\nX0, ENCASTRE\n", gravity))
                .expect("the linear hanging bar solves");
            close(answer.reaction[0], -weight, 1e-6 * weight, "linear support");
            assert!(
                answer
                    .ignored
                    .iter()
                    .any(|(card, _)| card == "*BOUNDARY (rotation)")
            );
        }
    }

    /// G1: a steel sheet of 100 x 60 mm clamped along one short edge sags under its own weight as
    /// plate theory says, w = q L^4 / (8 D) with D = E t^3 / (12 (1 - nu^2)), its long edges kept
    /// from moving sideways so that it bends into a cylinder. Shear adds 0.1 % at 3 mm and less at
    /// 0.3 mm. The thinner sheet cannot reach a residual of 1e-8 in double precision, for which it
    /// was refused. The thicker may not take the thousands of iterations of a solver that does not
    /// know that a part can turn; the thinner still does, its elements being 14 times as long as
    /// they are thick.
    #[test]
    fn a_thin_sheet_sags_as_plate_theory_says() {
        let (length, width) = (0.1, 0.06);
        for thickness in [0.003, 0.0003] {
            let sheet = grid(10, [length, width, thickness], [24, 14, 1]);
            let mut held = String::from("*BOUNDARY\nX0, 1, 3\nY0, 2, 2\n");
            for node in sheet.on(1, width) {
                let _ = writeln!(held, "{node}, 2, 2");
            }
            let answer = solve_deck(&sheet.deck(&held, "*DLOAD\nEALL, GRAV, 9.81, 0., 0., -1.\n"))
                .expect("the sheet solves");
            let load = 7800.0 * 9.81 * thickness;
            let stiffness = E * thickness.powi(3) / (12.0 * (1.0 - NU * NU));
            let want = load * length.powi(4) / (8.0 * stiffness);
            let got = -answer.displacement.iter().fold(0.0, |low, u| u[2].min(low));
            close(got, want, 0.01 * want, "the sag of the free edge");
            let thin = thickness < 0.001;
            assert!(
                thin || answer.iterations < 300,
                "{} iterations",
                answer.iterations
            );
            assert_eq!(answer.residual > 1.0e-8, thin);
        }
    }

    /// The load rules: the tetrahedron rule integrates every monomial of degree 5 or less, and the
    /// triangle rule every one of degree 4 or less, to rounding. On a quadratic element curved by
    /// z = l3 (1 + kappa l1), whose volume is 1/6 + kappa/24, gravity's nodal forces sum to that
    /// volume, and a pressure on its curved face sums to minus the vector area of the three flat
    /// faces, since a closed surface has none.
    #[test]
    fn loads_are_integrated_exactly_on_curved_quadratic_elements() {
        let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
        let rule = tet_rule();
        for a in 0..=5_u32 {
            for b in 0..=5 - a {
                for c in 0..=5 - a - b {
                    let got: f64 = rule
                        .iter()
                        .map(|(l, w)| {
                            w * det::powi(l[1], a as i32)
                                * det::powi(l[2], b as i32)
                                * det::powi(l[3], c as i32)
                        })
                        .sum();
                    let want =
                        factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3);
                    close(got, want, 1e-14 * want, &format!("tet x^{a} y^{b} z^{c}"));
                }
            }
        }
        for a in 0..=4_u32 {
            for b in 0..=4 - a {
                let got: f64 = triangle_rule()
                    .iter()
                    .map(|(m, w)| w * det::powi(m[1], a as i32) * det::powi(m[2], b as i32))
                    .sum();
                let want = factorial(a) * factorial(b) / factorial(a + b + 2);
                close(got, want, 1e-14 * want, &format!("triangle s^{a} t^{b}"));
            }
        }
        for (side, mids) in FACE_MIDS.iter().enumerate() {
            let corners = TET_FACES[side];
            for (k, mid) in mids.iter().enumerate() {
                let (a, b) = (corners[k], corners[(k + 1) % 3]);
                assert_eq!(EDGES[mid - 4], [a.min(b), a.max(b)], "face {side}");
            }
        }
        let kappa = 0.4;
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut points = corners.to_vec();
        for [a, b] in EDGES {
            let m: [f64; 3] = std::array::from_fn(|c| (corners[a][c] + corners[b][c]) / 2.0);
            points.push([m[0], m[1], m[2] + kappa * m[0] * m[2]]);
        }
        let gravity = volume_forces(&points, |_| [0.0, 0.0, -1.0], &volume_samples(10));
        let total: f64 = gravity.iter().map(|force| force[2]).sum();
        close(total, -(1.0 / 6.0 + kappa / 24.0), 1e-15, "curved volume");
        let mut resultant = [0.0; 3];
        for (_, force) in face_forces(&points, 2, 1.0) {
            for c in 0..3 {
                resultant[c] += force[c];
            }
        }
        let want = [-0.5, -(0.5 + kappa / 6.0), -0.5];
        for c in 0..3 {
            close(resultant[c], want[c], 1e-15, "curved face");
        }
    }

    /// The hexahedron's load rules. On the unit cube a pressure of 1 on each face, labelled as
    /// the Abaqus manual labels S1 to S6, pushes in with the face's unit area. On a curved HEX20
    /// and a skewed HEX8 the pressures on the six faces of the closed surface sum to nothing, and
    /// the volume by the divergence theorem, a third of the integral of x . n over the surface,
    /// is the volume gravity's nodal forces sum to: the face rule integrates x . n (degree 5 along
    /// each coordinate) and the volume rule the Jacobian (degree 5) exactly.
    #[test]
    fn hex_loads_are_integrated_exactly_on_curved_bricks() {
        for (side, corners) in ABAQUS_HEX_FACES.iter().enumerate() {
            let (axis, value) = HEX_FACES[side];
            let on: BTreeSet<usize> = (0..8)
                .filter(|a| HEX20_REFERENCE_NODES[*a][axis] == value)
                .collect();
            let want: BTreeSet<usize> = corners.iter().map(|c| c - 1).collect();
            assert_eq!(on, want, "face P{}", side + 1);
        }
        let cube = |width: usize| -> Vec<[f64; 3]> {
            HEX20_REFERENCE_NODES[..width]
                .iter()
                .map(|q| q.map(|v| (f64::from(v) + 1.0) / 2.0))
                .collect()
        };
        let inward = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ];
        for width in [8, 20] {
            let points = cube(width);
            for (side, want) in inward.iter().enumerate() {
                let forces = face_forces(&points, side, 1.0);
                assert_eq!(forces.len(), if width == 20 { 8 } else { 4 });
                for c in 0..3 {
                    let total: f64 = forces.iter().map(|(_, force)| force[c]).sum();
                    close(total, want[c], 1e-15, &format!("HEX{width} P{}", side + 1));
                }
            }
            let gravity = volume_forces(&points, |_| [0.0, 0.0, -1.0], &volume_samples(width));
            let volume: f64 = -gravity.iter().map(|force| force[2]).sum::<f64>();
            close(volume, 1.0, 1e-15, "unit cube");
        }
        let kappa = 0.15;
        let mut curved = cube(20);
        // The middles of the top face's edges rise, and the middle of the first vertical edge
        // bows out.
        for point in &mut curved[12..16] {
            point[2] += kappa;
        }
        curved[16][0] -= kappa;
        curved[16][1] -= kappa;
        let mut skewed = cube(8);
        skewed[6] = [1.3, 1.2, 1.4];
        for points in [curved, skewed] {
            let width = points.len();
            let mut closed = [0.0; 3];
            let mut flux = 0.0;
            for side in 0..6 {
                for (slot, force) in face_forces(&points, side, 1.0) {
                    for c in 0..3 {
                        closed[c] += force[c];
                        flux -= points[slot][c] * force[c];
                    }
                }
            }
            for value in closed {
                close(value, 0.0, 1e-14, &format!("HEX{width} closed surface"));
            }
            let gravity = volume_forces(&points, |_| [0.0, 0.0, -1.0], &volume_samples(width));
            let volume: f64 = -gravity.iter().map(|force| force[2]).sum::<f64>();
            assert!(volume > 1.0, "HEX{width}: {volume}");
            close(flux / 3.0, volume, 1e-14, &format!("HEX{width} volume"));
        }
    }

    /// The shipped example, a steel cantilever of 240 quadratic tetrahedra under 0.1 MPa on its top
    /// face, against an independent numpy solve of the same mesh, loads and supports (exact P2
    /// stiffness by a degree-5 rule): tip node 273 moves (1.439367909689e-8, 9.137854069099e-8,
    /// -1.412145709730e-4) m, the strain energy is 1.131848971925e-2 J, and the largest element
    /// von Mises stress is 1.945166473e7 Pa in element 125. The tip moves 0.978 of a Timoshenko
    /// beam's 1.443429e-4 m, and the clamped root carries the 400 N.
    #[test]
    fn the_example_cantilever_agrees_with_an_independent_solve() {
        let path = format!(
            "{}/../../examples/static-deck/cantilever.inp",
            env!("CARGO_MANIFEST_DIR")
        );
        let deck = std::fs::read_to_string(&path).expect("the example deck");
        let answer = solve_deck(&deck).expect("the example solves");
        assert_eq!((answer.nodes.len(), answer.elements.len()), (525, 240));
        let tip = answer
            .nodes
            .iter()
            .position(|node| *node == 273)
            .expect("node 273");
        let u = answer.displacement[tip];
        let want = [1.439367909689e-8, 9.137854069099e-8, -1.412145709730e-4];
        for c in 0..3 {
            close(
                u[c],
                want[c],
                1e-6 * want[2].abs(),
                &format!("tip axis {c}"),
            );
        }
        let ratio = u[2] / -1.443429e-4;
        assert!(ratio > 0.95 && ratio < 1.0, "{ratio}");
        close(
            answer.energy,
            1.131848971925e-2,
            1e-6 * 1.131848971925e-2,
            "energy",
        );
        close(
            answer.work,
            2.0 * answer.energy,
            1e-6 * answer.work,
            "Clapeyron",
        );
        close(answer.applied[2], -400.0, 400.0 * 1e-12, "load");
        let root = &answer.supports[0];
        assert_eq!((root.name.as_str(), root.nodes.len()), ("ROOT", 25));
        close(root.force[2], 400.0, 400.0 * 1e-6, "root force");
        close(root.force[0], 0.0, 400.0 * 1e-6, "root force x");
        let [mises, ..] = stress_extremes(&answer);
        assert_eq!(mises.0, 125);
        close(mises.1, 1.945166473e7, 1e-6 * 1.945166473e7, "von Mises");
        let mut text = None;
        let file = OsString::from(&path);
        let output = run(std::slice::from_ref(&file), OutputMode::Text, &mut text);
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let json = JsonValue::parse(&output.stdout).expect("JSON");
        assert_eq!(json.get("schema").and_then(JsonValue::as_str), Some(SCHEMA));
        assert_eq!(
            json.get("element_type").and_then(JsonValue::as_str),
            Some("C3D10")
        );
        let text = text.expect("the text answer");
        assert!(text.starts_with("Linear static solve of cantilever.inp by FrankenSim, on its 525 nodes and 240 C3D10 tetrahedra"), "{text}");
        assert!(
            text.contains("support ROOT (25 nodes held along x, y, z)"),
            "{text}"
        );
    }

    /// The Nastran example holds the Abaqus example's part, supports and pressures in Nastran's
    /// small field, its coordinates rounded to eight characters (within 3e-17 m of the Abaqus
    /// ones): its answer is the Abaqus one to the solver's tolerance (G3). GRAV's acceleration is
    /// A times the length of N, so 4.905 along a vector of length two hangs the bar's 0.628 kg
    /// from its root with 6.16 N.
    #[test]
    fn the_nastran_example_gives_the_answer_of_the_abaqus_one() {
        let example = |name: &str| {
            format!(
                "{}/../../examples/static-deck/{name}",
                env!("CARGO_MANIFEST_DIR")
            )
        };
        let abaqus = std::fs::read_to_string(example("cantilever.inp")).expect("the Abaqus deck");
        let abaqus = solve_deck(&abaqus).expect("the Abaqus deck solves");
        let path = example("cantilever.bdf");
        assert_eq!(Dialect::of(Path::new(&path)), Dialect::Nastran);
        assert_eq!(Dialect::of(Path::new("PART.DAT")), Dialect::Nastran);
        assert_eq!(Dialect::of(Path::new("part.inp")), Dialect::Abaqus);
        let deck = std::fs::read_to_string(&path).expect("the Nastran deck");
        let nastran = analyse(&deck, Dialect::Nastran).expect("the Nastran deck solves");
        assert_eq!(nastran.nodes, abaqus.nodes);
        assert_eq!(nastran.elements, abaqus.elements);
        let scale = abaqus
            .displacement
            .iter()
            .map(|u| length(*u))
            .fold(0.0, f64::max);
        for (a, b) in abaqus.displacement.iter().zip(&nastran.displacement) {
            close(length(sub(*a, *b)), 0.0, 1e-9 * scale, "displacement");
        }
        close(
            nastran.energy,
            abaqus.energy,
            1e-9 * abaqus.energy,
            "energy",
        );
        for c in 0..3 {
            close(nastran.applied[c], abaqus.applied[c], 1e-12 * 400.0, "load");
        }
        let root = &nastran.supports[0];
        assert_eq!((root.name.as_str(), root.nodes.len()), ("SPC 1", 25));
        // The support force differs from the load by the solver's residual summed over the free
        // nodes, about 3e-7 N here, and the two solves stop after different iterations; so the
        // forces are compared as the Abaqus test compares the force with the load.
        close(
            root.force[2],
            abaqus.supports[0].force[2],
            1e-6 * 400.0,
            "root force",
        );
        assert!(
            nastran
                .ignored
                .contains(&(NASTRAN_QUIET_CONTROL.to_owned(), 4)),
            "{:?}",
            nastran.ignored
        );
        let mut text = None;
        let file = OsString::from(&path);
        let output = run(std::slice::from_ref(&file), OutputMode::Text, &mut text);
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let json = JsonValue::parse(&output.stdout).expect("JSON");
        assert_eq!(
            json.get("element_type").and_then(JsonValue::as_str),
            Some("CTETRA10")
        );
        let text = text.expect("the text answer");
        assert!(
            text.starts_with(
                "Linear static solve of cantilever.bdf by FrankenSim, on its 525 nodes and 240 \
                 CTETRA10 tetrahedra"
            ),
            "{text}"
        );
        assert!(
            text.contains("support SPC 1 (25 nodes held along x, y, z)"),
            "{text}"
        );

        let hanging = deck
            .replace("LOAD = 2", "LOAD = 3")
            .replace("ENDDATA", "GRAV,3,,4.905,0.,0.,-2.\nENDDATA");
        let hanging = analyse(&hanging, Dialect::Nastran).expect("the hanging bar solves");
        let weight = 7850.0 * 0.2 * 0.02 * 0.02 * 9.81;
        close(hanging.applied[2], -weight, 1e-12 * weight, "weight");
        close(
            hanging.supports[0].force[2],
            weight,
            1e-6 * weight,
            "the root carries the weight",
        );
        assert!(
            hanging
                .ignored
                .contains(&("PLOAD4 (set not selected)".to_owned(), 40)),
            "{:?}",
            hanging.ignored
        );
    }

    /// The deck of `grid` in Nastran's words: free-field GRID cards, CHEXA with its edge nodes in
    /// Nastran's order (those between the faces before those of the second face), every second
    /// one written from its top face so that its first face turns clockwise seen from G5, PSOLID
    /// and MAT1 of the same steel, SPC1 123 on the plane x = 0, and a PLOAD4 of `pressure` on
    /// each face on the plane where coordinate `axis` is `value`, named by two opposite corners.
    pub(super) fn nastran_hexahedra(grid: &Grid, axis: usize, value: f64, pressure: f64) -> String {
        let mut deck = String::from("SOL 101\nCEND\nSPC = 1\nLOAD = 2\nBEGIN BULK\n");
        for (id, p) in &grid.nodes {
            let _ = writeln!(deck, "GRID,{id},,{:?},{:?},{:?}", p[0], p[1], p[2]);
        }
        let mut lines = |card: &str, fields: &[u64]| {
            let (first, rest) = fields.split_at(fields.len().min(8));
            let first: Vec<String> = first.iter().map(u64::to_string).collect();
            let _ = write!(deck, "{card},{}", first.join(","));
            for chunk in rest.chunks(8) {
                let chunk: Vec<String> = chunk.iter().map(u64::to_string).collect();
                let _ = write!(deck, "\n,{}", chunk.join(","));
            }
            deck.push('\n');
        };
        for (index, ids) in grid.elements.iter().enumerate() {
            let mut order: Vec<usize> = if index % 2 == 1 {
                [4, 5, 6, 7, 0, 1, 2, 3].to_vec()
            } else {
                (0..8).collect()
            };
            if grid.width == 20 {
                let (first, second) = if index % 2 == 1 {
                    (12..16, 8..12)
                } else {
                    (8..12, 12..16)
                };
                order.extend(first);
                order.extend(16..20);
                order.extend(second);
            }
            let mut fields = vec![index as u64 + 1, 1];
            fields.extend(order.iter().map(|k| ids[*k]));
            lines("CHEXA", &fields);
        }
        lines("SPC1", &[[1, 123].as_slice(), &grid.on(0, 0.0)].concat());
        deck.push_str("PSOLID,1,1\nMAT1,1,2.+11,,0.3,7800.\n");
        for (index, ids) in grid.elements.iter().enumerate() {
            for corners in grid.faces() {
                if corners
                    .iter()
                    .all(|c| (grid.nodes[&ids[*c]][axis] - value).abs() < 1e-12)
                {
                    let _ = writeln!(
                        deck,
                        "PLOAD4,2,{},{pressure:?},,,,{},{}",
                        index + 1,
                        ids[corners[0]],
                        ids[corners[2]]
                    );
                }
            }
        }
        deck.push_str("ENDDATA\n");
        deck
    }

    /// A cantilever of C3D20 or C3D8 hexahedra, written as an Abaqus deck and as a Nastran one,
    /// is the same model, and so gives the same answer to the bit: the reader puts each CHEXA in
    /// Abaqus's order, turns the mirrored ones and finds each PLOAD4's face. The answer of a
    /// Nastran CHEXA8 says that Nastran integrates its own brick otherwise.
    #[test]
    fn nastran_hexahedra_give_the_answer_of_the_abaqus_ones() {
        for width in [20, 8] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let abaqus = solve_deck(&grid.deck(
                "*BOUNDARY\nX0, 1, 3\n",
                &format!("*DLOAD\n{}", grid.pressure_on(2, 0.2, 1.0e5)),
            ))
            .expect("the Abaqus cantilever solves");
            let deck = nastran_hexahedra(&grid, 2, 0.2, 1.0e5);
            let nastran = analyse(&deck, Dialect::Nastran).expect("the Nastran cantilever solves");
            assert_eq!(nastran.kind, format!("CHEXA{width}"));
            assert_eq!(nastran.shape, "hexahedra");
            assert_eq!(
                nastran.note,
                if width == 8 {
                    Some(NASTRAN_BRICK)
                } else {
                    None
                }
            );
            assert_eq!(nastran.nodes, abaqus.nodes);
            assert_eq!(nastran.displacement, abaqus.displacement);
            assert_eq!(nastran.applied, abaqus.applied);
            close(abaqus.applied[2], -1.0e5 * 0.2, 1e-9, "pressure on the top");
            // An independent dense solve of the same mesh (numpy; HEX20 on 3 x 3 x 3 points,
            // HEX8 B-bar on 2 x 2 x 2) moves the node at (1, 0, 0) by `tip` and stores `energy`.
            // Timoshenko's beam gives a tip deflection of 9.765e-5; finer meshes of either
            // element approach it from below.
            let (node, tip, energy) = if width == 20 {
                (
                    9,
                    [-1.195_024_396_732_335_3e-5, -9.168_233_570_216_715e-5],
                    0.371_108_818_718_878_24,
                )
            } else {
                (
                    5,
                    [-1.214_784_237_680_309_3e-5, -9.163_736_559_138_532e-5],
                    0.374_319_755_225_951_96,
                )
            };
            let at = abaqus
                .nodes
                .iter()
                .position(|id| *id == node)
                .expect("tip node");
            let u = abaqus.displacement[at];
            close(
                u[0],
                tip[0],
                1e-6 * tip[1].abs(),
                &format!("HEX{width} tip along x"),
            );
            close(
                u[2],
                tip[1],
                1e-6 * tip[1].abs(),
                &format!("HEX{width} tip along z"),
            );
            close(
                abaqus.energy,
                energy,
                1e-6 * energy,
                &format!("HEX{width} energy"),
            );
        }
    }

    /// G3 (`frankensim-extreal-program-f85xj.11.11`): the brick cantilever, heated, is the same
    /// model written as Nastran (MAT1's A and TREF, and a TEMPD or TEMP set that
    /// TEMPERATURE(LOAD) selects) as written as Abaqus (*EXPANSION, *INITIAL CONDITIONS and
    /// *TEMPERATURE), and gives the same answer to the bit: for an even change from TREF, and for
    /// one that varies from node to node, from a TEMPERATURE(INITIAL) set that TREF does not
    /// override. What one initial temperature per grid point cannot hold is refused by name.
    #[test]
    fn nastran_temperature_loads_give_the_answer_of_the_abaqus_ones() {
        let expands = format!(",{ALPHA:?},55.");
        for width in [20, 8] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let pressure = format!("*DLOAD\n{}", grid.pressure_on(2, 0.2, 1.0e5));
            let nastran = |control: &str, bulk: &str, material: &str| {
                nastran_hexahedra(&grid, 2, 0.2, 1.0e5)
                    .replace("LOAD = 2\n", &format!("LOAD = 2\n{control}"))
                    .replace(
                        "MAT1,1,2.+11,,0.3,7800.\n",
                        &format!("MAT1,1,2.+11,,0.3,7800.{material}\n"),
                    )
                    .replace("ENDDATA", &format!("{bulk}ENDDATA"))
            };
            let heating = |answer: &Answer| {
                answer
                    .heating
                    .as_ref()
                    .map(|heating| (heating.nodes, heating.lowest, heating.highest))
            };
            let same = |abaqus: &Answer, nastran: &Answer, what: &str| {
                assert_eq!(nastran.nodes, abaqus.nodes, "{what}");
                assert_eq!(nastran.displacement, abaqus.displacement, "{what}");
                assert_eq!(nastran.stress, abaqus.stress, "{what}");
                assert_eq!(nastran.applied, abaqus.applied, "{what}");
                assert_eq!(nastran.energy, abaqus.energy, "{what}");
                assert!(heating(abaqus).is_some(), "{what}");
                assert_eq!(heating(nastran), heating(abaqus), "{what}");
            };
            let initial = "*BOUNDARY\nX0, 1, 3\n*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 55.\n";
            let abaqus = solve_deck(&heated(
                &grid,
                initial,
                &format!("{pressure}*TEMPERATURE\nNALL, 155.\n"),
            ))
            .expect("the heated Abaqus cantilever solves");
            let even = analyse(
                &nastran(
                    "TEMPERATURE(LOAD) = 3\n",
                    "TEMPD,3,155.\nTEMPD,9,500.\n",
                    &expands,
                ),
                Dialect::Nastran,
            )
            .expect("the heated Nastran cantilever solves");
            same(&abaqus, &even, &format!("HEX{width} heated evenly"));
            assert!(
                even.ignored
                    .contains(&("TEMPD (set not selected)".to_owned(), 1)),
                "{:?}",
                even.ignored
            );
            // A change from -10 to 60 degrees, from 20 everywhere.
            let warm = |p: [f64; 3]| 20.0 + 300.0 * p[0] * p[2] - 50.0 * p[1];
            let mut step = String::from("*TEMPERATURE\n");
            let mut bulk = String::from("TEMPD,4,20.\n");
            for (id, p) in &grid.nodes {
                let _ = writeln!(step, "{id}, {:?}", warm(*p));
                let _ = writeln!(bulk, "TEMP,3,{id},{:?}", warm(*p));
            }
            let abaqus = solve_deck(&heated(
                &grid,
                &initial.replace("NALL, 55.", "NALL, 20."),
                &format!("{pressure}{step}"),
            ))
            .expect("the warmed Abaqus cantilever solves");
            let varied = analyse(
                &nastran("TEMP(LOAD) = 3\nTEMP(INIT) = 4\n", &bulk, &expands),
                Dialect::Nastran,
            )
            .expect("the warmed Nastran cantilever solves");
            same(&abaqus, &varied, &format!("HEX{width} warmed unevenly"));
            let unexpanded = analyse(
                &nastran("TEMPERATURE(LOAD) = 3\n", "TEMPD,3,155.\n", ""),
                Dialect::Nastran,
            )
            .expect("a heated part that does not expand solves");
            let text = display("bar.bdf", &unexpanded);
            assert!(
                text.contains("; a material without A on its MAT1 does not expand"),
                "{text}"
            );
            for (change, says) in [
                (
                    nastran(
                        "TEMPERATURE(LOAD) = 3\n",
                        "TEMPD,3,155.\nMAT1,2,2.+11,,0.3,7800.,1.2e-5,30.\n",
                        &expands,
                    ),
                    "MAT1 (TREF that differs between materials, without TEMPERATURE(INITIAL)) (1)",
                ),
                (
                    nastran("TEMPERATURE(LOAD) = 3\n", "TEMP,3,1,155.\n", &expands),
                    "TEMPERATURE(LOAD) (a grid point without a temperature) (",
                ),
                (
                    nastran("TEMPERATURE(MATERIAL) = 3\n", "TEMPD,3,155.\n", &expands),
                    "case control TEMPERATURE(MATERIAL) (1)",
                ),
                (
                    nastran("", "TEMPD,3,155.\n", &expands),
                    "it holds 1 grid point temperatures (TEMP or TEMPD), and no \
                     TEMPERATURE(LOAD) = selects a set of them as the load",
                ),
            ] {
                let why = analyse(&change, Dialect::Nastran).err().expect(says);
                assert!(why.contains(says), "{says}: {why}");
            }
        }
    }

    /// Corner 4 of a brick is in the fixed face and in the moved one. The later line holds it, in
    /// either order and in the step over one before it, as CalculiX 2.24 does with these decks: the
    /// answer is that of the deck that gives the node once, and the force on it counts once.
    #[test]
    fn a_node_given_two_displacements_keeps_the_later() {
        let (fixed, moved) = ("LOW, 1, 3\n", "HIGH, 3, 3, 0.01\n");
        let brick = |before: &str, within: &str| {
            solve_deck(&format!(
                "*NODE\n1, 0., 0., 0.\n2, 1., 0., 0.\n3, 1., 1., 0.\n4, 0., 1., 0.\n\
                 5, 0., 0., 1.\n6, 1., 0., 1.\n7, 1., 1., 1.\n8, 0., 1., 1.\n\
                 *ELEMENT, TYPE=C3D8, ELSET=ALL\n1, 1, 2, 3, 4, 5, 6, 7, 8\n\
                 *NSET, NSET=LOW\n1, 2, 3, 4\n*NSET, NSET=HIGH\n4, 5, 6, 7, 8\n\
                 *MATERIAL, NAME=M\n*ELASTIC\n200000., 0.3\n\
                 *SOLID SECTION, ELSET=ALL, MATERIAL=M\n*BOUNDARY\n{before}*STEP\n*STATIC\n\
                 *BOUNDARY\n{within}*END STEP\n"
            ))
            .expect("the brick solves")
        };
        let both = brick(fixed, moved);
        let once = brick("1, 1, 3\n2, 1, 3\n3, 1, 3\n4, 1, 2\n", moved);
        assert_eq!(both.displacement, once.displacement);
        assert_eq!(both.displacement[3], [0.0, 0.0, 0.01]);
        assert_eq!(
            both.overruled,
            [Overruled {
                node: 4,
                what: "displacement along z",
                earlier: 0.0,
                held: 0.01
            }]
        );
        assert!(once.overruled.is_empty());
        let within = brick("1, 1, 3\n", &format!("{fixed}{moved}"));
        assert_eq!(within.displacement, both.displacement);
        let [low, high] = &both.supports[..] else {
            panic!("two supports")
        };
        assert!(
            (low.force[2] + high.force[2]).abs() < 1e-9 * high.force[2].abs(),
            "{:?} and {:?}",
            low.force,
            high.force
        );
        let said = display("brick.inp", &both);
        assert!(
            said.contains("the displacement along z of node 4 is 0.01, not 0\n"),
            "{said}"
        );

        let turned = brick(moved, fixed);
        let once = brick(
            "5, 3, 3, 0.01\n6, 3, 3, 0.01\n7, 3, 3, 0.01\n8, 3, 3, 0.01\n",
            fixed,
        );
        assert_eq!(turned.displacement[3], [0.0; 3]);
        assert_eq!(turned.displacement, once.displacement);
    }

    /// Nastran decks the command cannot solve are refused in Nastran's words.
    #[test]
    fn nastran_decks_it_cannot_solve_are_refused() {
        let path = format!(
            "{}/../../examples/static-deck/cantilever.bdf",
            env!("CARGO_MANIFEST_DIR")
        );
        let deck = std::fs::read_to_string(path).expect("the Nastran deck");
        let first = "CTETRA         1       1       1       3      45     255       2      24+\n\
                     +             23     128     129     150\n";
        assert!(deck.contains(first));
        for (change, says) in [
            (
                deck.replace("SOL 101", "SOL 103"),
                "it asks for SOL 103, natural frequencies; `frankensim frequency-deck` reads",
            ),
            (
                deck.replace("SOL 101\n", ""),
                "its executive control has no SOL 101 line",
            ),
            (
                deck.replace("SOL 101", "SOL 106"),
                "it uses what this command does not read: SOL 106 (1). It reads GRID, CTETRA",
            ),
            (
                deck.replace(
                    first,
                    "CTETRA         1       1       1       3      45     255\n",
                ),
                "it mixes CTETRA10 (239), CTETRA4 (1); one solve takes elements of one kind",
            ),
            (
                deck.replace("ENDDATA", "SPC,1,1,1,0.001\nENDDATA"),
                "is held at two displacements along x: 0 and 0.001",
            ),
            (
                deck.replace("PSOLID         1       1", "PSOLID         1       7"),
                "PSOLID names material 7, which the deck does not define",
            ),
            (
                deck.replace("ENDDATA", "MAT4,1,45.\nPSOLID,2,9\nENDDATA"),
                "",
            ),
        ] {
            let result = analyse(&change, Dialect::Nastran);
            if says.is_empty() {
                // A property no element names, even of a material the deck does not define, and
                // heat properties change nothing.
                let answer = result.expect("an unused property and MAT4 change nothing");
                assert!(
                    answer.ignored.contains(&("MAT4".to_owned(), 1)),
                    "{:?}",
                    answer.ignored
                );
                continue;
            }
            let why = result.err().expect(says);
            assert!(why.contains(says), "{says}: {why}");
        }
    }

    /// Steel's thermal expansion per degree, as the heated decks give it.
    const ALPHA: f64 = 1.2e-5;

    /// [`Grid::deck`] with the steel given [`ALPHA`] by `*EXPANSION`.
    fn heated(grid: &Grid, model: &str, step: &str) -> String {
        grid.deck(model, step).replace(
            "*DENSITY\n7800.\n",
            &format!("*DENSITY\n7800.\n*EXPANSION\n{ALPHA}\n"),
        )
    }

    /// G1: a bar heated evenly from 20 to 120 degrees, held only on its planes of symmetry,
    /// expands freely, u = alpha dT (x, y, z), which every element contains, with no stress and
    /// nothing on its supports. The answer names the temperature change and the expansion.
    #[test]
    fn a_bar_heated_evenly_expands_freely_without_stress() {
        let strain = ALPHA * 100.0;
        let held = E * strain;
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let deck = heated(
                &grid,
                "*BOUNDARY\nX0, 1\nY0, 2\nZ0, 3\n\
                 *INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.\n",
                "*TEMPERATURE\nNALL, 120.\n",
            );
            let answer = solve_deck(&deck).expect("the heated deck solves");
            for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                let p = grid.nodes[node];
                for c in 0..3 {
                    let what = format!("{width} nodes: node {node} axis {c}");
                    close(u[c], strain * p[c], 1e-6 * strain, &what);
                }
            }
            for s in &answer.stress {
                for value in s {
                    close(*value, 0.0, 1e-6 * held, "stress");
                }
            }
            for support in &answer.supports {
                let force = length(support.force);
                assert!(force <= 1e-6 * held * 0.04, "{}: {force}", support.name);
            }
            assert!(answer.imbalance < 1e-6, "{}", answer.imbalance);
            let heating = answer.heating.as_ref().expect("the step heats the bar");
            let all = answer.nodes.len();
            assert_eq!(
                (heating.nodes, heating.lowest, heating.highest),
                (all, 100.0, 100.0)
            );
            assert!(
                !answer
                    .ignored
                    .iter()
                    .any(|(card, _)| card.starts_with("*EXPANSION")
                        || card.starts_with("*INITIAL CONDITIONS")),
                "{:?}",
                answer.ignored
            );
            let json = document("bar.inp", &answer);
            assert!(json.contains(&format!(",\"expansion\":{ALPHA},\"elements\":")));
            let change = format!("\"temperature_change\":{{\"nodes\":{all},\"lowest\":100,");
            assert!(json.contains(&change), "{json}");
            let text = display("bar.inp", &answer);
            assert!(
                text.contains(&format!("thermal expansion {ALPHA}, in")),
                "{text}"
            );
            let line = format!("temperature change at {all} nodes, from 100 to 100\n");
            assert!(text.contains(&line), "{text}");
        }
    }

    /// G1: the bar held in x at both ends and heated by 100 degrees cannot lengthen. It carries
    /// the stress -E alpha dT along x and none across, u = (0, (1 + nu) alpha dT y,
    /// (1 + nu) alpha dT z), and pushes on each end with E alpha dT A. Its strain energy is
    /// E (alpha dT)^2 V / 2, while the supports, which do not move, do no work.
    #[test]
    fn a_heated_bar_held_at_both_ends_pushes_on_them() {
        let strain = ALPHA * 100.0;
        let held = E * strain;
        let (area, length_m) = (0.2 * 0.2, 1.0);
        let energy = held * strain * area * length_m / 2.0;
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let ends: Vec<String> = grid.on(0, 1.0).iter().map(u64::to_string).collect();
            let model = format!(
                "*NSET, NSET=X1\n{}\n*BOUNDARY\nX0, 1\nX1, 1\nY0, 2\nZ0, 3\n",
                ends.join(",\n")
            );
            let answer = solve_deck(&heated(&grid, &model, "*TEMPERATURE\nNALL, 100.\n"))
                .expect("the held deck solves");
            for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                let p = grid.nodes[node];
                let across = (1.0 + NU) * strain;
                let exact = [0.0, across * p[1], across * p[2]];
                for c in 0..3 {
                    let what = format!("{width} nodes: node {node} axis {c}");
                    close(u[c], exact[c], 1e-6 * strain, &what);
                }
            }
            for s in &answer.stress {
                for (value, want) in s.iter().zip([-held, 0.0, 0.0, 0.0, 0.0, 0.0]) {
                    close(*value, want, 1e-6 * held, "stress");
                }
            }
            for (name, push) in [("X0", held * area), ("X1", -held * area)] {
                let support = answer
                    .supports
                    .iter()
                    .find(|support| support.name == name)
                    .expect("the end is held");
                close(support.force[0], push, 1e-6 * held * area, name);
            }
            assert!(answer.imbalance < 1e-6, "{}", answer.imbalance);
            close(answer.energy, energy, 1e-6 * energy, "energy");
            close(answer.work, 0.0, 1e-9 * energy, "work");
            let text = display("bar.inp", &answer);
            assert!(text.contains("the two differ, as the free thermal strain does work too"));
        }
    }

    /// G1: a temperature that rises linearly through the bar, dT = g z, bends it without stress:
    /// u = alpha g (x z, y z, (z^2 - x^2 - y^2) / 2), quadratic, which quadratic tetrahedra and
    /// hexahedra contain and so reproduce, the change sampled at their own stiffness points. Held
    /// only against rigid motion (in x on x = 0, in y on y = 0 and in z at the origin), every
    /// element leaves its supports unloaded, as a thermal strain puts no net force on a part.
    #[test]
    fn a_linear_rise_in_temperature_bends_a_bar_without_stress() {
        let gradient = 500.0;
        let scale = ALPHA * gradient;
        let held = E * scale * 0.2;
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let mut step = String::from("*TEMPERATURE\n");
            for (id, p) in &grid.nodes {
                let _ = writeln!(step, "{id}, {}", gradient * p[2]);
            }
            let answer = solve_deck(&heated(&grid, "*BOUNDARY\nX0, 1\nY0, 2\n1, 3\n", &step))
                .expect("the graded deck solves");
            for support in &answer.supports {
                let force = length(support.force);
                assert!(
                    force <= 1e-6 * held * 0.04,
                    "{width}: {}: {force}",
                    support.name
                );
            }
            if !matches!(width, 10 | 20) {
                continue;
            }
            for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                let [x, y, z] = grid.nodes[node];
                let exact = [x * z, y * z, (z * z - x * x - y * y) / 2.0].map(|u| scale * u);
                for c in 0..3 {
                    let what = format!("{width} nodes: node {node} axis {c}");
                    close(u[c], exact[c], 1e-6 * scale, &what);
                }
            }
            for s in &answer.stress {
                for value in s {
                    close(*value, 0.0, 1e-6 * held, "stress");
                }
            }
            assert!(answer.imbalance < 1e-6, "{}", answer.imbalance);
        }
    }

    /// G3: only the change of temperature acts. Heating from 20 to 120 degrees gives, to the bit,
    /// the answer of heating from the default initial 0 to 100, and of a step that gives 40 and
    /// then 100, as the later value replaces the earlier. Without a step's *TEMPERATURE the
    /// expansion and the initial temperatures act on nothing: the answer is, to the bit, that of
    /// the deck without them, and names them as without effect.
    #[test]
    fn only_the_change_of_temperature_acts() {
        let grid = grid(10, [1.0, 0.2, 0.2], [2, 1, 1]);
        let held = "*BOUNDARY\nX0, ENCASTRE\n";
        let initial = format!("{held}*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.\n");
        let solve = |deck: String| solve_deck(&deck).expect("the deck solves");
        let from_zero = solve(heated(&grid, held, "*TEMPERATURE\nNALL, 100.\n"));
        let from_twenty = solve(heated(&grid, &initial, "*TEMPERATURE\nNALL, 120.\n"));
        assert_eq!(from_twenty.displacement, from_zero.displacement);
        let twice = solve(heated(
            &grid,
            held,
            "*TEMPERATURE\nNALL, 40.\n*TEMPERATURE\nNALL, 100.\n",
        ));
        assert_eq!(twice.displacement, from_zero.displacement);
        let load = "*CLOAD\n2, 3, -10.\n";
        let plain = solve(grid.deck(held, load));
        let unheated = solve(heated(&grid, &initial, load));
        assert_eq!(unheated.displacement, plain.displacement);
        assert!(unheated.heating.is_none() && plain.heating.is_none());
        for card in ["*EXPANSION", "*INITIAL CONDITIONS"] {
            let named = (card.to_owned(), 1);
            assert!(unheated.ignored.contains(&named), "{:?}", unheated.ignored);
        }
    }

    const COUPLED_STEP: &str = "*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE";

    /// G1: a bar of conductivity 45 warmed from 20 degrees, its far end held at 120 and its near
    /// one at 20. Its temperature rises linearly, dT = g x. Held at the origin and on its planes
    /// of symmetry it moves by alpha g ((x^2 - y^2 - z^2) / 2, x y, x z) without stress. The quadratic elements contain
    /// that; every element gives the answer of the static deck whose `*TEMPERATURE` names the same
    /// field, a pull on its end included, and the heat through the bar is k A g. CalculiX's
    /// uncoupled step asks for the same.
    #[test]
    fn a_coupled_step_strains_the_part_by_the_temperatures_it_solves() {
        let (k, area, g) = (45.0, 0.2 * 0.2, 100.0);
        let held = "*BOUNDARY\n1, 1\nY0, 2\nZ0, 3\n\
                    *INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.\n";
        for width in [4, 10, 8, 20] {
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let ends: Vec<String> = grid.on(0, 1.0).iter().map(u64::to_string).collect();
            let coupled = |step: &str, load: &str| {
                heated(
                    &grid,
                    &format!("*NSET, NSET=X1\n{}\n{held}", ends.join(",\n")),
                    &format!("*BOUNDARY\nX0, 11, 11, 20.\nX1, 11, 11, 120.\n{load}"),
                )
                .replace("*STATIC", step)
                .replace("*DENSITY", &format!("*CONDUCTIVITY\n{k}\n*DENSITY"))
            };
            let mut given = String::from("*TEMPERATURE\n");
            for (id, p) in &grid.nodes {
                let _ = writeln!(given, "{id}, {}", 20.0 + g * p[0]);
            }
            let scale = ALPHA * g;
            for load in ["", "*CLOAD\n2, 1, 1000.\n"] {
                let answer = solve_deck(&coupled(COUPLED_STEP, load)).expect("the coupled step");
                let known = solve_deck(&heated(&grid, held, &format!("{given}{load}")))
                    .expect("the static deck with the same field");
                for (u, want) in answer.displacement.iter().zip(&known.displacement) {
                    for c in 0..3 {
                        close(
                            u[c],
                            want[c],
                            1e-6 * scale,
                            &format!("{width} nodes, {load}"),
                        );
                    }
                }
                let heat = answer.heat.as_ref().expect("a coupled step has its heat");
                for (node, value) in answer.nodes.iter().zip(&heat.temperature) {
                    close(
                        *value,
                        20.0 + g * grid.nodes[node][0],
                        1e-8 * g,
                        "temperature",
                    );
                }
                if load.is_empty() && matches!(width, 10 | 20) {
                    for (node, u) in answer.nodes.iter().zip(&answer.displacement) {
                        let [x, y, z] = grid.nodes[node];
                        let exact = [(x * x - y * y - z * z) / 2.0, x * y, x * z];
                        for c in 0..3 {
                            let what = format!("{width} nodes: node {node} axis {c}");
                            close(u[c], scale * exact[c], 1e-6 * scale, &what);
                        }
                    }
                }
                let heating = answer.heating.as_ref().expect("the bar is warmed");
                close(heating.highest, 100.0, 1e-6, "largest change");
                let json = document("bar.inp", &answer);
                let value = JsonValue::parse(&json).expect("the document is JSON");
                let heat = value.get("heat").expect("the heat's own document");
                assert_eq!(
                    heat.get("schema").and_then(JsonValue::as_str),
                    Some(heat_deck::SCHEMA)
                );
                let text = display("bar.inp", &answer);
                let flow = format!("X1 ({} nodes at 120): {:.6} in", ends.len(), k * area * g);
                assert!(text.contains(&flow), "{flow}: {text}");
                assert!(document("bar.inp", &known).contains(",\"heat\":null,"));
            }
            let coupled_answer = solve_deck(&coupled(COUPLED_STEP, "")).expect("coupled");
            let apart = COUPLED_STEP.replace("*COUPLED", "*UNCOUPLED");
            let uncoupled = solve_deck(&coupled(&apart, "")).expect("uncoupled");
            assert_eq!(uncoupled.displacement, coupled_answer.displacement);
            let grid = coupled_answer.grid().expect("the mesh for a viewer");
            assert!(grid.arrays.iter().any(|row| row.name == "temperature"));
        }
    }

    /// Decks the command cannot solve, and requests it cannot follow, are refused with the reason.
    #[test]
    fn decks_it_cannot_solve_are_refused() {
        let grid = grid(4, [1.0, 0.2, 0.2], [2, 1, 1]);
        let good = grid.deck(
            "*BOUNDARY\nX0, ENCASTRE\n",
            "*CLOAD\n2, 3, -10.\n*DLOAD\nEALL, GRAV, 9.81, 0., 0., -1.\n",
        );
        solve_deck(&good).expect("the base deck solves");
        let warm = good.replace(
            "*DENSITY\n7800.\n",
            &format!("*DENSITY\n7800.\n*EXPANSION\n{ALPHA}\n"),
        );
        let step =
            |deck: &str, lines: &str| deck.replace("*STATIC\n", &format!("*STATIC\n{lines}"));
        let orthotropic = good.replace(
            "*DENSITY\n7800.\n",
            "*DENSITY\n7800.\n*EXPANSION, TYPE=ORTHO\n1e-5, 2e-5, 3e-5\n",
        );
        let mut flipped = grid.elements.clone();
        flipped[0].swap(1, 2);
        let inside_out = Grid {
            width: 4,
            nodes: grid.nodes.clone(),
            elements: flipped,
        }
        .deck("*BOUNDARY\nX0, ENCASTRE\n", "");
        for (deck, expected) in [
            (
                good.replace("*STATIC", "*HEAT TRANSFER, STEADY STATE"),
                "exactly one *STEP with *STATIC",
            ),
            (
                good.replace("*STATIC", "*COUPLED TEMPERATURE-DISPLACEMENT"),
                "*COUPLED TEMPERATURE-DISPLACEMENT (transient) (1)",
            ),
            (
                step(&good, &format!("{COUPLED_STEP}\n")),
                "1 *STEP, 1 *STATIC and 1 coupled",
            ),
            (
                good.replace("*STATIC", COUPLED_STEP),
                "material STEEL has no *CONDUCTIVITY",
            ),
            (
                good.replace("*STATIC", COUPLED_STEP)
                    .replace("*ELASTIC", "*CONDUCTIVITY\n45.\n*ELASTIC"),
                "nothing sets how warm it is",
            ),
            (
                good.replace(
                    "*STATIC",
                    &format!("{COUPLED_STEP}\n*TEMPERATURE\nNALL, 80."),
                ),
                "a coupled step solves for",
            ),
            (good.replace("*STEP\n", "*STEP, NLGEOM=YES\n"), "NLGEOM"),
            (
                good.replace("*DENSITY", "*PLASTIC\n2.5E8, 0.\n*DENSITY"),
                "*PLASTIC (1)",
            ),
            (
                good.replace("*ELASTIC\n200000000000, 0.3\n", ""),
                "no isotropic, constant *ELASTIC",
            ),
            (
                good.replace("GRAV, 9.81, 0., 0., -1.", "GRAV, 9.81, 0., 0., -2."),
                "is not a unit vector",
            ),
            (
                good.replace("*DENSITY\n7800.\n", ""),
                "has no *DENSITY, which gravity needs",
            ),
            (
                good.replace("TYPE=C3D4", "TYPE=C3D6"),
                "only C3D4 and C3D10",
            ),
            (
                good.replace("TYPE=C3D4", "TYPE=C3D8I"),
                "C3D8R and C3D8I are not read",
            ),
            (
                good.replace("TYPE=C3D4", "TYPE=C3D20"),
                "element 1 has 4 nodes; a C3D20 has 20",
            ),
            (inside_out, "element 1 is inside out"),
            (good.replace("X0, ENCASTRE", "X0, 1"), "free to move"),
            (
                good.replace("EALL, GRAV, 9.81, 0., 0., -1.", "EALL, P5, 1."),
                "faces P1 to P4",
            ),
            (
                good.replace("X0, ENCASTRE", "X9, ENCASTRE"),
                "there is no node set X9",
            ),
            (
                good.replace("EALL, GRAV", "BODY, GRAV"),
                "there is no element set BODY",
            ),
            (
                good.replace("*CLOAD", "*CFLUX\n1, 11, 5.\n*CLOAD"),
                "temperatures or heat loads",
            ),
            (good.replace("2, 3, -10.", "2, 5, -10."), "*CLOAD (moment)"),
            (
                good.replace("*STATIC\n", "*FREQUENCY\n3\n"),
                "`frankensim frequency-deck` reads frequency decks",
            ),
            (
                step(&warm, "*TEMPERATURE, FILE=HEAT.ODB\n"),
                "*TEMPERATURE, FILE=HEAT.ODB (1)",
            ),
            (
                step(&warm, "*TEMPERATURE\nHOT, 100.\n"),
                "there is no node set HOT",
            ),
            (
                step(&orthotropic, "*TEMPERATURE\nNALL, 100.\n"),
                "*EXPANSION, TYPE=ORTHO (1)",
            ),
            (
                step(&warm, "*TEMPERATURE\nNALL, 5000.\n"),
                "beyond the small strains",
            ),
            (
                step(&warm, "*TEMPERATURE\nNALL, -300.\n"),
                "falls 300 below its initial one",
            ),
        ] {
            let why = solve_deck(&deck)
                .err()
                .unwrap_or_else(|| panic!("{expected}: solved"));
            assert!(why.contains(expected), "{expected}: {why}");
        }
        let mut text = None;
        let usage = run(&[], OutputMode::Json, &mut text);
        assert_eq!(usage.exit_code, exit::USAGE);
        let two = [OsString::from("a.inp"), OsString::from("b.inp")];
        assert_eq!(
            run(&two, OutputMode::Json, &mut text).exit_code,
            exit::USAGE
        );
        let missing = [OsString::from("no-such-deck.inp")];
        assert_eq!(
            run(&missing, OutputMode::Json, &mut text).exit_code,
            exit::INPUT
        );
    }

    /// A new, empty folder for one test's files, under the system's temporary folder.
    pub(super) fn folder(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "frankensim-static-deck-{tag}-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("a folder for the test's decks");
        dir
    }

    pub(super) fn write(path: &Path, text: &str) {
        std::fs::write(path, text).expect("the test writes its deck");
    }

    /// G3: a deck split across files by `*INCLUDE`, nested and from another folder, is the deck
    /// of its lines put together, and its answer is that deck's to the byte; a line the reader
    /// cannot read is named by the file and line it is on. Nastran's `INCLUDE`, its quoted name
    /// running over two lines, splices the same way, and a deck that includes nothing is read
    /// to the byte, its line ends untouched. Includes that cannot be followed are refused.
    #[test]
    fn decks_split_across_files_are_read_whole() {
        let grid = grid(10, [1.0, 0.2, 0.2], [4, 1, 1]);
        let whole = grid.deck(
            "*BOUNDARY\nX0, 1, 3\n",
            &format!("*DLOAD\n{}", grid.pressure_on(2, 0.2, 1.0e5)),
        );
        let lines: Vec<&str> = whole.lines().collect();
        let join =
            |part: &[&str]| -> String { part.iter().map(|line| format!("{line}\n")).collect() };
        let (third, half) = (lines.len() / 3, lines.len() / 2);
        let split = folder("split");
        std::fs::create_dir_all(split.join("mesh")).expect("a folder for the mesh");
        write(
            &split.join("bar.inp"),
            &format!(
                "{}*INCLUDE, INPUT=mesh/part.inp\n{}",
                join(&lines[..third]),
                join(&lines[2 * third..])
            ),
        );
        write(
            &split.join("mesh/part.inp"),
            &format!(
                "{}*Include, Input=\"rest.inp\"\n",
                join(&lines[third..half])
            ),
        );
        write(&split.join("mesh/rest.inp"), &join(&lines[half..2 * third]));
        let deck =
            read_deck(&split.join("bar.inp"), Dialect::Abaqus).expect("the split deck reads");
        assert_eq!(deck.text, join(&lines));
        let one = folder("whole");
        write(&one.join("bar.inp"), &join(&lines));
        let answer = |path: PathBuf| {
            let mut text = None;
            let output = run(&[path.into_os_string()], OutputMode::Text, &mut text);
            assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
            (output.stdout, text)
        };
        let (split_document, split_text) = answer(split.join("bar.inp"));
        let (whole_document, whole_text) = answer(one.join("bar.inp"));
        assert_eq!(split_text, whole_text);
        assert!(!whole_document.contains("included_files"));
        let hash = |file: &str| {
            let bytes = std::fs::read(split.join(file)).expect("the included file");
            fs_blake3::hash_bytes(&bytes).to_hex()
        };
        let record = format!(
            ",\"included_files\":[{{\"file\":\"mesh/part.inp\",\"blake3\":\"{}\"}},{{\"file\":\
             \"mesh/rest.inp\",\"blake3\":\"{}\"}}]}}\n",
            hash("mesh/part.inp"),
            hash("mesh/rest.inp")
        );
        let whole_body = whole_document.strip_suffix("}\n").expect("one JSON object");
        assert_eq!(split_document, format!("{whole_body}{record}"));

        let broken = folder("broken");
        write(
            &broken.join("bar.inp"),
            "*HEADING\n*INCLUDE, INPUT=nodes.inp\n",
        );
        write(
            &broken.join("nodes.inp"),
            "*NODE\n1, 0., 0., 0.\n2, 0., abc, 0.\n",
        );
        let mut text = None;
        let output = run(
            &[broken.join("bar.inp").into_os_string()],
            OutputMode::Text,
            &mut text,
        );
        assert_eq!(output.exit_code, exit::INPUT);
        let place = format!("`{}` line 3", broken.join("nodes.inp").display());
        assert!(output.stderr.contains(&place), "{}", output.stderr);

        let nastran = folder("nastran");
        std::fs::create_dir_all(nastran.join("sub")).expect("a folder for the bulk data");
        write(
            &nastran.join("beam.bdf"),
            "SOL 101\nINCLUDE 'sub/\n  bulk.bdf'\ninclude more.bdf\n",
        );
        write(
            &nastran.join("sub/bulk.bdf"),
            "BEGIN BULK\nGRID,1,,0.,0.,0.\n",
        );
        write(&nastran.join("more.bdf"), "GRID,2,,1.,0.,0.\nENDDATA\n");
        let deck = read_deck(&nastran.join("beam.bdf"), Dialect::Nastran).expect("it reads");
        assert_eq!(
            deck.text,
            "SOL 101\nBEGIN BULK\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nENDDATA\n"
        );

        let plain = folder("plain");
        write(&plain.join("crlf.inp"), "*HEADING\r\nINCLUDED\r\n");
        let deck = read_deck(&plain.join("crlf.inp"), Dialect::Abaqus).expect("it reads");
        assert_eq!(deck.text, "*HEADING\r\nINCLUDED\r\n");

        let refused = folder("refused");
        write(&refused.join("a.inp"), "*INCLUDE, INPUT=b.inp\n");
        write(&refused.join("b.inp"), "*NODE\n*INCLUDE, INPUT=a.inp\n");
        write(&refused.join("away.inp"), "*INCLUDE, INPUT=nowhere.inp\n");
        write(&refused.join("bare.inp"), "*NODE\n*INCLUDE\n");
        write(&refused.join("open.bdf"), "INCLUDE 'bulk.bdf\n");
        for (file, dialect, says) in [
            ("a.inp", Dialect::Abaqus, "which is already being read"),
            (
                "away.inp",
                Dialect::Abaqus,
                "nowhere.inp`, which cannot be opened",
            ),
            (
                "bare.inp",
                Dialect::Abaqus,
                "line 2: *INCLUDE names no INPUT= file",
            ),
            (
                "open.bdf",
                Dialect::Nastran,
                "line 1: INCLUDE's quoted file name is not closed",
            ),
        ] {
            let why = read_deck(&refused.join(file), dialect)
                .err()
                .unwrap_or_else(|| panic!("{file} was read"));
            assert!(why.contains(says), "{file}: {why}");
        }
    }

    /// The answer written for a viewer (`--vtu=`) is the JSON document's, number for number: each
    /// node's displacement, each element's six stresses and von Mises stress, and its deck number.
    /// The cells are the deck's elements, and they are what VTK's cell types define: each
    /// midside node of a ten-node tetrahedron or twenty-node brick lies at the middle of the edge
    /// VTK gives it, and the corners turn the way VTK's do. The document names the file and the
    /// BLAKE3 hash of its bytes, and is otherwise the document of the same solve without the
    /// option. Requests that cannot be read, and a file that cannot be written, are refused.
    #[test]
    fn the_answer_is_written_for_a_viewer() {
        let place = folder("vtu");
        let tetra_edges: &[[usize; 2]] = &[[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
        let brick_edges: &[[usize; 2]] = &[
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
        ];
        for (width, cell, edges) in [
            (10, 24_u8, tetra_edges),
            (8, 12, &[][..]),
            (20, 25, brick_edges),
        ] {
            let bar = grid(width, [1.0, 0.2, 0.2], [2, 1, 1]);
            let deck = bar.deck(
                "*BOUNDARY\nX0, 1, 3\n",
                &format!("*DLOAD\n{}", bar.pressure_on(2, 0.2, 1.0e5)),
            );
            let input = place.join(format!("bar{width}.inp"));
            write(&input, &deck);
            let result = place.join(format!("bar{width}.vtu"));
            let mut text = None;
            let plain = run(
                &[input.clone().into_os_string()],
                OutputMode::Json,
                &mut text,
            );
            assert_eq!(plain.exit_code, exit::SUCCESS, "{}", plain.stderr);
            let option = OsString::from(format!("--vtu={}", result.display()));
            let output = run(
                &[input.clone().into_os_string(), option],
                OutputMode::Text,
                &mut text,
            );
            assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
            let bytes = std::fs::read(&result).expect("the VTU file");
            let mut field = String::from("\"vtu\":{\"file\":");
            push_json_string(&mut field, &result.display().to_string());
            let hash = fs_blake3::hash_bytes(&bytes).to_hex();
            let _ = write!(field, ",\"blake3\":\"{hash}\"}}");
            let body = plain.stdout.strip_suffix("}\n").expect("one JSON object");
            assert_eq!(output.stdout, format!("{body},{field}}}\n"));
            let said = text.expect("the text answer");
            assert!(
                said.contains(&format!("are in {}", result.display())),
                "{said}"
            );

            let xml = String::from_utf8(bytes).expect("UTF-8");
            let read = fs_viz::vtu::VtuChecker::parse_ascii(&xml).expect("a VTU file");
            let json = JsonValue::parse(&plain.stdout).expect("JSON");
            let rows = |key: &str| -> Vec<Vec<f64>> {
                let rows = json.get(key).and_then(JsonValue::as_array).expect(key);
                rows.iter()
                    .map(|row| {
                        let row = row.as_array().expect("a row");
                        row.iter().map(|v| v.as_f64().expect("a number")).collect()
                    })
                    .collect()
            };
            let (displacements, stresses) = (rows("displacements"), rows("element_stresses"));
            let columns = |rows: &[Vec<f64>], from: usize, to: usize| -> Vec<f64> {
                rows.iter().flat_map(|row| row[from..to].to_vec()).collect()
            };
            let array = |name: &str| -> Vec<f64> {
                let found = read.arrays.iter().find(|a| a.name == name).expect(name);
                match &found.values {
                    DataValues::Float64(values) => values.clone(),
                    DataValues::Int64(values) => values.iter().map(|&v| v as f64).collect(),
                    other => panic!("{name}: {other:?}"),
                }
            };
            assert_eq!(array("displacement"), columns(&displacements, 1, 4));
            assert_eq!(array("stress"), columns(&stresses, 1, 7));
            assert_eq!(array("von_mises"), columns(&stresses, 7, 8));
            assert_eq!(array("element"), columns(&stresses, 0, 1));

            let ids: Vec<u64> = bar.nodes.keys().copied().collect();
            assert_eq!(displacements.len(), ids.len());
            for (p, q) in read.points.iter().zip(bar.nodes.values()) {
                assert!((0..3).all(|c| (p[c] - q[c]).abs() < 1e-12), "{p:?} {q:?}");
            }
            let place_of = |id: &u64| ids.binary_search(id).expect("a node of the deck") as i64;
            let deck_cells: Vec<i64> = bar.elements.iter().flatten().map(place_of).collect();
            assert_eq!(read.cells_connectivity, deck_cells);
            assert_eq!(read.cells_types, vec![cell; bar.elements.len()]);
            let at = |n: i64| read.points[usize::try_from(n).expect("an index")];
            for nodes in read.cells_connectivity.chunks(width) {
                let corner = |k: usize| at(nodes[k]);
                for (k, [a, b]) in edges.iter().enumerate() {
                    let (mid, p, q) = (corner(corners(width) + k), corner(*a), corner(*b));
                    assert!(
                        (0..3).all(|c| (mid[c] - 0.5 * (p[c] + q[c])).abs() < 1e-12),
                        "{width}: node {} is not the middle of edge {a}-{b}",
                        corners(width) + k
                    );
                }
                // VTK's tetrahedron has 3 on the side 0-1-2 turns towards; its brick, 4 to 7 so.
                let apex = if corners(width) == 4 { 3 } else { 4 };
                let normal = cross(sub(corner(1), corner(0)), sub(corner(2), corner(0)));
                assert!(dot(normal, sub(corner(apex), corner(0))) > 0.0, "{width}");
            }
        }

        let input = place.join("bar10.inp").into_os_string();
        let mut text = None;
        for (arguments, says) in [
            (
                vec![input.clone(), "--vtu".into()],
                "follows an equals sign",
            ),
            (vec![input.clone(), "--vtu=".into()], "names no file"),
            (
                vec![input.clone(), "--vtu=a.vtu".into(), "--vtu=b.vtu".into()],
                "is given twice",
            ),
            (
                vec![input.clone(), input.clone()],
                "it takes one input deck",
            ),
            (vec!["--vtu=a.vtu".into()], "it takes one input deck"),
        ] {
            let output = run(&arguments, OutputMode::Text, &mut text);
            assert_eq!(output.exit_code, exit::USAGE, "{says}");
            assert!(output.stderr.contains(says), "{says}: {}", output.stderr);
        }
        let nowhere = place.join("no-such-folder").join("bar.vtu");
        let option = OsString::from(format!("--vtu={}", nowhere.display()));
        let output = run(&[input, option], OutputMode::Text, &mut text);
        assert_eq!(output.exit_code, exit::INPUT);
        assert!(output.stderr.contains("cannot write"), "{}", output.stderr);
    }

    /// Corners of an element of `width` nodes.
    fn corners(width: usize) -> usize {
        if matches!(width, 4 | 10) { 4 } else { 8 }
    }
}
