//! `frankensim frequency-deck <deck.inp|deck.bdf>`: natural frequencies and mode shapes of a part,
//! from an Abaqus or CalculiX `*FREQUENCY` deck (`frankensim-xsdyy`) or a Nastran `SOL 103` deck
//! with the `EIGRL` its case control selects (`frankensim-extreal-program-f85xj.11.8`).
//!
//! The deck is read as `static-deck` reads it, by the parent module's `mesh`, `materials` and
//! `supports`. fs-solid assembles the reduced stiffness K and consistent mass M of its linear or
//! quadratic tetrahedra or hexahedra (`frankensim-extreal-program-f85xj.11.9`), and
//! [`fs_modal::slice_window`] finds the modes of K φ = λ M φ. Sylvester
//! inertia of K − σM counts the eigenvalues below σ exactly, so the mode numbered k is the k-th of
//! the part, whatever window found it, and a residual bound puts an eigenvalue of the part within
//! a stated distance of each one found. The frequency is √λ / 2π. Loads, which do not change
//! natural frequencies, are named and left out, and a degree of freedom the deck holds is held at
//! zero, whatever displacement the deck gives it, as Abaqus holds it in a frequency step. The mass
//! is the consistent one even where Nastran would lump it, and the answer says so.

use std::f64::consts::PI;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_blake3::DomainHasher;
use fs_io::FeModel;
use fs_math::det;
use fs_modal::{ModalError, SliceOptions, slice_window};
use fs_solid::Formulation;
use fs_solid::linear3::hex::{HexConnectivity, HexElasticProblem, HexFamily, HexQuadrature};
use fs_solid::linear3::hex8::Hex8ElasticProblem;
use fs_solid::linear3::tet10::{QuadraticTetProblem, TetQuadrature};
use fs_solid::linear3::{
    TetAssemblyBudget, TetElasticAssembly, TetElasticError, TetElasticMaterial,
    TetLinearElasticProblem, TetMaterialField,
};

use fs_viz::vtu::{DataArray, UnstructuredGrid};

use super::{
    Dialect, Material, Mesh, NO_EFFECT, NO_EFFECT_NASTRAN, Support, Words, axes, element_note,
    length, materials, mesh, mesh_grid, read_deck, split_arguments, supports, unread, vector,
    write_vtu,
};
use crate::kitchen_appliance::with_cx;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.frequency-deck.v1";
pub(crate) const USAGE: &str =
    "frankensim frequency-deck <deck.inp|deck.bdf> [--vtu=<modes.vtu>] [--ledger <ledger.db>]";
const FIX: &str = "see `frankensim frequency-deck --help`; examples/frequency-deck/cantilever.inp \
                   and cantilever.bdf are decks it reads";
/// What a Nastran deck's answer says when the deck leaves Nastran to lump its mass.
const LUMPED: &str = "Nastran itself would lump the mass, as it does unless PARAM,COUPMASS is \
                      above zero, and so give somewhat different frequencies on a coarse mesh; \
                      these are of the consistent mass.";
/// The most modes one deck may ask for. Each is a vector over every degree of freedom, and the
/// Lanczos basis that finds them grows with their number.
const MAX_MODES: usize = 100;
const UNITS: &str = "The deck's numbers are used as they stand, in its own units, which must agree \
                     with one another: frequencies are cycles per unit of its time, hertz when its \
                     units are metres, kilograms and seconds, or millimetres, tonnes and seconds, \
                     and effective masses are in its unit of mass.";
const NO_CLAIM: &str = "FrankenSim's own modal analysis of the deck, for small vibrations of \
                        linear elastic materials about the unloaded part, with a consistent mass, \
                        not the answer of the program the deck was written for. Each interval \
                        holds an eigenvalue of the discrete model by a residual bound computed in \
                        floating point, not by interval arithmetic. The error of the mesh is not \
                        estimated, and the mode shapes carry no error bound.";

/// What the `*FREQUENCY` data line asks for.
struct Request {
    /// The number of modes, when it gives one.
    modes: Option<usize>,
    /// The lowest frequency of interest; zero when it gives none.
    lowest: f64,
    /// The highest frequency of interest, when it gives one.
    highest: Option<f64>,
}

struct Mode {
    /// Its place among the eigenvalues of the part, counted from the lowest by Sylvester inertia.
    number: usize,
    eigenvalue: f64,
    /// An eigenvalue of the part lies within this distance of `eigenvalue`.
    residual: f64,
    /// The mass the mode carries along x, y and z: the square of its participation factor.
    effective_mass: [f64; 3],
    /// Displacement of every node, scaled so that the modal mass is one and the largest
    /// component is positive.
    shape: Vec<[f64; 3]>,
}

struct Answer {
    kind: String,
    shape: &'static str,
    /// How this solve's element differs from the one the deck names, where it does.
    element_note: Option<&'static str>,
    nodes: Vec<u64>,
    /// Where each node is, in the order of `nodes`.
    positions: Vec<[f64; 3]>,
    elements: usize,
    /// Deck number of each element.
    element_ids: Vec<u64>,
    /// Nodes of each element as places in `nodes`, in the deck's node order.
    connectivity: Vec<Vec<usize>>,
    materials: Vec<Material>,
    supports: Vec<Support>,
    /// In how many ways the supports leave it free to move as a rigid body, at zero frequency.
    motions: usize,
    request: Request,
    modes: Vec<Mode>,
    total_mass: f64,
    /// The mass that moves when the part moves as a whole along x, y or z, its supports held.
    movable: [f64; 3],
    /// Where the program the deck was written for would use another mass, what the answer says.
    mass_note: Option<&'static str>,
    ignored: Vec<(String, usize)>,
}

fn eigenvalue(frequency: f64) -> f64 {
    let omega = 2.0 * PI * frequency;
    omega * omega
}

fn frequency(eigenvalue: f64) -> f64 {
    det::sqrt(eigenvalue.max(0.0)) / (2.0 * PI)
}

/// The cards the command does not read refuse the deck; those without effect on natural
/// frequencies are returned to be reported.
fn census(deck: &FeModel) -> Result<Vec<(String, usize)>, String> {
    if Words::of(deck).dialect == Dialect::Nastran {
        return nastran_census(deck);
    }
    // A thermal expansion of any kind acts only on a temperature change, which changes no
    // frequency of an unloaded part with constant properties.
    let mut ignored = unread(
        deck,
        |card| NO_EFFECT.contains(&card) || card.starts_with("*EXPANSION"),
        "C3D4 or C3D10 tetrahedra or C3D8, C3D20 or C3D20R hexahedra, *SOLID SECTION, an \
         isotropic constant *ELASTIC with *DENSITY, and *BOUNDARY on degrees of freedom 1 to 3 \
         or as ENCASTRE, PINNED, XSYMM, YSYMM or ZSYMM, in one *FREQUENCY step",
    )?;
    if !deck.boundary_conditions.is_empty() {
        return Err(format!(
            "it holds {} temperatures or heat loads, which a modal analysis does not take; \
             `frankensim heat-deck` reads heat-transfer decks",
            deck.boundary_conditions.len()
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    if card("*STATIC") != 0 {
        return Err(
            "it holds a *STATIC step; `frankensim static-deck` reads static decks".to_owned(),
        );
    }
    let (steps, frequencies) = (card("*STEP"), card("*FREQUENCY"));
    if steps != 1 || frequencies != 1 || card("*HEAT TRANSFER, STEADY STATE") != 0 {
        return Err(format!(
            "it must hold exactly one *STEP with *FREQUENCY; it holds {steps} *STEP and \
             {frequencies} *FREQUENCY"
        ));
    }
    // Loads, temperatures and large displacements act on a frequency step only through a
    // preloaded state, which a deck of one step does not have; the eigensolver's shift and
    // controls steer it, not the eigenvalues.
    for name in [
        "*CLOAD",
        "*DLOAD",
        "*TEMPERATURE",
        "*INITIAL CONDITIONS",
        "*EXPANSION",
        "*STEP, NLGEOM",
        "*FREQUENCY (shift)",
        "*FREQUENCY (solver controls)",
        "*CONDUCTIVITY",
        "*SPECIFIC HEAT",
    ] {
        if card(name) != 0 {
            ignored.push((name.to_owned(), card(name)));
        }
    }
    Ok(ignored)
}

/// A Nastran deck must be one `SOL 103` subcase of what the command reads, its `METHOD` selecting
/// an `EIGRL`. The loads and temperatures the case control selects, the eigensolver's controls
/// and how it scales the mode shapes are reported, as they do not change the natural frequencies.
fn nastran_census(deck: &FeModel) -> Result<Vec<(String, usize)>, String> {
    let mut ignored = unread(
        deck,
        |card| {
            NO_EFFECT_NASTRAN.contains(&card)
                || card.starts_with("TEMPERATURE(")
                || card.starts_with("MAT1 (TREF ")
                || matches!(
                    card,
                    "EIGRL (solver controls)" | "EIGRL (NORM=MAX)" | "EIGRL (normalization)"
                )
        },
        "GRID, CTETRA of 4 or 10 grid points or CHEXA of 8 or 20, PSOLID, MAT1 with RHO, SPC1, \
         SPC and SPCADD, as SPC = selects them, and the EIGRL that METHOD = selects, in one \
         subcase of SOL 103",
    )?;
    if !deck.boundary_conditions.is_empty() {
        return Err(format!(
            "it holds {} grid point temperatures (TEMP or TEMPD), and this command takes no \
             temperature",
            deck.boundary_conditions.len()
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    if card("SOL 101") != 0 {
        return Err(
            "it asks for SOL 101, a static solve; `frankensim static-deck` reads those decks"
                .to_owned(),
        );
    }
    if card("SOL 103") == 0 {
        return Err(
            "its executive control has no SOL 103 line, which a natural frequency deck gives"
                .to_owned(),
        );
    }
    for name in [
        "FORCE",
        "GRAV",
        "PLOAD4",
        "LOAD",
        "MAT4",
        "MAT5",
        "TEMPERATURE(LOAD) =",
        "TEMPERATURE(INITIAL) =",
    ] {
        if card(name) != 0 {
            ignored.push((name.to_owned(), card(name)));
        }
    }
    Ok(ignored)
}

/// What the deck asks for. A Nastran `EIGRL` whose lowest frequency V1 is below zero, as decks give
/// to take in the rigid motions of a free part, asks from zero: every eigenvalue lies at or above
/// it.
fn request(deck: &FeModel) -> Result<Request, String> {
    let nastran = Words::of(deck).dialect == Dialect::Nastran;
    let card = if nastran { "EIGRL" } else { "*FREQUENCY" };
    let Some(step) = deck.frequency else {
        return Err(if nastran {
            "its case control selects no EIGRL with METHOD =".to_owned()
        } else {
            "it has no *FREQUENCY request".to_owned()
        });
    };
    let modes = match step.modes {
        None => None,
        Some(count) => match usize::try_from(count) {
            Ok(count) if (1..=MAX_MODES).contains(&count) => Some(count),
            _ => {
                return Err(format!(
                    "its {card} asks for {count} modes; this command finds 1 to {MAX_MODES}"
                ));
            }
        },
    };
    let mut lowest = step.lowest.unwrap_or(0.0);
    if lowest < 0.0 {
        if !nastran {
            return Err(format!(
                "its lowest frequency of interest, {lowest}, is below zero"
            ));
        }
        lowest = 0.0;
    }
    if let Some(highest) = step.highest
        && highest <= lowest
    {
        return Err(format!(
            "its highest frequency of interest, {highest}, is not above its lowest, {lowest}"
        ));
    }
    if modes.is_none() && step.highest.is_none() {
        return Err(if nastran {
            "its EIGRL gives neither a number of modes, ND, nor a highest frequency of interest, \
             V2; give one of them"
                .to_owned()
        } else {
            "its *FREQUENCY data line gives neither a number of modes nor a highest frequency \
             of interest; give one of them"
                .to_owned()
        });
    }
    Ok(Request {
        modes,
        lowest,
        highest: step.highest,
    })
}

fn solver_error(error: &TetElasticError) -> String {
    format!("fs-solid refused it: {error}")
}

fn modal_error(error: &ModalError) -> String {
    format!("the eigensolver refused it: {error}")
}

/// fs-solid's form of the deck's materials.
fn elastic_materials(materials: &[Material]) -> Result<Vec<TetElasticMaterial>, String> {
    let mut states = Vec::with_capacity(materials.len());
    for material in materials {
        let density = material.density.unwrap_or(0.0);
        let mut identity = DomainHasher::new("org.frankensim.frequency-deck.material.v1");
        identity.update(material.name.as_bytes());
        for value in [material.modulus, material.ratio, density] {
            identity.update(&value.to_bits().to_le_bytes());
        }
        let state = TetElasticMaterial::try_new(
            density,
            material.modulus,
            material.ratio,
            identity.finalize().0,
        )
        .map_err(|error| format!("material {}: {error}", material.name))?;
        states.push(state);
    }
    Ok(states)
}

/// Every node joined through elements to `start`.
fn piece(mesh: &Mesh, start: usize) -> Vec<usize> {
    let mut around = vec![Vec::new(); mesh.nodes.len()];
    for (element, nodes) in mesh.elements.iter().enumerate() {
        for node in nodes {
            around[*node].push(element);
        }
    }
    let mut seen = vec![false; mesh.nodes.len()];
    seen[start] = true;
    let mut found = vec![start];
    let mut next = 0;
    while let Some(node) = found.get(next).copied() {
        next += 1;
        for element in &around[node] {
            for other in &mesh.elements[*element] {
                if !seen[*other] {
                    seen[*other] = true;
                    found.push(*other);
                }
            }
        }
    }
    found
}

/// In how many ways the supports leave the part free to move as a rigid body, by fs-solid's own
/// count: six for each piece without supports. A piece counted is then held whole, so that the
/// next one shows.
fn rigid_motions(
    mesh: &Mesh,
    material: &TetElasticMaterial,
    fixed: &[usize],
) -> Result<usize, String> {
    // fs-solid joins groups of four nodes: an element's first node with each next three, the last
    // group ending at its last node. A C3D4 is one group, its corners; a C3D10 is three.
    let groups: Vec<[usize; 4]> = mesh
        .elements
        .iter()
        .flat_map(|nodes| {
            (1..nodes.len()).step_by(3).map(|k| {
                let k = k.min(nodes.len() - 3);
                [nodes[0], nodes[k], nodes[k + 1], nodes[k + 2]]
            })
        })
        .collect();
    let mut fixed = fixed.to_vec();
    let mut motions = 0;
    loop {
        let checked = with_cx(2_806, |cx| {
            TetLinearElasticProblem {
                nodes_m: &mesh.positions,
                tetrahedra: &groups,
                materials: TetMaterialField::Uniform(material),
                fixed_dofs: &fixed,
                budget: TetAssemblyBudget::standard(),
            }
            .validate_static_constraints(cx)
        });
        match checked {
            Ok(_) => return Ok(motions),
            Err(TetElasticError::UnconstrainedRigidModes {
                component,
                constrained_rank,
            }) => {
                motions += 6 - constrained_rank;
                fixed.extend(
                    piece(mesh, component)
                        .into_iter()
                        .flat_map(|node| [3 * node, 3 * node + 1, 3 * node + 2]),
                );
                fixed.sort_unstable();
                fixed.dedup();
            }
            Err(error) => return Err(solver_error(&error)),
        }
    }
}

/// fs-solid's reduced stiffness and consistent mass of the deck's elements.
fn assemble(
    mesh: &Mesh,
    states: &[TetElasticMaterial],
    of_element: &[usize],
    fixed: &[usize],
) -> Result<TetElasticAssembly, String> {
    let per_element: Vec<TetElasticMaterial> = of_element
        .iter()
        .map(|slot| states[*slot].clone())
        .collect();
    with_cx(2_807, |cx| {
        let materials = TetMaterialField::PerElement(&per_element);
        let assembled = if mesh.width == 4 {
            let tetrahedra: Vec<[usize; 4]> = mesh
                .elements
                .iter()
                .map(|nodes| [nodes[0], nodes[1], nodes[2], nodes[3]])
                .collect();
            TetLinearElasticProblem {
                nodes_m: &mesh.positions,
                tetrahedra: &tetrahedra,
                materials,
                fixed_dofs: fixed,
                budget: TetAssemblyBudget::standard(),
            }
            .assemble(cx)
        } else if mesh.width == 8 {
            let hexahedra: Vec<[usize; 8]> = mesh
                .elements
                .iter()
                .map(|nodes| std::array::from_fn(|k| nodes[k]))
                .collect();
            // As static-deck solves it: Abaqus's selectively reduced C3D8, whose consistent mass
            // fs-solid integrates on 3 x 3 x 3 points.
            Hex8ElasticProblem {
                nodes_m: &mesh.positions,
                hexahedra: &hexahedra,
                materials,
                formulation: Formulation::BBar,
                fixed_dofs: fixed,
                budget: TetAssemblyBudget::standard(),
                stiffness_points_per_dir: 2,
            }
            .assemble(cx)
        } else if mesh.width == 20 {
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
                fixed_dofs: fixed,
                budget: TetAssemblyBudget::standard(),
                quadrature: HexQuadrature { points_per_dir: 3 },
            }
            .assemble(cx)
        } else {
            let elements: Vec<[usize; 10]> = mesh
                .elements
                .iter()
                .map(|nodes| std::array::from_fn(|k| nodes[k]))
                .collect();
            QuadraticTetProblem {
                nodes_m: &mesh.positions,
                elements: &elements,
                materials,
                fixed_dofs: fixed,
                budget: TetAssemblyBudget::standard(),
                quadrature: TetQuadrature {
                    stiffness_points_per_dir: 4,
                    mass_points_per_dir: 4,
                },
            }
            .assemble(cx)
        };
        assembled.map_err(|error| solver_error(&error))
    })
}

/// `a x`, for a matrix kept as compressed rows.
fn product(rows: &[usize], columns: &[usize], values: &[f64], x: &[f64]) -> Vec<f64> {
    rows.windows(2)
        .map(|row| {
            (row[0]..row[1])
                .map(|at| values[at] * x[columns[at]])
                .sum::<f64>()
        })
        .collect()
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The part moved as a whole along `axis`, its supports held: one on each free degree of freedom
/// along it.
fn translation(assembly: &TetElasticAssembly, axis: usize) -> Vec<f64> {
    assembly
        .free_dofs
        .iter()
        .map(|dof| if dof % 3 == axis { 1.0 } else { 0.0 })
        .collect()
}

fn times_mass(assembly: &TetElasticAssembly, x: &[f64]) -> Vec<f64> {
    let m = &assembly.mass;
    product(m.row_ptr(), m.col_idx(), m.values(), x)
}

/// Half again the smallest Rayleigh quotient of the part moved as a whole along one axis. No
/// eigenvalue lies below a Rayleigh quotient, so a window ending here holds at least one mode;
/// the half again keeps its end off an eigenvalue when the translation is itself a mode.
fn first_end(assembly: &TetElasticAssembly) -> f64 {
    let k = &assembly.stiffness;
    let mut lowest = f64::INFINITY;
    for axis in 0..3 {
        let r = translation(assembly, axis);
        let heavy = inner(&r, &times_mass(assembly, &r));
        if heavy > 0.0 {
            let stiff = inner(&r, &product(k.row_ptr(), k.col_idx(), k.values(), &r));
            lowest = lowest.min(stiff / heavy);
        }
    }
    1.5 * lowest
}

/// The largest stiffness over mass of one degree of freedom. The part's largest eigenvalue is at
/// least this, since no Rayleigh quotient lies above it.
fn scale(assembly: &TetElasticAssembly) -> f64 {
    let (k, m) = (&assembly.stiffness, &assembly.mass);
    let diagonal = |rows: &[usize], columns: &[usize], values: &[f64], row: usize| {
        (rows[row]..rows[row + 1])
            .filter(|at| columns[*at] == row)
            .map(|at| values[at])
            .sum::<f64>()
    };
    (0..assembly.free_dofs.len())
        .map(|row| {
            diagonal(k.row_ptr(), k.col_idx(), k.values(), row)
                / diagonal(m.row_ptr(), m.col_idx(), m.values(), row)
        })
        .fold(0.0, f64::max)
}

/// The rigid motions of a free part have eigenvalue zero, which rounding spreads over about 1e-16
/// of the largest one. There no count is possible, so a search that would start at or in that
/// residue starts at this share of the largest instead.
const ABOVE_ROUNDING: f64 = 1e-12;

/// Where the search starts. For a free part whose lowest frequency of interest lies in the
/// rounding of its rigid motions, that is just above them, once a count has shown that they are
/// all that lies below: then no other mode is passed over.
fn start(assembly: &TetElasticAssembly, lowest: f64, motions: usize) -> Result<f64, String> {
    let floor = ABOVE_ROUNDING * scale(assembly);
    if motions == 0 || lowest >= floor {
        return Ok(lowest);
    }
    let below = count(assembly, -floor, floor)?;
    if below != motions {
        return Err(format!(
            "its supports leave it {motions} motions as a rigid body, and {below} modes lie below \
             {:.3e}, too near to zero frequency to tell them from those motions; give a lowest \
             frequency of interest above that, or look for a hinge between its elements",
            frequency(floor)
        ));
    }
    Ok(floor)
}

/// The number of eigenvalues in (low, high], by Sylvester inertia, without finding them: with a
/// budget of one Lanczos step, fs-modal reports the count it could not harvest.
fn count(assembly: &TetElasticAssembly, low: f64, high: f64) -> Result<usize, String> {
    let probe = SliceOptions {
        max_lanczos: 1,
        max_restarts: 1,
        ..SliceOptions::default()
    };
    match slice_window(&assembly.stiffness, &assembly.mass, (low, high), &probe) {
        Ok(report) => Ok(report.expected),
        Err(ModalError::WindowUnresolved { expected, .. }) => Ok(expected),
        Err(error) => Err(modal_error(&error)),
    }
}

/// The upper end of the window (low, end] that holds what the request asks for: every mode up to
/// its highest frequency, or at least its number of modes and not many more.
fn window_end(assembly: &TetElasticAssembly, low: f64, request: &Request) -> Result<f64, String> {
    let cap = request.highest.map(eigenvalue);
    let Some(want) = request.modes else {
        let Some(cap) = cap else {
            return Err("it asks for no modes".to_owned());
        };
        let found = count(assembly, low, cap)?;
        if found > MAX_MODES {
            return Err(format!(
                "{found} modes lie in its range of frequencies of interest, and this command \
                 finds at most {MAX_MODES}; ask for a number of modes, or a narrower range"
            ));
        }
        return Ok(cap);
    };
    if let Some(cap) = cap
        && count(assembly, low, cap)? <= want
    {
        return Ok(cap);
    }
    // At least the modes asked for and at most about twice as many: the window grows fourfold
    // from an end that holds too few, and between one that holds too few and one that holds too
    // many, its end goes to their geometric mean.
    let enough = 2 * want + 8;
    let (mut below, mut above) = (low, cap);
    let mut end = if low > 0.0 {
        // The middle, on a scale of powers, of what the search can meet.
        (1e-6 * scale(assembly)).max(2.0 * low)
    } else {
        first_end(assembly)
    };
    if let Some(cap) = cap {
        end = end.min(cap);
    }
    if !(end.is_finite() && end > low) {
        return Err("its stiffness and mass give no window to search".to_owned());
    }
    for _ in 0..256 {
        let found = count(assembly, low, end)?;
        if (want..=enough).contains(&found) {
            return Ok(end);
        }
        if found < want {
            below = end;
        } else {
            above = Some(end);
        }
        end = match above {
            // Eigenvalues too close together to part: the window takes all of them.
            Some(above) if above <= below * (1.0 + 1e-9) => return Ok(above),
            Some(above) if below > 0.0 => det::sqrt(below * above),
            Some(above) => above / 16.0,
            None => 4.0 * end,
        };
    }
    Err(format!(
        "no window was found that holds the {want} modes it asks for"
    ))
}

fn analyse(deck_text: &str, dialect: Dialect) -> Result<Answer, String> {
    let deck = dialect.read(deck_text)?;
    let words = Words::of(&deck);
    let mut ignored = census(&deck)?;
    let mut request = request(&deck)?;
    let mesh = mesh(&deck)?;
    let (materials, of_element) = materials(&deck, &mesh)?;
    if let Some(material) = materials.iter().find(|material| {
        !material
            .density
            .is_some_and(|density| density.is_finite() && density > 0.0)
    }) {
        return Err(format!(
            "material {} has no {} above zero, and natural frequencies need the mass",
            material.name, words.density
        ));
    }
    let (held, supports, _) = supports(&deck, &mesh)?;
    let moved = held.values().filter(|value| **value != 0.0).count();
    if moved > 0 {
        ignored.push((words.moved.to_owned(), moved));
    }
    let mass_note = (words.dialect == Dialect::Nastran
        && !deck
            .supported_cards
            .contains_key("PARAM,COUPMASS (coupled mass)"))
    .then_some(LUMPED);
    let fixed: Vec<usize> = held.keys().copied().collect();
    if fixed.len() == 3 * mesh.nodes.len() {
        return Err(
            "its supports hold every degree of freedom, so nothing is left to vibrate".to_owned(),
        );
    }
    let states = elastic_materials(&materials)?;
    let Some(first) = states.first() else {
        return Err("it has no material".to_owned());
    };
    let motions = rigid_motions(&mesh, first, &fixed)?;
    // Asked for its first modes, a free part gives its rigid motions first, as Abaqus and CalculiX
    // count them.
    let asked = request.modes;
    if request.lowest <= 0.0
        && let Some(want) = asked
    {
        if want <= motions {
            return Err(format!(
                "it asks for {want} modes, and the first {motions} of a part free to move are its \
                 motions as a rigid body, at zero frequency; ask for more than {motions}"
            ));
        }
        request.modes = Some(want - motions);
    }
    let assembly = assemble(&mesh, &states, &of_element, &fixed)?;
    let low = start(&assembly, eigenvalue(request.lowest), motions)?;
    let end = window_end(&assembly, low, &request)?;
    // The default allows one solve for each unknown, too few where a part of a few elements has
    // many equal frequencies: a sweep finds one of each. The number of sweeps ends the search.
    let search = SliceOptions {
        max_lanczos: usize::MAX,
        ..SliceOptions::default()
    };
    let report = slice_window(&assembly.stiffness, &assembly.mass, (low, end), &search)
        .map_err(|error| modal_error(&error))?;
    let pulls: [Vec<f64>; 3] =
        std::array::from_fn(|axis| times_mass(&assembly, &translation(&assembly, axis)));
    let movable: [f64; 3] =
        std::array::from_fn(|axis| inner(&translation(&assembly, axis), &pulls[axis]));
    let take = request
        .modes
        .map_or(report.modes.len(), |want| want.min(report.modes.len()));
    request.modes = asked;
    let mut modes = Vec::with_capacity(take);
    for (index, pair) in report.modes.iter().take(take).enumerate() {
        let largest = pair.phi.iter().fold(0.0_f64, |largest, value| {
            if value.abs() > largest.abs() {
                *value
            } else {
                largest
            }
        });
        let sign = if largest < 0.0 { -1.0 } else { 1.0 };
        let mut shape = vec![[0.0; 3]; mesh.nodes.len()];
        for (value, dof) in pair.phi.iter().zip(&assembly.free_dofs) {
            shape[dof / 3][dof % 3] = sign * value;
        }
        let effective_mass = std::array::from_fn(|axis| {
            let participation = inner(&pair.phi, &pulls[axis]);
            participation * participation
        });
        modes.push(Mode {
            number: report.below_low + index + 1,
            eigenvalue: pair.lambda,
            residual: pair.residual,
            effective_mass,
            shape,
        });
    }
    Ok(Answer {
        element_note: element_note(&mesh.kind),
        kind: mesh.kind,
        shape: mesh.shape,
        nodes: mesh.nodes,
        positions: mesh.positions,
        elements: mesh.ids.len(),
        element_ids: mesh.ids,
        connectivity: mesh.elements,
        materials,
        supports,
        motions,
        request,
        modes,
        total_mass: assembly.total_mass_kg,
        movable,
        mass_note,
        ignored,
    })
}

impl Answer {
    /// The part's modes for a viewer: the mesh, and the shape of each mode as a motion of every
    /// node, scaled as the JSON document scales it and named by the mode's number and frequency.
    fn grid(&self) -> Result<UnstructuredGrid, String> {
        let mut grid = mesh_grid(&self.positions, &self.connectivity, &self.element_ids)?;
        for mode in &self.modes {
            let name = format!("mode {} ({:.6e})", mode.number, frequency(mode.eigenvalue));
            grid.add_array(DataArray::new_point_vector(name, &mode.shape));
        }
        Ok(grid)
    }
}

/// The node of a mode's largest motion, and its motion.
fn largest_motion(answer: &Answer, mode: &Mode) -> (u64, [f64; 3]) {
    let mut best = (answer.nodes[0], [0.0; 3], -1.0);
    for (node, u) in answer.nodes.iter().zip(&mode.shape) {
        let size = length(*u);
        if size > best.2 {
            best = (*node, *u, size);
        }
    }
    (best.0, best.1)
}

/// The share of the movable mass along each axis that the modes found carry together.
fn share(answer: &Answer) -> [f64; 3] {
    std::array::from_fn(|axis| {
        let found: f64 = answer
            .modes
            .iter()
            .map(|mode| mode.effective_mass[axis])
            .sum();
        if answer.movable[axis] > 0.0 {
            found / answer.movable[axis]
        } else {
            0.0
        }
    })
}

fn bounds(mode: &Mode) -> [f64; 2] {
    [
        frequency(mode.eigenvalue - mode.residual),
        frequency(mode.eigenvalue + mode.residual),
    ]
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
    match answer.element_note {
        Some(note) => push_json_string(&mut out, note),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"nodes\":{},\"elements\":{},\"materials\":[",
        answer.nodes.len(),
        answer.elements
    );
    for (index, material) in answer.materials.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &material.name);
        let _ = write!(
            out,
            ",\"youngs_modulus\":{},\"poissons_ratio\":{},\"density\":{},\"elements\":{}}}",
            material.modulus,
            material.ratio,
            material.density.unwrap_or(0.0),
            material.elements
        );
    }
    out.push_str("],\"supports\":[");
    for (index, support) in answer.supports.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_json_string(&mut out, &support.name);
        out.push_str(",\"axes\":");
        push_json_string(&mut out, &axes(&support.axes));
        let _ = write!(out, ",\"nodes\":{}}}", support.nodes.len());
    }
    let _ = write!(
        out,
        "],\"rigid_motions\":{},\"request\":{{\"modes\":",
        answer.motions
    );
    match answer.request.modes {
        Some(modes) => {
            let _ = write!(out, "{modes}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"lowest_frequency\":{},\"highest_frequency\":",
        answer.request.lowest
    );
    match answer.request.highest {
        Some(highest) => {
            let _ = write!(out, "{highest}");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        "}},\"mass\":{{\"total\":{},\"movable\":",
        answer.total_mass
    );
    vector(&mut out, answer.movable);
    out.push_str(",\"share_in_modes_found\":");
    vector(&mut out, share(answer));
    out.push_str(",\"note\":");
    match answer.mass_note {
        Some(note) => push_json_string(&mut out, note),
        None => out.push_str("null"),
    }
    out.push_str("},\"modes\":[");
    for (index, mode) in answer.modes.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let [low, high] = bounds(mode);
        let _ = write!(
            out,
            "{{\"mode\":{},\"frequency\":{},\"frequency_interval\":[{low},{high}],\
             \"eigenvalue\":{},\"eigenvalue_residual\":{},\"effective_mass\":",
            mode.number,
            frequency(mode.eigenvalue),
            mode.eigenvalue,
            mode.residual
        );
        vector(&mut out, mode.effective_mass);
        let (node, along) = largest_motion(answer, mode);
        let _ = write!(out, ",\"largest_motion\":{{\"node\":{node},\"vector\":");
        vector(&mut out, along);
        out.push_str("}}");
    }
    out.push_str("],\"no_effect\":[");
    for (index, (card, count)) in answer.ignored.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"card\":");
        push_json_string(&mut out, card);
        let _ = write!(out, ",\"count\":{count}}}");
    }
    out.push_str("],\"mode_shapes\":[");
    for (index, mode) in answer.modes.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"mode\":{},\"displacements\":[", mode.number);
        for (at, (node, u)) in answer.nodes.iter().zip(&mode.shape).enumerate() {
            if at > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{node},{},{},{}]", u[0], u[1], u[2]);
        }
        out.push_str("]}");
    }
    out.push_str("],\"units\":");
    push_json_string(&mut out, UNITS);
    out.push_str(",\"no_claim\":");
    push_json_string(&mut out, NO_CLAIM);
    out.push_str("}\n");
    out
}

/// The few lines the terminal shows.
fn display(deck: &str, answer: &Answer) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Natural frequencies of {deck} by FrankenSim, on its {} nodes and {} {} {}",
        answer.nodes.len(),
        answer.elements,
        answer.kind,
        answer.shape
    );
    if let Some(note) = answer.element_note {
        let _ = writeln!(out, "  {note}");
    }
    for material in &answer.materials {
        let _ = writeln!(
            out,
            "  material {}: Young's modulus {}, Poisson's ratio {}, density {}, in {} elements",
            material.name,
            material.modulus,
            material.ratio,
            material.density.unwrap_or(0.0),
            material.elements
        );
    }
    for support in &answer.supports {
        let _ = writeln!(
            out,
            "  support {} ({} nodes held along {})",
            support.name,
            support.nodes.len(),
            axes(&support.axes)
        );
    }
    if answer.motions > 0 {
        let _ = writeln!(
            out,
            "  free to move in {} ways as a rigid body: its first modes, at zero frequency, which \
             are not listed",
            answer.motions
        );
    }
    let mut range = String::new();
    if answer.request.lowest > 0.0 {
        let _ = write!(range, " above {}", answer.request.lowest);
    }
    if let Some(highest) = answer.request.highest {
        let _ = write!(range, " up to {highest}");
    }
    let _ = writeln!(
        out,
        "  {} modes{range}, numbered from the part's lowest by Sylvester inertia:",
        answer.modes.len()
    );
    for mode in &answer.modes {
        let [low, high] = bounds(mode);
        let [x, y, z] = mode.effective_mass;
        let (node, _) = largest_motion(answer, mode);
        let _ = writeln!(
            out,
            "  mode {}: {:.6e} (between {low:.6e} and {high:.6e}); effective mass along x \
             {x:.3e}, y {y:.3e}, z {z:.3e}; largest motion at node {node}",
            mode.number,
            frequency(mode.eigenvalue)
        );
    }
    let first = if answer.request.lowest > 0.0 {
        0
    } else {
        answer.motions
    };
    if let Some(asked) = answer.request.modes
        && first + answer.modes.len() < asked
    {
        let _ = writeln!(
            out,
            "  {asked} modes were asked for, and only {} lie in its range",
            first + answer.modes.len()
        );
    }
    let [x, y, z] = share(answer).map(|share| 100.0 * share);
    let _ = writeln!(
        out,
        "  together the modes carry {x:.1} % of the movable mass along x, {y:.1} % along y and \
         {z:.1} % along z; the movable mass is {}, of a total {}",
        answer.movable[0], answer.total_mass
    );
    if let Some(note) = answer.mass_note {
        let _ = writeln!(out, "  {note}");
    }
    if !answer.ignored.is_empty() {
        let cards: Vec<&str> = answer
            .ignored
            .iter()
            .map(|(card, _)| card.as_str())
            .collect();
        let _ = writeln!(
            out,
            "  not read, without effect on natural frequencies: {}",
            cards.join(", ")
        );
    }
    let _ = writeln!(out, "  {UNITS}");
    let _ = writeln!(out, "  {NO_CLAIM}");
    out
}

/// Analyse the deck the one argument names. The JSON document goes to stdout for the ledger; in
/// text mode `display_text` receives the short answer the terminal shows.
pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display_text: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("frequency-deck", "cli-frequency-deck", what, fix),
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
                "  The mesh and the shapes of the modes are in {}, for a viewer such as \
                 ParaView.",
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
    use crate::static_deck::NASTRAN_BRICK;
    use crate::static_deck::tests::{grid, nastran_hexahedra};

    /// The answer to an Abaqus deck.
    fn solve_deck(deck_text: &str) -> Result<Answer, String> {
        analyse(deck_text, Dialect::Abaqus)
    }

    /// `got` within `tolerance` of `want`, as a share of `want`.
    fn near(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!(
            (got - want).abs() <= tolerance * want.abs(),
            "{what}: {got} against {want}, beyond {tolerance} of it"
        );
    }

    fn frequencies(answer: &Answer) -> Vec<f64> {
        answer
            .modes
            .iter()
            .map(|mode| frequency(mode.eigenvalue))
            .collect()
    }

    fn numbers(answer: &Answer) -> Vec<usize> {
        answer.modes.iter().map(|mode| mode.number).collect()
    }

    /// The deck of a box of steel tetrahedra (E 2e11, ν 0.3, density 7800), `model` lines before
    /// its step, and `request` as the data line of its `*FREQUENCY`.
    fn box_deck(width: usize, cells: [usize; 3], model: &str, request: &str) -> String {
        grid(width, [1.0, 0.2, 0.2], cells)
            .deck(model, "")
            .replace("*STATIC\n", &format!("*FREQUENCY\n{request}\n"))
    }

    /// The example cantilever's eight lowest modes agree with a dense generalized eigensolve of
    /// the same mesh's stiffness and consistent mass in numpy (G2): bending in pairs, torsion,
    /// which moves no mass along any axis, and stretching, which moves it along the bar.
    #[test]
    fn the_example_cantilever_agrees_with_a_dense_eigensolve() {
        let path = format!(
            "{}/../../examples/frequency-deck/cantilever.inp",
            env!("CARGO_MANIFEST_DIR")
        );
        let deck = std::fs::read_to_string(&path).expect("the example deck");
        let answer = solve_deck(&deck).expect("the example solves");
        assert_eq!((answer.nodes.len(), answer.elements), (525, 240));
        assert_eq!(numbers(&answer), (1..=8).collect::<Vec<_>>());
        let want = [
            419.152137155504,
            419.450456155382,
            2516.969349536634,
            2521.757531561582,
            3764.776254267301,
            6497.378753151148,
            6646.380754308685,
            6672.702239031606,
        ];
        for (got, want) in frequencies(&answer).iter().zip(want) {
            near(*got, want, 1e-8, "frequency");
        }
        // The interval the answer states for each mode holds numpy's frequency. fs-modal accepts
        // a Ritz pair by its residual relative to the shift-inverted eigenvalue, so the certified
        // residual of a low mode is not small beside that mode's own eigenvalue: 533 for the
        // first mode here, 8e-5 of it, an interval of 4e-5 of its frequency either side.
        for (mode, want) in answer.modes.iter().zip(want) {
            let (low, high) = (
                frequency(mode.eigenvalue - mode.residual),
                frequency(mode.eigenvalue + mode.residual),
            );
            assert!(
                low <= want && want <= high,
                "mode {}: {want} outside [{low}, {high}]",
                mode.number
            );
            assert!(
                mode.residual <= 1e-3 * mode.eigenvalue,
                "mode {}: residual {}",
                mode.number,
                mode.residual
            );
        }
        near(answer.total_mass, 0.628, 1e-12, "total mass");
        for movable in answer.movable {
            near(movable, 0.61544, 1e-12, "movable mass");
        }
        for (mode, axis, want) in [
            (0, 1, 1.915964568658e-1),
            (1, 2, 1.915576834821e-1),
            (2, 1, 6.038825709336e-2),
            (3, 2, 6.034671291640e-2),
            (5, 0, 5.058807535716e-1),
            (7, 1, 2.125913760266e-2),
        ] {
            near(
                answer.modes[mode].effective_mass[axis],
                want,
                1e-6,
                &format!("mode {} effective mass along axis {axis}", mode + 1),
            );
        }
        assert!(
            answer.modes[4]
                .effective_mass
                .iter()
                .all(|mass| *mass < 1e-7 * 0.61544),
            "torsion: {:?}",
            answer.modes[4].effective_mass
        );
        let (_, along) = largest_motion(&answer, &answer.modes[5]);
        assert!(along[0] > 10.0 * along[1].abs(), "stretching: {along:?}");
        let share = share(&answer);
        near(share[0], 8.227489002612e-1, 1e-6, "share along x");
        near(share[1], 8.879661272933e-1, 1e-6, "share along y");
        // An Euler-Bernoulli beam of the same steel has its fundamental at 417.76 Hz; the solid
        // of two elements through its depth is a little stiffer.
        let beam = 1.875_104_068_7 * 1.875_104_068_7 / (2.0 * PI * 0.04)
            * det::sqrt(2.1e11 * 0.02 * 0.02 / 12.0 / 7850.0);
        let ratio = frequencies(&answer)[0] / beam;
        assert!(ratio > 1.0 && ratio < 1.01, "{ratio}");
        let mut text = None;
        let file = OsString::from(&path);
        let output = run(std::slice::from_ref(&file), OutputMode::Text, &mut text);
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let json = JsonValue::parse(&output.stdout).expect("JSON");
        assert_eq!(json.get("schema").and_then(JsonValue::as_str), Some(SCHEMA));
        let modes = json
            .get("modes")
            .and_then(JsonValue::as_array)
            .expect("modes");
        assert_eq!(modes.len(), 8);
        let first = modes[0].get("frequency").and_then(JsonValue::as_f64);
        near(first.expect("a frequency"), want[0], 1e-8, "JSON frequency");
        let shapes = json.get("mode_shapes").and_then(JsonValue::as_array);
        assert_eq!(shapes.map(<[JsonValue]>::len), Some(8));
        let text = text.expect("the text answer");
        assert!(
            text.starts_with(
                "Natural frequencies of cantilever.inp by FrankenSim, on its 525 nodes and 240 \
                 C3D10 tetrahedra"
            ),
            "{text}"
        );
        assert!(text.contains("  mode 1: 4.191521e2 (between "), "{text}");
        assert!(
            text.contains("support ROOT (25 nodes held along x, y, z)"),
            "{text}"
        );
    }

    /// The Nastran example holds the Abaqus example's part and supports in Nastran's small field,
    /// its coordinates rounded to eight characters, with the EIGRL that METHOD selects and
    /// PARAM,COUPMASS,1 for the consistent mass: its eight lowest frequencies are the Abaqus
    /// example's to the solver's tolerance (G3). Without COUPMASS the answer says that Nastran
    /// would lump the mass; an EIGRL from below zero asks from zero.
    #[test]
    fn the_nastran_example_gives_the_frequencies_of_the_abaqus_one() {
        let example = |name: &str| {
            format!(
                "{}/../../examples/frequency-deck/{name}",
                env!("CARGO_MANIFEST_DIR")
            )
        };
        let abaqus = std::fs::read_to_string(example("cantilever.inp")).expect("the Abaqus deck");
        let abaqus = solve_deck(&abaqus).expect("the Abaqus deck solves");
        let path = example("cantilever.bdf");
        let deck = std::fs::read_to_string(&path).expect("the Nastran deck");
        let nastran = analyse(&deck, Dialect::Nastran).expect("the Nastran deck solves");
        assert_eq!(numbers(&nastran), (1..=8).collect::<Vec<_>>());
        for (got, want) in frequencies(&nastran).iter().zip(frequencies(&abaqus)) {
            near(*got, want, 1e-9, "frequency");
        }
        near(nastran.total_mass, abaqus.total_mass, 1e-12, "total mass");
        assert_eq!(nastran.mass_note, None);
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
            text.contains("support SPC 1 (25 nodes held along x, y, z)"),
            "{text}"
        );

        let lumped = analyse(
            &deck.replace("PARAM   COUPMASS       1\n", ""),
            Dialect::Nastran,
        )
        .expect("the deck without COUPMASS solves");
        assert_eq!(lumped.mass_note, Some(LUMPED));
        assert_eq!(frequencies(&lumped), frequencies(&nastran));
        let from_below = deck.replace(
            "EIGRL         10                       8",
            "EIGRL,10,-1.,,8",
        );
        let from_below = analyse(&from_below, Dialect::Nastran).expect("V1 below zero solves");
        assert_eq!(frequencies(&from_below), frequencies(&nastran));
        // A temperature load changes no frequency of a part with constant properties, and is
        // named as without effect (frankensim-extreal-program-f85xj.11.11).
        let heated = analyse(
            &deck
                .replace("METHOD = 10\n", "METHOD = 10\nTEMPERATURE(LOAD) = 5\n")
                .replace("ENDDATA", "TEMPD,5,100.\nENDDATA"),
            Dialect::Nastran,
        )
        .expect("the deck with a temperature load solves");
        assert_eq!(frequencies(&heated), frequencies(&nastran));
        assert!(
            heated
                .ignored
                .contains(&("TEMPERATURE(LOAD) =".to_owned(), 1)),
            "{:?}",
            heated.ignored
        );
        for (change, says) in [
            (
                deck.replace("SOL 103", "SOL 101"),
                "it asks for SOL 101, a static solve; `frankensim static-deck` reads those decks",
            ),
            (
                deck.replace("METHOD = 10\n", ""),
                "its case control selects no EIGRL with METHOD =",
            ),
            (
                deck.replace("METHOD = 10", "METHOD = 11"),
                "METHOD = 11 (no EIGRL 11) (1)",
            ),
            (
                deck.replace("EIGRL         10                       8", "EIGRL,10"),
                "its EIGRL gives neither a number of modes, ND, nor a highest frequency",
            ),
            (
                deck.replace("7850.", ""),
                "material 1 has no RHO on its MAT1 above zero",
            ),
        ] {
            let why = analyse(&change, Dialect::Nastran).err().expect(says);
            assert!(why.contains(says), "{says}: {why}");
        }
    }

    /// Olson and Hazell's rib-stiffened plate (J. Sound Vib. 50 (1977) 43-61), clamped on all
    /// four edges, as `examples/frequency-deck/olson-hazell-plate.inp` meshes it in 648 C3D20
    /// bricks: its six lowest frequencies are those of an independent solve of the same mesh
    /// (numpy and scipy, `plate_decks.py` beside the deck; G2), and its mass is the
    /// plate's and the rib's. The test holds the solver to that model. The model stands 6 to 11 %
    /// above the frequencies Olson and Hazell measured, for the reasons the example's README
    /// gives; those are printed, not held.
    #[test]
    fn the_rib_stiffened_plate_agrees_with_an_independent_solve() {
        let path = format!(
            "{}/../../examples/frequency-deck/olson-hazell-plate.inp",
            env!("CARGO_MANIFEST_DIR")
        );
        let deck = std::fs::read_to_string(&path).expect("the example deck");
        let start = std::time::Instant::now();
        let answer = solve_deck(&deck).expect("the plate solves");
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!((answer.nodes.len(), answer.elements), (4794, 648));
        assert_eq!(numbers(&answer), (1..=6).collect::<Vec<_>>());
        let want = [
            757.371_271_448,
            801.741_219_872,
            1_038.331_782_902,
            1_054.318_978_085,
            1_462.979_246_191,
            1_469.862_990_793,
        ];
        let got = frequencies(&answer);
        for (got, want) in got.iter().zip(want) {
            near(*got, want, 1e-7, "plate frequency");
        }
        // 203 x 203 x 1.37 mm of plate and 203 x 6.35 x 12.7 mm of rib, at 2820 kg/m3.
        near(answer.total_mass, 0.205_372_887_3, 1e-9, "total mass");
        let measured = [689.0, 725.0, 961.0, 986.0, 1376.0];
        let above: Vec<String> = got
            .iter()
            .zip(measured)
            .map(|(got, measured)| format!("{:+.1}%", 100.0 * (got / measured - 1.0)))
            .collect();
        println!("{{\"plate_hz\":{got:?},\"above_measured\":{above:?},\"solve_s\":{seconds:.1}}}");
    }

    /// NAFEMS FV52 (NAFEMS R0015): a "solid" plate of 10 x 10 x 1 m, held along z on the four
    /// edges of its bottom face only, as `examples/frequency-deck/nafems-fv52.inp` meshes it in
    /// 4 x 4 x 1 C3D20 bricks. Three rigid motions remain, and the deck asks for the seven modes
    /// above 1 Hz: they are numbered from four, and they are those of an independent solve of the
    /// same mesh (numpy and scipy, `plate_decks.py`; G2). Divided by the benchmark's frequencies,
    /// they give the ratios that Altair's verification problem OS-V 0455 prints for OptiStruct's
    /// 20-node bricks on a 4 x 4 x 1 mesh, to its four decimals.
    #[test]
    fn the_nafems_solid_plate_gives_the_frequencies_of_two_other_solvers() {
        let path = format!(
            "{}/../../examples/frequency-deck/nafems-fv52.inp",
            env!("CARGO_MANIFEST_DIR")
        );
        let deck = std::fs::read_to_string(&path).expect("the example deck");
        let answer = solve_deck(&deck).expect("the plate solves");
        assert_eq!((answer.nodes.len(), answer.elements), (155, 16));
        assert_eq!(numbers(&answer), (4..=10).collect::<Vec<_>>());
        let want = [
            44.796_272_088,
            110.542_680_643,
            110.542_680_811,
            169.095_461_490,
            193.924_657_059,
            206.637_809_179,
            206.637_809_185,
        ];
        let got = frequencies(&answer);
        for (got, want) in got.iter().zip(want) {
            near(*got, want, 1e-7, "plate frequency");
        }
        near(answer.total_mass, 8.0e5, 1e-12, "total mass");
        let nafems = [45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19];
        let optistruct = [0.9760, 1.0101, 1.0101, 1.0072, 1.0017, 1.0022, 1.0022];
        for ((got, nafems), printed) in got.iter().zip(nafems).zip(optistruct) {
            let ratio = got / nafems;
            assert!(
                (ratio - printed).abs() <= 5e-5,
                "ratio {ratio} against OptiStruct's {printed}"
            );
        }
    }

    /// Hexahedra (G2): a cantilever of four C3D20 or C3D8 bricks, clamped at x = 0, has the four
    /// lowest frequencies of an independent dense eigensolve of the same stiffness and consistent
    /// mass (numpy and scipy; HEX20 on 3 x 3 x 3 points, the B-bar HEX8 on 2 x 2 x 2), and a mass
    /// of 7800 x 0.04. Written as a Nastran deck, with every second CHEXA mirrored, the same model
    /// gives the same frequencies to the bit. An Euler-Bernoulli beam of the same steel has its
    /// fundamental at 163.6 Hz.
    #[test]
    fn hexahedra_agree_with_a_dense_eigensolve_in_either_dialect() {
        for (width, want) in [
            (
                20,
                [
                    164.135_062_884_756_48,
                    164.135_062_885_368_14,
                    785.105_728_381_283_4,
                    898.361_572_886_661_3,
                ],
            ),
            (
                8,
                [
                    164.985_127_540_088_74,
                    164.985_127_540_181_7,
                    790.146_747_013_734_1,
                    1_006.756_398_557_868,
                ],
            ),
        ] {
            let abaqus = solve_deck(&box_deck(
                width,
                [4, 1, 1],
                "*BOUNDARY\nX0, ENCASTRE\n",
                "4",
            ))
            .expect("the hexahedra solve");
            assert_eq!(abaqus.kind, if width == 20 { "C3D20" } else { "C3D8" });
            assert_eq!(abaqus.shape, "hexahedra");
            assert_eq!(numbers(&abaqus), vec![1, 2, 3, 4]);
            for (got, want) in frequencies(&abaqus).iter().zip(want) {
                near(*got, want, 1e-8, &format!("HEX{width} frequency"));
            }
            near(abaqus.total_mass, 312.0, 1e-12, "total mass");
            let grid = grid(width, [1.0, 0.2, 0.2], [4, 1, 1]);
            let deck = nastran_hexahedra(&grid, 2, -1.0, 0.0)
                .replace("SOL 101", "SOL 103")
                .replace("LOAD = 2", "METHOD = 10")
                .replace("ENDDATA", "EIGRL,10,,,4\nPARAM,COUPMASS,1\nENDDATA");
            let nastran = analyse(&deck, Dialect::Nastran).expect("the Nastran hexahedra solve");
            assert_eq!(nastran.kind, format!("CHEXA{width}"));
            assert_eq!(nastran.mass_note, None);
            assert_eq!(
                nastran.element_note,
                if width == 8 {
                    Some(NASTRAN_BRICK)
                } else {
                    None
                }
            );
            assert_eq!(frequencies(&nastran), frequencies(&abaqus));
        }
    }

    /// A part with no supports moves in six rigid ways, at zero frequency. Asked for the modes
    /// above 1 Hz, the command numbers them from seven, by inertia, and they are the seventh to
    /// ninth of a dense numpy eigensolve (G2). Asked for the first nine, or for three above a
    /// frequency that rounding cannot tell from zero, it gives the same three.
    #[test]
    fn a_free_part_numbers_its_modes_after_its_rigid_motions() {
        let free = box_deck(4, [2, 1, 1], "", "3, 1.");
        let answer = solve_deck(&free).expect("the free bar solves above 1 Hz");
        assert_eq!(numbers(&answer), [7, 8, 9]);
        let want = [2500.179396658, 2525.126506847, 2724.546020946];
        for (got, want) in frequencies(&answer).iter().zip(want) {
            near(*got, want, 1e-8, "free frequency");
        }
        near(answer.total_mass, 312.0, 1e-12, "total mass");
        for movable in answer.movable {
            near(movable, 312.0, 1e-12, "movable mass of a free part");
        }
        assert_eq!(answer.motions, 6);
        for line in ["9", "3, 0.0001", "3, 1e-9"] {
            let asked = free.replace("*FREQUENCY\n3, 1.\n", &format!("*FREQUENCY\n{line}\n"));
            let same = solve_deck(&asked).unwrap_or_else(|why| panic!("{line}: {why}"));
            assert_eq!(numbers(&same), [7, 8, 9], "{line}");
            for (got, want) in frequencies(&same).iter().zip(want) {
                near(*got, want, 1e-8, line);
            }
            let said = display("free.inp", &same);
            assert!(
                said.contains("free to move in 6 ways as a rigid body"),
                "{said}"
            );
            assert!(!said.contains("were asked for"), "{said}");
        }
        let why = solve_deck(&free.replace("*FREQUENCY\n3, 1.\n", "*FREQUENCY\n3\n"))
            .err()
            .expect("only rigid motions");
        assert!(why.contains("ask for more than 6"), "{why}");
    }

    /// Two unit cubes of one brick each, touching along an edge: nodes 3 and 7 of the first. The
    /// second is joined to it there only where `second` names those nodes.
    fn two_bricks(second: [u64; 8], step: &str) -> String {
        let mut deck = String::from("*NODE\n");
        let corner = |k: usize| [[0, 0], [1, 0], [1, 1], [0, 1]][k % 4];
        for (at, node) in second.iter().enumerate() {
            let ([x, y], z) = (corner(at), at / 4);
            let _ = writeln!(deck, "{}, {x}, {y}, {z}", at + 1);
            if *node > 8 {
                let _ = writeln!(deck, "{node}, {}, {}, {z}", x + 1, y + 1);
            }
        }
        let second = second.map(|node| node.to_string()).join(", ");
        let _ = write!(
            deck,
            "*ELEMENT, TYPE=C3D8, ELSET=ALL\n1, 1, 2, 3, 4, 5, 6, 7, 8\n2, {second}\n\
             *NSET, NSET=ONE\n1, 2, 3, 4\n*MATERIAL, NAME=M\n*ELASTIC\n2e11, 0.3\n\
             *DENSITY\n7800.\n*SOLID SECTION, ELSET=ALL, MATERIAL=M\n*STEP\n{step}*END STEP\n"
        );
        deck
    }

    /// Two bricks that nothing joins have twelve rigid motions, and six when one of them is held.
    /// Joined along one edge they are one piece with six; turning about that edge is a seventh
    /// motion without stiffness, no motion of a rigid body, and the deck is refused.
    #[test]
    fn rigid_motions_are_counted_piece_by_piece_and_a_hinge_is_none() {
        let apart = [11, 12, 13, 14, 15, 16, 17, 18];
        let two = solve_deck(&two_bricks(apart, "*FREQUENCY\n16\n")).expect("two free bricks");
        assert_eq!(two.motions, 12);
        assert_eq!(numbers(&two), [13, 14, 15, 16]);
        let step = "*BOUNDARY\nONE, ENCASTRE\n*FREQUENCY\n16\n";
        let one = solve_deck(&two_bricks(apart, step)).expect("one of two bricks held");
        assert_eq!((one.motions, numbers(&one)[0]), (6, 7));
        let hinge = [3, 12, 13, 14, 7, 16, 17, 18];
        let why = solve_deck(&two_bricks(hinge, "*FREQUENCY\n12\n"))
            .err()
            .expect("a hinge");
        assert!(
            why.contains("6 motions as a rigid body, and 7 modes"),
            "{why}"
        );
    }

    /// One linear tetrahedron held at three corners leaves one node free. Its stiffness there is
    /// V (G I + (λ + G) n nᵀ), with n = e_z the gradient of its shape function, and its consistent
    /// mass ρV/10 I, so its frequencies are √(10G/ρ)/2π twice and √(10(λ + 2G)/ρ)/2π, and its three
    /// modes together carry the node's whole mass, ρV/10, along each axis (G1, exact).
    #[test]
    fn one_free_node_has_its_frequencies_in_closed_form() {
        let deck = "*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 1, 0\n4, 0, 0, 1\n\
                    *ELEMENT, TYPE=C3D4, ELSET=EALL\n1, 1, 2, 3, 4\n*NSET, NSET=BASE\n1, 2, 3\n\
                    *MATERIAL, NAME=STEEL\n*ELASTIC\n2E11, 0.3\n*DENSITY\n7800.\n\
                    *SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n*BOUNDARY\nBASE, ENCASTRE\n\
                    *STEP\n*FREQUENCY\n3\n*END STEP\n";
        let answer = solve_deck(deck).expect("one free node");
        let (modulus, ratio, density) = (2.0e11, 0.3, 7800.0);
        let shear = modulus / (2.0 * (1.0 + ratio));
        let lame = modulus * ratio / ((1.0 + ratio) * (1.0 - 2.0 * ratio));
        let want = [
            frequency(10.0 * shear / density),
            frequency(10.0 * shear / density),
            frequency(10.0 * (lame + 2.0 * shear) / density),
        ];
        assert_eq!(numbers(&answer), [1, 2, 3]);
        for (got, want) in frequencies(&answer).iter().zip(want) {
            near(*got, want, 1e-10, "closed-form frequency");
        }
        for axis in 0..3 {
            let carried: f64 = answer
                .modes
                .iter()
                .map(|mode| mode.effective_mass[axis])
                .sum();
            near(carried, density / 60.0, 1e-10, "mass carried by all modes");
            near(answer.movable[axis], density / 60.0, 1e-12, "movable mass");
        }
        let all = deck.replace("BASE\n1, 2, 3\n", "BASE\n1, 2, 3, 4\n");
        let why = solve_deck(&all).err().expect("nothing to vibrate");
        assert!(why.contains("nothing is left to vibrate"), "{why}");
    }

    /// The held bar of four cubes against numpy (G2), and scaled (G3): four times the density
    /// halves every frequency and quadruples every effective mass, and four times the modulus
    /// doubles every frequency. A highest frequency of interest ends the window there and a
    /// lowest one starts it there, and the modes keep their numbers; the subspace layout gives
    /// the highest second. Loads change nothing and are named.
    #[test]
    fn frequencies_follow_stiffness_over_density_and_the_range_asked_for() {
        let held = "*BOUNDARY\nX0, ENCASTRE\n";
        let base = box_deck(4, [4, 1, 1], held, "3");
        let answer = solve_deck(&base).expect("the held bar solves");
        let want = [310.624858794616, 381.072622048941, 1305.266826937989];
        assert_eq!(numbers(&answer), [1, 2, 3]);
        for (got, want) in frequencies(&answer).iter().zip(want) {
            near(*got, want, 1e-8, "frequency");
        }
        near(
            answer.modes[2].effective_mass[0],
            2.319730975821e2,
            1e-6,
            "stretching mode's mass",
        );
        let heavy = solve_deck(&base.replace("*DENSITY\n7800.", "*DENSITY\n31200."))
            .expect("four times the density");
        let stiff = solve_deck(&base.replace("200000000000, 0.3", "800000000000, 0.3"))
            .expect("four times the modulus");
        for ((plain, heavy), stiff) in answer.modes.iter().zip(&heavy.modes).zip(&stiff.modes) {
            let f = frequency(plain.eigenvalue);
            near(
                frequency(heavy.eigenvalue),
                f / 2.0,
                1e-9,
                "four times the density",
            );
            near(
                frequency(stiff.eigenvalue),
                2.0 * f,
                1e-9,
                "four times the modulus",
            );
            for axis in 0..3 {
                let (got, want) = (heavy.effective_mass[axis], 4.0 * plain.effective_mass[axis]);
                assert!(
                    (got - want).abs() <= 1e-8 * 4.0 * 260.0,
                    "mode {} axis {axis}: {got} against {want}",
                    plain.number
                );
            }
        }
        let below = solve_deck(&base.replace("*FREQUENCY\n3\n", "*FREQUENCY\n, , 1000.\n"))
            .expect("up to 1000 Hz");
        assert_eq!(numbers(&below), [1, 2]);
        let above = solve_deck(&base.replace("*FREQUENCY\n3\n", "*FREQUENCY\n2, 350.\n"))
            .expect("above 350 Hz");
        assert_eq!(numbers(&above), [2, 3]);
        for (got, want) in frequencies(&above).iter().zip(&want[1..]) {
            near(*got, *want, 1e-8, "frequency above 350 Hz");
        }
        let subspace = solve_deck(&base.replace(
            "*FREQUENCY\n3\n",
            "*FREQUENCY, EIGENSOLVER=SUBSPACE\n3, 1000.\n",
        ))
        .expect("subspace up to 1000 Hz");
        assert_eq!(numbers(&subspace), [1, 2]);
        assert!(
            display("bar.inp", &subspace)
                .contains("3 modes were asked for, and only 2 lie in its range")
        );
        let loaded = solve_deck(&base.replace("*NODE FILE", "*CLOAD\n2, 3, -10.\n*NODE FILE"))
            .expect("loaded");
        assert_eq!(frequencies(&loaded), frequencies(&answer));
        assert!(
            loaded.ignored.contains(&("*CLOAD".to_owned(), 1)),
            "{:?}",
            loaded.ignored
        );
        // Nor does heating a part with constant properties, unloaded before the step.
        let heated = solve_deck(
            &base
                .replace("*DENSITY\n7800.\n", "*DENSITY\n7800.\n*EXPANSION\n1.2E-5\n")
                .replace(
                    "*STEP\n",
                    "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 20.\n*STEP\n",
                )
                .replace("*NODE FILE", "*TEMPERATURE\nNALL, 120.\n*NODE FILE"),
        )
        .expect("heated");
        assert_eq!(frequencies(&heated), frequencies(&answer));
        for card in ["*TEMPERATURE", "*INITIAL CONDITIONS", "*EXPANSION"] {
            let named = (card.to_owned(), 1);
            assert!(heated.ignored.contains(&named), "{:?}", heated.ignored);
        }
    }

    /// Decks the command cannot analyse, and requests it cannot follow, are refused with the
    /// reason.
    #[test]
    fn decks_it_cannot_analyse_are_refused() {
        let held = "*BOUNDARY\nX0, ENCASTRE\n";
        let good = box_deck(4, [2, 1, 1], held, "3");
        solve_deck(&good).expect("the base deck solves");
        let request = |line: &str| good.replace("*FREQUENCY\n3\n", line);
        for (deck, expected) in [
            (
                grid(4, [1.0, 0.2, 0.2], [2, 1, 1]).deck(held, ""),
                "`frankensim static-deck` reads static decks",
            ),
            (
                good.replace("*DENSITY\n7800.\n", ""),
                "has no *DENSITY above zero",
            ),
            (
                request("*FREQUENCY\n\n"),
                "neither a number of modes nor a highest frequency",
            ),
            (request("*FREQUENCY\n0\n"), "asks for 0 modes"),
            (request("*FREQUENCY\n101\n"), "finds 1 to 100"),
            (
                request("*FREQUENCY\n3, 500., 400.\n"),
                "is not above its lowest",
            ),
            (good.replace("X0, ENCASTRE", "X0, 1"), "free to move"),
            (
                good.replace(
                    "*END STEP\n",
                    "*END STEP\n*STEP\n*FREQUENCY\n3\n*END STEP\n",
                ),
                "exactly one *STEP with *FREQUENCY",
            ),
            (
                request("*FREQUENCY\n3\n*CFLUX\n1, 11, 5.\n"),
                "temperatures or heat loads",
            ),
            (
                request("*FREQUENCY, ACOUSTIC COUPLING=ON\n3\n"),
                "*FREQUENCY, ACOUSTIC COUPLING=ON (1)",
            ),
            (
                good.replace("TYPE=C3D4", "TYPE=C3D6"),
                "only C3D4 and C3D10",
            ),
            (
                good.replace("TYPE=C3D4", "TYPE=C3D8R"),
                "C3D8R and C3D8I are not read",
            ),
        ] {
            let why = solve_deck(&deck)
                .err()
                .unwrap_or_else(|| panic!("{expected}: solved"));
            assert!(why.contains(expected), "{expected}: {why}");
        }
        let mut text = None;
        assert_eq!(run(&[], OutputMode::Json, &mut text).exit_code, exit::USAGE);
        let missing = [OsString::from("no-such-deck.inp")];
        assert_eq!(
            run(&missing, OutputMode::Json, &mut text).exit_code,
            exit::INPUT
        );
    }

    /// The modes written for a viewer (`--vtu=`): the deck's four C3D20 bricks, and each mode's
    /// shape as the JSON document gives it, number for number, named by the mode's number and
    /// frequency. The document names the file and the BLAKE3 hash of its bytes, and is otherwise
    /// the document of the same solve without the option.
    #[test]
    fn the_modes_are_written_for_a_viewer() {
        use crate::static_deck::tests::{folder, write};
        let place = folder("modes");
        let input = place.join("bar.inp");
        let deck = box_deck(20, [4, 1, 1], "*BOUNDARY\nX0, ENCASTRE\n", "4");
        write(&input, &deck);
        let result = place.join("bar.vtu");
        let mut text = None;
        let plain = run(
            &[input.clone().into_os_string()],
            OutputMode::Json,
            &mut text,
        );
        assert_eq!(plain.exit_code, exit::SUCCESS, "{}", plain.stderr);
        let option = OsString::from(format!("--vtu={}", result.display()));
        let output = run(
            &[input.into_os_string(), option],
            OutputMode::Text,
            &mut text,
        );
        assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
        let bytes = std::fs::read(&result).expect("the VTU file");
        let mut field = String::from("\"vtu\":{\"file\":");
        push_json_string(&mut field, &result.display().to_string());
        field.push_str(&format!(
            ",\"blake3\":\"{}\"}}",
            fs_blake3::hash_bytes(&bytes).to_hex()
        ));
        let body = plain.stdout.strip_suffix("}\n").expect("one JSON object");
        assert_eq!(output.stdout, format!("{body},{field}}}\n"));
        let said = text.expect("the text answer");
        assert!(said.contains("shapes of the modes are in"), "{said}");

        let xml = String::from_utf8(bytes).expect("UTF-8");
        let read = fs_viz::vtu::VtuChecker::parse_ascii(&xml).expect("a VTU file");
        assert_eq!(read.cells_types, vec![25; 4]);
        let json = JsonValue::parse(&plain.stdout).expect("JSON");
        let list = |key: &str| json.get(key).and_then(JsonValue::as_array).expect(key);
        let (modes, shapes) = (list("modes"), list("mode_shapes"));
        assert_eq!((modes.len(), shapes.len()), (4, 4));
        assert_eq!(read.arrays.len(), 1 + modes.len());
        for (mode, shape) in modes.iter().zip(shapes) {
            let number = |key: &str| mode.get(key).and_then(JsonValue::as_f64).expect(key);
            let name = format!("mode {} ({:.6e})", number("mode"), number("frequency"));
            let found = read.arrays.iter().find(|a| a.name == name);
            let found = found.unwrap_or_else(|| panic!("no array {name}"));
            let fs_viz::vtu::DataValues::Float64(values) = &found.values else {
                panic!("{name} is not Float64");
            };
            let rows = shape.get("displacements").and_then(JsonValue::as_array);
            let want: Vec<f64> = rows
                .expect("its displacements")
                .iter()
                .flat_map(|row| {
                    let row = row.as_array().expect("a row");
                    row[1..4].iter().map(|v| v.as_f64().expect("a number"))
                })
                .collect();
            assert_eq!(values, &want, "{name}");
        }
    }
}
