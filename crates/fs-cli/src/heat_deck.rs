//! `frankensim heat-deck <deck.inp>`: steady heat in a part described by an Abaqus or CalculiX
//! input deck.
//!
//! [`fs_io::parse_abaqus_inp`] reads the deck. This module turns its linear tetrahedra, solid
//! sections, conductivities, prescribed temperatures, films and fluxes into one [`fs_conduction`]
//! steady solve, and reports the temperatures, the heat through each prescribed set, film and flux,
//! and the balance of the whole part. Every card the reader does not take refuses the deck by name,
//! except those in [`NO_EFFECT`], which cannot change a steady temperature field with constant
//! conductivities.
//!
//! Abaqus has no unit system, so the answer is in the deck's own units. With constant
//! conductivities and no radiation the field does not depend on whether the temperatures are kelvin
//! or Celsius.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductionError;
use fs_conduction::assemble_operator_with_element_materials;
use fs_conduction::bc::{ThermalBc, ThermalBoundaryBuilder};
use fs_conduction::field::ScalarField;
use fs_conduction::material::{ConductivityModel, ElementMaterials, MaterialId, MaterialTable};
use fs_conduction::mesh::ConductionMesh;
use fs_conduction::solve::{
    ConductionProblem, InitialGuess, LinearConfig, Nonlinearity, SolveConfig, StopRule, solve,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_io::{FeBoundaryCondition, FeMechanicalCondition, FeModel, parse_abaqus_inp};
use fs_rep_mesh::TetComplex;
use fs_viz::vtu::{DataArray, UnstructuredGrid};

use crate::static_deck::{Dialect, mesh_grid, read_deck, split_arguments, write_vtu};
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.heat-deck.v1";
pub(crate) const USAGE: &str =
    "frankensim heat-deck <deck.inp> [--vtu=<field.vtu>] [--ledger <ledger.db>]";
const UNITS: &str = "The deck's numbers are used as they stand, in its own units, since Abaqus \
                     has none of its own. With constant conductivities the field is the same \
                     whether its temperatures are kelvin or Celsius.";
const NO_CLAIM: &str = "FrankenSim's own steady solve of the deck on its linear tetrahedra, not \
                        the answer of the program the deck was written for. The error of the mesh \
                        is not estimated.";
const FIX: &str =
    "see `frankensim heat-deck --help`; examples/heat-deck/fin.inp is a deck it reads";

/// The local nodes of each face of a linear tetrahedron, faces 1 to 4, as the Abaqus element
/// library numbers them: 1-2-3, 1-4-2, 2-4-3 and 3-4-1.
pub(crate) const TET_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]];

/// The element types read: Abaqus's heat-transfer tetrahedron and the one CalculiX uses for heat
/// transfer.
const TETRAHEDRA: [&str; 2] = ["DC3D4", "C3D4"];

/// Cards that cannot change a steady conduction field with constant conductivities: a title, output
/// requests, mechanical properties, the physical constants of radiation, which is refused, and the
/// starting temperature.
pub(crate) const NO_EFFECT: [&str; 17] = [
    "*HEADING",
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
    "*ELASTIC",
    "*EXPANSION",
    "*PLASTIC",
    "*PHYSICAL CONSTANTS",
    "*INITIAL CONDITIONS",
];

/// A set of nodes with prescribed temperatures, as the deck names it.
struct Prescribed {
    name: String,
    nodes: usize,
    low: f64,
    high: f64,
    /// Heat entering the part through these nodes.
    heat_in: f64,
}

/// The faces that share one film coefficient and one sink temperature.
struct Film {
    faces: usize,
    area: f64,
    h: f64,
    sink: f64,
    /// Mean temperature of the faces.
    wall: f64,
    /// Heat leaving the part through the film.
    heat_out: f64,
}

/// The faces that share one flux into the part.
struct Flux {
    faces: usize,
    area: f64,
    into: f64,
}

/// What the deck asked for and what the solve found.
struct Answer {
    /// The deck's number of each node of the mesh, in increasing order.
    nodes: Vec<u64>,
    /// Where each node is, in the order of `nodes`.
    positions: Vec<[f64; 3]>,
    temperature: Vec<f64>,
    elements: usize,
    /// Deck number of each element.
    element_ids: Vec<u64>,
    /// Nodes of each element as places in `nodes`, in the deck's node order.
    connectivity: Vec<Vec<usize>>,
    kinds: BTreeMap<String, usize>,
    /// Name, conductivity and number of elements.
    materials: Vec<(String, f64, usize)>,
    prescribed: Vec<Prescribed>,
    films: Vec<Film>,
    fluxes: Vec<Flux>,
    generation: f64,
    generated: f64,
    prescribed_in: f64,
    flux_out: f64,
    film_out: f64,
    /// The heat that does not balance, as a share of the largest flow.
    imbalance: f64,
    iterations: usize,
    residual: f64,
    threshold: f64,
    /// Cards present that cannot change the field.
    ignored: Vec<(String, usize)>,
}

/// The mesh of the deck's tetrahedra.
struct Tetrahedra {
    /// Deck node number of each vertex, increasing.
    nodes: Vec<u64>,
    vertex: BTreeMap<u64, u32>,
    positions: Vec<[f64; 3]>,
    /// Vertices of each element, in the deck's element order and node order.
    tets: Vec<[u32; 4]>,
    /// Deck element number of each tet.
    ids: Vec<u64>,
    index: BTreeMap<u64, usize>,
}

/// Cards, and parts of cards, of a structural analysis: supports, forces and stiffness, which do
/// not change a temperature field. The reader keeps some of them and names the rest with these
/// prefixes.
const MECHANICAL: [&str; 4] = ["*ELASTIC", "*CLOAD", "*DLOAD", "*BOUNDARY (rotation)"];

/// The cards the command does not read refuse the deck; those without effect are returned to be
/// reported, with the structural supports and loads the reader kept.
fn census(deck: &FeModel) -> Result<Vec<(String, usize)>, String> {
    let (mut ignored, refused): (Vec<_>, Vec<_>) = deck
        .unsupported_cards
        .iter()
        .map(|(card, count)| (card.clone(), *count))
        .partition(|(card, _)| {
            NO_EFFECT.contains(&card.as_str())
                || MECHANICAL.iter().any(|prefix| card.starts_with(prefix))
                || card.starts_with("*EXPANSION")
                || card.starts_with("*INITIAL CONDITIONS")
        });
    if !refused.is_empty() {
        let list: Vec<String> = refused
            .iter()
            .map(|(card, count)| format!("{card} ({count})"))
            .collect();
        return Err(format!(
            "it uses what this command does not read: {}. It reads linear tetrahedra, \
             *SOLID SECTION, an isotropic constant *CONDUCTIVITY, *BOUNDARY on degree of \
             freedom 11, *FILM on faces F1 to F4, and *DFLUX on faces S1 to S4 or as BF over \
             every element",
            list.join(", ")
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    let (steps, steady) = (card("*STEP"), card("*HEAT TRANSFER, STEADY STATE"));
    if steps != 1 || steady != 1 || card("*STATIC") != 0 {
        return Err(format!(
            "it must hold exactly one *STEP with *HEAT TRANSFER, STEADY STATE and no *STATIC; it \
             holds {steps} *STEP, {steady} steady *HEAT TRANSFER and {} *STATIC; \
             `frankensim static-deck` reads static decks",
            card("*STATIC")
        ));
    }
    // The reader keeps a thermal expansion and the initial temperatures, the starting point of
    // an iteration a steady linear field does not need; a step's *TEMPERATURE prescribes what
    // this step solves for (`frankensim-extreal-program-f85xj.11.10`).
    let given = deck
        .temperatures
        .iter()
        .filter(|temperature| !temperature.initial)
        .count();
    if given != 0 {
        return Err(format!(
            "its step gives {given} node temperatures by *TEMPERATURE, which a heat-transfer step \
             solves for; prescribe temperatures by *BOUNDARY on degree of freedom 11"
        ));
    }
    for name in [
        "*ELASTIC",
        "*CLOAD",
        "*DLOAD",
        "*EXPANSION",
        "*INITIAL CONDITIONS",
    ] {
        if card(name) != 0 {
            ignored.push((name.to_owned(), card(name)));
        }
    }
    let supports = deck
        .mechanical
        .iter()
        .filter(|condition| matches!(condition, FeMechanicalCondition::Displacement { .. }))
        .count();
    if supports != 0 {
        ignored.push(("*BOUNDARY (displacement)".to_owned(), supports));
    }
    Ok(ignored)
}

fn tetrahedra(deck: &FeModel) -> Result<Tetrahedra, String> {
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for element in &deck.elements {
        *kinds.entry(element.element_type.as_str()).or_insert(0) += 1;
    }
    let other: Vec<String> = kinds
        .iter()
        .filter(|(kind, _)| !TETRAHEDRA.contains(kind))
        .map(|(kind, count)| format!("{kind} ({count})"))
        .collect();
    if !other.is_empty() {
        return Err(format!(
            "only linear tetrahedra ({}) are read; the deck also has {}",
            TETRAHEDRA.join(", "),
            other.join(", ")
        ));
    }
    if deck.elements.is_empty() {
        return Err("it has no elements".to_owned());
    }
    let defined: BTreeMap<u64, [f64; 3]> = deck
        .nodes
        .iter()
        .map(|node| (node.id, node.coords))
        .collect();
    let mut used = BTreeSet::new();
    for element in &deck.elements {
        if element.node_ids.len() != 4 {
            return Err(format!(
                "element {} has {} nodes; a linear tetrahedron has 4",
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
    let mut vertex = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        let index = u32::try_from(index)
            .map_err(|_| "it has more nodes than one mesh can hold".to_owned())?;
        vertex.insert(*node, index);
    }
    let positions = nodes.iter().map(|node| defined[node]).collect();
    let tets = deck
        .elements
        .iter()
        .map(|element| {
            let at = |k: usize| vertex[&element.node_ids[k]];
            [at(0), at(1), at(2), at(3)]
        })
        .collect();
    let ids: Vec<u64> = deck.elements.iter().map(|element| element.id).collect();
    let index = ids
        .iter()
        .enumerate()
        .map(|(index, id)| (*id, index))
        .collect();
    Ok(Tetrahedra {
        nodes,
        vertex,
        positions,
        tets,
        ids,
        index,
    })
}

/// The nodes a `*BOUNDARY` or `*CFLUX` target names: one node, or a node set.
fn nodes_of(deck: &FeModel, target: &str) -> Result<Vec<u64>, String> {
    if let Ok(node) = target.parse::<u64>() {
        return Ok(vec![node]);
    }
    deck.node_sets
        .get(target)
        .cloned()
        .ok_or_else(|| format!("there is no node set {target}"))
}

/// The elements a `*FILM` or `*DFLUX` target names: one element, or an element set.
fn elements_of(deck: &FeModel, target: &str, mesh: &Tetrahedra) -> Result<Vec<usize>, String> {
    let ids = if let Ok(element) = target.parse::<u64>() {
        vec![element]
    } else {
        deck.element_sets
            .get(target)
            .cloned()
            .ok_or_else(|| format!("there is no element set {target}"))?
    };
    ids.iter()
        .map(|id| {
            mesh.index.get(id).copied().ok_or_else(|| {
                format!("{target} names element {id}, which the deck does not define")
            })
        })
        .collect()
}

/// One material model per element, from the solid sections, and the name, conductivity and size of
/// each material.
fn materials(
    deck: &FeModel,
    mesh: &Tetrahedra,
) -> Result<
    (
        ElementMaterials,
        ConductivityModel,
        Vec<(String, f64, usize)>,
    ),
    String,
> {
    let mut of_element: Vec<Option<usize>> = vec![None; mesh.ids.len()];
    let mut used: Vec<(String, f64, usize)> = Vec::new();
    for section in &deck.sections {
        let material = deck
            .materials
            .iter()
            .find(|material| material.name == section.material)
            .ok_or_else(|| {
                format!(
                    "*SOLID SECTION names material {}, which the deck does not define",
                    section.material
                )
            })?;
        let k = material
            .thermal_conductivity
            .ok_or_else(|| format!("material {} has no *CONDUCTIVITY", material.name))?;
        let slot = match used.iter().position(|(name, _, _)| *name == material.name) {
            Some(slot) => slot,
            None => {
                used.push((material.name.clone(), k, 0));
                used.len() - 1
            }
        };
        let members = deck.element_sets.get(&section.element_set).ok_or_else(|| {
            format!(
                "*SOLID SECTION names element set {}, which the deck does not define",
                section.element_set
            )
        })?;
        for id in members {
            let element = *mesh.index.get(id).ok_or_else(|| {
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
                    used[earlier].0, used[slot].0
                ));
            }
        }
    }
    let mut ids = Vec::with_capacity(of_element.len());
    for (element, slot) in of_element.iter().enumerate() {
        let slot = slot.ok_or_else(|| {
            format!(
                "element {} is in no *SOLID SECTION, so it has no material",
                mesh.ids[element]
            )
        })?;
        used[slot].2 += 1;
        ids.push(MaterialId(
            u32::try_from(slot).map_err(|_| "too many materials".to_owned())?,
        ));
    }
    let models = used
        .iter()
        .map(|(name, k, _)| {
            ConductivityModel::isotropic_declared(*k)
                .map_err(|error| format!("material {name}: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fallback = models[0].clone();
    let table = MaterialTable::new(
        models
            .into_iter()
            .enumerate()
            .map(|(slot, model)| (MaterialId(u32::try_from(slot).unwrap_or(u32::MAX)), model)),
    )
    .map_err(|error| error.to_string())?;
    let assigned = ElementMaterials::new(table, ids).map_err(|error| error.to_string())?;
    Ok((assigned, fallback, used))
}

/// Record one condition; the same one again is no change, a different one is refused with `what`.
fn once<K: Ord, V: PartialEq + Copy>(
    map: &mut BTreeMap<K, V>,
    key: K,
    value: V,
    what: impl FnOnce() -> String,
) -> Result<(), String> {
    match map.insert(key, value) {
        Some(earlier) if earlier != value => Err(what()),
        _ => Ok(()),
    }
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 2805,
            kernel_id: 2805,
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

fn config() -> SolveConfig {
    SolveConfig {
        nonlinearity: Nonlinearity::FixedPoint {
            relaxation: 1.0,
            max_backtracks: 8,
        },
        stop: StopRule {
            residual_rtol: 1e-11,
            residual_atol: 1e-24,
            step_atol: 0.0,
            max_iterations: 12,
        },
        linear: LinearConfig {
            tolerance: 1e-13,
            max_iterations: 60_000,
            restart: 60,
        },
        initial: InitialGuess::DirichletMean,
    }
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

#[allow(clippy::too_many_lines)] // one deck to one solve, in the order the deck is read
fn solve_deck(deck_text: &str) -> Result<Answer, String> {
    let deck = parse_abaqus_inp(deck_text)
        .map_err(|error| format!("it cannot be read: {error}"))?
        .0
        .into_inner();
    let ignored = census(&deck)?;
    let tets = tetrahedra(&deck)?;
    let (assigned, fallback, materials) = materials(&deck, &tets)?;
    let mesh = ConductionMesh::new(
        TetComplex::from_tets(tets.positions.len(), tets.tets.clone()),
        tets.positions.clone(),
    )
    .map_err(|error| match error {
        ConductionError::DegenerateElement { element, .. } => {
            format!("element {} is flat: {error}", tets.ids[element])
        }
        other => other.to_string(),
    })?;
    // Each boundary face by its sorted vertices: its index among the complex's faces, and its area.
    let surface: BTreeMap<[u32; 3], (usize, f64)> = mesh
        .boundary()
        .iter()
        .map(|face| (face.vertices, (face.face, face.area)))
        .collect();

    // A node, face or element given the same condition twice has it once; given two different ones,
    // the deck is refused. A node prescribed by two sets at one temperature counts in the first.
    let mut names: Vec<String> = Vec::new();
    let mut fixed: BTreeMap<u32, (f64, usize)> = BTreeMap::new();
    let mut body: BTreeMap<usize, f64> = BTreeMap::new();
    let mut films: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    let mut fluxes: BTreeMap<usize, f64> = BTreeMap::new();
    let face_of = |element: usize, label: &str| -> Result<usize, String> {
        let number: usize = label[1..].parse().unwrap_or(0);
        let id = tets.ids[element];
        if !(1..=4).contains(&number) {
            return Err(format!(
                "element {id} has no face {label}: a tetrahedron's faces are 1 to 4"
            ));
        }
        let tet = tets.tets[element];
        let mut corners = TET_FACES[number - 1].map(|local| tet[local]);
        corners.sort_unstable();
        surface.get(&corners).map(|(face, _)| *face).ok_or_else(|| {
            format!("face {label} of element {id} is inside the part, not on its surface")
        })
    };
    for condition in &deck.boundary_conditions {
        match condition {
            FeBoundaryCondition::PrescribedTemperature {
                set_name,
                temperature_k,
            } => {
                let name = match names.iter().position(|name| name == set_name) {
                    Some(name) => name,
                    None => {
                        names.push(set_name.clone());
                        names.len() - 1
                    }
                };
                for node in nodes_of(&deck, set_name)
                    .map_err(|why| format!("*BOUNDARY {set_name}: {why}"))?
                {
                    let vertex = tets.vertex.get(&node).ok_or_else(|| {
                        format!("*BOUNDARY {set_name} names node {node}, which no element uses")
                    })?;
                    match fixed.get(vertex) {
                        Some((earlier, _)) if earlier != temperature_k => {
                            return Err(format!(
                                "node {node} is prescribed at {earlier} and at {temperature_k}"
                            ));
                        }
                        Some(_) => {}
                        None => {
                            fixed.insert(*vertex, (*temperature_k, name));
                        }
                    }
                }
            }
            FeBoundaryCondition::ConvectiveFilm {
                set_name,
                face,
                h_coeff,
                ambient_k,
            } => {
                for element in elements_of(&deck, set_name, &tets)
                    .map_err(|why| format!("*FILM {set_name}: {why}"))?
                {
                    once(
                        &mut films,
                        face_of(element, face)?,
                        (*h_coeff, *ambient_k),
                        || {
                            format!(
                                "face {face} of element {} has two different films",
                                tets.ids[element]
                            )
                        },
                    )?;
                }
            }
            FeBoundaryCondition::SurfaceFlux {
                set_name,
                face,
                flux_w_m2,
            } => {
                for element in elements_of(&deck, set_name, &tets)
                    .map_err(|why| format!("*DFLUX {set_name}: {why}"))?
                {
                    once(&mut fluxes, face_of(element, face)?, *flux_w_m2, || {
                        format!(
                            "face {face} of element {} has two different fluxes",
                            tets.ids[element]
                        )
                    })?;
                }
            }
            FeBoundaryCondition::BodyFlux {
                set_name,
                flux_w_m3,
            } => {
                for element in elements_of(&deck, set_name, &tets)
                    .map_err(|why| format!("*DFLUX {set_name}: {why}"))?
                {
                    once(&mut body, element, *flux_w_m3, || {
                        format!(
                            "element {} has two different body fluxes",
                            tets.ids[element]
                        )
                    })?;
                }
            }
            FeBoundaryCondition::ConcentratedFlux { set_name, .. } => {
                return Err(format!(
                    "*CFLUX {set_name}: a heat load at a node is not read, because its spread \
                     over the mesh would differ from the deck's; put it on faces with *DFLUX \
                     instead"
                ));
            }
        }
    }

    // Temperatures are prescribed on whole boundary faces.
    let pinned: BTreeSet<usize> = surface
        .iter()
        .filter(|(corners, _)| corners.iter().all(|vertex| fixed.contains_key(vertex)))
        .map(|(_, (face, _))| *face)
        .collect();
    let covered: BTreeSet<u32> = surface
        .iter()
        .filter(|(_, (face, _))| pinned.contains(face))
        .flat_map(|(corners, _)| corners.iter().copied())
        .collect();
    if let Some((vertex, (_, name))) = fixed.iter().find(|(vertex, _)| !covered.contains(*vertex)) {
        return Err(format!(
            "*BOUNDARY {} prescribes node {}, but FrankenSim prescribes temperatures on whole \
             boundary faces and no boundary face has all three of its corners prescribed there",
            names[*name], tets.nodes[*vertex as usize]
        ));
    }
    for face in films.keys().chain(fluxes.keys()) {
        if pinned.contains(face) {
            return Err(
                "a face with a prescribed temperature at all three corners also carries a film \
                 or a flux; this command takes one condition per face"
                    .to_owned(),
            );
        }
    }
    if films.keys().any(|face| fluxes.contains_key(face)) {
        return Err(
            "a face carries both a film and a flux; this command takes one condition per face"
                .to_owned(),
        );
    }
    let generation = match body.values().next() {
        None => 0.0,
        Some(&first)
            if body.len() == tets.ids.len() && body.values().all(|&value| value == first) =>
        {
            first
        }
        Some(_) => {
            return Err(
                "a body flux (*DFLUX BF) is read only when every element has the same one; the \
                 deck gives it to some elements, or of different sizes"
                    .to_owned(),
            );
        }
    };

    // One region per set of faces with the same condition.
    let mut film_groups: BTreeMap<(u64, u64), BTreeSet<usize>> = BTreeMap::new();
    for (face, (h, sink)) in &films {
        film_groups
            .entry((h.to_bits(), sink.to_bits()))
            .or_default()
            .insert(*face);
    }
    let mut flux_groups: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
    for (face, into) in &fluxes {
        flux_groups.entry(into.to_bits()).or_default().insert(*face);
    }
    let mut builder = ThermalBoundaryBuilder::new(&mesh);
    if !pinned.is_empty() {
        let mut values = vec![0.0; mesh.vertex_count()];
        for (vertex, (temperature, _)) in &fixed {
            values[*vertex as usize] = *temperature;
        }
        builder = builder
            .region(
                "prescribed",
                |face| pinned.contains(&face.face),
                ThermalBc::Dirichlet {
                    temperature: ScalarField::Nodal(values),
                },
            )
            .map_err(text)?;
    }
    for (index, ((h, sink), faces)) in film_groups.iter().enumerate() {
        let condition = ThermalBc::robin(f64::from_bits(*h), f64::from_bits(*sink))
            .map_err(|error| format!("*FILM: {error}"))?;
        builder = builder
            .region(
                &format!("film {}", index + 1),
                |face| faces.contains(&face.face),
                condition,
            )
            .map_err(text)?;
    }
    for (index, (into, faces)) in flux_groups.iter().enumerate() {
        let condition = ThermalBc::neumann(-f64::from_bits(*into))
            .map_err(|error| format!("*DFLUX: {error}"))?;
        builder = builder
            .region(
                &format!("flux {}", index + 1),
                |face| faces.contains(&face.face),
                condition,
            )
            .map_err(text)?;
    }
    // Abaqus leaves a face without a condition insulated.
    let boundary = builder.adiabatic_remainder().finish().map_err(text)?;
    let source = ScalarField::Uniform(generation);
    let problem = || ConductionProblem {
        mesh: &mesh,
        boundary: &boundary,
        material: &fallback,
        element_materials: Some(&assigned),
        source: &source,
    };
    let (solution, system) = with_cx(|cx| {
        let solution = solve(cx, problem(), config())?;
        let system = assemble_operator_with_element_materials(
            cx,
            &mesh,
            &boundary,
            &fallback,
            &source,
            &solution.temperature,
            &assigned,
        )?;
        Ok::<_, ConductionError>((solution, system))
    })
    .map_err(|error| format!("its steady temperature could not be found: {error}"))?;

    // The heat each prescribed node lets in: the conduction out of it less the loads on it.
    let temperature = solution.temperature;
    let mut flow = vec![0.0; temperature.len()];
    system.operator.spmv(&temperature, &mut flow);
    let mut prescribed: Vec<Prescribed> = names
        .iter()
        .map(|name| Prescribed {
            name: name.clone(),
            nodes: 0,
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
            heat_in: 0.0,
        })
        .collect();
    for (vertex, (value, name)) in &fixed {
        let row = &mut prescribed[*name];
        row.nodes += 1;
        row.low = row.low.min(*value);
        row.high = row.high.max(*value);
        row.heat_in += flow[*vertex as usize] - system.load[*vertex as usize];
    }
    prescribed.retain(|row| row.nodes > 0);
    let report = solution.report;
    let films: Vec<Film> = film_groups
        .iter()
        .enumerate()
        .map(|(index, ((h, sink), faces))| {
            let name = format!("film {}", index + 1);
            let row = report.robin_fluxes.iter().find(|row| row.region == name);
            Film {
                faces: faces.len(),
                area: row.map_or(0.0, |row| row.area_m2),
                h: f64::from_bits(*h),
                sink: f64::from_bits(*sink),
                wall: row.map_or(f64::NAN, |row| row.mean_wall_temperature_k),
                heat_out: row.map_or(0.0, |row| row.heat_rate_w),
            }
        })
        .collect();
    let area: BTreeMap<usize, f64> = surface.values().copied().collect();
    let fluxes: Vec<Flux> = flux_groups
        .iter()
        .map(|(into, faces)| Flux {
            faces: faces.len(),
            area: faces.iter().map(|face| area[face]).sum(),
            into: f64::from_bits(*into),
        })
        .collect();
    let mut kinds = BTreeMap::new();
    for element in &deck.elements {
        *kinds.entry(element.element_type.clone()).or_insert(0) += 1;
    }
    let energy = report.energy;
    // fs-conduction measures the closure against the largest of its four net terms. Where
    // prescribed sets carry all the heat, in at one and out at another, their net is a rounding
    // residue, and the closure would be measured against its own size. The largest flow is the
    // largest of those terms and of the heat through each set, film and flux.
    let largest = prescribed
        .iter()
        .map(|row| row.heat_in.abs())
        .chain(films.iter().map(|film| film.heat_out.abs()))
        .chain(fluxes.iter().map(|flux| (flux.into * flux.area).abs()))
        .fold(energy.scale_w, f64::max);
    Ok(Answer {
        nodes: tets.nodes,
        positions: tets.positions,
        temperature,
        elements: tets.ids.len(),
        element_ids: tets.ids,
        connectivity: tets
            .tets
            .iter()
            .map(|tet| tet.iter().map(|&vertex| vertex as usize).collect())
            .collect(),
        kinds,
        materials,
        prescribed,
        films,
        fluxes,
        generation,
        generated: energy.source_w,
        prescribed_in: energy.dirichlet_in_w,
        flux_out: energy.neumann_out_w,
        film_out: energy.robin_out_w,
        imbalance: if largest > 0.0 {
            energy.closure_w.abs() / largest
        } else {
            0.0
        },
        iterations: report.iterations,
        residual: report.final_residual,
        threshold: report.residual_threshold,
        ignored,
    })
}

/// The coldest and the hottest node: deck number and temperature.
fn extremes(answer: &Answer) -> ((u64, f64), (u64, f64)) {
    let mut low = (answer.nodes[0], answer.temperature[0]);
    let mut high = low;
    for (node, value) in answer.nodes.iter().zip(&answer.temperature) {
        if *value < low.1 {
            low = (*node, *value);
        }
        if *value > high.1 {
            high = (*node, *value);
        }
    }
    (low, high)
}

fn number(out: &mut String, key: &str, value: f64) {
    push_json_string(out, key);
    if value.is_finite() {
        let _ = write!(out, ":{value},");
    } else {
        out.push_str(":null,");
    }
}

/// The JSON document the ledger keeps.
fn document(deck: &str, answer: &Answer) -> String {
    let mut out = String::from("{");
    push_json_string(&mut out, "schema");
    out.push(':');
    push_json_string(&mut out, SCHEMA);
    out.push(',');
    push_json_string(&mut out, "deck");
    out.push(':');
    push_json_string(&mut out, deck);
    let _ = write!(
        out,
        ",\"nodes\":{},\"elements\":{},\"element_types\":{{",
        answer.nodes.len(),
        answer.elements
    );
    for (index, (kind, count)) in answer.kinds.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        push_json_string(&mut out, kind);
        let _ = write!(out, ":{count}");
    }
    out.push_str("},\"materials\":[");
    for (index, (name, k, elements)) in answer.materials.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        push_json_string(&mut out, "name");
        out.push(':');
        push_json_string(&mut out, name);
        let _ = write!(out, ",\"conductivity\":{k},\"elements\":{elements}}}");
    }
    let ((cold_node, cold), (hot_node, hot)) = extremes(answer);
    let _ = write!(
        out,
        "],\"coldest\":{{\"node\":{cold_node},\"temperature\":{cold}}},\
         \"hottest\":{{\"node\":{hot_node},\"temperature\":{hot}}},\"prescribed\":["
    );
    for (index, row) in answer.prescribed.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        push_json_string(&mut out, "name");
        let _ = write!(out, ":");
        push_json_string(&mut out, &row.name);
        let _ = write!(
            out,
            ",\"nodes\":{},\"lowest\":{},\"highest\":{},\"heat_in\":{}}}",
            row.nodes, row.low, row.high, row.heat_in
        );
    }
    out.push_str("],\"films\":[");
    for (index, film) in answer.films.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        let _ = write!(out, "\"faces\":{},", film.faces);
        number(&mut out, "area", film.area);
        number(&mut out, "film_coefficient", film.h);
        number(&mut out, "sink", film.sink);
        number(&mut out, "mean_surface_temperature", film.wall);
        let _ = write!(out, "\"heat_out\":{}}}", film.heat_out);
    }
    out.push_str("],\"fluxes\":[");
    for (index, flux) in answer.fluxes.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"faces\":{},\"area\":{},\"flux_in\":{},\"heat_in\":{}}}",
            flux.faces,
            flux.area,
            flux.into,
            flux.into * flux.area
        );
    }
    let _ = write!(
        out,
        "],\"body_flux\":{},\"balance\":{{\"generated\":{},\"in_through_prescribed\":{},\
         \"out_through_fluxes\":{},\"out_through_films\":{},\"imbalance_share\":{}}},\
         \"solver\":{{\"iterations\":{},\"residual\":{},\"residual_threshold\":{}}},\
         \"no_effect\":[",
        answer.generation,
        answer.generated,
        answer.prescribed_in,
        answer.flux_out,
        answer.film_out,
        answer.imbalance,
        answer.iterations,
        answer.residual,
        answer.threshold
    );
    for (index, (card, count)) in answer.ignored.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        push_json_string(&mut out, "card");
        out.push(':');
        push_json_string(&mut out, card);
        let _ = write!(out, ",\"count\":{count}}}");
    }
    out.push_str("],\"temperatures\":[");
    for (index, (node, value)) in answer.nodes.iter().zip(&answer.temperature).enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{node},{value}]");
    }
    out.push_str("],");
    push_json_string(&mut out, "units");
    out.push(':');
    push_json_string(&mut out, UNITS);
    out.push(',');
    push_json_string(&mut out, "no_claim");
    out.push(':');
    push_json_string(&mut out, NO_CLAIM);
    out.push_str("}\n");
    out
}

/// The few lines the terminal shows.
fn display(deck: &str, answer: &Answer) -> String {
    let mut out = String::new();
    let kinds: Vec<String> = answer
        .kinds
        .iter()
        .map(|(kind, count)| format!("{count} {kind}"))
        .collect();
    let _ = writeln!(
        out,
        "Steady heat in {deck}, solved by FrankenSim on its {} nodes and {} tetrahedra",
        answer.nodes.len(),
        kinds.join(" and ")
    );
    for (name, k, elements) in &answer.materials {
        let _ = writeln!(
            out,
            "  material {name}: conductivity {k} in {elements} elements"
        );
    }
    let ((cold_node, cold), (hot_node, hot)) = extremes(answer);
    let _ = writeln!(
        out,
        "  temperature from {cold:.6} at node {cold_node} to {hot:.6} at node {hot_node}"
    );
    for row in &answer.prescribed {
        let held = if row.low == row.high {
            format!("{}", row.low)
        } else {
            format!("{} to {}", row.low, row.high)
        };
        let _ = writeln!(
            out,
            "  {} ({} nodes at {held}): {:.6} in",
            row.name, row.nodes, row.heat_in
        );
    }
    for film in &answer.films {
        let _ = writeln!(
            out,
            "  film on {} faces (area {:.6}, coefficient {}, sink {}): {:.6} out, \
             mean surface {:.6}",
            film.faces, film.area, film.h, film.sink, film.heat_out, film.wall
        );
    }
    for flux in &answer.fluxes {
        let _ = writeln!(
            out,
            "  flux {} into {} faces (area {:.6}): {:.6} in",
            flux.into,
            flux.faces,
            flux.area,
            flux.into * flux.area
        );
    }
    if answer.generation != 0.0 {
        let _ = writeln!(
            out,
            "  generated in the volume: {} per volume, {:.6} in all",
            answer.generation, answer.generated
        );
    }
    let _ = writeln!(
        out,
        "  the heat in and out of the part agree to {:.1e} of the largest flow",
        answer.imbalance
    );
    if !answer.ignored.is_empty() {
        let cards: Vec<&str> = answer
            .ignored
            .iter()
            .map(|(card, _)| card.as_str())
            .collect();
        let _ = writeln!(
            out,
            "  not read, without effect on a steady field: {}",
            cards.join(", ")
        );
    }
    let _ = writeln!(out, "  {UNITS}");
    let _ = writeln!(out, "  {NO_CLAIM}");
    out
}

/// Solve the deck the one argument names. The JSON document goes to stdout for the ledger; in text
/// mode `display` receives the short answer the terminal shows.
pub(crate) fn run(
    args: &[OsString],
    mode: OutputMode,
    display_text: &mut Option<String>,
) -> CommandOutput {
    let refused = |class, what: String, fix: &str| {
        refusal(
            mode,
            class,
            &Diagnostic::new("heat-deck", "cli-heat-deck", what, fix),
            None,
        )
    };
    let (file, vtu) = match split_arguments(args) {
        Ok(split) => split,
        Err(why) => return refused(exit::USAGE, why, USAGE),
    };
    let path = Path::new(file);
    let deck = match read_deck(path, Dialect::Abaqus) {
        Ok(deck) => deck,
        Err(why) => return refused(exit::INPUT, why, USAGE),
    };
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    let answer = match solve_deck(&deck.text) {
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
                "  The mesh and its temperatures are in {}, for a viewer such as ParaView.",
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

impl Answer {
    /// The temperature field for a viewer: the mesh, and each node's temperature.
    fn grid(&self) -> Result<UnstructuredGrid, String> {
        let mut grid = mesh_grid(&self.positions, &self.connectivity, &self.element_ids)?;
        grid.add_array(DataArray::new_point_scalar(
            "temperature",
            self.temperature.clone(),
        ));
        Ok(grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_read::JsonValue;

    /// The axis orders of the six tetrahedra of a Kuhn-cut cell: each walks from the cell's low
    /// corner to its high corner one axis at a time.
    const PATHS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    /// The node number of grid point `(i, j, k)` of an `n`-cell cube.
    fn node(n: usize, at: [usize; 3]) -> u64 {
        (1 + at[0] + (n + 1) * (at[1] + (n + 1) * at[2])) as u64
    }

    /// The grid points of the tetrahedra of an `n`-cell cube, in deck order.
    fn kuhn(n: usize) -> Vec<[[usize; 3]; 4]> {
        let mut tets = Vec::new();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    for path in PATHS {
                        let mut at = [i, j, k];
                        let mut tet = [at; 4];
                        for (step, axis) in path.iter().enumerate() {
                            at[*axis] += 1;
                            tet[step + 1] = at;
                        }
                        tets.push(tet);
                    }
                }
            }
        }
        tets
    }

    /// `element, face` for every tetrahedron face on the cube's face x = side.
    fn faces_at_far_end(n: usize, prefix: char) -> Vec<String> {
        let mut lines = Vec::new();
        for (index, tet) in kuhn(n).iter().enumerate() {
            for (face, corners) in TET_FACES.iter().enumerate() {
                if corners.iter().all(|corner| tet[*corner][0] == n) {
                    lines.push(format!("{}, {prefix}{}", index + 1, face + 1));
                }
            }
        }
        lines
    }

    /// A cube of side `side` cut into `n`³ cells of six linear tetrahedra, with node sets X0 and X1
    /// on its faces x = 0 and x = side, element set ALL of material M with conductivity `k`, and
    /// `step` as the steady step's data.
    fn cube(n: usize, side: f64, k: f64, step: &str) -> String {
        let mut deck = String::from("*HEADING\nA cube in Kuhn tetrahedra\n*NODE, NSET=EVERY\n");
        let (mut x0, mut x1) = (Vec::new(), Vec::new());
        for kk in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    let id = node(n, [i, j, kk]);
                    let h = side / n as f64;
                    let _ = writeln!(
                        deck,
                        "{id}, {}, {}, {}",
                        i as f64 * h,
                        j as f64 * h,
                        kk as f64 * h
                    );
                    if i == 0 {
                        x0.push(id.to_string());
                    }
                    if i == n {
                        x1.push(id.to_string());
                    }
                }
            }
        }
        deck.push_str("*ELEMENT, TYPE=DC3D4, ELSET=ALL\n");
        for (index, tet) in kuhn(n).iter().enumerate() {
            let ids: Vec<String> = tet.iter().map(|at| node(n, *at).to_string()).collect();
            let _ = writeln!(deck, "{}, {}", index + 1, ids.join(", "));
        }
        let _ = write!(
            deck,
            "*NSET, NSET=X0\n{}\n*NSET, NSET=X1\n{}\n*MATERIAL, NAME=M\n*CONDUCTIVITY\n{k}\n\
             *SOLID SECTION, ELSET=ALL, MATERIAL=M\n*STEP\n*HEAT TRANSFER, STEADY STATE\n{step}\
             *NODE PRINT, NSET=EVERY\nNT\n*END STEP\n",
            x0.join(",\n"),
            x1.join(",\n")
        );
        deck
    }

    fn answer(deck: &str) -> Answer {
        solve_deck(deck).unwrap_or_else(|why| panic!("the deck is refused: {why}"))
    }

    fn refused(deck: &str) -> String {
        match solve_deck(deck) {
            Ok(_) => panic!("the deck is solved"),
            Err(why) => why,
        }
    }

    /// The largest difference between the nodal temperatures and `exact` of x, on an `n`-cell cube
    /// of side `side`.
    fn largest_miss(answer: &Answer, n: usize, side: f64, exact: impl Fn(f64) -> f64) -> f64 {
        answer
            .nodes
            .iter()
            .zip(&answer.temperature)
            .map(|(id, value)| {
                let i = (*id as usize - 1) % (n + 1);
                (value - exact(i as f64 * side / n as f64)).abs()
            })
            .fold(0.0, f64::max)
    }

    fn close(value: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (value - expected).abs() <= tolerance,
            "{what}: {value} is not {expected} within {tolerance}"
        );
    }

    /// G1: a linear field is exact for linear tetrahedra, so the prescribed slab holds T = 300 +
    /// 100 x at every node, and each end passes k ΔT / L A = 2 x 100 x 1 = 200 W, in at the hot end
    /// and out at the cold one.
    #[test]
    fn a_slab_between_two_temperatures_carries_the_conducted_heat() {
        let deck = cube(
            2,
            1.0,
            2.0,
            "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 400.\n",
        );
        let answer = answer(&deck);
        assert_eq!((answer.nodes.len(), answer.elements), (27, 48));
        assert!(largest_miss(&answer, 2, 1.0, |x| 300.0 + 100.0 * x) < 1e-8);
        let [cold, hot] = &answer.prescribed[..] else {
            panic!("two prescribed sets")
        };
        assert_eq!(
            (cold.name.as_str(), cold.nodes, hot.name.as_str(), hot.nodes),
            ("X0", 9, "X1", 9)
        );
        close(cold.heat_in, -200.0, 1e-6, "heat in at x = 0");
        close(hot.heat_in, 200.0, 1e-6, "heat in at x = 1");
        close(answer.prescribed_in, 0.0, 1e-6, "net prescribed heat");
        assert!(answer.imbalance < 1e-9, "imbalance {}", answer.imbalance);
        let ignored: Vec<&str> = answer
            .ignored
            .iter()
            .map(|(card, _)| card.as_str())
            .collect();
        assert_eq!(ignored, ["*HEADING", "*NODE PRINT"]);
    }

    /// Stiffness, supports and forces cannot change a temperature field, nor can a thermal
    /// expansion or the initial temperatures, the start of an iteration a linear steady field
    /// does not need. The slab deck with an `*ELASTIC`, an `*EXPANSION`, an initial temperature, a
    /// clamp, a force and gravity gives the same temperatures and names them as without effect.
    /// With a `*STATIC` procedure as well it is refused and sent to `static-deck`.
    #[test]
    fn structural_cards_have_no_effect_and_a_static_step_is_refused() {
        let held = "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 400.\n";
        let plain = answer(&cube(2, 1.0, 2.0, held));
        let structural = cube(
            2,
            1.0,
            2.0,
            &format!(
                "{held}X0, ENCASTRE\n*CLOAD\nX1, 1, 5.\n*DLOAD\nALL, GRAV, 9.81, 0., 0., -1.\n"
            ),
        )
        .replace(
            "*SOLID SECTION",
            "*ELASTIC\n2.0E11, 0.3\n*EXPANSION\n1.2E-5\n*SOLID SECTION",
        )
        .replace(
            "*STEP\n",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n1, 350.\n*STEP\n",
        );
        let both = answer(&structural);
        assert_eq!(both.temperature, plain.temperature);
        let ignored: Vec<(&str, usize)> = both
            .ignored
            .iter()
            .map(|(card, count)| (card.as_str(), *count))
            .collect();
        assert_eq!(
            ignored,
            [
                ("*BOUNDARY (rotation)", 1),
                ("*HEADING", 1),
                ("*NODE PRINT", 1),
                ("*ELASTIC", 1),
                ("*CLOAD", 1),
                ("*DLOAD", 1),
                ("*EXPANSION", 1),
                ("*INITIAL CONDITIONS", 1),
                ("*BOUNDARY (displacement)", 3),
            ]
        );
        let why = refused(&structural.replace("STEADY STATE\n", "STEADY STATE\n*STATIC\n"));
        assert!(
            why.contains("`frankensim static-deck` reads static decks"),
            "{why}"
        );
    }

    /// A film of h = 10 to a sink at 400 on x = 1, with x = 0 held at 300 and k = 2: the two
    /// resistances in series, L/k = 0.5 and 1/h = 0.1, pass 100 / 0.6 = 166.67 W, and the field is
    /// the line T = 300 + 83.33 x.
    #[test]
    fn a_film_and_a_prescribed_face_carry_the_series_heat() {
        let films: Vec<String> = faces_at_far_end(2, 'F')
            .iter()
            .map(|face| format!("{face}, 400., 10."))
            .collect();
        assert_eq!(films.len(), 8, "two triangles per cell face");
        let step = format!("*BOUNDARY\nX0, 11, 11, 300.\n*FILM\n{}\n", films.join("\n"));
        let answer = answer(&cube(2, 1.0, 2.0, &step));
        let q = 100.0 / 0.6;
        assert!(largest_miss(&answer, 2, 1.0, |x| 300.0 + q / 2.0 * x) < 1e-8);
        let [film] = &answer.films[..] else {
            panic!("one film")
        };
        assert_eq!((film.faces, film.h, film.sink), (8, 10.0, 400.0));
        close(film.area, 1.0, 1e-12, "film area");
        close(film.heat_out, -q, 1e-6, "heat out through the film");
        close(
            film.wall,
            300.0 + q / 2.0,
            1e-8,
            "mean film surface temperature",
        );
        close(answer.prescribed[0].heat_in, -q, 1e-6, "heat in at x = 0");
    }

    /// G3, units: the same film deck written in millimetres (k in W/(mm K), h in W/(mm² K)) gives
    /// the same temperatures and the same heat, because Abaqus decks carry no units of their own.
    #[test]
    fn the_film_deck_in_millimetres_gives_the_same_answer() {
        let films: Vec<String> = faces_at_far_end(2, 'F')
            .iter()
            .map(|face| format!("{face}, 400., 1e-5"))
            .collect();
        let step = format!("*BOUNDARY\nX0, 11, 11, 300.\n*FILM\n{}\n", films.join("\n"));
        let answer = answer(&cube(2, 1000.0, 0.002, &step));
        let q = 100.0 / 0.6;
        assert!(largest_miss(&answer, 2, 1000.0, |x| 300.0 + q / 2.0 * x / 1000.0) < 1e-8);
        close(answer.films[0].area, 1e6, 1e-6, "film area, mm²");
        close(
            answer.films[0].heat_out,
            -q,
            1e-6,
            "heat out through the film",
        );
        close(answer.prescribed[0].heat_in, -q, 1e-6, "heat in at x = 0");
    }

    /// A flux of 50 into x = 1 with x = 0 at 300 and k = 2: the field is T = 300 + 25 x and the 50
    /// W leave at x = 0.
    #[test]
    fn a_surface_flux_into_one_end_leaves_through_the_other() {
        let fluxes: Vec<String> = faces_at_far_end(2, 'S')
            .iter()
            .map(|face| format!("{face}, 50."))
            .collect();
        let step = format!(
            "*BOUNDARY\nX0, 11, 11, 300.\n*DFLUX\n{}\n",
            fluxes.join("\n")
        );
        let answer = answer(&cube(2, 1.0, 2.0, &step));
        assert!(largest_miss(&answer, 2, 1.0, |x| 300.0 + 25.0 * x) < 1e-8);
        let [flux] = &answer.fluxes[..] else {
            panic!("one flux")
        };
        assert_eq!((flux.faces, flux.into), (8, 50.0));
        close(flux.area, 1.0, 1e-12, "flux area");
        close(answer.flux_out, -50.0, 1e-9, "flux out of the part");
        close(
            answer.prescribed[0].heat_in,
            -50.0,
            1e-6,
            "heat in at x = 0",
        );
    }

    /// A body flux of 1000 in a slab whose two ends are held at 300, k = 2: the 1000 W generated
    /// leave half through each end, and the middle of the slab, a node of this mesh, is at 300 + q
    /// L² / (8 k) = 362.5. Linear tetrahedra are exact at the nodes of this one-dimensional problem
    /// (checked against an independent assembly in numpy, 2026-12-27).
    #[test]
    fn heat_generated_in_the_volume_leaves_through_both_ends() {
        let step = "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 300.\n*DFLUX\nALL, BF, 1000.\n";
        let answer = answer(&cube(2, 1.0, 2.0, step));
        assert!(largest_miss(&answer, 2, 1.0, |x| 300.0 + 1000.0 * x * (1.0 - x) / 4.0) < 1e-8);
        let (_, (_, hottest)) = extremes(&answer);
        close(hottest, 362.5, 1e-8, "hottest temperature");
        close(answer.generated, 1000.0, 1e-9, "heat generated");
        for row in &answer.prescribed {
            close(
                row.heat_in,
                -500.0,
                1e-6,
                &format!("heat in through {}", row.name),
            );
        }
    }

    /// The faces of a tetrahedron are numbered as Abaqus numbers them: on the tet with corners at
    /// the origin and on the three axes at 1, 2 and 3, faces 1 to 4 have areas 1, 1.5, 3.5 and 3.
    /// Films alone set the level.
    #[test]
    fn tetrahedron_faces_are_numbered_as_in_abaqus() {
        let deck = "*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n3, 0, 2, 0\n4, 0, 0, 3\n\
                    *ELEMENT, TYPE=C3D4, ELSET=E\n1, 1, 2, 3, 4\n\
                    *MATERIAL, NAME=M\n*CONDUCTIVITY\n1.\n\
                    *SOLID SECTION, ELSET=E, MATERIAL=M\n\
                    *STEP\n*HEAT TRANSFER, STEADY STATE\n*FILM\n\
                    1, F1, 300., 1.\n1, F2, 310., 2.\n1, F3, 320., 3.\n1, F4, 330., 4.\n\
                    *END STEP\n";
        let answer = answer(deck);
        let areas: Vec<(f64, f64)> = answer
            .films
            .iter()
            .map(|film| (film.h, film.area))
            .collect();
        assert_eq!(areas.len(), 4);
        for ((h, area), expected) in areas.iter().zip([1.0, 1.5, 3.5, 3.0]) {
            close(
                *area,
                expected,
                1e-12,
                &format!("area of the face with h = {h}"),
            );
        }
        let net: f64 = answer.films.iter().map(|film| film.heat_out).sum();
        close(net, 0.0, 1e-9, "net film heat with no source");
    }

    /// G2: the example deck, an aluminium pin fin, against the one-dimensional fin with a
    /// convective tip (Incropera, table 3.4, case A). Its Biot number h t / k = 3e-4 makes the fin
    /// one-dimensional, so the base heat agrees to 1e-4. An independent assembly of the same linear
    /// tetrahedra in numpy (2026-12-27) gives 1.130214284 W, which this solve meets to 1e-8.
    #[test]
    fn the_example_fin_passes_the_heat_of_a_one_dimensional_fin() {
        let answer = answer(include_str!("../../../examples/heat-deck/fin.inp"));
        let (k, h, side, length, excess) = (167.0_f64, 10.0_f64, 0.01_f64, 0.05_f64, 55.0_f64);
        let m = (h * 4.0 * side / (k * side * side)).sqrt();
        let r = h / (m * k);
        let (s, c) = ((m * length).sinh(), (m * length).cosh());
        let fin = (h * 4.0 * side * k * side * side).sqrt() * excess * (s + r * c) / (c + r * s);
        let base = &answer.prescribed[0];
        assert_eq!((base.name.as_str(), base.nodes), ("BASE", 9));
        assert!(
            (base.heat_in / fin - 1.0).abs() < 1e-4,
            "base heat {} W against the one-dimensional fin's {fin} W",
            base.heat_in
        );
        close(
            base.heat_in,
            1.130_214_284,
            1e-8,
            "base heat against the numpy assembly",
        );
        close(
            answer.films[0].area,
            0.0021,
            1e-15,
            "film area, sides and tip",
        );
        close(
            answer.films[0].heat_out,
            base.heat_in,
            1e-9,
            "heat out through the film",
        );
    }

    /// The JSON document parses and carries the numbers the text shows.
    #[test]
    fn the_document_is_json_with_the_answer() {
        let deck = cube(
            2,
            1.0,
            2.0,
            "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 400.\n",
        );
        let answer = answer(&deck);
        let json = JsonValue::parse(&document("slab.inp", &answer)).expect("the document is JSON");
        assert_eq!(json.get("schema").and_then(JsonValue::as_str), Some(SCHEMA));
        assert_eq!(
            json.path(&["hottest", "temperature"])
                .and_then(JsonValue::as_f64)
                .map(f64::round),
            Some(400.0)
        );
        let text = display("slab.inp", &answer);
        assert!(
            text.contains("X1 (9 nodes at 400): 200.000000 in"),
            "{text}"
        );
    }

    /// What the command does not take is refused with the card, the element or the set that is the
    /// reason.
    #[test]
    fn decks_it_cannot_solve_faithfully_are_refused_by_name() {
        let held = "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 400.\n";
        let slab = cube(2, 1.0, 2.0, held);
        let lone = "*BOUNDARY\n1, 11, 11, 300.\n*DFLUX\n1, S1, 5.\n";
        let interior = {
            // A face of the first tetrahedron that is not on the cube's surface.
            let tet = kuhn(2)[0];
            let face = TET_FACES
                .iter()
                .position(|corners| {
                    !(0..3).any(|axis| {
                        corners.iter().all(|c| tet[*c][axis] == 0)
                            || corners.iter().all(|c| tet[*c][axis] == 2)
                    })
                })
                .expect("an inner face");
            format!("{held}*FILM\n1, F{}, 20., 5.\n", face + 1)
        };
        for (deck, reason) in [
            (
                slab.replace("TYPE=DC3D4", "TYPE=DC3D8"),
                "only linear tetrahedra",
            ),
            (
                slab.replace("*HEAT TRANSFER, STEADY STATE", "*HEAT TRANSFER\n0.1, 1."),
                "*HEAT TRANSFER (transient)",
            ),
            (
                slab.replace(
                    "*END STEP\n",
                    "*END STEP\n*STEP\n*HEAT TRANSFER, STEADY STATE\n*END STEP\n",
                ),
                "exactly one *STEP",
            ),
            (
                cube(2, 1.0, 2.0, "*BOUNDARY\nX9, 11, 11, 300.\n"),
                "there is no node set X9",
            ),
            (cube(2, 1.0, 2.0, &interior), "is inside the part"),
            (
                cube(2, 1.0, 2.0, lone),
                "no boundary face has all three of its corners prescribed",
            ),
            (
                slab.replace("*SOLID SECTION, ELSET=ALL, MATERIAL=M\n", ""),
                "is in no *SOLID SECTION",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*CFLUX\n14, 11, 5.\n")),
                "*CFLUX",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*TEMPERATURE\nX0, 300.\n")),
                "which a heat-transfer step solves for",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*DFLUX\n1, BF, 5.\n")),
                "every element has the same one",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*RADIATE\n1, R1, 20., 0.8\n")),
                "*RADIATE (1)",
            ),
            (
                cube(2, 1.0, 2.0, "*DFLUX\nALL, BF, 5.\n"),
                "could not be found",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*BOUNDARY\n1, 11, 11, 310.\n")),
                "node 1 is prescribed at 300 and at 310",
            ),
        ] {
            let why = refused(&deck);
            assert!(why.contains(reason), "expected `{reason}`, got: {why}");
        }
    }

    /// The field written for a viewer (`--vtu=`): the slab's 48 tetrahedra and each node's
    /// temperature as the JSON document gives it, number for number. The document names the
    /// file and the BLAKE3 hash of its bytes, and is otherwise the document of the same solve
    /// without the option.
    #[test]
    fn the_field_is_written_for_a_viewer() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos());
        let place = std::env::temp_dir().join(format!(
            "frankensim-heat-deck-vtu-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&place).expect("a folder for the deck");
        let input = place.join("slab.inp");
        let deck = cube(
            2,
            1.0,
            2.0,
            "*BOUNDARY\nX0, 11, 11, 300.\nX1, 11, 11, 400.\n",
        );
        std::fs::write(&input, deck).expect("the deck");
        let result = place.join("slab.vtu");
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
        let hash = fs_blake3::hash_bytes(&bytes).to_hex();
        let _ = write!(field, ",\"blake3\":\"{hash}\"}}");
        let body = plain.stdout.strip_suffix("}\n").expect("one JSON object");
        assert_eq!(output.stdout, format!("{body},{field}}}\n"));
        let said = text.expect("the text answer");
        assert!(said.contains("temperatures are in"), "{said}");

        let xml = String::from_utf8(bytes).expect("UTF-8");
        let read = fs_viz::vtu::VtuChecker::parse_ascii(&xml).expect("a VTU file");
        assert_eq!(read.cells_types, vec![10; 48]);
        assert_eq!(read.points.len(), 27);
        let json = JsonValue::parse(&plain.stdout).expect("JSON");
        let rows = json.get("temperatures").and_then(JsonValue::as_array);
        let want: Vec<f64> = rows
            .expect("the temperatures")
            .iter()
            .map(|row| {
                row.as_array().expect("a row")[1]
                    .as_f64()
                    .expect("a number")
            })
            .collect();
        let found = read.arrays.iter().find(|a| a.name == "temperature");
        let found = found.expect("the temperature array");
        let fs_viz::vtu::DataValues::Float64(values) = &found.values else {
            panic!("the temperatures are not Float64");
        };
        assert_eq!(values, &want);
    }
}
