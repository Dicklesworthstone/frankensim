//! `frankensim heat-deck <deck.inp>`: steady heat in a part described by an Abaqus or CalculiX
//! input deck.
//!
//! [`fs_io::parse_abaqus_inp`] reads the deck. This module turns its elements, tetrahedra of 4 or 10
//! nodes or hexahedra of 8 or 20, its solid sections, conductivities, prescribed temperatures, films
//! and heat loads into one [`fs_conduction::isoparametric`] solve, and reports the temperatures, the
//! heat through each prescribed set, film and load, and the balance of the whole part. Every card
//! the reader does not take refuses the deck by name, except those in [`NO_EFFECT`], which cannot
//! change a steady temperature field with constant conductivities.
//!
//! Abaqus has no unit system, so the answer is in the deck's own units. With constant
//! conductivities and no radiation the field does not depend on whether the temperatures are kelvin
//! or Celsius.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductionError;
use fs_conduction::isoparametric::{IsoparametricHeat, IsoparametricSolve, RulePoint};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_io::{FeBoundaryCondition, FeMechanicalCondition, FeModel, parse_abaqus_inp};
use fs_viz::vtu::{DataArray, UnstructuredGrid};

use crate::static_deck::{
    Dialect, Mesh, Overruled, elements_of, face_rule, mesh_grid, mesh_of, nodes_of, overruled_json,
    overruled_line, read_deck, split_arguments, volume_samples, write_vtu,
};
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

pub(crate) const SCHEMA: &str = "frankensim.heat-deck.v2";
pub(crate) const USAGE: &str =
    "frankensim heat-deck <deck.inp> [--vtu=<field.vtu>] [--ledger <ledger.db>]";
const UNITS: &str = "The deck's numbers are used as they stand, in its own units, since Abaqus \
                     has none of its own. With constant conductivities the field is the same \
                     whether its temperatures are kelvin or Celsius.";
const NO_CLAIM: &str = "FrankenSim's own steady solve of the deck on its elements, not the answer \
                        of the program the deck was written for. The error of the mesh is not \
                        estimated.";
const FIX: &str =
    "see `frankensim heat-deck --help`; examples/heat-deck/fin.inp is a deck it reads";

/// The local nodes of each face of a linear tetrahedron, faces 1 to 4, as the Abaqus element
/// library numbers them: 1-2-3, 1-4-2, 2-4-3 and 3-4-1.
pub(crate) const TET_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]];

/// The elements read, for a refusal.
const ELEMENTS: &str = "tetrahedra (DC3D4, DC3D10, C3D4, C3D10) and hexahedra (DC3D8, DC3D20, \
                        C3D8, C3D20, C3D20R)";

/// Nodes per element and the element's shape, for each kind read: Abaqus's heat-transfer elements
/// and the ones CalculiX uses for heat transfer.
fn heat_kind(kind: &str) -> Option<(usize, &'static str)> {
    match kind {
        "DC3D4" | "C3D4" => Some((4, "tetrahedra")),
        "DC3D10" | "C3D10" => Some((10, "tetrahedra")),
        "DC3D8" | "C3D8" => Some((8, "hexahedra")),
        "DC3D20" | "C3D20" | "C3D20R" => Some((20, "hexahedra")),
        _ => None,
    }
}

/// The residual aimed at, and the largest one taken as solved.
const SOLVE: IsoparametricSolve = IsoparametricSolve {
    goal: 1e-12,
    limit: 1e-9,
    maximum_iterations: 60_000,
};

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

/// The elements that share one heat generated per volume.
struct Generation {
    elements: usize,
    volume: f64,
    per_volume: f64,
}

/// One `*CFLUX` line: a node or a node set, and the heat put in at each of its nodes.
struct NodeHeat {
    name: String,
    nodes: usize,
    each: f64,
}

/// What the deck asked for and what the solve found.
pub(crate) struct Answer {
    mesh: Mesh,
    /// In the order of the mesh's nodes.
    pub(crate) temperature: Vec<f64>,
    /// Name, conductivity and number of elements.
    materials: Vec<(String, f64, usize)>,
    prescribed: Vec<Prescribed>,
    overruled: Vec<Overruled>,
    films: Vec<Film>,
    fluxes: Vec<Flux>,
    generation: Vec<Generation>,
    node_heats: Vec<NodeHeat>,
    generated: f64,
    prescribed_in: f64,
    flux_in: f64,
    node_in: f64,
    film_out: f64,
    /// The heat that does not balance, as a share of the largest flow.
    imbalance: f64,
    /// Iterations of the linear solve, and its recomputed relative residual.
    iterations: usize,
    residual: f64,
    /// Cards present that cannot change the field.
    ignored: Vec<(String, usize)>,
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
            "it uses what this command does not read: {}. It reads {ELEMENTS}, *SOLID SECTION, \
             an isotropic constant *CONDUCTIVITY, *BOUNDARY and *CFLUX on degree of freedom 11, \
             *FILM on faces, and *DFLUX on faces or as BF over elements",
            list.join(", ")
        ));
    }
    let card = |name: &str| deck.supported_cards.get(name).copied().unwrap_or(0);
    let (steps, steady) = (card("*STEP"), card("*HEAT TRANSFER, STEADY STATE"));
    if steps != 1 || steady != 1 || card("*STATIC") != 0 {
        return Err(format!(
            "it must hold exactly one *STEP with *HEAT TRANSFER, STEADY STATE and no *STATIC; it \
             holds {steps} *STEP, {steady} steady *HEAT TRANSFER and {} *STATIC; \
             `frankensim static-deck` reads static decks and coupled ones",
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

/// The name, conductivity and number of elements of each material, and each element's material.
fn materials(
    deck: &FeModel,
    mesh: &Mesh,
) -> Result<(Vec<(String, f64, usize)>, Vec<usize>), String> {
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
        if !(k.is_finite() && k > 0.0) {
            return Err(format!(
                "material {}: its conductivity {k} is not above zero",
                material.name
            ));
        }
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
                    used[earlier].0, used[slot].0
                ));
            }
        }
    }
    let of_element = of_element
        .iter()
        .zip(&mesh.ids)
        .map(|(slot, id)| {
            slot.ok_or_else(|| {
                format!("element {id} is in no *SOLID SECTION, so it has no material")
            })
        })
        .collect::<Result<Vec<usize>, String>>()?;
    for slot in &of_element {
        used[*slot].2 += 1;
    }
    Ok((used, of_element))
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

/// One side of the deck's elements: the element-local nodes of its face, corners first, and the
/// rule over it.
struct Side {
    slots: Vec<usize>,
    rule: Vec<RulePoint<2>>,
}

/// The sides of the mesh's elements, and which of its faces lie on its surface.
struct Faces {
    sides: Vec<Side>,
    /// Corners of a face: 3 or 4.
    corners: usize,
    /// How many elements have the face with these corners, in increasing order.
    shared: BTreeMap<[usize; 4], usize>,
}

impl Faces {
    fn new(mesh: &Mesh) -> Self {
        let (count, corners) = if mesh.shape == "hexahedra" {
            (6, 4)
        } else {
            (4, 3)
        };
        let sides = (0..count)
            .map(|side| {
                let rule = face_rule(mesh.width, side);
                let samples = rule.samples.into_iter();
                Side {
                    slots: rule.slots,
                    rule: samples
                        .map(|(shapes, derivatives, weight)| RulePoint {
                            shapes,
                            derivatives,
                            weight,
                        })
                        .collect(),
                }
            })
            .collect();
        let mut faces = Self {
            sides,
            corners,
            shared: BTreeMap::new(),
        };
        for element in 0..mesh.elements.len() {
            for side in 0..count {
                *faces
                    .shared
                    .entry(faces.key(mesh, element, side))
                    .or_insert(0) += 1;
            }
        }
        faces
    }

    fn key(&self, mesh: &Mesh, element: usize, side: usize) -> [usize; 4] {
        let mut key = [usize::MAX; 4];
        for (corner, slot) in key.iter_mut().zip(&self.sides[side].slots[..self.corners]) {
            *corner = mesh.elements[element][*slot];
        }
        key.sort_unstable();
        key
    }

    fn nodes(&self, mesh: &Mesh, (element, side): (usize, usize)) -> Vec<usize> {
        self.sides[side]
            .slots
            .iter()
            .map(|slot| mesh.elements[element][*slot])
            .collect()
    }

    /// The side that a film or flux label such as `F2` or `S2` names on an element.
    fn side(&self, mesh: &Mesh, element: usize, label: &str) -> Result<usize, String> {
        let id = mesh.ids[element];
        let side = label
            .get(1..)
            .and_then(|digits| digits.parse::<usize>().ok())
            .filter(|side| (1..=self.sides.len()).contains(side))
            .ok_or_else(|| {
                format!(
                    "element {id} has no face {label}: the faces of {} are 1 to {}",
                    mesh.shape,
                    self.sides.len()
                )
            })?
            - 1;
        if self.shared[&self.key(mesh, element, side)] > 1 {
            return Err(format!(
                "face {label} of element {id} is inside the part, not on its surface"
            ));
        }
        Ok(side)
    }
}

/// The conditions of a deck's step, by node, face and element of its mesh. A face or element given
/// the same condition twice has it once; given two different ones, the deck is refused. Of two
/// temperatures at one node the later holds, as in CalculiX: where a hot face meets a cold one,
/// FreeCAD writes the nodes of their edge in both. The heats at one node add up, as the forces of
/// `static-deck` do.
#[derive(Default)]
struct Conditions {
    /// The targets of `*BOUNDARY`, in the deck's order.
    names: Vec<String>,
    /// Temperature, and the place in `names` of the first target that gave it.
    fixed: BTreeMap<usize, (f64, usize)>,
    /// The temperature that a later line overruled.
    before: BTreeMap<usize, f64>,
    /// By element and side: coefficient and sink temperature.
    films: BTreeMap<(usize, usize), (f64, f64)>,
    /// By element and side: heat into the part per area.
    fluxes: BTreeMap<(usize, usize), f64>,
    /// By element: heat generated per volume.
    body: BTreeMap<usize, f64>,
    node_heats: Vec<NodeHeat>,
    at_nodes: BTreeMap<usize, f64>,
}

fn conditions(deck: &FeModel, mesh: &Mesh, faces: &Faces) -> Result<Conditions, String> {
    let mut out = Conditions::default();
    for condition in &deck.boundary_conditions {
        match condition {
            FeBoundaryCondition::PrescribedTemperature {
                set_name,
                temperature_k,
            } => {
                let name = match out.names.iter().position(|name| name == set_name) {
                    Some(name) => name,
                    None => {
                        out.names.push(set_name.clone());
                        out.names.len() - 1
                    }
                };
                for node in nodes_of(deck, mesh, "*BOUNDARY", set_name)? {
                    let held = out.fixed.entry(node).or_insert((*temperature_k, name));
                    if held.0 != *temperature_k {
                        out.before.insert(node, held.0);
                        *held = (*temperature_k, name);
                    }
                }
            }
            FeBoundaryCondition::ConvectiveFilm {
                set_name,
                face,
                h_coeff,
                ambient_k,
            } => {
                for element in elements_of(deck, mesh, "*FILM", set_name)? {
                    let place = (element, faces.side(mesh, element, face)?);
                    once(&mut out.films, place, (*h_coeff, *ambient_k), || {
                        format!(
                            "face {face} of element {} has two different films",
                            mesh.ids[element]
                        )
                    })?;
                }
            }
            FeBoundaryCondition::SurfaceFlux {
                set_name,
                face,
                flux_w_m2,
            } => {
                for element in elements_of(deck, mesh, "*DFLUX", set_name)? {
                    let place = (element, faces.side(mesh, element, face)?);
                    once(&mut out.fluxes, place, *flux_w_m2, || {
                        format!(
                            "face {face} of element {} has two different fluxes",
                            mesh.ids[element]
                        )
                    })?;
                }
            }
            FeBoundaryCondition::BodyFlux {
                set_name,
                flux_w_m3,
            } => {
                for element in elements_of(deck, mesh, "*DFLUX", set_name)? {
                    once(&mut out.body, element, *flux_w_m3, || {
                        format!(
                            "element {} has two different body fluxes",
                            mesh.ids[element]
                        )
                    })?;
                }
            }
            FeBoundaryCondition::ConcentratedFlux { set_name, flux_w } => {
                let nodes = nodes_of(deck, mesh, "*CFLUX", set_name)?;
                out.node_heats.push(NodeHeat {
                    name: set_name.clone(),
                    nodes: nodes.len(),
                    each: *flux_w,
                });
                for node in nodes {
                    *out.at_nodes.entry(node).or_insert(0.0) += flux_w;
                }
            }
        }
    }
    Ok(out)
}

/// What the terminal says when the solve refuses the deck.
fn unsolved(error: &ConductionError, mesh: &Mesh) -> String {
    match error {
        ConductionError::DegenerateElement { element, .. } => format!(
            "element {} is flat or turned inside out near one of its nodes",
            mesh.ids[*element]
        ),
        ConductionError::SingularPureNeumann => {
            "its steady temperature could not be found: a connected piece of it has neither a \
             prescribed temperature nor a film, so nothing sets how warm it is"
                .to_owned()
        }
        other => format!("its steady temperature could not be found: {other}"),
    }
}

fn solve_deck(deck_text: &str) -> Result<Answer, String> {
    let deck = parse_abaqus_inp(deck_text)
        .map_err(|error| format!("it cannot be read: {error}"))?
        .0
        .into_inner();
    let ignored = census(&deck)?;
    Ok(Answer {
        ignored,
        ..solve(&deck)?
    })
}

/// The steady temperatures of a deck whose cards the caller has looked at: the heat half of a
/// coupled step ([`crate::static_deck`]), or all of a heat deck.
pub(crate) fn solve(deck: &FeModel) -> Result<Answer, String> {
    let mesh = mesh_of(deck, ELEMENTS, heat_kind)?;
    let (materials, of_element) = materials(deck, &mesh)?;
    let faces = Faces::new(&mesh);
    let given = conditions(deck, &mesh, &faces)?;
    let rule: Vec<RulePoint<3>> = volume_samples(mesh.width)
        .into_iter()
        .map(|(shapes, derivatives, weight)| RulePoint {
            shapes,
            derivatives,
            weight,
        })
        .collect();
    let (heat, volumes, solution) = with_cx(|cx| {
        let mut heat = IsoparametricHeat::new(mesh.positions.clone())?;
        let mut volumes = Vec::with_capacity(mesh.elements.len());
        for (element, nodes) in mesh.elements.iter().enumerate() {
            let k = materials[of_element[element]].1;
            let generation = given.body.get(&element).copied().unwrap_or(0.0);
            volumes.push(heat.element(cx, element, nodes, &rule, k, generation)?);
        }
        for (place, (h, sink)) in &given.films {
            let rule = &faces.sides[place.1].rule;
            heat.film(&faces.nodes(&mesh, *place), rule, *h, *sink)?;
        }
        for (place, into) in &given.fluxes {
            let rule = &faces.sides[place.1].rule;
            heat.flux(&faces.nodes(&mesh, *place), rule, *into)?;
        }
        for (node, into) in &given.at_nodes {
            heat.node_heat(*node, *into)?;
        }
        let fixed = given
            .fixed
            .iter()
            .map(|(node, (temperature, _))| (*node, *temperature))
            .collect();
        let solution = heat.solve(cx, &fixed, SOLVE)?;
        Ok((heat, volumes, solution))
    })
    .map_err(|error| unsolved(&error, &mesh))?;

    let mut prescribed: Vec<Prescribed> = given
        .names
        .iter()
        .map(|name| Prescribed {
            name: name.clone(),
            nodes: 0,
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
            heat_in: 0.0,
        })
        .collect();
    for (node, (value, name)) in &given.fixed {
        let row = &mut prescribed[*name];
        row.nodes += 1;
        row.low = row.low.min(*value);
        row.high = row.high.max(*value);
        row.heat_in += solution.heat_in[*node];
    }
    prescribed.retain(|row| row.nodes > 0);
    let overruled = (given.before.iter())
        .map(|(node, earlier)| Overruled {
            node: mesh.nodes[*node],
            what: "temperature",
            earlier: *earlier,
            held: given.fixed[node].0,
        })
        .filter(|row| row.earlier != row.held)
        .collect();
    // One row for the faces, or the elements, that share a condition.
    let over = |place: (usize, usize)| {
        heat.over(
            &faces.nodes(&mesh, place),
            &faces.sides[place.1].rule,
            &solution.temperature,
        )
        .map_err(|error| unsolved(&error, &mesh))
    };
    let mut films: BTreeMap<(u64, u64), Film> = BTreeMap::new();
    for (place, (h, sink)) in &given.films {
        let face = over(*place)?;
        let row = films.entry((h.to_bits(), sink.to_bits())).or_insert(Film {
            faces: 0,
            area: 0.0,
            h: *h,
            sink: *sink,
            wall: 0.0,
            heat_out: 0.0,
        });
        row.faces += 1;
        row.area += face.area;
        row.wall += face.field;
    }
    let films: Vec<Film> = films
        .into_values()
        .map(|row| Film {
            wall: row.wall / row.area,
            heat_out: row.h * (row.wall - row.sink * row.area),
            ..row
        })
        .collect();
    let mut fluxes: BTreeMap<u64, Flux> = BTreeMap::new();
    for (place, into) in &given.fluxes {
        let face = over(*place)?;
        let row = fluxes.entry(into.to_bits()).or_insert(Flux {
            faces: 0,
            area: 0.0,
            into: *into,
        });
        row.faces += 1;
        row.area += face.area;
    }
    let fluxes: Vec<Flux> = fluxes.into_values().collect();
    let mut generation: BTreeMap<u64, Generation> = BTreeMap::new();
    for (element, per_volume) in &given.body {
        let row = generation
            .entry(per_volume.to_bits())
            .or_insert(Generation {
                elements: 0,
                volume: 0.0,
                per_volume: *per_volume,
            });
        row.elements += 1;
        row.volume += volumes[*element];
    }
    let generation: Vec<Generation> = generation.into_values().collect();

    let heats = |rows: &mut dyn Iterator<Item = f64>| {
        rows.fold((0.0, 0.0_f64), |(sum, largest), heat| {
            (sum + heat, largest.max(heat.abs()))
        })
    };
    let (generated, a) = heats(&mut generation.iter().map(|row| row.per_volume * row.volume));
    let (prescribed_in, b) = heats(&mut prescribed.iter().map(|row| row.heat_in));
    let (flux_in, c) = heats(&mut fluxes.iter().map(|row| row.into * row.area));
    let (node_in, d) = heats(&mut (given.node_heats.iter()).map(|row| row.each * row.nodes as f64));
    let (film_out, e) = heats(&mut films.iter().map(|row| row.heat_out));
    // Against the largest single flow. Where prescribed sets carry all the heat, in at one and out
    // at another, their sum is a rounding residue and no measure.
    let largest = [a, b, c, d, e].into_iter().fold(0.0, f64::max);
    let closure = generated + prescribed_in + flux_in + node_in - film_out;
    Ok(Answer {
        mesh,
        temperature: solution.temperature,
        materials,
        prescribed,
        overruled,
        films,
        fluxes,
        generation,
        node_heats: given.node_heats,
        generated,
        prescribed_in,
        flux_in,
        node_in,
        film_out,
        imbalance: if largest > 0.0 {
            closure.abs() / largest
        } else {
            0.0
        },
        iterations: solution.iterations,
        residual: solution.residual,
        ignored: Vec::new(),
    })
}

/// The coldest and the hottest node: deck number and temperature.
fn extremes(answer: &Answer) -> ((u64, f64), (u64, f64)) {
    let mut low = (answer.mesh.nodes[0], answer.temperature[0]);
    let mut high = low;
    for (node, value) in answer.mesh.nodes.iter().zip(&answer.temperature) {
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

/// The JSON document the ledger keeps, which a coupled step's document holds as its `heat`.
pub(crate) fn document(deck: &str, answer: &Answer) -> String {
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
        answer.mesh.nodes.len(),
        answer.mesh.elements.len()
    );
    push_json_string(&mut out, &answer.mesh.kind);
    let _ = write!(out, ":{}}},\"materials\":[", answer.mesh.elements.len());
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
    out.push_str("],\"body_fluxes\":[");
    for (index, row) in answer.generation.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"elements\":{},\"volume\":{},\"per_volume\":{},\"heat_in\":{}}}",
            row.elements,
            row.volume,
            row.per_volume,
            row.per_volume * row.volume
        );
    }
    out.push_str("],\"node_heats\":[");
    for (index, row) in answer.node_heats.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        push_json_string(&mut out, "name");
        out.push(':');
        push_json_string(&mut out, &row.name);
        let _ = write!(
            out,
            ",\"nodes\":{},\"into_each\":{},\"heat_in\":{}}}",
            row.nodes,
            row.each,
            row.each * row.nodes as f64
        );
    }
    let _ = write!(
        out,
        "],\"balance\":{{\"generated\":{},\"in_through_prescribed\":{},\
         \"in_through_fluxes\":{},\"in_at_nodes\":{},\"out_through_films\":{},\
         \"imbalance_share\":{}}},\"solver\":{{\"iterations\":{},\"residual\":{},\
         \"residual_threshold\":{}}},\"no_effect\":[",
        answer.generated,
        answer.prescribed_in,
        answer.flux_in,
        answer.node_in,
        answer.film_out,
        answer.imbalance,
        answer.iterations,
        answer.residual,
        SOLVE.limit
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
    out.push(']');
    overruled_json(&mut out, &answer.overruled);
    out.push_str(",\"temperatures\":[");
    for (index, (node, value)) in answer
        .mesh
        .nodes
        .iter()
        .zip(&answer.temperature)
        .enumerate()
    {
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
    let _ = writeln!(
        out,
        "Steady heat in {deck}, solved by FrankenSim on its {} nodes and {} {} {}",
        answer.mesh.nodes.len(),
        answer.mesh.elements.len(),
        answer.mesh.kind,
        answer.mesh.shape
    );
    rows(&mut out, answer);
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

/// The lines on the temperatures and the heat, which a coupled step shows too.
pub(crate) fn rows(out: &mut String, answer: &Answer) {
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
    overruled_line(out, &answer.overruled);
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
    for row in &answer.generation {
        let _ = writeln!(
            out,
            "  generated in {} elements (volume {:.6}): {} per volume, {:.6} in all",
            row.elements,
            row.volume,
            row.per_volume,
            row.per_volume * row.volume
        );
    }
    for row in &answer.node_heats {
        let _ = writeln!(
            out,
            "  heat {} at each of the {} nodes of {}: {:.6} in",
            row.each,
            row.nodes,
            row.name,
            row.each * row.nodes as f64
        );
    }
    let _ = writeln!(
        out,
        "  the heat in and out of the part agree to {:.1e} of the largest flow",
        answer.imbalance
    );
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
        let mut grid = mesh_grid(&self.mesh.positions, &self.mesh.elements, &self.mesh.ids)?;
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
                        // Half of the paths turn the other way; Abaqus wants all of them alike.
                        if (path[1] + 3 - path[0]) % 3 == 2 {
                            tet.swap(1, 2);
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
        (answer.mesh.nodes)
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
        assert_eq!(
            (answer.mesh.nodes.len(), answer.mesh.elements.len()),
            (27, 48)
        );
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
            why.contains("`frankensim static-deck` reads static decks and coupled ones"),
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
        close(answer.flux_in, 50.0, 1e-9, "flux into the part");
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

    /// The elements of an `n`-cell cube as points of a grid of `2n + 1` points a side: hexahedra one
    /// per cell, tetrahedra six.
    fn grid_elements(kind: &str, n: usize) -> Vec<Vec<[usize; 3]>> {
        let halfway = |a: [usize; 3], b: [usize; 3]| [0, 1, 2].map(|c| usize::midpoint(a[c], b[c]));
        let (width, shape) = heat_kind(kind).expect("a kind that is read");
        if shape == "tetrahedra" {
            return kuhn(n)
                .iter()
                .map(|tet| {
                    let mut points: Vec<[usize; 3]> =
                        tet.iter().map(|p| p.map(|c| 2 * c)).collect();
                    if width == 10 {
                        for (a, b) in [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)] {
                            points.push(halfway(points[a], points[b]));
                        }
                    }
                    points
                })
                .collect();
        }
        // The corners anticlockwise at the bottom and at the top, then the middles of the bottom
        // edges, of the top edges and of the upright ones.
        let corner = |k: usize| [[0, 0], [2, 0], [2, 2], [0, 2]][k % 4];
        (0..n * n * n)
            .map(|cell| {
                let low = [cell % n, cell / n % n, cell / (n * n)].map(|c| 2 * c);
                let mut points: Vec<[usize; 3]> = (0..8)
                    .map(|k| [corner(k)[0], corner(k)[1], 2 * (k / 4)])
                    .map(|p| [0, 1, 2].map(|c| low[c] + p[c]))
                    .collect();
                for (first, step) in [(0, 1), (4, 1), (0, 4)] {
                    for k in 0..if width == 20 { 4 } else { 0 } {
                        let other = if step == 1 { (k + 1) % 4 } else { k + 4 };
                        points.push(halfway(points[first + k], points[first + other]));
                    }
                }
                points
            })
            .collect()
    }

    /// The deck of a unit cube of `n`³ cells in elements of `kind`, its nodes moved by `place`,
    /// with element set ALL of conductivity `k`, node set SKIN on the whole surface and X0 on
    /// x = 0. A line of `step` that begins with `{F}` or `{S}` is written once for each face on
    /// x = 1, with the element's number and that letter and the face's number in front.
    fn cube_of(
        kind: &str,
        n: usize,
        k: f64,
        place: impl Fn([f64; 3]) -> [f64; 3],
        step: &str,
    ) -> String {
        let elements = grid_elements(kind, n);
        let number = |p: [usize; 3]| 1 + p[0] + (2 * n + 1) * (p[1] + (2 * n + 1) * p[2]);
        let points: BTreeMap<usize, [usize; 3]> = elements
            .iter()
            .flatten()
            .map(|p| (number(*p), *p))
            .collect();
        let mut deck = String::from("*NODE\n");
        let (mut skin, mut x0) = (String::new(), String::new());
        for (id, p) in &points {
            let [x, y, z] = place(p.map(|c| c as f64 / (2 * n) as f64));
            let _ = writeln!(deck, "{id}, {x:?}, {y:?}, {z:?}");
            if p.iter().any(|c| *c == 0 || *c == 2 * n) {
                let _ = writeln!(skin, "{id},");
            }
            if p[0] == 0 {
                let _ = writeln!(x0, "{id},");
            }
        }
        let _ = writeln!(deck, "*ELEMENT, TYPE={kind}, ELSET=ALL");
        for (at, element) in elements.iter().enumerate() {
            let mut line = (at + 1).to_string();
            for (slot, p) in element.iter().enumerate() {
                // A line holds 16 numbers at most.
                line.push_str(if slot == 15 { ",\n" } else { ", " });
                line.push_str(&number(*p).to_string());
            }
            let _ = writeln!(deck, "{line}");
        }
        let (width, shape) = heat_kind(kind).expect("a kind that is read");
        let sides = if shape == "hexahedra" { 6 } else { 4 };
        let mut far_end = Vec::new();
        for (at, element) in elements.iter().enumerate() {
            for side in 0..sides {
                let slots = face_rule(width, side).slots;
                if slots.iter().all(|slot| element[*slot][0] == 2 * n) {
                    far_end.push((at + 1, side + 1));
                }
            }
        }
        let mut lines = String::new();
        for line in step.lines() {
            if let Some((letter, rest)) =
                line.strip_prefix('{').and_then(|line| line.split_once('}'))
            {
                for (element, side) in &far_end {
                    let _ = writeln!(lines, "{element}, {letter}{side}{rest}");
                }
            } else {
                let _ = writeln!(lines, "{line}");
            }
        }
        let _ = write!(
            deck,
            "*NSET, NSET=SKIN\n{skin}*NSET, NSET=X0\n{x0}*MATERIAL, NAME=M\n*CONDUCTIVITY\n{k:?}\n\
             *SOLID SECTION, ELSET=ALL, MATERIAL=M\n*STEP\n*HEAT TRANSFER, STEADY STATE\n{lines}\
             *END STEP\n"
        );
        deck
    }

    /// The same deck with every node of its surface held at `exact` of where it is.
    fn held_on_the_skin(
        kind: &str,
        place: impl Fn([f64; 3]) -> [f64; 3] + Copy,
        step: &str,
        exact: impl Fn([f64; 3]) -> f64,
    ) -> String {
        let free = cube_of(kind, 2, 2.0, place, "");
        let model = parse_abaqus_inp(&free).expect("the deck").0.into_inner();
        let at: BTreeMap<u64, [f64; 3]> = model.nodes.iter().map(|n| (n.id, n.coords)).collect();
        let mut step = format!("{step}*BOUNDARY\n");
        for node in &model.node_sets["SKIN"] {
            let _ = writeln!(step, "{node}, 11, 11, {:?}", exact(at[node]));
        }
        cube_of(kind, 2, 2.0, place, &step)
    }

    const KINDS: [&str; 5] = ["DC3D4", "DC3D10", "DC3D8", "DC3D20", "C3D20R"];

    /// G0, patch test: with the surface held at a linear field the inside has it too, on every
    /// kind of element, on a straight cube and on a bent one. Where edges are curved this holds
    /// only if the rule integrates the gradients exactly.
    #[test]
    fn a_linear_field_is_exact_on_every_kind_of_element() {
        let exact = |[x, y, z]: [f64; 3]| 300.0 + 20.0 * x - 7.0 * y + 11.0 * z;
        let bent = |[x, y, z]: [f64; 3]| {
            [
                x + 0.06 * y * (1.0 - z) + 0.05 * z * z,
                y + 0.08 * x * x,
                z + 0.05 * x * y,
            ]
        };
        for kind in KINDS {
            for deck in [
                held_on_the_skin(kind, |p| p, "", exact),
                held_on_the_skin(kind, bent, "", exact),
            ] {
                let answer = answer(&deck);
                let held = answer.prescribed.iter().map(|row| row.nodes).sum::<usize>();
                assert!(held < answer.mesh.nodes.len(), "{kind}: nothing to solve");
                for (position, value) in answer.mesh.positions.iter().zip(&answer.temperature) {
                    close(*value, exact(*position), 1e-8, kind);
                }
                assert!(answer.imbalance < 1e-9, "{kind}: {}", answer.imbalance);
            }
        }
    }

    /// G1: heat generated evenly makes a field of degree two, which the elements with nodes on
    /// their edges hold exactly: T = x² + 2y² - xy + 3z has k ∇²T = 12 with k = 2, so 12 per volume
    /// is taken out.
    #[test]
    fn a_quadratic_field_is_exact_on_quadratic_elements() {
        let exact = |[x, y, z]: [f64; 3]| x * x + 2.0 * y * y - x * y + 3.0 * z;
        for kind in ["DC3D10", "DC3D20", "C3D20R"] {
            let deck = held_on_the_skin(kind, |p| p, "*DFLUX\nALL, BF, -12.\n", exact);
            let answer = answer(&deck);
            for (position, value) in answer.mesh.positions.iter().zip(&answer.temperature) {
                close(*value, exact(*position), 1e-9, kind);
            }
            close(answer.generated, -12.0, 1e-9, "heat generated");
            close(answer.prescribed_in, 12.0, 1e-7, "heat in at the surface");
        }
    }

    /// The slab of `a_film_and_a_prescribed_face_carry_the_series_heat` in every kind of element,
    /// once with the film at x = 1 and once with a flux there. Each field is a straight line, and
    /// each load finds the whole area.
    #[test]
    fn films_and_fluxes_act_on_the_faces_of_every_kind_of_element() {
        let held = "*BOUNDARY\nX0, 11, 11, 300.\n";
        let q = 100.0 / 0.6;
        for kind in KINDS {
            let solved =
                |load: &str| answer(&cube_of(kind, 2, 2.0, |p| p, &format!("{held}{load}")));
            let film = solved("*FILM\n{F}, 400., 10.\n");
            let flux = solved("*DFLUX\n{S}, 50.\n");
            for (answer, slope) in [(&film, q / 2.0), (&flux, 25.0)] {
                for (position, value) in answer.mesh.positions.iter().zip(&answer.temperature) {
                    close(*value, 300.0 + slope * position[0], 1e-8, kind);
                }
            }
            close(film.films[0].area, 1.0, 1e-12, "film area");
            close(film.films[0].wall, 300.0 + q / 2.0, 1e-8, "mean surface");
            close(film.films[0].heat_out, -q, 1e-6, "heat out of the film");
            close(flux.fluxes[0].area, 1.0, 1e-12, "flux area");
            close(flux.prescribed[0].heat_in, -50.0, 1e-6, "heat in at x = 0");
        }
    }

    /// Faces 1 to 6 of a hexahedron are 1-2-3-4, 5-8-7-6, 1-5-6-2, 2-6-7-3, 3-7-8-4 and 4-8-5-1.
    /// Here they are the flat faces of a truncated pyramid, each of another area: 1 x 2 at z = 0,
    /// 0.5 x 1 at z = 3, and four trapezoids.
    #[test]
    fn hexahedron_faces_are_numbered_as_in_abaqus() {
        let mut deck = String::from(
            "*NODE\n1, 0, 0, 0\n2, 1, 0, 0\n3, 1, 2, 0\n4, 0, 2, 0\n\
             5, 0, 0, 3\n6, 0.5, 0, 3\n7, 0.5, 1, 3\n8, 0, 1, 3\n\
             *ELEMENT, TYPE=DC3D8, ELSET=E\n1, 1, 2, 3, 4, 5, 6, 7, 8\n\
             *MATERIAL, NAME=M\n*CONDUCTIVITY\n1.\n*SOLID SECTION, ELSET=E, MATERIAL=M\n\
             *STEP\n*HEAT TRANSFER, STEADY STATE\n*FILM\n",
        );
        for face in 1..=6 {
            let _ = writeln!(deck, "1, F{face}, 300., {face}.");
        }
        deck.push_str("*END STEP\n");
        let answer = answer(&deck);
        let areas = [
            2.0,
            0.5,
            2.25,
            1.5 * 9.25_f64.sqrt(),
            0.75 * 10.0_f64.sqrt(),
            4.5,
        ];
        assert_eq!(answer.films.len(), 6);
        for (film, expected) in answer.films.iter().zip(areas) {
            close(film.area, expected, 1e-12, &format!("face {}", film.h));
        }
    }

    /// Heat at nodes, heat in one of the elements and a temperature at a single node, on a bar of
    /// two bricks with k = 2. Four heats of 12.5 at the far end are the 50 of a flux there. Of the
    /// 100 generated in the far brick, half is put at its far end, so that brick rises by 25 over
    /// the 350 between them. Two heats at one node add up.
    #[test]
    fn heat_at_nodes_and_in_some_elements_is_read() {
        let bar = |step: &str| {
            let mut deck = String::from("*NODE\n");
            for i in 0..3 {
                for (corner, [y, z]) in [[0, 0], [1, 0], [1, 1], [0, 1]].iter().enumerate() {
                    let _ = writeln!(deck, "{}, {i}, {y}, {z}", 4 * i + corner + 1);
                }
            }
            let _ = write!(
                deck,
                "*ELEMENT, TYPE=C3D8, ELSET=ALL\n1, 1, 2, 3, 4, 5, 6, 7, 8\n\
                 2, 5, 6, 7, 8, 9, 10, 11, 12\n*NSET, NSET=FAR\n9, 10, 11, 12\n\
                 *NSET, NSET=NEAR\n1, 2, 3, 4\n*MATERIAL, NAME=M\n*CONDUCTIVITY\n2.\n\
                 *SOLID SECTION, ELSET=ALL, MATERIAL=M\n*STEP\n*HEAT TRANSFER, STEADY STATE\n\
                 {step}*END STEP\n"
            );
            deck
        };
        let held = "*BOUNDARY\nNEAR, 11, 11, 300.\n";
        let at_nodes = answer(&bar(&format!("{held}*CFLUX\nFAR, 11, 12.5\n")));
        for (position, value) in at_nodes.mesh.positions.iter().zip(&at_nodes.temperature) {
            close(*value, 300.0 + 25.0 * position[0], 1e-9, "heats at nodes");
        }
        close(at_nodes.node_in, 50.0, 1e-12, "heat put in at nodes");
        close(at_nodes.prescribed[0].heat_in, -50.0, 1e-9, "heat at x = 0");
        let said = display("bar.inp", &at_nodes);
        assert!(
            said.contains("heat 12.5 at each of the 4 nodes of FAR: 50.000000 in"),
            "{said}"
        );
        let twice = answer(&bar(&format!("{held}*CFLUX\nFAR, 11, 5.\nFAR, 11, 7.5\n")));
        assert_eq!(twice.temperature, at_nodes.temperature);

        // Node 9 is in two lines, as the nodes of an edge between a hot and a cold face are. The
        // later one holds it, and the heat into it counts once.
        let hot = "*BOUNDARY\nFAR, 11, 11, 350.\n9, 11, 11, 320.\n";
        let later = answer(&bar(&format!("{held}{hot}")));
        let once = "*BOUNDARY\n10, 11, 11, 350.\n11, 11, 11, 350.\n12, 11, 11, 350.\n\
                    9, 11, 11, 320.\n";
        let once = answer(&bar(&format!("{held}{once}")));
        assert_eq!(later.temperature, once.temperature);
        assert_eq!(later.temperature[8], 320.0);
        close(later.prescribed_in, 0.0, 1e-9, "the heat in and out");
        assert!(once.overruled.is_empty());
        assert!(
            display("bar.inp", &later).contains("the temperature of node 9 is 320, not 350\n"),
            "{}",
            display("bar.inp", &later)
        );
        assert!(document("bar.inp", &later).contains(
            "\"overruled\":[{\"node\":9,\"what\":\"temperature\",\"earlier\":350,\"held\":320}]"
        ));

        let half = answer(&bar(&format!("{held}*DFLUX\n2, BF, 100.\n")));
        close(half.temperature[4], 350.0, 1e-9, "between the bricks");
        close(half.temperature[8], 375.0, 1e-9, "at the far end");
        let [heated] = &half.generation[..] else {
            panic!("one heated group")
        };
        assert_eq!(heated.elements, 1);
        close(heated.volume, 1.0, 1e-12, "heated volume");
        close(half.prescribed[0].heat_in, -100.0, 1e-9, "heat at x = 0");

        let level = answer(&bar("*BOUNDARY\n7, 11, 11, 300.\n"));
        for value in &level.temperature {
            close(*value, 300.0, 1e-9, "one node sets the level");
        }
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
                "element 1 has 4 nodes; a DC3D8 has 8",
            ),
            (
                slab.replace("TYPE=DC3D4", "TYPE=DC3D6"),
                "only tetrahedra (DC3D4, DC3D10, C3D4, C3D10)",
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
                cube(2, 1.0, 2.0, &format!("{held}*FILM\n1, F5, 20., 5.\n")),
                "the faces of tetrahedra are 1 to 4",
            ),
            (
                slab.replace("*SOLID SECTION, ELSET=ALL, MATERIAL=M\n", ""),
                "is in no *SOLID SECTION",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*CFLUX\n999, 11, 5.\n")),
                "*CFLUX 999 names node 999, which no element uses",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*TEMPERATURE\nX0, 300.\n")),
                "which a heat-transfer step solves for",
            ),
            (
                cube(
                    2,
                    1.0,
                    2.0,
                    &format!("{held}*DFLUX\nALL, BF, 5.\n1, BF, 6.\n"),
                ),
                "element 1 has two different body fluxes",
            ),
            (
                slab.replace("*CONDUCTIVITY\n2", "*CONDUCTIVITY\n-2"),
                "material M: its conductivity -2 is not above zero",
            ),
            (
                cube(2, 1.0, 2.0, &format!("{held}*RADIATE\n1, R1, 20., 0.8\n")),
                "*RADIATE (1)",
            ),
            (
                cube(2, 1.0, 2.0, "*DFLUX\nALL, BF, 5.\n"),
                "neither a prescribed temperature nor a film",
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
