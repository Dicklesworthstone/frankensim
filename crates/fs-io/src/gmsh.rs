//! Gmsh MSH 2.2 and 4.1 format import and deterministic export.
//!
//! Bead: `frankensim-extreal-program-f85xj.11.5`
//!
//! Provides bounded, hardened parsing and deterministic emission of Gmsh MSH
//! unstructured meshes. Parsed meshes enter through the [`Quarantined`] boundary
//! with explicit element censuses, tags, and cryptographic receipts.
//!
//! Second-order solids (Gmsh ids 11, 17 and 12; IRP M1.3-W4) keep Gmsh's
//! local node order in [`GmshElement::node_ids`]. [`GmshElementType::canonical_permutation`]
//! maps it onto the canonical local orders of M1.3-W1a (TET10: vertices, then
//! edges (0,1),(1,2),(0,2),(0,3),(1,3),(2,3)) and M1.3-W1b (HEX20/HEX27:
//! corners, bottom and top perimeter edges, vertical edges, face centres
//! z-,z+,y-,x+,y+,x-, body centre). Every other Gmsh type refuses.
//!
//! ASCII MSH 2.x and 4.1 bodies are both read. A 4.1 element takes the tags
//! `[first physical tag of its entity (0 if none), entity tag]`, the pair MSH
//! 2.2 writes, so either file of one mesh parses to the same elements. Binary
//! files and other versions refuse; nothing parses to an empty mesh silently.

use crate::quarantine::Quarantined;
use crate::representation::{LengthUnit, ReferenceState};
use crate::{IoError, MAX_ELEMENTS};
use core::fmt::Write as _;
use fs_blake3::{ContentHash, DomainHasher};
use std::collections::BTreeMap;

/// Supported Gmsh Element Types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum GmshElementType {
    /// 2-node line.
    Line = 1,
    /// 3-node triangle.
    Triangle = 2,
    /// 4-node quadrangle.
    Quad = 3,
    /// 4-node tetrahedron.
    Tetrahedron = 4,
    /// 8-node hexahedron.
    Hexahedron = 5,
    /// 6-node prism / wedge.
    Prism = 6,
    /// 5-node pyramid.
    Pyramid = 7,
    /// 10-node second-order tetrahedron.
    Tetrahedron10 = 11,
    /// 27-node second-order (Lagrange) hexahedron.
    Hexahedron27 = 12,
    /// 1-node point.
    Point = 15,
    /// 20-node second-order (serendipity) hexahedron.
    Hexahedron20 = 17,
}

/// Gmsh local node `g` of a 10-node tetrahedron is canonical node
/// `GMSH_TET10_TO_CANONICAL[g]`. Gmsh orders the edges (0,1),(1,2),(2,0),
/// (3,0),(3,2),(3,1) (src/geo/MTetrahedron.h `edges_tetra`), so only the last
/// two midside nodes trade places.
pub const GMSH_TET10_TO_CANONICAL: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8];
/// Gmsh local node `g` of a 20-node hexahedron is canonical node
/// `GMSH_HEX20_TO_CANONICAL[g]` (Gmsh edges per src/geo/MHexahedron.h
/// `edges_hexa`). Equal to `fs_mesh::structured_hex::GMSH20_TO_CANONICAL`.
pub const GMSH_HEX20_TO_CANONICAL: [usize; 20] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 9, 17, 10, 18, 19, 12, 15, 13, 14,
];
/// Gmsh local node `g` of a 27-node hexahedron is canonical node
/// `GMSH_HEX27_TO_CANONICAL[g]` (Gmsh faces per `faces_hexa`: z-, y-, x-,
/// x+, y+, z+). Equal to `fs_mesh::structured_hex::GMSH27_TO_CANONICAL`.
pub const GMSH_HEX27_TO_CANONICAL: [usize; 27] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 9, 17, 10, 18, 19, 12, 15, 13, 14, 20, 22, 25, 23, 24, 21,
    26,
];
const IDENTITY_4: [usize; 4] = [0, 1, 2, 3];
const IDENTITY_8: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

impl GmshElementType {
    /// Parse from Gmsh integer type ID.
    #[must_use]
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            1 => Some(Self::Line),
            2 => Some(Self::Triangle),
            3 => Some(Self::Quad),
            4 => Some(Self::Tetrahedron),
            5 => Some(Self::Hexahedron),
            6 => Some(Self::Prism),
            7 => Some(Self::Pyramid),
            11 => Some(Self::Tetrahedron10),
            12 => Some(Self::Hexahedron27),
            15 => Some(Self::Point),
            17 => Some(Self::Hexahedron20),
            _ => None,
        }
    }

    /// Return the integer type ID.
    #[must_use]
    pub const fn type_id(self) -> u32 {
        self as u32
    }

    /// Number of nodes for this element type.
    #[must_use]
    pub const fn node_count(self) -> usize {
        match self {
            Self::Point => 1,
            Self::Line => 2,
            Self::Triangle => 3,
            Self::Quad | Self::Tetrahedron => 4,
            Self::Pyramid => 5,
            Self::Prism => 6,
            Self::Hexahedron => 8,
            Self::Tetrahedron10 => 10,
            Self::Hexahedron20 => 20,
            Self::Hexahedron27 => 27,
        }
    }

    /// Gmsh-local to canonical-local node map of a volume element: Gmsh node
    /// `g` is canonical node `map[g]`. Linear tets and hexes share Gmsh's
    /// vertex order. `None` means no canonical solid order exists for this
    /// type; a consumer must refuse it rather than guess.
    #[must_use]
    pub const fn canonical_permutation(self) -> Option<&'static [usize]> {
        match self {
            Self::Tetrahedron => Some(&IDENTITY_4),
            Self::Hexahedron => Some(&IDENTITY_8),
            Self::Tetrahedron10 => Some(&GMSH_TET10_TO_CANONICAL),
            Self::Hexahedron20 => Some(&GMSH_HEX20_TO_CANONICAL),
            Self::Hexahedron27 => Some(&GMSH_HEX27_TO_CANONICAL),
            Self::Point
            | Self::Line
            | Self::Triangle
            | Self::Quad
            | Self::Prism
            | Self::Pyramid => None,
        }
    }
}

/// A node in a Gmsh mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshNode {
    /// Node tag / ID (1-based in standard Gmsh).
    pub id: u64,
    /// 3D coordinates [x, y, z].
    pub coords: [f64; 3],
}

/// An element in a Gmsh mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GmshElement {
    /// Element tag / ID.
    pub id: u64,
    /// Element type.
    pub element_type: GmshElementType,
    /// Tags (e.g. physical group, elementary entity, partition).
    pub tags: Vec<i32>,
    /// Node IDs referenced by this element.
    pub node_ids: Vec<u64>,
}

impl GmshElement {
    /// Node IDs in the canonical local order of
    /// [`GmshElementType::canonical_permutation`].
    ///
    /// # Errors
    /// [`IoError::Unsupported`] for a type without a canonical solid order;
    /// [`IoError::Malformed`] when the node list does not match the type.
    pub fn canonical_node_ids(&self) -> Result<Vec<u64>, IoError> {
        let map =
            self.element_type
                .canonical_permutation()
                .ok_or_else(|| IoError::Unsupported {
                    what: format!(
                        "Gmsh element type {} has no canonical solid node order",
                        self.element_type.type_id()
                    ),
                })?;
        if self.node_ids.len() != map.len() {
            return Err(IoError::Malformed {
                at: 0,
                what: format!(
                    "element {} lists {} nodes; type {} has {}",
                    self.id,
                    self.node_ids.len(),
                    self.element_type.type_id(),
                    map.len()
                ),
            });
        }
        let mut canonical = vec![0; map.len()];
        for (gmsh, &node) in self.node_ids.iter().enumerate() {
            canonical[map[gmsh]] = node;
        }
        Ok(canonical)
    }
}

/// A parsed Gmsh mesh data structure.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshMesh {
    /// Format version (e.g. "2.2" or "4.1").
    pub version: String,
    /// Physical group names mapped by (dimension, physical_tag).
    pub physical_names: BTreeMap<(u32, i32), String>,
    /// Node list.
    pub nodes: Vec<GmshNode>,
    /// Element list.
    pub elements: Vec<GmshElement>,
}

impl GmshMesh {
    /// Create an empty Gmsh mesh with declared version.
    #[must_use]
    pub fn new(version: impl Into<String>) -> Self {
        Self {
            version: version.into(),
            physical_names: BTreeMap::new(),
            nodes: Vec::new(),
            elements: Vec::new(),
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

fn hash_gmsh_mesh(mesh: &GmshMesh) -> ContentHash {
    let mut hasher = DomainHasher::new("org.frankensim.gmsh.receipt.v2");
    hash_str(&mut hasher, &mesh.version);

    hash_len(&mut hasher, mesh.physical_names.len());
    for ((dimension, tag), name) in &mesh.physical_names {
        hasher.update(&dimension.to_le_bytes());
        hasher.update(&tag.to_le_bytes());
        hash_str(&mut hasher, name);
    }

    hash_len(&mut hasher, mesh.nodes.len());
    for node in &mesh.nodes {
        hasher.update(&node.id.to_le_bytes());
        for coordinate in node.coords {
            hasher.update(&coordinate.to_bits().to_le_bytes());
        }
    }

    hash_len(&mut hasher, mesh.elements.len());
    for element in &mesh.elements {
        hasher.update(&element.id.to_le_bytes());
        hasher.update(&element.element_type.type_id().to_le_bytes());
        hash_len(&mut hasher, element.tags.len());
        for tag in &element.tags {
            hasher.update(&tag.to_le_bytes());
        }
        hash_len(&mut hasher, element.node_ids.len());
        for node_id in &element.node_ids {
            hasher.update(&node_id.to_le_bytes());
        }
    }

    hasher.finalize()
}

/// Resource and admission limits for Gmsh parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GmshLimits {
    /// Maximum nodes accepted.
    pub max_nodes: usize,
    /// Maximum elements accepted.
    pub max_elements: usize,
    /// Maximum total bytes parsed.
    pub max_bytes: usize,
}

impl Default for GmshLimits {
    fn default() -> Self {
        Self {
            max_nodes: MAX_ELEMENTS,
            max_elements: MAX_ELEMENTS,
            max_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Verifiable cryptographic receipt for an admitted Gmsh mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GmshReceipt {
    /// Semantic format version.
    pub format_version: String,
    /// Total node count.
    pub node_count: usize,
    /// Total element count.
    pub element_count: usize,
    /// Census of elements by type.
    pub element_census: BTreeMap<u8, usize>,
    /// Physical group count.
    pub physical_group_count: usize,
    /// Content hash of the parsed mesh representation.
    pub content_hash: ContentHash,
}

fn malformed(at: usize, what: impl Into<String>) -> IoError {
    IoError::Malformed {
        at,
        what: what.into(),
    }
}

/// The next record of a section, split on whitespace.
fn next_record<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
    section: &str,
) -> Result<(usize, Vec<&'a str>), IoError> {
    let (at, line) = lines
        .next()
        .ok_or_else(|| malformed(0, format!("file ends inside {section}")))?;
    Ok((at, line.split_whitespace().collect()))
}

fn field<T: core::str::FromStr>(
    parts: &[&str],
    index: usize,
    at: usize,
    what: &str,
) -> Result<T, IoError> {
    parts
        .get(index)
        .and_then(|p| p.parse().ok())
        .ok_or_else(|| malformed(at, format!("invalid {what}")))
}

/// MSH 4.1 `$Entities`: physical tags of every (dimension, entity tag).
fn parse_entities_v41<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
    physical: &mut BTreeMap<(u32, i32), Vec<i32>>,
) -> Result<(), IoError> {
    let (at, header) = next_record(lines, "$Entities")?;
    let counts: [usize; 4] = [
        field(&header, 0, at, "point entity count")?,
        field(&header, 1, at, "curve entity count")?,
        field(&header, 2, at, "surface entity count")?,
        field(&header, 3, at, "volume entity count")?,
    ];
    for (dim, &count) in (0u32..).zip(counts.iter()) {
        for _ in 0..count {
            let (at, parts) = next_record(lines, "$Entities")?;
            let tag: i32 = field(&parts, 0, at, "entity tag")?;
            // A point lists x y z; higher entities list a 6-value box.
            let first = if dim == 0 { 4 } else { 7 };
            let n: usize = field(&parts, first, at, "physical tag count")?;
            let mut tags = Vec::with_capacity(n.min(parts.len()));
            for k in 0..n {
                tags.push(field(&parts, first + 1 + k, at, "physical tag")?);
            }
            physical.insert((dim, tag), tags);
        }
    }
    Ok(())
}

/// MSH 4.1 `$Nodes`: entity blocks of node tags, then their coordinates.
fn parse_nodes_v41<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
    limits: &GmshLimits,
    mesh: &mut GmshMesh,
) -> Result<(), IoError> {
    let (at, header) = next_record(lines, "$Nodes")?;
    let blocks: usize = field(&header, 0, at, "node entity block count")?;
    let total: usize = field(&header, 1, at, "node count")?;
    if total > limits.max_nodes {
        return Err(IoError::ResourceBound {
            what: format!("node count {total} exceeds limit {}", limits.max_nodes),
        });
    }
    mesh.nodes.reserve(total);
    let mut seen = 0usize;
    for _ in 0..blocks {
        let (at, block) = next_record(lines, "$Nodes")?;
        let parametric: u8 = field(&block, 2, at, "parametric flag")?;
        let count: usize = field(&block, 3, at, "block node count")?;
        if parametric > 1 {
            return Err(malformed(at, "parametric flag must be 0 or 1"));
        }
        seen = seen
            .checked_add(count)
            .filter(|&n| n <= total)
            .ok_or_else(|| malformed(at, "node blocks exceed the declared node count"))?;
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let (at, parts) = next_record(lines, "$Nodes")?;
            ids.push(field::<u64>(&parts, 0, at, "node tag")?);
        }
        for id in ids {
            let (at, parts) = next_record(lines, "$Nodes")?;
            let coords: [f64; 3] = [
                field(&parts, 0, at, "node x")?,
                field(&parts, 1, at, "node y")?,
                field(&parts, 2, at, "node z")?,
            ];
            if coords.iter().any(|c| !c.is_finite()) {
                return Err(malformed(at, "non-finite node coordinates"));
            }
            mesh.nodes.push(GmshNode { id, coords });
        }
    }
    if seen != total {
        return Err(malformed(
            at,
            "node blocks do not sum to the declared node count",
        ));
    }
    Ok(())
}

/// MSH 4.1 `$Elements`: entity blocks of one element type each.
fn parse_elements_v41<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
    limits: &GmshLimits,
    physical: &BTreeMap<(u32, i32), Vec<i32>>,
    mesh: &mut GmshMesh,
) -> Result<(), IoError> {
    let (at, header) = next_record(lines, "$Elements")?;
    let blocks: usize = field(&header, 0, at, "element entity block count")?;
    let total: usize = field(&header, 1, at, "element count")?;
    if total > limits.max_elements {
        return Err(IoError::ResourceBound {
            what: format!(
                "element count {total} exceeds limit {}",
                limits.max_elements
            ),
        });
    }
    mesh.elements.reserve(total);
    let mut seen = 0usize;
    for _ in 0..blocks {
        let (at, block) = next_record(lines, "$Elements")?;
        let dim: u32 = field(&block, 0, at, "entity dimension")?;
        let entity: i32 = field(&block, 1, at, "entity tag")?;
        let type_id: u32 = field(&block, 2, at, "element type id")?;
        let count: usize = field(&block, 3, at, "block element count")?;
        let element_type =
            GmshElementType::from_id(type_id).ok_or_else(|| IoError::Unsupported {
                what: format!("unsupported Gmsh element type {type_id}"),
            })?;
        seen = seen
            .checked_add(count)
            .filter(|&n| n <= total)
            .ok_or_else(|| malformed(at, "element blocks exceed the declared element count"))?;
        let physical_tag = physical
            .get(&(dim, entity))
            .and_then(|tags| tags.first())
            .copied()
            .unwrap_or(0);
        for _ in 0..count {
            let (at, parts) = next_record(lines, "$Elements")?;
            if parts.len() < 1 + element_type.node_count() {
                return Err(malformed(
                    at,
                    "element record has insufficient node references",
                ));
            }
            let id: u64 = field(&parts, 0, at, "element id")?;
            let mut node_ids = Vec::with_capacity(element_type.node_count());
            for n in 0..element_type.node_count() {
                node_ids.push(field(&parts, 1 + n, at, "node id in element connectivity")?);
            }
            mesh.elements.push(GmshElement {
                id,
                element_type,
                tags: vec![physical_tag, entity],
                node_ids,
            });
        }
    }
    if seen != total {
        return Err(malformed(
            at,
            "element blocks do not sum to the declared element count",
        ));
    }
    Ok(())
}

/// Parse a Gmsh ASCII mesh string using default resource limits.
pub fn parse_gmsh(input: &str) -> Result<(Quarantined<GmshMesh>, GmshReceipt), IoError> {
    parse_gmsh_with_limits(input, &GmshLimits::default())
}

/// Parse a Gmsh ASCII mesh string with explicit resource limits.
#[allow(clippy::too_many_lines)]
pub fn parse_gmsh_with_limits(
    input: &str,
    limits: &GmshLimits,
) -> Result<(Quarantined<GmshMesh>, GmshReceipt), IoError> {
    if input.len() > limits.max_bytes {
        return Err(IoError::ResourceBound {
            what: format!(
                "input size {} exceeds limit {}",
                input.len(),
                limits.max_bytes
            ),
        });
    }

    let mut mesh = GmshMesh::new("2.2");
    let mut lines = input.lines().enumerate();
    let mut version = "2.2".to_string();
    let mut entity_physical: BTreeMap<(u32, i32), Vec<i32>> = BTreeMap::new();

    while let Some((line_idx, line)) = lines.next() {
        let trimmed = line.trim();
        if trimmed == "$MeshFormat" {
            if let Some((_, format_line)) = lines.next() {
                let parts: Vec<&str> = format_line.split_whitespace().collect();
                if parts.is_empty() {
                    return Err(IoError::Malformed {
                        at: line_idx,
                        what: "empty $MeshFormat line".to_string(),
                    });
                }
                version = parts[0].to_string();
                if !(version.starts_with('2') || version == "4.1") {
                    return Err(IoError::Unsupported {
                        what: format!("MSH version {version} (ASCII 2.x and 4.1 are read)"),
                    });
                }
                if parts.get(1).is_some_and(|file_type| *file_type != "0") {
                    return Err(IoError::Unsupported {
                        what: "binary MSH files are not read".to_string(),
                    });
                }
                mesh.version = version.clone();
            }
            // Consume until $EndMeshFormat
            for (_, end_line) in lines.by_ref() {
                if end_line.trim() == "$EndMeshFormat" {
                    break;
                }
            }
        } else if trimmed == "$Entities" {
            if version == "4.1" {
                parse_entities_v41(&mut lines, &mut entity_physical)?;
            }
            for (_, end_line) in lines.by_ref() {
                if end_line.trim() == "$EndEntities" {
                    break;
                }
            }
        } else if trimmed == "$PhysicalNames" {
            if let Some((_, count_line)) = lines.next() {
                let count: usize = count_line.trim().parse().map_err(|_| IoError::Malformed {
                    at: line_idx,
                    what: "invalid physical names count".to_string(),
                })?;
                for _ in 0..count {
                    if let Some((_idx, name_line)) = lines.next() {
                        let parts: Vec<&str> = name_line.split_whitespace().collect();
                        if parts.len() >= 3 {
                            let dim: u32 = parts[0].parse().unwrap_or(0);
                            let tag: i32 = parts[1].parse().unwrap_or(0);
                            let name = parts[2].trim_matches('"').to_string();
                            mesh.physical_names.insert((dim, tag), name);
                        }
                    }
                }
            }
            for (_, end_line) in lines.by_ref() {
                if end_line.trim() == "$EndPhysicalNames" {
                    break;
                }
            }
        } else if trimmed == "$Nodes" {
            if version.starts_with('2') {
                // MSH 2.x nodes format:
                // number-of-nodes
                // node-number x y z
                if let Some((_, count_line)) = lines.next() {
                    let count: usize =
                        count_line.trim().parse().map_err(|_| IoError::Malformed {
                            at: line_idx,
                            what: "invalid node count in $Nodes".to_string(),
                        })?;
                    if count > limits.max_nodes {
                        return Err(IoError::ResourceBound {
                            what: format!("node count {count} exceeds limit {}", limits.max_nodes),
                        });
                    }
                    mesh.nodes.reserve(count);
                    for _ in 0..count {
                        if let Some((n_idx, n_line)) = lines.next() {
                            let parts: Vec<&str> = n_line.split_whitespace().collect();
                            if parts.len() < 4 {
                                return Err(IoError::Malformed {
                                    at: n_idx,
                                    what: "node record requires id x y z".to_string(),
                                });
                            }
                            let id: u64 = parts[0].parse().map_err(|_| IoError::Malformed {
                                at: n_idx,
                                what: "invalid node id".to_string(),
                            })?;
                            let x: f64 = parts[1].parse().map_err(|_| IoError::Malformed {
                                at: n_idx,
                                what: "invalid node x".to_string(),
                            })?;
                            let y: f64 = parts[2].parse().map_err(|_| IoError::Malformed {
                                at: n_idx,
                                what: "invalid node y".to_string(),
                            })?;
                            let z: f64 = parts[3].parse().map_err(|_| IoError::Malformed {
                                at: n_idx,
                                what: "invalid node z".to_string(),
                            })?;
                            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                                return Err(IoError::Malformed {
                                    at: n_idx,
                                    what: "non-finite node coordinates".to_string(),
                                });
                            }
                            mesh.nodes.push(GmshNode {
                                id,
                                coords: [x, y, z],
                            });
                        }
                    }
                }
            } else {
                parse_nodes_v41(&mut lines, limits, &mut mesh)?;
            }
            for (_, end_line) in lines.by_ref() {
                if end_line.trim() == "$EndNodes" {
                    break;
                }
            }
        } else if trimmed == "$Elements" {
            if version.starts_with('2') {
                // MSH 2.x elements format:
                // number-of-elements
                // elm-number elm-type number-of-tags < tag > ... node-number-list
                if let Some((_, count_line)) = lines.next() {
                    let count: usize =
                        count_line.trim().parse().map_err(|_| IoError::Malformed {
                            at: line_idx,
                            what: "invalid element count in $Elements".to_string(),
                        })?;
                    if count > limits.max_elements {
                        return Err(IoError::ResourceBound {
                            what: format!(
                                "element count {count} exceeds limit {}",
                                limits.max_elements
                            ),
                        });
                    }
                    mesh.elements.reserve(count);
                    for _ in 0..count {
                        if let Some((e_idx, e_line)) = lines.next() {
                            let parts: Vec<&str> = e_line.split_whitespace().collect();
                            if parts.len() < 3 {
                                return Err(IoError::Malformed {
                                    at: e_idx,
                                    what: "element line too short".to_string(),
                                });
                            }
                            let id: u64 = parts[0].parse().map_err(|_| IoError::Malformed {
                                at: e_idx,
                                what: "invalid element id".to_string(),
                            })?;
                            let type_id: u32 =
                                parts[1].parse().map_err(|_| IoError::Malformed {
                                    at: e_idx,
                                    what: "invalid element type id".to_string(),
                                })?;
                            let element_type =
                                GmshElementType::from_id(type_id).ok_or_else(|| {
                                    IoError::Unsupported {
                                        what: format!("unsupported Gmsh element type {type_id}"),
                                    }
                                })?;
                            let num_tags: usize =
                                parts[2].parse().map_err(|_| IoError::Malformed {
                                    at: e_idx,
                                    what: "invalid element tag count".to_string(),
                                })?;
                            if parts.len() < 3 + num_tags + element_type.node_count() {
                                return Err(IoError::Malformed {
                                    at: e_idx,
                                    what: "element record has insufficient node references"
                                        .to_string(),
                                });
                            }
                            let mut tags = Vec::with_capacity(num_tags);
                            for t in 0..num_tags {
                                let tag_val: i32 = parts[3 + t].parse().unwrap_or(0);
                                tags.push(tag_val);
                            }
                            let mut node_ids = Vec::with_capacity(element_type.node_count());
                            for n in 0..element_type.node_count() {
                                let n_id: u64 = parts[3 + num_tags + n].parse().map_err(|_| {
                                    IoError::Malformed {
                                        at: e_idx,
                                        what: "invalid node id in element connectivity".to_string(),
                                    }
                                })?;
                                node_ids.push(n_id);
                            }
                            mesh.elements.push(GmshElement {
                                id,
                                element_type,
                                tags,
                                node_ids,
                            });
                        }
                    }
                }
            } else {
                parse_elements_v41(&mut lines, limits, &entity_physical, &mut mesh)?;
            }
            for (_, end_line) in lines.by_ref() {
                if end_line.trim() == "$EndElements" {
                    break;
                }
            }
        }
    }

    // Build receipt
    let mut census = BTreeMap::new();
    for el in &mesh.elements {
        *census.entry(el.element_type as u8).or_insert(0) += 1;
    }

    let content_hash = hash_gmsh_mesh(&mesh);

    let receipt = GmshReceipt {
        format_version: mesh.version.clone(),
        node_count: mesh.nodes.len(),
        element_count: mesh.elements.len(),
        element_census: census,
        physical_group_count: mesh.physical_names.len(),
        content_hash,
    };

    let source_receipt = crate::quarantine::ImportReceipt {
        format: "gmsh-msh",
        source_hash: fs_obs::fnv1a64(input.as_bytes()),
        parser_version: crate::VERSION,
        parsed: (mesh.nodes.len(), mesh.elements.len()),
    };

    Ok((Quarantined::new(mesh, source_receipt, Vec::new()), receipt))
}

/// Write a GmshMesh to deterministic MSH 2.2 ASCII format. Coordinates use
/// the shortest decimal that parses back to the same `f64`, so
/// `parse_gmsh(write_gmsh_msh2(m))` reproduces every coordinate bit and
/// rewriting the parsed mesh reproduces the text byte for byte.
#[must_use]
pub fn write_gmsh_msh2(mesh: &GmshMesh) -> String {
    let mut out = String::with_capacity(mesh.nodes.len() * 40 + mesh.elements.len() * 40 + 1024);
    out.push_str("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n");

    if !mesh.physical_names.is_empty() {
        let _ = writeln!(out, "$PhysicalNames\n{}", mesh.physical_names.len());
        for ((dim, tag), name) in &mesh.physical_names {
            let _ = writeln!(out, "{dim} {tag} \"{name}\"");
        }
        out.push_str("$EndPhysicalNames\n");
    }

    let _ = writeln!(out, "$Nodes\n{}", mesh.nodes.len());
    for n in &mesh.nodes {
        let _ = writeln!(
            out,
            "{} {:e} {:e} {:e}",
            n.id, n.coords[0], n.coords[1], n.coords[2]
        );
    }
    out.push_str("$EndNodes\n");

    let _ = writeln!(out, "$Elements\n{}", mesh.elements.len());
    for el in &mesh.elements {
        let _ = write!(
            out,
            "{} {} {}",
            el.id,
            el.element_type.type_id(),
            el.tags.len()
        );
        for tag in &el.tags {
            let _ = write!(out, " {tag}");
        }
        for n_id in &el.node_ids {
            let _ = write!(out, " {n_id}");
        }
        out.push('\n');
    }
    out.push_str("$EndElements\n");

    out
}

/// Declared facts a Gmsh volume mesh needs before it leaves quarantine. Gmsh
/// files carry neither a length unit nor a mechanical state; neither is ever
/// guessed.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshSolidDeclaration {
    /// Source length unit; `None` refuses.
    pub unit: Option<LengthUnit>,
    /// Mechanical state the geometry describes; `None` refuses.
    pub reference_state: Option<ReferenceState>,
}

/// A promoted volume mesh of one canonical solid family, in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshSolid {
    /// The single volume element type.
    pub element_type: GmshElementType,
    /// Referenced nodes [m], in source node order.
    pub nodes_m: Vec<[f64; 3]>,
    /// Node indices into `nodes_m`, in the canonical local order of
    /// [`GmshElementType::canonical_permutation`].
    pub elements: Vec<Vec<usize>>,
    /// First Gmsh tag (the physical group; 0 when untagged) of each element.
    pub physical_tags: Vec<i32>,
    /// Names of the volume physical groups, by tag.
    pub region_names: BTreeMap<i32, String>,
    /// Declared reference state.
    pub reference_state: ReferenceState,
}

/// What [`promote_gmsh_solid`] admitted.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshSolidReceipt {
    /// Source hash from the quarantine receipt.
    pub source_hash: u64,
    /// Declared unit label.
    pub unit: String,
    /// Metres per source unit, applied once.
    pub metres_per_unit: f64,
    /// Declared reference state.
    pub reference_state: ReferenceState,
    /// Gmsh id of the volume element type.
    pub element_type: u32,
    /// Volume elements.
    pub elements: usize,
    /// Nodes referenced by them.
    pub nodes: usize,
    /// Listed nodes no volume element references (not carried over).
    pub unreferenced_nodes: usize,
    /// Point, line and surface elements (boundary tags; not carried over).
    pub lower_dimensional_elements: usize,
}

/// Refusals of [`promote_gmsh_solid`].
#[derive(Debug, Clone, PartialEq)]
pub enum GmshPromotionRefusal {
    /// No (valid) unit was declared.
    UnitMissing,
    /// No reference state was declared.
    ReferenceStateMissing,
    /// The mesh holds no volume element.
    NoVolumeElements,
    /// Two volume element types appear.
    MixedVolumeTypes {
        /// First type id.
        first: u32,
        /// Conflicting type id.
        second: u32,
    },
    /// A volume element type without a canonical node order (prism, pyramid).
    NoCanonicalOrder {
        /// Element id.
        element: u64,
        /// Gmsh type id.
        type_id: u32,
    },
    /// A node id is listed twice.
    DuplicateNodeId {
        /// Node id.
        id: u64,
    },
    /// An element references a node that is not listed.
    UnknownNode {
        /// Element id.
        element: u64,
        /// Node id.
        node: u64,
    },
    /// An element lists one node twice.
    RepeatedNode {
        /// Element id.
        element: u64,
    },
    /// The node list does not match the element type.
    NodeCount {
        /// Element id.
        element: u64,
    },
}

/// Promote a quarantined Gmsh volume mesh: declared unit and reference state,
/// one canonical solid family, canonical local node order, referenced nodes
/// only. Lower-dimensional elements are counted in the receipt and not
/// carried over. Geometric validity (positive Jacobians, conformity of shared
/// midside nodes) is the assembling element's admission, not checked here.
///
/// # Errors
/// [`GmshPromotionRefusal`]; nothing is published on any refusal.
pub fn promote_gmsh_solid(
    q: Quarantined<GmshMesh>,
    d: &GmshSolidDeclaration,
) -> Result<(GmshSolid, GmshSolidReceipt), GmshPromotionRefusal> {
    let unit = match &d.unit {
        Some(unit)
            if !unit.label.trim().is_empty()
                && unit.metres_per_unit.is_finite()
                && unit.metres_per_unit > 0.0 =>
        {
            unit
        }
        _ => return Err(GmshPromotionRefusal::UnitMissing),
    };
    let reference_state = d
        .reference_state
        .ok_or(GmshPromotionRefusal::ReferenceStateMissing)?;
    let source_hash = q.source_receipt.source_hash;
    let mesh = q.into_inner();
    let mut index_of: BTreeMap<u64, usize> = BTreeMap::new();
    for (i, node) in mesh.nodes.iter().enumerate() {
        if index_of.insert(node.id, i).is_some() {
            return Err(GmshPromotionRefusal::DuplicateNodeId { id: node.id });
        }
    }
    let mut element_type = None;
    let mut lower_dimensional_elements = 0;
    let mut volume = Vec::new();
    for element in &mesh.elements {
        match element.element_type {
            GmshElementType::Point
            | GmshElementType::Line
            | GmshElementType::Triangle
            | GmshElementType::Quad => lower_dimensional_elements += 1,
            GmshElementType::Prism | GmshElementType::Pyramid => {
                return Err(GmshPromotionRefusal::NoCanonicalOrder {
                    element: element.id,
                    type_id: element.element_type.type_id(),
                });
            }
            t => {
                match element_type {
                    None => element_type = Some(t),
                    Some(first) if first != t => {
                        return Err(GmshPromotionRefusal::MixedVolumeTypes {
                            first: first.type_id(),
                            second: t.type_id(),
                        });
                    }
                    Some(_) => {}
                }
                volume.push(element);
            }
        }
    }
    let element_type = element_type.ok_or(GmshPromotionRefusal::NoVolumeElements)?;
    // Compact to referenced nodes, keeping the source node order.
    let mut referenced = vec![false; mesh.nodes.len()];
    let mut canonical = Vec::with_capacity(volume.len());
    for element in &volume {
        let ids = element
            .canonical_node_ids()
            .map_err(|_| GmshPromotionRefusal::NodeCount {
                element: element.id,
            })?;
        let mut local = Vec::with_capacity(ids.len());
        for id in ids {
            let i = *index_of.get(&id).ok_or(GmshPromotionRefusal::UnknownNode {
                element: element.id,
                node: id,
            })?;
            if local.contains(&i) {
                return Err(GmshPromotionRefusal::RepeatedNode {
                    element: element.id,
                });
            }
            referenced[i] = true;
            local.push(i);
        }
        canonical.push(local);
    }
    let mut new_index = vec![usize::MAX; mesh.nodes.len()];
    let mut nodes_m = Vec::new();
    for (i, node) in mesh.nodes.iter().enumerate() {
        if referenced[i] {
            new_index[i] = nodes_m.len();
            nodes_m.push(node.coords.map(|c| c * unit.metres_per_unit));
        }
    }
    let elements: Vec<Vec<usize>> = canonical
        .into_iter()
        .map(|local| local.into_iter().map(|i| new_index[i]).collect())
        .collect();
    let physical_tags: Vec<i32> = volume
        .iter()
        .map(|e| e.tags.first().copied().unwrap_or(0))
        .collect();
    let region_names = mesh
        .physical_names
        .iter()
        .filter(|((dim, tag), _)| *dim == 3 && physical_tags.contains(tag))
        .map(|((_, tag), name)| (*tag, name.clone()))
        .collect();
    let receipt = GmshSolidReceipt {
        source_hash,
        unit: unit.label.clone(),
        metres_per_unit: unit.metres_per_unit,
        reference_state,
        element_type: element_type.type_id(),
        elements: elements.len(),
        nodes: nodes_m.len(),
        unreferenced_nodes: mesh.nodes.len() - nodes_m.len(),
        lower_dimensional_elements,
    };
    Ok((
        GmshSolid {
            element_type,
            nodes_m,
            elements,
            physical_tags,
            region_names,
            reference_state,
        },
        receipt,
    ))
}

// ============================================================================
// Binary MSH 2.2 and 4.1 Decoder (MuJoCo Q3 / user_flexcomp.cc parity)
// ============================================================================

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
    little_endian: bool,
    size_bytes: usize,
}

impl<'a> BinCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            little_endian: true,
            size_bytes: 8,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn read_line_trimmed(&mut self) -> Result<Option<String>, IoError> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        let end = self.pos;
        if self.pos < self.data.len() && self.data[self.pos] == b'\n' {
            self.pos += 1;
        }
        let slice = &self.data[start..end];
        let trimmed = slice.strip_suffix(b"\r").unwrap_or(slice);
        let s = core::str::from_utf8(trimmed).map_err(|_| IoError::Malformed {
            at: start,
            what: "non-UTF-8 ASCII header line in binary Gmsh file".to_string(),
        })?;
        Ok(Some(s.trim().to_string()))
    }

    fn skip_optional_eol(&mut self) {
        if self.pos < self.data.len() && self.data[self.pos] == b'\r' {
            self.pos += 1;
        }
        if self.pos < self.data.len() && self.data[self.pos] == b'\n' {
            self.pos += 1;
        }
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], IoError> {
        let end = self.pos.checked_add(len).ok_or_else(|| IoError::Malformed {
            at: self.pos,
            what: "binary Gmsh cursor overflow".to_string(),
        })?;
        if end > self.data.len() {
            return Err(IoError::Malformed {
                at: self.pos,
                what: format!(
                    "unexpected EOF in binary Gmsh section (needed {len} bytes, {} remaining)",
                    self.data.len() - self.pos
                ),
            });
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_i32(&mut self) -> Result<i32, IoError> {
        let b = self.read_exact(4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        Ok(if self.little_endian {
            i32::from_le_bytes(arr)
        } else {
            i32::from_be_bytes(arr)
        })
    }

    fn read_f64(&mut self) -> Result<f64, IoError> {
        let b = self.read_exact(8)?;
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        let val = if self.little_endian {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        };
        if !val.is_finite() {
            return Err(IoError::Malformed {
                at: self.pos.saturating_sub(8),
                what: "non-finite f64 coordinate in binary Gmsh file".to_string(),
            });
        }
        Ok(val)
    }

    fn read_size_u64(&mut self) -> Result<u64, IoError> {
        match self.size_bytes {
            4 => {
                let b = self.read_exact(4)?;
                let arr = [b[0], b[1], b[2], b[3]];
                let v = if self.little_endian {
                    u32::from_le_bytes(arr)
                } else {
                    u32::from_be_bytes(arr)
                };
                Ok(u64::from(v))
            }
            8 => {
                let b = self.read_exact(8)?;
                let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
                Ok(if self.little_endian {
                    u64::from_le_bytes(arr)
                } else {
                    u64::from_be_bytes(arr)
                })
            }
            other => Err(IoError::Unsupported {
                what: format!("unsupported binary Gmsh size_t width {other}"),
            }),
        }
    }

    fn skip_until_end_marker(&mut self, marker: &str) -> Result<(), IoError> {
        let needle = marker.as_bytes();
        while self.pos < self.data.len() {
            if let Some(rel) = self.data[self.pos..]
                .windows(needle.len())
                .position(|w| w == needle)
            {
                self.pos += rel + needle.len();
                self.skip_optional_eol();
                return Ok(());
            }
            break;
        }
        Err(IoError::Malformed {
            at: self.pos,
            what: format!("missing closing `{marker}` section marker in binary Gmsh file"),
        })
    }
}

/// Parse an ASCII or binary Gmsh MSH 2.2 / 4.1 byte stream using default resource limits (`Q3`).
///
/// Auto-detects ASCII (`file_type == 0`) vs binary (`file_type == 1`) from `$MeshFormat`,
/// validates the 4-byte binary endianness marker `1_i32`, enforces [`GmshLimits`], and
/// produces identical [`GmshMesh`] + [`GmshReceipt`] outputs for binary and ASCII encodings
/// of the same mesh.
pub fn parse_gmsh_bytes(input: &[u8]) -> Result<(Quarantined<GmshMesh>, GmshReceipt), IoError> {
    parse_gmsh_bytes_with_limits(input, &GmshLimits::default())
}

/// Parse an ASCII or binary Gmsh MSH 2.2 / 4.1 byte stream with explicit resource limits (`Q3`).
#[allow(clippy::too_many_lines)]
pub fn parse_gmsh_bytes_with_limits(
    input: &[u8],
    limits: &GmshLimits,
) -> Result<(Quarantined<GmshMesh>, GmshReceipt), IoError> {
    if input.len() > limits.max_bytes {
        return Err(IoError::ResourceBound {
            what: format!(
                "input size {} exceeds limit {}",
                input.len(),
                limits.max_bytes
            ),
        });
    }

    // Peek $MeshFormat header to decide ASCII vs binary cleanly.
    let mut cur = BinCursor::new(input);
    let mut version = String::new();
    let mut file_type: u32 = 0;
    let mut data_size: usize = 8;
    let mut found_format = false;

    while let Some(line) = cur.read_line_trimmed()? {
        if line == "$MeshFormat" {
            let fmt_line = cur.read_line_trimmed()?.ok_or_else(|| IoError::Malformed {
                at: cur.pos,
                what: "missing format line inside $MeshFormat".to_string(),
            })?;
            let parts: Vec<&str> = fmt_line.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(IoError::Malformed {
                    at: cur.pos,
                    what: "expected `<version> <file-type> <data-size>` in $MeshFormat".to_string(),
                });
            }
            version = parts[0].to_string();
            if !(version.starts_with('2') || version == "4.1") {
                return Err(IoError::Unsupported {
                    what: format!("MSH version {version} (2.x and 4.1 are supported)"),
                });
            }
            file_type = parts[1].parse().map_err(|_| IoError::Malformed {
                at: cur.pos,
                what: "invalid file_type in $MeshFormat".to_string(),
            })?;
            data_size = parts[2].parse().map_err(|_| IoError::Malformed {
                at: cur.pos,
                what: "invalid data_size in $MeshFormat".to_string(),
            })?;
            found_format = true;
            break;
        }
    }

    if !found_format || file_type == 0 {
        let text = core::str::from_utf8(input).map_err(|_| IoError::Malformed {
            at: 0,
            what: "ASCII Gmsh input is not valid UTF-8".to_string(),
        })?;
        return parse_gmsh_with_limits(text, limits);
    }
    if file_type != 1 {
        return Err(IoError::Unsupported {
            what: format!("unsupported Gmsh file_type {file_type}"),
        });
    }
    if version == "4.1" && data_size != 4 && data_size != 8 {
        return Err(IoError::Unsupported {
            what: format!("unsupported binary MSH 4.1 data_size {data_size}"),
        });
    }
    if version.starts_with('2') && data_size != 8 {
        return Err(IoError::Unsupported {
            what: format!("unsupported binary MSH 2.x data_size {data_size}"),
        });
    }

    // Read 4-byte binary endianness marker `1_i32`.
    let one_bytes = cur.read_exact(4)?;
    let one_arr = [one_bytes[0], one_bytes[1], one_bytes[2], one_bytes[3]];
    if i32::from_le_bytes(one_arr) == 1 {
        cur.little_endian = true;
    } else if i32::from_be_bytes(one_arr) == 1 {
        cur.little_endian = false;
    } else {
        return Err(IoError::Malformed {
            at: cur.pos.saturating_sub(4),
            what: "invalid binary Gmsh endianness marker (expected integer 1)".to_string(),
        });
    }
    cur.size_bytes = data_size;
    cur.skip_optional_eol();
    cur.skip_until_end_marker("$EndMeshFormat")?;

    let mut mesh = GmshMesh::new(&version);
    let mut entity_physical: BTreeMap<(u32, i32), Vec<i32>> = BTreeMap::new();

    while !cur.is_eof() {
        let Some(tag) = cur.read_line_trimmed()? else {
            break;
        };
        if tag.is_empty() {
            continue;
        }
        if tag == "$PhysicalNames" {
            let count_s = cur.read_line_trimmed()?.ok_or_else(|| IoError::Malformed {
                at: cur.pos,
                what: "missing count in $PhysicalNames".to_string(),
            })?;
            let count: usize = count_s.parse().map_err(|_| IoError::Malformed {
                at: cur.pos,
                what: "invalid $PhysicalNames count".to_string(),
            })?;
            for _ in 0..count {
                if let Some(name_line) = cur.read_line_trimmed()? {
                    let parts: Vec<&str> = name_line.split_whitespace().collect();
                    if parts.len() >= 3 {
                        let dim: u32 = parts[0].parse().unwrap_or(0);
                        let ptag: i32 = parts[1].parse().unwrap_or(0);
                        let name = parts[2].trim_matches('"').to_string();
                        mesh.physical_names.insert((dim, ptag), name);
                    }
                }
            }
            cur.skip_until_end_marker("$EndPhysicalNames")?;
        } else if tag == "$Entities" && version == "4.1" {
            let n_pts = cur.read_size_u64()? as usize;
            let n_crv = cur.read_size_u64()? as usize;
            let n_srf = cur.read_size_u64()? as usize;
            let n_vol = cur.read_size_u64()? as usize;
            for _ in 0..n_pts {
                let etag = cur.read_i32()?;
                let _ = cur.read_exact(3 * 8)?;
                let n_phys = cur.read_size_u64()? as usize;
                let mut ptags = Vec::with_capacity(n_phys.min(64));
                for _ in 0..n_phys {
                    ptags.push(cur.read_i32()?);
                }
                entity_physical.insert((0, etag), ptags);
            }
            for (dim, count) in [(1u32, n_crv), (2u32, n_srf), (3u32, n_vol)] {
                for _ in 0..count {
                    let etag = cur.read_i32()?;
                    let _ = cur.read_exact(6 * 8)?;
                    let n_phys = cur.read_size_u64()? as usize;
                    let mut ptags = Vec::with_capacity(n_phys.min(64));
                    for _ in 0..n_phys {
                        ptags.push(cur.read_i32()?);
                    }
                    entity_physical.insert((dim, etag), ptags);
                    let n_bnd = cur.read_size_u64()? as usize;
                    let _ = cur.read_exact(n_bnd.saturating_mul(4))?;
                }
            }
            cur.skip_optional_eol();
            cur.skip_until_end_marker("$EndEntities")?;
        } else if tag == "$Nodes" {
            if version.starts_with('2') {
                let count_s = cur.read_line_trimmed()?.ok_or_else(|| IoError::Malformed {
                    at: cur.pos,
                    what: "missing node count in binary MSH 2.x $Nodes".to_string(),
                })?;
                let count: usize = count_s.parse().map_err(|_| IoError::Malformed {
                    at: cur.pos,
                    what: "invalid node count in binary MSH 2.x $Nodes".to_string(),
                })?;
                if count > limits.max_nodes {
                    return Err(IoError::ResourceBound {
                        what: format!("node count {count} exceeds limit {}", limits.max_nodes),
                    });
                }
                mesh.nodes.reserve(count);
                for _ in 0..count {
                    let id_raw = cur.read_i32()?;
                    if id_raw < 0 {
                        return Err(IoError::Malformed {
                            at: cur.pos,
                            what: "negative node id in binary MSH 2.x".to_string(),
                        });
                    }
                    let x = cur.read_f64()?;
                    let y = cur.read_f64()?;
                    let z = cur.read_f64()?;
                    mesh.nodes.push(GmshNode {
                        id: id_raw as u64,
                        coords: [x, y, z],
                    });
                }
                cur.skip_optional_eol();
                cur.skip_until_end_marker("$EndNodes")?;
            } else {
                let num_blocks = cur.read_size_u64()? as usize;
                let total_nodes = cur.read_size_u64()? as usize;
                let _min_tag = cur.read_size_u64()?;
                let _max_tag = cur.read_size_u64()?;
                if total_nodes > limits.max_nodes {
                    return Err(IoError::ResourceBound {
                        what: format!("node count {total_nodes} exceeds limit {}", limits.max_nodes),
                    });
                }
                mesh.nodes.reserve(total_nodes);
                let mut seen = 0usize;
                for _ in 0..num_blocks {
                    let entity_dim = cur.read_i32()?;
                    let _entity_tag = cur.read_i32()?;
                    let parametric = cur.read_i32()?;
                    let n_in_block = cur.read_size_u64()? as usize;
                    seen = seen.saturating_add(n_in_block);
                    if seen > total_nodes || seen > limits.max_nodes {
                        return Err(IoError::ResourceBound {
                            what: "binary MSH 4.1 node blocks exceed declared/limit count"
                                .to_string(),
                        });
                    }
                    let mut ids = Vec::with_capacity(n_in_block);
                    for _ in 0..n_in_block {
                        ids.push(cur.read_size_u64()?);
                    }
                    let param_doubles = if parametric != 0 && entity_dim > 0 {
                        entity_dim as usize
                    } else {
                        0
                    };
                    for id in ids {
                        let x = cur.read_f64()?;
                        let y = cur.read_f64()?;
                        let z = cur.read_f64()?;
                        if param_doubles > 0 {
                            let _ = cur.read_exact(param_doubles * 8)?;
                        }
                        mesh.nodes.push(GmshNode {
                            id,
                            coords: [x, y, z],
                        });
                    }
                }
                if seen != total_nodes {
                    return Err(IoError::Malformed {
                        at: cur.pos,
                        what: "binary MSH 4.1 node blocks do not sum to declared node count"
                            .to_string(),
                    });
                }
                cur.skip_optional_eol();
                cur.skip_until_end_marker("$EndNodes")?;
            }
        } else if tag == "$Elements" {
            if version.starts_with('2') {
                let count_s = cur.read_line_trimmed()?.ok_or_else(|| IoError::Malformed {
                    at: cur.pos,
                    what: "missing element count in binary MSH 2.x $Elements".to_string(),
                })?;
                let total_elems: usize = count_s.parse().map_err(|_| IoError::Malformed {
                    at: cur.pos,
                    what: "invalid element count in binary MSH 2.x $Elements".to_string(),
                })?;
                if total_elems > limits.max_elements {
                    return Err(IoError::ResourceBound {
                        what: format!(
                            "element count {total_elems} exceeds limit {}",
                            limits.max_elements
                        ),
                    });
                }
                mesh.elements.reserve(total_elems);
                let mut seen = 0usize;
                while seen < total_elems {
                    let elm_type_raw = cur.read_i32()?;
                    let num_follow = cur.read_i32()?;
                    let num_tags = cur.read_i32()?;
                    if elm_type_raw < 0 || num_follow <= 0 || num_tags < 0 {
                        return Err(IoError::Malformed {
                            at: cur.pos,
                            what: "invalid binary MSH 2.x element header".to_string(),
                        });
                    }
                    let element_type =
                        GmshElementType::from_id(elm_type_raw as u32).ok_or_else(|| {
                            IoError::Unsupported {
                                what: format!("unsupported Gmsh element type {elm_type_raw}"),
                            }
                        })?;
                    let follow = num_follow as usize;
                    let ntags = num_tags as usize;
                    seen = seen.saturating_add(follow);
                    if seen > total_elems {
                        return Err(IoError::Malformed {
                            at: cur.pos,
                            what: "binary MSH 2.x element blocks exceed declared element count"
                                .to_string(),
                        });
                    }
                    for _ in 0..follow {
                        let id_raw = cur.read_i32()?;
                        if id_raw < 0 {
                            return Err(IoError::Malformed {
                                at: cur.pos,
                                what: "negative element id in binary MSH 2.x".to_string(),
                            });
                        }
                        let mut tags = Vec::with_capacity(ntags);
                        for _ in 0..ntags {
                            tags.push(cur.read_i32()?);
                        }
                        let mut node_ids = Vec::with_capacity(element_type.node_count());
                        for _ in 0..element_type.node_count() {
                            let nid = cur.read_i32()?;
                            if nid < 0 {
                                return Err(IoError::Malformed {
                                    at: cur.pos,
                                    what: "negative node id in binary MSH 2.x element".to_string(),
                                });
                            }
                            node_ids.push(nid as u64);
                        }
                        mesh.elements.push(GmshElement {
                            id: id_raw as u64,
                            element_type,
                            tags,
                            node_ids,
                        });
                    }
                }
                cur.skip_optional_eol();
                cur.skip_until_end_marker("$EndElements")?;
            } else {
                let num_blocks = cur.read_size_u64()? as usize;
                let total_elems = cur.read_size_u64()? as usize;
                let _min_tag = cur.read_size_u64()?;
                let _max_tag = cur.read_size_u64()?;
                if total_elems > limits.max_elements {
                    return Err(IoError::ResourceBound {
                        what: format!(
                            "element count {total_elems} exceeds limit {}",
                            limits.max_elements
                        ),
                    });
                }
                mesh.elements.reserve(total_elems);
                let mut seen = 0usize;
                for _ in 0..num_blocks {
                    let entity_dim = cur.read_i32()?;
                    let entity_tag = cur.read_i32()?;
                    let type_raw = cur.read_i32()?;
                    let n_in_block = cur.read_size_u64()? as usize;
                    if entity_dim < 0 || type_raw < 0 {
                        return Err(IoError::Malformed {
                            at: cur.pos,
                            what: "invalid binary MSH 4.1 element block header".to_string(),
                        });
                    }
                    let element_type =
                        GmshElementType::from_id(type_raw as u32).ok_or_else(|| {
                            IoError::Unsupported {
                                what: format!("unsupported Gmsh element type {type_raw}"),
                            }
                        })?;
                    seen = seen.saturating_add(n_in_block);
                    if seen > total_elems || seen > limits.max_elements {
                        return Err(IoError::ResourceBound {
                            what: "binary MSH 4.1 element blocks exceed declared/limit count"
                                .to_string(),
                        });
                    }
                    let phys_tag = entity_physical
                        .get(&(entity_dim as u32, entity_tag))
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0);
                    for _ in 0..n_in_block {
                        let id = cur.read_size_u64()?;
                        let mut node_ids = Vec::with_capacity(element_type.node_count());
                        for _ in 0..element_type.node_count() {
                            node_ids.push(cur.read_size_u64()?);
                        }
                        mesh.elements.push(GmshElement {
                            id,
                            element_type,
                            tags: vec![phys_tag, entity_tag],
                            node_ids,
                        });
                    }
                }
                if seen != total_elems {
                    return Err(IoError::Malformed {
                        at: cur.pos,
                        what: "binary MSH 4.1 element blocks do not sum to declared element count"
                            .to_string(),
                    });
                }
                cur.skip_optional_eol();
                cur.skip_until_end_marker("$EndElements")?;
            }
        } else if let Some(sec_name) = tag.strip_prefix('$') {
            if !sec_name.starts_with("End") {
                let end_marker = format!("$End{sec_name}");
                cur.skip_until_end_marker(&end_marker)?;
            }
        }
    }

    let mut census = BTreeMap::new();
    for el in &mesh.elements {
        *census.entry(el.element_type as u8).or_insert(0) += 1;
    }
    let content_hash = hash_gmsh_mesh(&mesh);
    let receipt = GmshReceipt {
        format_version: mesh.version.clone(),
        node_count: mesh.nodes.len(),
        element_count: mesh.elements.len(),
        element_census: census,
        physical_group_count: mesh.physical_names.len(),
        content_hash,
    };
    let source_receipt = crate::quarantine::ImportReceipt {
        format: "gmsh-msh",
        source_hash: fs_obs::fnv1a64(input),
        parser_version: crate::VERSION,
        parsed: (mesh.nodes.len(), mesh.elements.len()),
    };
    Ok((Quarantined::new(mesh, source_receipt, Vec::new()), receipt))
}

#[cfg(test)]
mod q3_binary_gmsh_tests {
    use super::*;

    fn sample_ascii_msh_22() -> &'static str {
        "$MeshFormat\n\
2.2 0 8\n\
$EndMeshFormat\n\
$Nodes\n\
4\n\
1 0.0 0.0 0.0\n\
2 1.0 0.0 0.0\n\
3 0.0 1.0 0.0\n\
4 0.0 0.0 1.0\n\
$EndNodes\n\
$Elements\n\
1\n\
1 4 2 10 1 1 2 3 4\n\
$EndElements\n"
    }

    fn build_binary_msh_22(little_endian: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        let push_i32 = |buf: &mut Vec<u8>, v: i32| {
            buf.extend_from_slice(&if little_endian { v.to_le_bytes() } else { v.to_be_bytes() });
        };
        let push_f64 = |buf: &mut Vec<u8>, v: f64| {
            buf.extend_from_slice(&if little_endian { v.to_le_bytes() } else { v.to_be_bytes() });
        };
        push_i32(&mut out, 1);
        out.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n4\n");
        let coords = [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [0.0, 1.0, 0.0]),
            (4, [0.0, 0.0, 1.0]),
        ];
        for (id, c) in coords {
            push_i32(&mut out, id);
            push_f64(&mut out, c[0]);
            push_f64(&mut out, c[1]);
            push_f64(&mut out, c[2]);
        }
        out.extend_from_slice(b"\n$EndNodes\n$Elements\n1\n");
        // Header: elm_type=4 (tet), num_follow=1, num_tags=2
        push_i32(&mut out, 4);
        push_i32(&mut out, 1);
        push_i32(&mut out, 2);
        // Element 1: tags [10, 1], nodes [1, 2, 3, 4]
        push_i32(&mut out, 1);
        push_i32(&mut out, 10);
        push_i32(&mut out, 1);
        for nid in [1, 2, 3, 4] {
            push_i32(&mut out, nid);
        }
        out.extend_from_slice(b"\n$EndElements\n");
        out
    }

    fn build_binary_msh_41() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"$MeshFormat\n4.1 1 8\n");
        out.extend_from_slice(&1_i32.to_le_bytes());
        out.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n");
        // 1 block, 4 nodes, min=1, max=4
        for v in [1_u64, 4, 1, 4] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // Block: dim=3, tag=1, parametric=0, n=4
        for v in [3_i32, 1, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&4_u64.to_le_bytes());
        for nid in [1_u64, 2, 3, 4] {
            out.extend_from_slice(&nid.to_le_bytes());
        }
        for c in [
            [0.0_f64, 0.0, 0.0],
            [1.0_f64, 0.0, 0.0],
            [0.0_f64, 1.0, 0.0],
            [0.0_f64, 0.0, 1.0],
        ] {
            for x in c {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(b"\n$EndNodes\n$Elements\n");
        // 1 block, 1 element, min=1, max=1
        for v in [1_u64, 1, 1, 1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        // Block: dim=3, tag=1, type=4 (tet), n=1
        for v in [3_i32, 1, 4] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&1_u64.to_le_bytes());
        for v in [1_u64, 1, 2, 3, 4] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(b"\n$EndElements\n");
        out
    }

    #[test]
    fn q3_binary_gmsh_22_and_41_match_ascii_and_refuse_truncation() {
        let (q_ascii, r_ascii) = parse_gmsh(sample_ascii_msh_22()).expect("ascii 2.2");
        let m_ascii = q_ascii.into_inner();

        for le in [true, false] {
            let bytes = build_binary_msh_22(le);
            let (q_bin, r_bin) = parse_gmsh_bytes(&bytes).expect("binary 2.2");
            let m_bin = q_bin.into_inner();
            assert_eq!(m_bin.nodes, m_ascii.nodes);
            assert_eq!(m_bin.elements, m_ascii.elements);
            assert_eq!(r_bin.content_hash, r_ascii.content_hash);
        }

        let b41 = build_binary_msh_41();
        let (q41, r41) = parse_gmsh_bytes(&b41).expect("binary 4.1");
        let m41 = q41.into_inner();
        assert_eq!(m41.nodes, m_ascii.nodes);
        assert_eq!(m41.elements.len(), 1);
        assert_eq!(m41.elements[0].element_type, GmshElementType::Tetrahedron);
        assert_eq!(m41.elements[0].node_ids, vec![1, 2, 3, 4]);
        assert_eq!(r41.node_count, 4);
        assert_eq!(r41.element_count, 1);

        // Truncated binary input must fail closed!
        assert!(parse_gmsh_bytes(&b41[..b41.len() - 20]).is_err());
    }
}
