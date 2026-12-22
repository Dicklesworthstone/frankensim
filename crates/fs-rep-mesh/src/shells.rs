//! Closed-shell decomposition and dihedral-angle splitting for polygon soups
//! that hold several disjoint solids or touching shells (bead `frankensim-a1etx`).
//!
//! Real vendor STL exports routinely pack multiple solid bodies into one file,
//! or export adjacent CAD bodies whose boundaries meet along shared edges or
//! flush opposite-winding faces. Treating such a soup as a single shell either
//! merges disconnected solids into one region, deletes one side of a shared
//! flush wall during orientation-blind deduplication, or fails with an
//! unlocalized non-manifold refusal.
//!
//! This module decomposes a raw [`Soup`] deterministically:
//! - Same-orientation duplicate triangles and degenerate triangles are removed;
//!   opposite-winding coincident faces (flush shared walls between two touching
//!   solids) are preserved.
//! - When every edge has valence 2 (single body or disjoint multi-body),
//!   connected components are oriented outward independently by signed enclosed
//!   volume and checked for vertex-manifoldness.
//! - When edges have valence >= 4 (touching shells), incident half-edges around
//!   each shared edge are ordered cyclically by dihedral angle (clustering
//!   coplanar opposite-sign pairs with `+` before `-` so solid 1 exits before
//!   solid 2 enters) and paired only when every `-` is followed CCW by `+`
//!   without crossing or coplanar same-sign overlap.
//! - Whenever an edge is open, odd-valence, orientation-unbalanced, degenerate,
//!   coplanar-overlapping, or crossing, decomposition refuses fail-closed and
//!   returns the exact count and 3-D endpoint positions of every edge at fault.

use crate::halfedge::HalfEdgeMesh;
use crate::winding::Soup;
use fs_geom::Point3;
use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;

/// Angular clustering tolerance (radians) for detecting coplanar back-to-back
/// faces around a shared edge in f32-quantized STL exports.
const COPLANAR_ANGLE_EPS: f64 = 1.0e-4;

/// Why one edge prevented clean closed-shell decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonManifoldEdgeReason {
    /// Edge is used by only 1 facet (open boundary).
    Boundary,
    /// Edge is used by an odd number of facets >= 3 (T-junction / incomplete shell).
    OddValence,
    /// Edge has even valence, but unequal forward (`u->v`) and backward (`v->u`) counts.
    UnbalancedOrientation,
    /// Edge has zero length or an incident facet is collinear with the edge axis.
    DegenerateEdge,
    /// Three or more incident facets share one plane around the edge, or two
    /// coplanar facets carry identical orientation (overlapping walls).
    CoplanarOverlap,
    /// Incident balanced facets do not alternate `(-, +)` around the edge axis
    /// (interpenetrating / crossing shells).
    CrossingSectors,
}

impl NonManifoldEdgeReason {
    /// Stable kebab-case identifier for JSON receipts and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Boundary => "boundary",
            Self::OddValence => "odd-valence",
            Self::UnbalancedOrientation => "unbalanced-orientation",
            Self::DegenerateEdge => "degenerate-edge",
            Self::CoplanarOverlap => "coplanar-overlap",
            Self::CrossingSectors => "crossing-sectors",
        }
    }
}

impl fmt::Display for NonManifoldEdgeReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exact location and cause of one edge that blocked closed-shell decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct NonManifoldEdgeDiagnostic {
    /// Canonical undirected vertex indices `[min(u, v), max(u, v)]` in the input soup.
    pub edge: [u32; 2],
    /// 3-D position of `edge[0]`.
    pub start: Point3,
    /// 3-D position of `edge[1]`.
    pub end: Point3,
    /// Number of non-degenerate facets incident to this edge.
    pub incident_facets: usize,
    /// Why this edge could not be resolved into disjoint manifold shell pairs.
    pub reason: NonManifoldEdgeReason,
}

impl NonManifoldEdgeDiagnostic {
    /// Canonical JSON object for receipts and machine diagnostics.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"edge\":[{},{}],\"start\":[{:.17e},{:.17e},{:.17e}],\
             \"end\":[{:.17e},{:.17e},{:.17e}],\"incident_facets\":{},\"reason\":\"{}\"}}",
            self.edge[0],
            self.edge[1],
            self.start.x,
            self.start.y,
            self.start.z,
            self.end.x,
            self.end.y,
            self.end.z,
            self.incident_facets,
            self.reason.as_str(),
        )
    }
}

impl fmt::Display for NonManifoldEdgeDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "edge [{}, {}] ({:.6}, {:.6}, {:.6}) -> ({:.6}, {:.6}, {:.6}): {} facets ({})",
            self.edge[0],
            self.edge[1],
            self.start.x,
            self.start.y,
            self.start.z,
            self.end.x,
            self.end.y,
            self.end.z,
            self.incident_facets,
            self.reason,
        )
    }
}

/// Result of decomposing a polygon soup into independent closed 2-manifold shells.
#[derive(Debug, Clone)]
pub struct ShellDecomposition {
    /// One independent, compacted, closed, vertex-manifold, outward-oriented
    /// [`Soup`] per solid body, in deterministic first-face order.
    pub shells: Vec<Soup>,
    /// Number of edges with valence >= 4 cleanly split via dihedral pairing.
    pub split_edges: usize,
    /// Degenerate triangles dropped before topology analysis.
    pub removed_degenerate_faces: usize,
    /// Identical same-orientation duplicate triangles dropped (opposite-winding
    /// shared walls are never deleted).
    pub removed_same_orientation_duplicates: usize,
}

/// Structured fail-closed refusal when a soup cannot be decomposed into clean
/// closed outward 2-manifold shells.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellDecompositionRefusal {
    /// All edges at fault, in canonical sorted vertex-index order, with their
    /// exact 3-D endpoint positions.
    pub fault_edges: Vec<NonManifoldEdgeDiagnostic>,
    /// Human-readable summary of the refusal.
    pub reason: String,
}

impl ShellDecompositionRefusal {
    /// Format up to `max_listed` fault edges with exact count and positions.
    #[must_use]
    pub fn format_summary(&self, max_listed: usize) -> String {
        if self.fault_edges.is_empty() {
            return self.reason.clone();
        }
        let mut out = format!(
            "{} ({} edge(s) at fault",
            self.reason,
            self.fault_edges.len()
        );
        let shown = self.fault_edges.len().min(max_listed);
        if shown > 0 {
            out.push_str(": ");
            for (i, diag) in self.fault_edges.iter().take(shown).enumerate() {
                if i > 0 {
                    out.push_str("; ");
                }
                let _ = write!(out, "{diag}");
            }
            if self.fault_edges.len() > shown {
                let _ = write!(out, "; ... +{} more", self.fault_edges.len() - shown);
            }
        }
        out.push(')');
        out
    }
}

impl fmt::Display for ShellDecompositionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_summary(8))
    }
}

impl std::error::Error for ShellDecompositionRefusal {}

fn sub(a: Point3, b: Point3) -> [f64; 3] {
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

fn norm(v: [f64; 3]) -> f64 {
    fs_math::det::sqrt(dot(v, v))
}

/// Signed enclosed volume of a closed triangle mesh (divergence theorem).
/// Returns zero for an empty mesh and NaN for an invalid vertex index.
#[must_use]
pub fn signed_enclosed_volume(positions: &[Point3], triangles: &[[u32; 3]]) -> f64 {
    // Anchor the tetrahedra on the shell. A distant world origin can lose
    // even the sign when the large face contributions cancel.
    let Some(first) = triangles.first() else {
        return 0.0;
    };
    let Some(&origin) = positions.get(first[0] as usize) else {
        return f64::NAN;
    };
    let mut sum = 0.0_f64;
    for &tri in triangles {
        let [Some(&a), Some(&b), Some(&c)] = tri.map(|i| positions.get(i as usize)) else {
            return f64::NAN;
        };
        sum += dot(sub(a, origin), cross(sub(b, origin), sub(c, origin))) / 6.0;
    }
    sum
}

/// Rotation-canonical oriented triangle key (minimum vertex first, preserving winding).
fn canonical_oriented(tri: [u32; 3]) -> [u32; 3] {
    if tri[0] <= tri[1] && tri[0] <= tri[2] {
        tri
    } else if tri[1] <= tri[0] && tri[1] <= tri[2] {
        [tri[1], tri[2], tri[0]]
    } else {
        [tri[2], tri[0], tri[1]]
    }
}

fn circular_angle_diff(a: f64, b: f64) -> f64 {
    let two_pi = core::f64::consts::TAU;
    let d = (a - b).abs() % two_pi;
    d.min(two_pi - d)
}

/// Pair incident half-edges around an even-valence (`>= 4`) shared edge by
/// cyclic dihedral order.
///
/// Around directed edge `u -> v`, a face with half-edge `u -> v` (`+`) has its
/// outward normal +90° CCW from its half-plane vector (solid interior lies CW),
/// while a face with half-edge `v -> u` (`-`) has its outward normal -90° CW
/// (solid interior lies CCW). Sweeping CCW around `u -> v`, entering a solid
/// crosses `-` and exiting crosses `+`. For two back-to-back flush walls at the
/// same angle, `+` (exiting Solid 1) precedes `-` (entering Solid 2).
fn pair_high_valence_edge(
    positions: &[Point3],
    edge: [u32; 2],
    incident: &[(usize, bool, u32)],
) -> Result<Vec<(usize, usize)>, NonManifoldEdgeReason> {
    let k = incident.len();
    let pos_count = incident.iter().filter(|&&(_, forward, _)| forward).count();
    if pos_count * 2 != k {
        return Err(NonManifoldEdgeReason::UnbalancedOrientation);
    }
    let u = positions[edge[0] as usize];
    let v = positions[edge[1] as usize];
    let axis = sub(v, u);
    let axis_len = norm(axis);
    if !(axis_len.is_finite() && axis_len >= 1.0e-30) {
        return Err(NonManifoldEdgeReason::DegenerateEdge);
    }
    let ax = [axis[0] / axis_len, axis[1] / axis_len, axis[2] / axis_len];
    let ref_vec = if ax[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let b1_raw = cross(ax, ref_vec);
    let b1_len = norm(b1_raw);
    if !(b1_len.is_finite() && b1_len >= 1.0e-30) {
        return Err(NonManifoldEdgeReason::DegenerateEdge);
    }
    let b1 = [b1_raw[0] / b1_len, b1_raw[1] / b1_len, b1_raw[2] / b1_len];
    let b2 = cross(ax, b1);

    let mut items: Vec<(f64, bool, usize)> = Vec::with_capacity(k);
    for &(fi, forward, opp) in incident {
        let w = sub(positions[opp as usize], u);
        let proj = dot(w, ax);
        let perp = [
            w[0] - proj * ax[0],
            w[1] - proj * ax[1],
            w[2] - proj * ax[2],
        ];
        let perp_len = norm(perp);
        if !(perp_len.is_finite() && perp_len >= 1.0e-30) {
            return Err(NonManifoldEdgeReason::DegenerateEdge);
        }
        let mut ang = fs_math::det::atan2(dot(perp, b2), dot(perp, b1));
        if ang < 0.0 {
            ang += core::f64::consts::TAU;
        }
        items.push((ang, forward, fi));
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

    // Group coplanar faces circularly (handling the 0 / 2pi seam).
    let mut clusters: Vec<Vec<(f64, bool, usize)>> = Vec::new();
    for item in items {
        if let Some(last) = clusters.last_mut()
            && circular_angle_diff(item.0, last[0].0) <= COPLANAR_ANGLE_EPS
        {
            last.push(item);
        } else {
            clusters.push(vec![item]);
        }
    }
    if clusters.len() > 1
        && circular_angle_diff(clusters[0][0].0, clusters.last().unwrap()[0].0)
            <= COPLANAR_ANGLE_EPS
    {
        let tail = clusters.pop().unwrap();
        let mut merged = tail;
        merged.append(&mut clusters[0]);
        clusters[0] = merged;
    }

    let mut ordered: Vec<(bool, usize)> = Vec::with_capacity(k);
    for cluster in clusters {
        match cluster.as_slice() {
            [only] => ordered.push((only.1, only.2)),
            [a, b] if a.1 != b.1 => {
                // `+` (solid exit) strictly precedes `-` (adjacent solid entry).
                if a.1 {
                    ordered.push((a.1, a.2));
                    ordered.push((b.1, b.2));
                } else {
                    ordered.push((b.1, b.2));
                    ordered.push((a.1, a.2));
                }
            }
            _ => return Err(NonManifoldEdgeReason::CoplanarOverlap),
        }
    }

    let mut pairs = Vec::with_capacity(k / 2);
    for i in 0..ordered.len() {
        let (d0, f0) = ordered[i];
        let (d1, f1) = ordered[(i + 1) % ordered.len()];
        if !d0 && d1 {
            pairs.push((f0, f1));
        }
    }
    if pairs.len() * 2 != k {
        return Err(NonManifoldEdgeReason::CrossingSectors);
    }
    Ok(pairs)
}

fn compact_shell(positions: &[Point3], triangles: &[[u32; 3]], face_indices: &[usize]) -> Soup {
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut new_positions = Vec::new();
    let mut new_triangles = Vec::with_capacity(face_indices.len());
    for &fi in face_indices {
        let tri = triangles[fi];
        let mut mapped = [0u32; 3];
        for (slot, &old_v) in mapped.iter_mut().zip(&tri) {
            *slot = *remap.entry(old_v).or_insert_with(|| {
                let id = u32::try_from(new_positions.len()).expect("vertex index fits u32");
                new_positions.push(positions[old_v as usize]);
                id
            });
        }
        new_triangles.push(mapped);
    }
    Soup {
        positions: new_positions,
        triangles: new_triangles,
    }
}

fn verify_closed_manifold_shell(
    shell: &Soup,
    shell_idx: usize,
) -> Result<(), ShellDecompositionRefusal> {
    let mut edge_dirs: BTreeMap<[u32; 2], Vec<bool>> = BTreeMap::new();
    for &tri in &shell.triangles {
        for c in 0..3 {
            let (a, b) = (tri[c], tri[(c + 1) % 3]);
            let key = if a < b { [a, b] } else { [b, a] };
            edge_dirs.entry(key).or_default().push(a < b);
        }
    }
    let mut fault_edges = Vec::new();
    for (edge, dirs) in edge_dirs {
        let reason = match dirs.as_slice() {
            [d0, d1] if d0 != d1 => None,
            [_] => Some(NonManifoldEdgeReason::Boundary),
            [_, _] => Some(NonManifoldEdgeReason::UnbalancedOrientation),
            s if s.len() % 2 == 1 => Some(NonManifoldEdgeReason::OddValence),
            _ => Some(NonManifoldEdgeReason::CrossingSectors),
        };
        if let Some(reason) = reason {
            fault_edges.push(NonManifoldEdgeDiagnostic {
                edge,
                start: shell.positions[edge[0] as usize],
                end: shell.positions[edge[1] as usize],
                incident_facets: dirs.len(),
                reason,
            });
        }
    }
    if !fault_edges.is_empty() {
        return Err(ShellDecompositionRefusal {
            fault_edges,
            reason: format!("separated shell {shell_idx} is not a closed oriented 2-manifold"),
        });
    }
    if let Err(err) = HalfEdgeMesh::from_triangles(shell.positions.clone(), &shell.triangles) {
        return Err(ShellDecompositionRefusal {
            fault_edges: Vec::new(),
            reason: format!(
                "separated shell {shell_idx} failed vertex-manifold verification: {err:?}"
            ),
        });
    }
    let vol = signed_enclosed_volume(&shell.positions, &shell.triangles);
    if !(vol.is_finite() && vol > 0.0) {
        return Err(ShellDecompositionRefusal {
            fault_edges: Vec::new(),
            reason: format!(
                "separated shell {shell_idx} has non-positive signed enclosed volume ({vol:e})"
            ),
        });
    }
    Ok(())
}

/// Decompose a polygon soup into independent, closed, vertex-manifold,
/// outward-oriented solid shells, or refuse with the exact edges at fault.
///
/// # Errors
/// Returns [`ShellDecompositionRefusal`] carrying every unresolved edge and its
/// exact 3-D endpoint positions whenever the soup contains open boundaries,
/// odd-valence edges, inconsistent orientations, coplanar overlapping walls,
/// crossing shells, pinch vertices, or non-positive shell volume.
pub fn decompose_closed_shells(
    soup: &Soup,
) -> Result<ShellDecomposition, ShellDecompositionRefusal> {
    for (vi, p) in soup.positions.iter().enumerate() {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Err(ShellDecompositionRefusal {
                fault_edges: Vec::new(),
                reason: format!("vertex {vi} has non-finite coordinate"),
            });
        }
    }

    let n_verts = soup.positions.len();
    let mut seen_oriented: BTreeMap<[u32; 3], usize> = BTreeMap::new();
    let mut clean_tris: Vec<[u32; 3]> = Vec::with_capacity(soup.triangles.len());
    let mut removed_degenerate_faces = 0usize;
    let mut removed_same_orientation_duplicates = 0usize;

    for (fi, &tri) in soup.triangles.iter().enumerate() {
        if tri.iter().any(|&v| v as usize >= n_verts) {
            return Err(ShellDecompositionRefusal {
                fault_edges: Vec::new(),
                reason: format!("triangle {fi} references out-of-range vertex index {tri:?}"),
            });
        }
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
            removed_degenerate_faces += 1;
            continue;
        }
        let pa = soup.positions[tri[0] as usize];
        let pb = soup.positions[tri[1] as usize];
        let pc = soup.positions[tri[2] as usize];
        if norm(cross(sub(pb, pa), sub(pc, pa))) < 1.0e-30 {
            removed_degenerate_faces += 1;
            continue;
        }
        let key = canonical_oriented(tri);
        if seen_oriented.contains_key(&key) {
            removed_same_orientation_duplicates += 1;
            continue;
        }
        seen_oriented.insert(key, clean_tris.len());
        clean_tris.push(tri);
    }

    if clean_tris.is_empty() {
        return Err(ShellDecompositionRefusal {
            fault_edges: Vec::new(),
            reason: "soup contains no non-degenerate triangles".to_string(),
        });
    }

    let mut edges: BTreeMap<[u32; 2], Vec<(usize, bool, u32)>> = BTreeMap::new();
    for (fi, &tri) in clean_tris.iter().enumerate() {
        for c in 0..3 {
            let (u, v, opp) = (tri[c], tri[(c + 1) % 3], tri[(c + 2) % 3]);
            let key = if u < v { [u, v] } else { [v, u] };
            edges.entry(key).or_default().push((fi, u < v, opp));
        }
    }

    let all_valence_two = edges.values().all(|inc| inc.len() == 2);
    if all_valence_two {
        return decompose_valence_two_components(
            &soup.positions,
            &mut clean_tris,
            &edges,
            removed_degenerate_faces,
            removed_same_orientation_duplicates,
        );
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); clean_tris.len()];
    let mut fault_edges: Vec<NonManifoldEdgeDiagnostic> = Vec::new();
    let mut split_edges = 0usize;

    for (&edge, inc) in &edges {
        let start = soup.positions[edge[0] as usize];
        let end = soup.positions[edge[1] as usize];
        match inc.len() {
            1 => fault_edges.push(NonManifoldEdgeDiagnostic {
                edge,
                start,
                end,
                incident_facets: 1,
                reason: NonManifoldEdgeReason::Boundary,
            }),
            2 => {
                let (f0, d0, _) = inc[0];
                let (f1, d1, _) = inc[1];
                if d0 != d1 {
                    adj[f0].push(f1);
                    adj[f1].push(f0);
                } else {
                    fault_edges.push(NonManifoldEdgeDiagnostic {
                        edge,
                        start,
                        end,
                        incident_facets: 2,
                        reason: NonManifoldEdgeReason::UnbalancedOrientation,
                    });
                }
            }
            n if n % 2 == 1 => fault_edges.push(NonManifoldEdgeDiagnostic {
                edge,
                start,
                end,
                incident_facets: n,
                reason: NonManifoldEdgeReason::OddValence,
            }),
            n => match pair_high_valence_edge(&soup.positions, edge, inc) {
                Ok(pairs) => {
                    split_edges += 1;
                    for (a, b) in pairs {
                        adj[a].push(b);
                        adj[b].push(a);
                    }
                }
                Err(reason) => fault_edges.push(NonManifoldEdgeDiagnostic {
                    edge,
                    start,
                    end,
                    incident_facets: n,
                    reason,
                }),
            },
        }
    }

    if !fault_edges.is_empty() {
        return Err(ShellDecompositionRefusal {
            fault_edges,
            reason:
                "touching or non-manifold edges could not be unambiguously split into closed shells"
                    .to_string(),
        });
    }

    let mut visited = vec![false; clean_tris.len()];
    let mut shells = Vec::new();
    for seed in 0..clean_tris.len() {
        if visited[seed] {
            continue;
        }
        let mut stack = vec![seed];
        visited[seed] = true;
        let mut component = Vec::new();
        while let Some(f) = stack.pop() {
            component.push(f);
            for &neighbor in &adj[f] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    stack.push(neighbor);
                }
            }
        }
        component.sort_unstable();
        let shell = compact_shell(&soup.positions, &clean_tris, &component);
        verify_closed_manifold_shell(&shell, shells.len())?;
        shells.push(shell);
    }

    Ok(ShellDecomposition {
        shells,
        split_edges,
        removed_degenerate_faces,
        removed_same_orientation_duplicates,
    })
}

fn decompose_valence_two_components(
    positions: &[Point3],
    tris: &mut [[u32; 3]],
    edges: &BTreeMap<[u32; 2], Vec<(usize, bool, u32)>>,
    removed_degenerate_faces: usize,
    removed_same_orientation_duplicates: usize,
) -> Result<ShellDecomposition, ShellDecompositionRefusal> {
    let nt = tris.len();
    let mut visited = vec![false; nt];
    let mut flipped = vec![false; nt];
    let mut components: Vec<Vec<usize>> = Vec::new();

    for seed in 0..nt {
        if visited[seed] {
            continue;
        }
        let mut stack = vec![seed];
        visited[seed] = true;
        let mut comp = Vec::new();
        while let Some(f) = stack.pop() {
            comp.push(f);
            let tri = tris[f];
            for c in 0..3 {
                let (u, v) = (tri[c], tri[(c + 1) % 3]);
                let key = if u < v { [u, v] } else { [v, u] };
                let dir_here = (u < v) != flipped[f];
                for &(g, dir_there_raw, _) in &edges[&key] {
                    if g == f {
                        continue;
                    }
                    if !visited[g] {
                        flipped[g] = dir_there_raw == dir_here;
                        visited[g] = true;
                        stack.push(g);
                    }
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }

    for (fi, &flip) in flipped.iter().enumerate() {
        if flip {
            tris[fi].swap(1, 2);
        }
    }

    // Verify orientation consistency (catches non-orientable surfaces like Klein bottle).
    let mut conflict_edges = Vec::new();
    for (&edge, inc) in edges {
        let (f0, _, _) = inc[0];
        let (f1, _, _) = inc[1];
        let d0 = edge_dir_in_tri(tris[f0], edge);
        let d1 = edge_dir_in_tri(tris[f1], edge);
        if d0 == d1 {
            conflict_edges.push(NonManifoldEdgeDiagnostic {
                edge,
                start: positions[edge[0] as usize],
                end: positions[edge[1] as usize],
                incident_facets: 2,
                reason: NonManifoldEdgeReason::UnbalancedOrientation,
            });
        }
    }
    if !conflict_edges.is_empty() {
        return Err(ShellDecompositionRefusal {
            fault_edges: conflict_edges,
            reason: "surface component is non-orientable".to_string(),
        });
    }

    let mut shells = Vec::with_capacity(components.len());
    for (idx, comp) in components.into_iter().enumerate() {
        let mut shell = compact_shell(positions, tris, &comp);
        let vol = signed_enclosed_volume(&shell.positions, &shell.triangles);
        if vol < 0.0 {
            for tri in &mut shell.triangles {
                tri.swap(1, 2);
            }
        }
        verify_closed_manifold_shell(&shell, idx)?;
        shells.push(shell);
    }

    Ok(ShellDecomposition {
        shells,
        split_edges: 0,
        removed_degenerate_faces,
        removed_same_orientation_duplicates,
    })
}

fn edge_dir_in_tri(tri: [u32; 3], edge: [u32; 2]) -> bool {
    for c in 0..3 {
        let (u, v) = (tri[c], tri[(c + 1) % 3]);
        if u == edge[0] && v == edge[1] {
            return true;
        }
        if u == edge[1] && v == edge[0] {
            return false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::cube;

    fn translate(soup: &Soup, dx: f64, dy: f64, dz: f64) -> Soup {
        Soup {
            positions: soup
                .positions
                .iter()
                .map(|p| Point3::new(p.x + dx, p.y + dy, p.z + dz))
                .collect(),
            triangles: soup.triangles.clone(),
        }
    }

    fn merge_welded(soups: &[Soup]) -> Soup {
        let mut index: BTreeMap<[u64; 3], u32> = BTreeMap::new();
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for s in soups {
            for &tri in &s.triangles {
                let mut mapped = [0u32; 3];
                for (slot, &v) in mapped.iter_mut().zip(&tri) {
                    let p = s.positions[v as usize];
                    let key = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
                    *slot = *index.entry(key).or_insert_with(|| {
                        positions.push(p);
                        u32::try_from(positions.len() - 1).unwrap()
                    });
                }
                triangles.push(mapped);
            }
        }
        Soup {
            positions,
            triangles,
        }
    }

    fn unit_cube() -> Soup {
        cube(Point3::new(0.5, 0.5, 0.5), 0.5)
    }

    #[test]
    fn g3_translation_preserves_volume_and_outward_orientation() {
        let mut far = translate(&unit_cube(), 1e8, 1e8, 1e8);
        assert!((signed_enclosed_volume(&far.positions, &far.triangles) - 1.0).abs() < 1e-12);
        for tri in &mut far.triangles {
            tri.swap(1, 2);
        }
        assert!((signed_enclosed_volume(&far.positions, &far.triangles) + 1.0).abs() < 1e-12);
        let result = decompose_closed_shells(&far).expect("orient the translated cube");
        let shell = &result.shells[0];
        assert!((signed_enclosed_volume(&shell.positions, &shell.triangles) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn malformed_triangle_has_no_volume_estimate() {
        let cube = unit_cube();
        assert!(signed_enclosed_volume(&[], &cube.triangles).is_nan());
        assert!(signed_enclosed_volume(&cube.positions, &[[0, 1, u32::MAX]]).is_nan());
        assert_eq!(signed_enclosed_volume(&[], &[]).to_bits(), 0);
    }

    #[test]
    fn single_and_disjoint_cubes_decompose_to_outward_shells() {
        let a = unit_cube();
        let one = decompose_closed_shells(&a).expect("single cube");
        assert_eq!(one.shells.len(), 1);
        assert_eq!(one.split_edges, 0);
        assert!(
            (signed_enclosed_volume(&one.shells[0].positions, &one.shells[0].triangles) - 1.0)
                .abs()
                < 1e-12
        );

        // Two disjoint cubes, with the second one initially inverted.
        let mut b = translate(&unit_cube(), 3.0, 0.0, 0.0);
        for tri in &mut b.triangles {
            tri.swap(1, 2);
        }
        let merged = merge_welded(&[a, b]);
        let two = decompose_closed_shells(&merged).expect("two disjoint cubes");
        assert_eq!(two.shells.len(), 2);
        assert_eq!(two.split_edges, 0);
        for sh in &two.shells {
            assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn cubes_touching_face_edge_and_vertex_split_cleanly() {
        // Face-to-face touching cubes (opposite-winding shared wall + 4-facet perimeter edges).
        let a = unit_cube();
        let b = translate(&unit_cube(), 1.0, 0.0, 0.0);
        let face_touch = merge_welded(&[a.clone(), b]);
        let res = decompose_closed_shells(&face_touch).expect("face-touching cubes");
        assert_eq!(res.shells.len(), 2);
        assert!(
            res.split_edges >= 4,
            "expected >=4 split edges, got {}",
            res.split_edges
        );
        for sh in &res.shells {
            assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
        }

        // Edge-touching cubes (single 4-facet shared edge).
        let c = translate(&unit_cube(), 1.0, 1.0, 0.0);
        let edge_touch = merge_welded(&[a.clone(), c]);
        let res_edge = decompose_closed_shells(&edge_touch).expect("edge-touching cubes");
        assert_eq!(res_edge.shells.len(), 2);
        assert_eq!(res_edge.split_edges, 1);
        for sh in &res_edge.shells {
            assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
        }

        // Vertex-touching cubes (shared corner vertex).
        let d = translate(&unit_cube(), 1.0, 1.0, 1.0);
        let vert_touch = merge_welded(&[a, d]);
        let res_vert = decompose_closed_shells(&vert_touch).expect("vertex-touching cubes");
        assert_eq!(res_vert.shells.len(), 2);
        assert_eq!(res_vert.split_edges, 0);
        for sh in &res_vert.shells {
            assert!((signed_enclosed_volume(&sh.positions, &sh.triangles) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn open_and_overlapping_meshes_refuse_with_exact_fault_edge_positions() {
        // Open cube (missing one triangle -> 3 boundary edges).
        let mut open = unit_cube();
        open.triangles.pop();
        let err = decompose_closed_shells(&open).expect_err("open cube must refuse");
        assert_eq!(err.fault_edges.len(), 3);
        assert!(
            err.fault_edges
                .iter()
                .all(|d| d.reason == NonManifoldEdgeReason::Boundary && d.incident_facets == 1)
        );

        // Two overlapping/coplanar-same-sign cubes sharing a face with IDENTICAL winding
        // (one solid inside-out on top of another -> CrossingSectors or UnbalancedOrientation).
        let a = unit_cube();
        let mut b_inv = translate(&unit_cube(), 1.0, 0.0, 0.0);
        for tri in &mut b_inv.triangles {
            tri.swap(1, 2);
        }
        let bad = merge_welded(&[a, b_inv]);
        let err = decompose_closed_shells(&bad)
            .expect_err("oppositely-oriented touching cubes must refuse");
        assert!(!err.fault_edges.is_empty());
        assert!(err.to_string().contains("edge(s) at fault"));
    }
}
