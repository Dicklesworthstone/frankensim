//! Constrained boundary recovery, conforming-Delaunay slice (bead
//! uee3 item 1): every PLC SEGMENT becomes a union of mesh edges by
//! recursive midpoint Steiner insertion — if (a, b) is not an edge of
//! the current tetrahedralization, insert the midpoint and recurse on
//! the halves (the classic stitching argument: sub-segments shorter
//! than the local feature size have empty diametral balls and are
//! Delaunay edges). The BOUNDARY CORRESPONDENCE table maps every
//! recovered sub-edge back to its parent segment BY CONSTRUCTION
//! (the recursion knows which points it created for which segment) —
//! and the battery re-verifies each recorded sub-edge against the
//! finished mesh anyway. Depth/budget caps are counted honestly
//! (`unrecovered`), never silently dropped. Segment Steiner midpoints
//! snap onto the original parent chord so a general-position segment
//! stays on the line under bisection. A second diagonal that crosses
//! the first at its centre adopts that existing vertex when bitwise
//! midpoints no longer match after a general-position rotation.
//!
//! INTERIOR FACET recovery ([`recover_facets`], the uee3/iw3l successor
//! slice): every SIMPLE planar PLC facet becomes a union of mesh FACES
//! by longest-edge midpoint bisection of a valid triangulation — the
//! 2D analogue of the segment argument (sub-triangles below the local
//! feature size have empty min-enclosing balls and are Delaunay faces).
//! The triangulation is EXACT-PREDICATE ROBUST: convex facets keep the
//! cheap fan (unchanged); NON-CONVEX facets are ear-clipped in the
//! facet plane using `orient2d` for the ear and containment tests
//! (bead iw3l item (a): interior/non-convex PLC facets) — a loop that
//! is not a simple non-degenerate polygon is counted `unrecovered`,
//! never faked. Steiner midpoints on INTERIOR triangulation edges are
//! snapped onto the parent facet's supporting plane (Newell normal
//! through the first loop vertex) so a planar facet stays planar under
//! bisection even when it is not axis-aligned. A point already on the
//! plane (`t == 0`) is left bitwise unchanged, which keeps the
//! axis-aligned identity. Constraint edges — the original loop and
//! every bisection descendant — keep the raw midpoint so two
//! non-coplanar parent facets that share a crease adopt the same
//! Steiner vertex.

use crate::delaunay::{GHOST, MeshError, Tetrahedralization};
use fs_exec::Cx;
use fs_ivl::{Sign, orient2d};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

/// Preserve the quoted, escaped OS-string diagnostic through Display.
struct RecoveryDumpPath<'a>(&'a std::ffi::OsString);

impl fmt::Display for RecoveryDumpPath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

/// Recovery policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryOptions {
    /// Bisection depth cap per segment (2^depth sub-edges at worst).
    pub max_depth: u32,
    /// Total Steiner budget.
    pub max_steiner: u32,
}

impl Default for RecoveryOptions {
    fn default() -> Self {
        RecoveryOptions {
            max_depth: 12,
            max_steiner: 4000,
        }
    }
}

/// Recovery evidence.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RecoveryStats {
    /// Segments requested.
    pub segments_in: u64,
    /// Segments fully recovered as edge chains.
    pub recovered: u64,
    /// Segments abandoned at a cap (HONESTY counter — must be zero
    /// for a pass).
    pub unrecovered: u64,
    /// Steiner points inserted on segments.
    pub steiner_inserted: u64,
    /// Deepest bisection level used.
    pub max_depth_used: u32,
    /// Sub-edges in the correspondence table.
    pub sub_edges: u64,
}

impl RecoveryStats {
    /// Canonical JSON ledger row.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"segments_in\":{},\"recovered\":{},\"unrecovered\":{},\
             \"steiner_inserted\":{},\"max_depth_used\":{},\"sub_edges\":{}}}",
            self.segments_in,
            self.recovered,
            self.unrecovered,
            self.steiner_inserted,
            self.max_depth_used,
            self.sub_edges
        )
    }
}

/// The boundary correspondence: every recovered sub-edge (sorted
/// vertex pair) with its parent segment index — the DWR mapping back
/// to source charts.
#[derive(Debug, Clone, Default)]
pub struct Correspondence {
    /// (sub-edge, parent segment) rows, deterministic order.
    pub rows: Vec<([u32; 2], u32)>,
}

/// Live mesh edge set, for the volumetric layer's diagnostics.
pub(crate) fn edge_set_of(tetra: &Tetrahedralization) -> BTreeSet<[u32; 2]> {
    edge_set(tetra)
}

/// The crate's segment membership test (parameter strictly inside `(a, b)`
/// within the chord tolerance), for the volumetric layer's Steiner
/// perturbation: a point on a chord must be moved ALONG it.
pub(crate) fn chord_parameter(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    parameter_on_segment(p, a, b)
}

/// The mesh vertices on the segment from `a` to `b`, both included, in that
/// order, for the volumetric layer.
pub(crate) fn chain_between(points: &[[f64; 3]], a: u32, b: u32) -> Vec<u32> {
    let mut chain = chain_on_chord(points, None, a, b);
    if chain[0] != a {
        chain.reverse();
    }
    chain
}

/// `snap_to_line` for the volumetric layer.
pub(crate) fn snap_point_to_line(point: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    snap_to_line(point, a, b)
}

/// `snap_to_plane` for the volumetric layer.
pub(crate) fn snap_point_to_plane(point: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    snap_to_plane(point, origin, normal)
}

/// Live mesh edge set (sorted vertex pairs of live real tets).
fn edge_set(tetra: &Tetrahedralization) -> BTreeSet<[u32; 2]> {
    let mut edges = BTreeSet::new();
    for tet in tetra.tets() {
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (a, b) = (tet[i], tet[j]);
                if a == GHOST || b == GHOST {
                    continue;
                }
                edges.insert(if a < b { [a, b] } else { [b, a] });
            }
        }
    }
    edges
}

/// Live real-tet count per edge: an edge exists iff its count is positive.
/// Kept current across insertions from the kernel's recorded cavity delta
/// (killed vertex sets out, created tets in) instead of rebuilding the whole
/// edge set after every Steiner point, which made segment recovery
/// O(Steiner x tets): MEASURED 2026-09-30, 1907 midpoints on a 5644-facet
/// perforated plate rebuilt a ~39k-edge set each time (a third of a solve).
struct EdgeCounts(BTreeMap<[u32; 2], u32>);

impl EdgeCounts {
    fn new(tetra: &Tetrahedralization) -> Self {
        let mut counts = Self(BTreeMap::new());
        for tet in tetra.tets() {
            counts.apply(tet, true);
        }
        counts
    }

    fn apply(&mut self, tet: [u32; 4], add: bool) {
        if tet.contains(&GHOST) {
            return;
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (a, b) = (tet[i], tet[j]);
                let key = if a < b { [a, b] } else { [b, a] };
                if add {
                    *self.0.entry(key).or_insert(0) += 1;
                } else if let Some(count) = self.0.get_mut(&key) {
                    *count -= 1;
                    if *count == 0 {
                        self.0.remove(&key);
                    }
                }
            }
        }
    }

    /// Account for the kernel's last successful insertion.
    fn apply_last_insertion(&mut self, tetra: &Tetrahedralization) {
        for &tet in &tetra.mesh.last_killed {
            self.apply(tet, false);
        }
        for &t in &tetra.mesh.last_created {
            self.apply(tetra.mesh.tets[t as usize], true);
        }
    }

    fn contains(&self, key: [u32; 2]) -> bool {
        self.0.contains_key(&key)
    }
}

fn insert_segment_midpoint(
    tetra: &mut Tetrahedralization,
    edges: &mut EdgeCounts,
    by_bits: &mut BTreeMap<[u64; 3], u32>,
    stats: &mut RecoveryStats,
    midpoint: ([f64; 3], [u64; 3]),
    depth: u32,
    segment: (usize, [u32; 2]),
) -> Option<u32> {
    let (mid, bits) = midpoint;
    let (sid, key) = segment;
    let new_idx = u32::try_from(tetra.mesh.points.len()).expect("point count fits u32");
    tetra.mesh.points.push(mid);
    if tetra.mesh.insert(new_idx) {
        stats.steiner_inserted += 1;
        stats.max_depth_used = stats.max_depth_used.max(depth + 1);
        by_bits.insert(bits, new_idx);
        edges.apply_last_insertion(tetra);
        debug_assert!(
            edges.0.keys().copied().eq(edge_set(tetra)),
            "incremental edge index diverged from a full rebuild"
        );
        if std::env::var_os("FS_MESH_TRACE_MIDPOINTS").is_some() && edges.contains(key) {
            eprintln!(
                "TRACE recovery: segment {sid} midpoint {new_idx} of sub-edge {key:?} left the edge alive"
            );
        }
        Some(new_idx)
    } else {
        // Keep the pushed point and the original honest collision failure.
        None
    }
}

fn initial_segment_chain(points: &[[f64; 3]], a: u32, b: u32) -> Vec<(f64, u32)> {
    let (oa, ob) = (points[a as usize], points[b as usize]);
    let mut chain = vec![(0.0, a), (1.0, b)];
    // Re-recovery adopts every vertex already on the parent chord.
    for v in chain_on_chord(points, None, a, b) {
        if v != a
            && v != b
            && let Some(t) = parameter_on_segment(points[v as usize], oa, ob)
        {
            chain.push((t, v));
        }
    }
    chain.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| {
                crate::delaunay::coord_key(points[x.1 as usize])
                    .cmp(&crate::delaunay::coord_key(points[y.1 as usize]))
            })
            .then_with(|| x.1.cmp(&y.1))
    });
    chain
}

fn record_segment_chain(
    chain: &[(f64, u32)],
    edges: &EdgeCounts,
    table: &mut Correspondence,
    sid: usize,
    stats: &mut RecoveryStats,
) -> bool {
    let mut all_edges = true;
    let sid32 = u32::try_from(sid).expect("segment count fits u32");
    for w in chain.windows(2) {
        let (u, v) = (w[0].1, w[1].1);
        let key = if u < v { [u, v] } else { [v, u] };
        if edges.contains(key) {
            table.rows.push((key, sid32));
            stats.sub_edges += 1;
        } else {
            all_edges = false;
        }
    }
    all_edges
}

fn trace_unrecovered_segment(
    tetra: &Tetrahedralization,
    edges: &EdgeCounts,
    chain: &[(f64, u32)],
    stats: &RecoveryStats,
    segment: (usize, [u32; 2]),
    original: [[f64; 3]; 2],
    failed: bool,
) {
    let (sid, [a, b]) = segment;
    let [oa, ob] = original;
    let missing: Vec<String> = chain
        .windows(2)
        .filter(|w| {
            let (u, v) = (w[0].1, w[1].1);
            !edges.contains(if u < v { [u, v] } else { [v, u] })
        })
        .map(|w| format!("[{:.6}..{:.6}]", w[0].0, w[1].0))
        .collect();
    eprintln!(
        "TRACE segments: segment {sid} ({a}-{b}) FAILED: chain {} vertices, depth-capped {failed}, missing sub-edges {}: {} (steiner so far {}, duplicates_skipped {}, exhaustive_locates {})",
        chain.len(),
        missing.len(),
        missing.join(" "),
        stats.steiner_inserted,
        tetra.mesh.stats.duplicates_skipped,
        tetra.mesh.stats.exhaustive_locates
    );
    // Anatomy of the first missing sub-edge, retaining the original scan.
    if let Some(w) = chain.windows(2).find(|w| {
        let (u, v) = (w[0].1, w[1].1);
        !edges.contains(if u < v { [u, v] } else { [v, u] })
    }) {
        let (u, v) = (w[0].1, w[1].1);
        let (pu, pv) = (tetra.mesh.points[u as usize], tetra.mesh.points[v as usize]);
        let dist =
            ((pu[0] - pv[0]).powi(2) + (pu[1] - pv[1]).powi(2) + (pu[2] - pv[2]).powi(2)).sqrt();
        let mut touch_u = 0;
        let mut touch_v = 0;
        let mut both = 0;
        let mut hull_u = false;
        let mut hull_v = false;
        for (ti, tet) in tetra.mesh.tets.iter().enumerate() {
            if !tetra.mesh.alive[ti] {
                continue;
            }
            let ghost = tet[3] == GHOST;
            let has_u = tet.contains(&u);
            let has_v = tet.contains(&v);
            if ghost {
                hull_u |= has_u;
                hull_v |= has_v;
                continue;
            }
            touch_u += usize::from(has_u);
            touch_v += usize::from(has_v);
            both += usize::from(has_u && has_v);
        }
        let along = parameter_on_segment(pv, oa, ob).or_else(|| parameter_on_segment(pu, oa, ob));
        eprintln!(
            "TRACE segments:   first missing ({u},{v}): |uv| {dist:.3e} m, live tets touching u {touch_u} v {touch_v} both {both}, hull u {hull_u} v {hull_v}, on-segment parameter {along:?}"
        );
    }
}

/// Recover every PLC segment as a chain of mesh edges. Segment
/// endpoints are indices into the ORIGINAL input points (before any
/// Steiner insertion).
///
/// # Errors
/// [`MeshError::Cancelled`] between insertions.
///
/// # Panics
/// Only on kernel programmer contracts.
pub fn recover_segments(
    tetra: &mut Tetrahedralization,
    segments: &[[u32; 2]],
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(RecoveryStats, Correspondence), MeshError> {
    let mut stats = RecoveryStats {
        segments_in: segments.len() as u64,
        ..RecoveryStats::default()
    };
    let mut table = Correspondence::default();
    let mut edges = EdgeCounts::new(tetra);
    // Coordinate-bits index: a bisection midpoint that ALREADY exists
    // as a vertex (segments crossing at a shared midpoint — the four
    // body diagonals of a box all meet at its center) is ADOPTED, not
    // abandoned: bitwise equality to the exact midpoint of on-segment
    // endpoints puts the twin on the segment by construction.
    let mut by_bits: std::collections::BTreeMap<[u64; 3], u32> = tetra
        .mesh
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
                u32::try_from(i).expect("point count fits u32"),
            )
        })
        .collect();
    for (sid, &[a, b]) in segments.iter().enumerate() {
        cx.checkpoint()?;
        // Chain of on-segment vertices, kept in parameter order: the
        // recursion only ever SPLITS an interval, so a sorted list of
        // (dyadic parameter, vertex) is the whole bookkeeping.
        let (oa, ob) = (tetra.mesh.points[a as usize], tetra.mesh.points[b as usize]);
        // Vertices already ON the chord (a re-mesh after Steiner
        // perturbation, or a refinement re-recovery) are part of the chain
        // from the start: a sub-edge that skipped one could never be a mesh
        // edge, and bisection would only mint midpoints beside it until the
        // depth cap. A fresh PLC has none, so its chain is unchanged.
        let mut chain = initial_segment_chain(&tetra.mesh.points, a, b);
        // Work stack of open sub-intervals (param lo, vert lo, param
        // hi, vert hi, depth).
        let mut stack: Vec<(f64, u32, f64, u32, u32)> = chain
            .windows(2)
            .map(|w| (w[0].0, w[0].1, w[1].0, w[1].1, 0))
            .collect();
        let mut failed = false;
        while let Some((tlo, vlo, thi, vhi, depth)) = stack.pop() {
            let key = if vlo < vhi { [vlo, vhi] } else { [vhi, vlo] };
            if edges.contains(key) {
                continue;
            }
            if depth >= opts.max_depth || stats.steiner_inserted >= u64::from(opts.max_steiner) {
                failed = true;
                continue;
            }
            // Midpoint Steiner point (exact halving of the parameter;
            // coordinates via f64::midpoint per axis, then snapped onto
            // the ORIGINAL parent segment so later generations cannot
            // walk off a general-position chord).
            let (pa, pb) = (
                tetra.mesh.points[vlo as usize],
                tetra.mesh.points[vhi as usize],
            );
            let mid = snap_to_line(
                [
                    f64::midpoint(pa[0], pb[0]),
                    f64::midpoint(pa[1], pb[1]),
                    f64::midpoint(pa[2], pb[2]),
                ],
                oa,
                ob,
            );
            let bits = [mid[0].to_bits(), mid[1].to_bits(), mid[2].to_bits()];
            let split = if let Some(&twin) = by_bits.get(&bits) {
                // Adopt the existing on-segment vertex.
                Some(twin)
            } else if let Some(twin) = adopt_on_segment(&tetra.mesh.points, oa, ob, mid) {
                // Crossing PLC diagonals after a general-position
                // rotation do not share bitwise midpoints. The first
                // diagonal's centre still lies on the second chord.
                Some(twin)
            } else {
                insert_segment_midpoint(
                    tetra,
                    &mut edges,
                    &mut by_bits,
                    &mut stats,
                    (mid, bits),
                    depth,
                    (sid, key),
                )
            };
            if let Some(v) = split {
                let tmid = f64::midpoint(tlo, thi);
                let pos = chain
                    .binary_search_by(|(t, _)| t.partial_cmp(&tmid).expect("finite"))
                    .unwrap_err();
                chain.insert(pos, (tmid, v));
                stack.push((tlo, vlo, tmid, v, depth + 1));
                stack.push((tmid, v, thi, vhi, depth + 1));
            } else {
                failed = true;
            }
            if stats.steiner_inserted.is_multiple_of(64) {
                cx.checkpoint()?;
            }
        }
        // Verify the finished chain edge-by-edge against the mesh and
        // record the correspondence.
        let all_edges = record_segment_chain(&chain, &edges, &mut table, sid, &mut stats);
        if all_edges && !failed {
            stats.recovered += 1;
        } else {
            stats.unrecovered += 1;
            if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
                trace_unrecovered_segment(
                    tetra,
                    &edges,
                    &chain,
                    &stats,
                    (sid, [a, b]),
                    [oa, ob],
                    failed,
                );
            }
        }
    }
    table.rows.sort_by_key(|&(edge, sid)| (sid, edge));
    Ok((stats, table))
}

/// Facet-recovery evidence.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FacetRecoveryStats {
    /// Facets requested.
    pub facets_in: u64,
    /// Facets fully recovered as face unions.
    pub recovered: u64,
    /// Facets abandoned at a cap (HONESTY counter).
    pub unrecovered: u64,
    /// Steiner points inserted on facets.
    pub steiner_inserted: u64,
    /// Bisection rounds used (worst facet).
    pub rounds_used: u32,
    /// Sub-faces in the correspondence table.
    pub sub_faces: u64,
}

impl FacetRecoveryStats {
    /// Canonical JSON ledger row.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"facets_in\":{},\"recovered\":{},\"unrecovered\":{},\
             \"steiner_inserted\":{},\"rounds_used\":{},\"sub_faces\":{}}}",
            self.facets_in,
            self.recovered,
            self.unrecovered,
            self.steiner_inserted,
            self.rounds_used,
            self.sub_faces
        )
    }
}

/// The facet correspondence: every recovered sub-face (sorted vertex
/// triple) with its parent facet index.
#[derive(Debug, Clone, Default)]
pub struct FacetCorrespondence {
    /// (sub-face, parent facet) rows, deterministic order.
    pub rows: Vec<([u32; 3], u32)>,
}

/// A planar PLC facet defined by an outer simple boundary loop and zero or
/// more disjoint inner simple hole loops in the same supporting plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolygonalFacet {
    /// Outer boundary loop vertex indices (into the original mesh points).
    pub outer: Vec<u32>,
    /// Inner hole boundary loops (each simple, disjoint, and strictly inside `outer`).
    pub holes: Vec<Vec<u32>>,
}

impl PolygonalFacet {
    /// A simple single-loop facet without holes.
    #[must_use]
    pub const fn simple(outer: Vec<u32>) -> Self {
        Self {
            outer,
            holes: Vec::new(),
        }
    }

    /// A planar facet with an outer boundary loop and inner hole loops.
    #[must_use]
    pub const fn with_holes(outer: Vec<u32>, holes: Vec<Vec<u32>>) -> Self {
        Self { outer, holes }
    }

    fn boundary_loops(&self) -> impl Iterator<Item = &[u32]> {
        std::iter::once(self.outer.as_slice()).chain(self.holes.iter().map(Vec::as_slice))
    }
}

/// Live mesh face set (sorted vertex triples of live real tets).
/// Live real faces → the apex of each incident real tet (`GHOST` in the
/// second slot of a hull face). Which side of a facet's plane those apexes
/// lie on is what tells a tiling apart from a double cover
/// (`coplanar_tiling`).
type FaceApexes = std::collections::BTreeMap<[u32; 3], [u32; 2]>;

/// The indices a facet-recovery pass reuses for one state of the mesh: the
/// face map, the faces incident to each vertex, and the vertices sorted by x.
///
/// Facet recovery asks the same two questions of every facet — "which faces
/// lie in this facet's plane" and "which vertices lie on this chord" — and
/// answering either by walking the whole mesh makes a pass O(facets × mesh).
/// Both are answered here from the facet's own bounding box: a vertex on a
/// facet is inside that box by definition, and a face can only tile the facet
/// if all three of its vertices are.
struct MeshIndex {
    faces: FaceApexes,
    vertex_faces: BTreeMap<u32, Vec<[u32; 3]>>,
    by_x: Vec<(f64, u32)>,
    /// Points already entered in `by_x` (every pushed point, inserted or
    /// not, exactly as a rebuild enumerates them).
    points_seen: usize,
}

/// One kernel insertion's effect on the real tets: the killed and created
/// vertex sets, captured at insertion time (later insertions reuse slots).
struct InsertionDelta {
    killed: Vec<[u32; 4]>,
    created: Vec<[u32; 4]>,
}

impl InsertionDelta {
    fn capture(tetra: &Tetrahedralization) -> Self {
        InsertionDelta {
            killed: tetra.mesh.last_killed.clone(),
            created: tetra
                .mesh
                .last_created
                .iter()
                .map(|&t| tetra.mesh.tets[t as usize])
                .collect(),
        }
    }
}

fn tet_faces(tet: [u32; 4]) -> [([u32; 3], u32); 4] {
    let mut out = [([0u32; 3], 0u32); 4];
    for (skip, slot) in out.iter_mut().enumerate() {
        let mut f = [0u32; 3];
        let mut j = 0;
        for (i, &v) in tet.iter().enumerate() {
            if i != skip {
                f[j] = v;
                j += 1;
            }
        }
        f.sort_unstable();
        *slot = (f, tet[skip]);
    }
    out
}

impl MeshIndex {
    fn build(tetra: &Tetrahedralization) -> Self {
        let faces = face_set(tetra);
        let mut vertex_faces: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
        for face in faces.keys() {
            for &v in face {
                vertex_faces.entry(v).or_default().push(*face);
            }
        }
        let mut by_x: Vec<(f64, u32)> = tetra
            .mesh
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| (p[0], u32::try_from(i).expect("point count fits u32")))
            .collect();
        by_x.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let points_seen = tetra.mesh.points.len();
        MeshIndex {
            faces,
            vertex_faces,
            by_x,
            points_seen,
        }
    }

    /// Bring the index to the mesh state after `deltas`, exactly as a fresh
    /// [`MeshIndex::build`] would see it (apex slots compared as a set, which
    /// is how every consumer reads them). Rebuilding after each facet's
    /// Steiner insertion made facet recovery O(insertions x tets): MEASURED
    /// 2026-09-30 at a third of a 16.6k-facet mesh.
    fn apply(&mut self, tetra: &Tetrahedralization, deltas: &mut Vec<InsertionDelta>) {
        for delta in deltas.drain(..) {
            for &tet in delta.killed.iter().filter(|tet| tet[3] != GHOST) {
                for (face, apex) in tet_faces(tet) {
                    let Some(slots) = self.faces.get_mut(&face) else {
                        continue;
                    };
                    if slots[0] == apex {
                        slots[0] = slots[1];
                        slots[1] = GHOST;
                    } else if slots[1] == apex {
                        slots[1] = GHOST;
                    }
                    if slots[0] == GHOST {
                        self.faces.remove(&face);
                        for v in face {
                            if let Some(list) = self.vertex_faces.get_mut(&v) {
                                list.retain(|f| *f != face);
                                if list.is_empty() {
                                    self.vertex_faces.remove(&v);
                                }
                            }
                        }
                    }
                }
            }
            for &tet in delta.created.iter().filter(|tet| tet[3] != GHOST) {
                for (face, apex) in tet_faces(tet) {
                    if let Some(slots) = self.faces.get_mut(&face) {
                        slots[1] = apex;
                    } else {
                        self.faces.insert(face, [apex, GHOST]);
                        for v in face {
                            self.vertex_faces.entry(v).or_default().push(face);
                        }
                    }
                }
            }
        }
        for (i, p) in tetra.mesh.points.iter().enumerate().skip(self.points_seen) {
            let entry = (p[0], u32::try_from(i).expect("point count fits u32"));
            let at = self
                .by_x
                .partition_point(|e| e.0.total_cmp(&entry.0).then(e.1.cmp(&entry.1)).is_lt());
            self.by_x.insert(at, entry);
        }
        self.points_seen = tetra.mesh.points.len();
        debug_assert!(
            self.matches(&MeshIndex::build(tetra)),
            "incremental mesh index diverged"
        );
    }

    /// Equality as the consumers read the index (debug cross-check).
    fn matches(&self, other: &MeshIndex) -> bool {
        let set = |slots: &[u32; 2]| {
            let mut s = *slots;
            s.sort_unstable();
            s
        };
        let sorted = |map: &BTreeMap<u32, Vec<[u32; 3]>>| -> Vec<(u32, Vec<[u32; 3]>)> {
            map.iter()
                .map(|(v, list)| {
                    let mut list = list.clone();
                    list.sort_unstable();
                    (*v, list)
                })
                .collect()
        };
        self.faces.len() == other.faces.len()
            && self
                .faces
                .iter()
                .zip(&other.faces)
                .all(|((fa, sa), (fb, sb))| fa == fb && set(sa) == set(sb))
            && sorted(&self.vertex_faces) == sorted(&other.vertex_faces)
            && self.by_x == other.by_x
    }

    /// The vertices whose x coordinate lies in `[lo, hi]`, in index order
    /// within equal coordinates (deterministic).
    fn in_x_range(&self, lo: f64, hi: f64) -> &[(f64, u32)] {
        let start = self.by_x.partition_point(|(x, _)| *x < lo);
        let end = self.by_x.partition_point(|(x, _)| *x <= hi);
        &self.by_x[start..end]
    }
}

fn face_set(tetra: &Tetrahedralization) -> FaceApexes {
    let mut faces = FaceApexes::new();
    for tet in tetra.tets() {
        for skip in 0..4 {
            let mut f = [0u32; 3];
            let mut j = 0;
            for (i, &vertex) in tet.iter().enumerate() {
                if i != skip {
                    f[j] = vertex;
                    j += 1;
                }
            }
            f.sort_unstable();
            let slots = faces.entry(f).or_insert([GHOST, GHOST]);
            if slots[0] == GHOST {
                slots[0] = tet[skip];
            } else {
                slots[1] = tet[skip];
            }
        }
    }
    faces
}

/// Project a facet loop to 2D by dropping the DOMINANT-normal axis and keeping
/// the two remaining coordinates VERBATIM (exact sub-coordinates, so `orient2d`
/// on them stays exact). Newell's method gives a robust normal for any
/// near-planar simple loop.
/// Newell's polygon normal. Used both to pick the 2-D drop axis and
/// to snap Steiner midpoints back onto the supporting plane.
fn newell_normal(points: &[[f64; 3]], loop_verts: &[u32]) -> [f64; 3] {
    let m = loop_verts.len();
    let mut nrm = [0.0f64; 3];
    for i in 0..m {
        let a = points[loop_verts[i] as usize];
        let b = points[loop_verts[(i + 1) % m] as usize];
        nrm[0] += (a[1] - b[1]) * (a[2] + b[2]);
        nrm[1] += (a[2] - b[2]) * (a[0] + b[0]);
        nrm[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    nrm
}

/// Existing vertex on `ab` closest to `target`, if it is within
/// `1e-12` of the chord length of both the line and the target.
fn adopt_on_segment(
    points: &[[f64; 3]],
    a: [f64; 3],
    b: [f64; 3],
    target: [f64; 3],
) -> Option<u32> {
    let scale2 = (b[0] - a[0]).mul_add(
        b[0] - a[0],
        (b[1] - a[1]).mul_add(b[1] - a[1], (b[2] - a[2]) * (b[2] - a[2])),
    );
    let tol2 = 1e-24 * scale2.max(1.0);
    let mut best: Option<(u32, f64)> = None;
    for (i, p) in points.iter().enumerate() {
        if parameter_on_segment(*p, a, b).is_none() {
            continue;
        }
        let d2 = (p[0] - target[0]).mul_add(
            p[0] - target[0],
            (p[1] - target[1]).mul_add(p[1] - target[1], (p[2] - target[2]) * (p[2] - target[2])),
        );
        if d2 > tol2 {
            continue;
        }
        let better = match best {
            None => true,
            Some((_, bd)) => d2 < bd,
        };
        if better {
            best = Some((u32::try_from(i).expect("point count fits u32"), d2));
        }
    }
    best.map(|(i, _)| i)
}

/// Existing vertex within the segment tolerance (`1e-12` of the chord
/// `ab`) of `target`, closest first — the facet-recovery twin of
/// [`adopt_on_segment`] for midpoints that need not lie on a segment.
fn adopt_near(points: &[[f64; 3]], a: [f64; 3], b: [f64; 3], target: [f64; 3]) -> Option<u32> {
    let scale2 = (b[0] - a[0]).mul_add(
        b[0] - a[0],
        (b[1] - a[1]).mul_add(b[1] - a[1], (b[2] - a[2]) * (b[2] - a[2])),
    );
    let tol2 = 1e-24 * scale2.max(1.0);
    let mut best: Option<(u32, f64)> = None;
    for (i, p) in points.iter().enumerate() {
        let d2 = (p[0] - target[0]).mul_add(
            p[0] - target[0],
            (p[1] - target[1]).mul_add(p[1] - target[1], (p[2] - target[2]) * (p[2] - target[2])),
        );
        if d2 > tol2 {
            continue;
        }
        if best.is_none_or(|(_, bd)| d2 < bd) {
            best = Some((u32::try_from(i).expect("point count fits u32"), d2));
        }
    }
    best.map(|(i, _)| i)
}

/// Parameter `t ∈ (0, 1)` if `p` lies on the open segment `ab`
/// within a relative residual of `1e-12` of the chord length.
fn parameter_on_segment(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let dd = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
    if dd == 0.0 || !dd.is_finite() {
        return None;
    }
    let w = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = w[0].mul_add(d[0], w[1].mul_add(d[1], w[2] * d[2])) / dd;
    if t <= 0.0 || t >= 1.0 {
        return None;
    }
    let q = [
        t.mul_add(d[0], a[0]),
        t.mul_add(d[1], a[1]),
        t.mul_add(d[2], a[2]),
    ];
    let res2 = (p[0] - q[0]).mul_add(
        p[0] - q[0],
        (p[1] - q[1]).mul_add(p[1] - q[1], (p[2] - q[2]) * (p[2] - q[2])),
    );
    if res2 > 1e-24 * dd {
        return None;
    }
    Some(t)
}

fn sorted2(a: u32, b: u32) -> [u32; 2] {
    if a < b { [a, b] } else { [b, a] }
}

/// Vertex `i` lies strictly between the chord endpoints `a` and `b` within
/// the segment tolerance. The chord is evaluated with its endpoints in index
/// order so that the two facets sharing a segment — which walk it in
/// opposite directions — reach the same verdict on every vertex near it.
fn on_chord(points: &[[f64; 3]], i: u32, a: u32, b: u32) -> bool {
    let [p, q, r] = [i, a, b].map(|v| points[v as usize]);
    let reach = (0..3).map(|k| (q[k] - r[k]).abs()).fold(0.0, f64::max);
    // Most points are far from it. The margin is wide of the segment tolerance.
    if (0..3).any(|k| p[k] < q[k].min(r[k]) - 1e-9 * reach || p[k] > q[k].max(r[k]) + 1e-9 * reach)
    {
        return false;
    }
    let (lo, hi) = if (crate::delaunay::coord_key(points[a as usize]), a)
        <= (crate::delaunay::coord_key(points[b as usize]), b)
    {
        (a, b)
    } else {
        (b, a)
    };
    parameter_on_segment(points[i as usize], points[lo as usize], points[hi as usize]).is_some()
}

/// Every mesh vertex on the chord `(a, b)` — its endpoints and each vertex
/// within the segment tolerance of it — in parameter order from the lower
/// coordinate endpoint to the higher. Consecutive pairs are the sub-edges any
/// tiling that touches this segment must use as its free edges: a chain that
/// skipped a vertex would pass a rounding hair from it, and the facet across
/// the segment, tiled through that vertex, would then not meet this one.
/// `index` restricts the search to the chord's x slab; `None` scans every
/// point, which is what segment recovery does because it mutates the mesh
/// between chords and has nothing to index.
fn chain_on_chord(points: &[[f64; 3]], index: Option<&MeshIndex>, a: u32, b: u32) -> Vec<u32> {
    let (lo, hi) = if (crate::delaunay::coord_key(points[a as usize]), a)
        <= (crate::delaunay::coord_key(points[b as usize]), b)
    {
        (a, b)
    } else {
        (b, a)
    };
    let (pa, pb) = (points[lo as usize], points[hi as usize]);
    let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let pad = 1e-12 * d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2])).sqrt();
    let min = [
        pa[0].min(pb[0]) - pad,
        pa[1].min(pb[1]) - pad,
        pa[2].min(pb[2]) - pad,
    ];
    let max = [
        pa[0].max(pb[0]) + pad,
        pa[1].max(pb[1]) + pad,
        pa[2].max(pb[2]) + pad,
    ];
    let mut on: Vec<(f64, u32)> = vec![(0.0, lo), (1.0, hi)];
    let mut consider = |i: u32| {
        let p = points[i as usize];
        if i == lo
            || i == hi
            || p[0] < min[0]
            || p[0] > max[0]
            || p[1] < min[1]
            || p[1] > max[1]
            || p[2] < min[2]
            || p[2] > max[2]
        {
            return;
        }
        if let Some(t) = parameter_on_segment(p, pa, pb) {
            on.push((t, i));
        }
    };
    match index {
        Some(index) => {
            for &(_, i) in index.in_x_range(min[0], max[0]) {
                consider(i);
            }
        }
        None => {
            for i in 0..u32::try_from(points.len()).expect("point count fits u32") {
                consider(i);
            }
        }
    }
    on.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| {
                crate::delaunay::coord_key(points[x.1 as usize])
                    .cmp(&crate::delaunay::coord_key(points[y.1 as usize]))
            })
            .then_with(|| x.1.cmp(&y.1))
    });
    on.into_iter().map(|(_, v)| v).collect()
}

/// The free edges every tiling of the facet must have: the consecutive
/// pairs of each loop edge's chord chain.
fn required_boundary(
    points: &[[f64; 3]],
    index: Option<&MeshIndex>,
    loop_verts: &[u32],
) -> BTreeSet<[u32; 2]> {
    let n = loop_verts.len();
    let mut required = BTreeSet::new();
    for k in 0..n {
        let chain = chain_on_chord(points, index, loop_verts[k], loop_verts[(k + 1) % n]);
        for w in chain.windows(2) {
            required.insert(sorted2(w[0], w[1]));
        }
    }
    required
}

/// Edges used by exactly one of `tiles`; `None` when some edge is used more
/// than twice (not a tiling of anything).
fn free_edges(tiles: &[[u32; 3]]) -> Option<BTreeSet<[u32; 2]>> {
    let mut edge_use: std::collections::BTreeMap<[u32; 2], u32> = std::collections::BTreeMap::new();
    for t in tiles {
        for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edge_use.entry(sorted2(x, y)).or_insert(0) += 1;
        }
    }
    let mut free = BTreeSet::new();
    for (edge, uses) in edge_use {
        match uses {
            1 => {
                free.insert(edge);
            }
            2 => {}
            _ => return None,
        }
    }
    Some(free)
}

/// Orthogonal projection onto the line through `a` and `b`. A point
/// already on the line is returned unchanged so axis-aligned bitwise
/// identity and concurrent-segment twins survive.
fn snap_to_line(point: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let dd = d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2]));
    if dd == 0.0 || !dd.is_finite() {
        return point;
    }
    let w = [point[0] - a[0], point[1] - a[1], point[2] - a[2]];
    let t = w[0].mul_add(d[0], w[1].mul_add(d[1], w[2] * d[2])) / dd;
    let q = [
        t.mul_add(d[0], a[0]),
        t.mul_add(d[1], a[1]),
        t.mul_add(d[2], a[2]),
    ];
    if q.iter()
        .zip(&point)
        .all(|(a, b)| a.partial_cmp(b) == Some(std::cmp::Ordering::Equal))
    {
        return point;
    }
    q
}

/// Orthogonal projection onto the plane through `origin` with
/// unnormalized `normal`. A point already on the plane (`t == 0`) is
/// returned unchanged so axis-aligned bitwise identity survives.
fn snap_to_plane(point: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let nn = normal[0].mul_add(
        normal[0],
        normal[1].mul_add(normal[1], normal[2] * normal[2]),
    );
    if nn == 0.0 || !nn.is_finite() {
        return point;
    }
    let w0 = point[0] - origin[0];
    let w1 = point[1] - origin[1];
    let w2 = point[2] - origin[2];
    let t = w0.mul_add(normal[0], w1.mul_add(normal[1], w2 * normal[2])) / nn;
    if t == 0.0 {
        return point;
    }
    [
        point[0] - t * normal[0],
        point[1] - t * normal[1],
        point[2] - t * normal[2],
    ]
}

fn project_facet(points: &[[f64; 3]], loop_verts: &[u32]) -> Vec<[f64; 2]> {
    let (u, v) = plane_axes(newell_normal(points, loop_verts));
    loop_verts
        .iter()
        .map(|&idx| {
            let p = points[idx as usize];
            [p[u], p[v]]
        })
        .collect()
}

/// The two coordinate axes a plane with normal `nrm` projects onto: drop
/// the dominant axis (largest |component|) and keep the other two in
/// ascending axis order (a fixed, deterministic choice).
fn plane_axes(nrm: [f64; 3]) -> (usize, usize) {
    let mut ax = 0usize;
    let mut best = nrm[0].abs();
    for (a, &c) in nrm.iter().enumerate().skip(1) {
        if c.abs() > best {
            best = c.abs();
            ax = a;
        }
    }
    match ax {
        0 => (1usize, 2usize),
        1 => (0usize, 2usize),
        _ => (0usize, 1usize),
    }
}

/// True iff the projected simple polygon is convex (every turn one way;
/// collinear vertices allowed). Convex facets keep the exact fan triangulation.
fn is_convex(proj: &[[f64; 2]]) -> bool {
    let n = proj.len();
    let mut sign = 0i8;
    for i in 0..n {
        let a = proj[(i + n - 1) % n];
        let b = proj[i];
        let c = proj[(i + 1) % n];
        match orient2d(a, b, c) {
            Sign::Positive => {
                if sign < 0 {
                    return false;
                }
                sign = 1;
            }
            Sign::Negative => {
                if sign > 0 {
                    return false;
                }
                sign = -1;
            }
            Sign::Zero => {}
        }
    }
    true
}

/// Closed-region containment via exact `orient2d`: is `p` inside triangle
/// `(a, b, c)` (oriented `ccw`), boundary included?
fn in_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], ccw: bool) -> bool {
    for (x, y) in [(a, b), (b, c), (c, a)] {
        match orient2d(x, y, p) {
            Sign::Zero => {}
            Sign::Positive => {
                if !ccw {
                    return false;
                }
            }
            Sign::Negative => {
                if ccw {
                    return false;
                }
            }
        }
    }
    true
}

/// Ear-clipping triangulation of a SIMPLE (convex or non-convex) planar facet
/// loop, exact-predicate robust: `orient2d` decides both the convex-corner test
/// and the ear-emptiness test, and the scan clips the FIRST valid ear in index
/// order (deterministic). Returns the triangle vertex triples (original point
/// indices), or `None` if the loop is not a simple non-degenerate polygon (an
/// HONEST failure — the caller counts it `unrecovered`).
fn ear_clip(proj: &[[f64; 2]], loop_verts: &[u32]) -> Option<Vec<[u32; 3]>> {
    let m = loop_verts.len();
    if m < 3 {
        return None;
    }
    // Signed area (shoelace) → orientation; zero area is degenerate.
    let mut area2 = 0.0f64;
    for i in 0..m {
        let a = proj[i];
        let b = proj[(i + 1) % m];
        area2 += a[0].mul_add(b[1], -(b[0] * a[1]));
    }
    if area2 == 0.0 {
        return None;
    }
    let ccw = area2 > 0.0;
    let mut poly: Vec<usize> = (0..m).collect();
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(m - 2);
    // Each successful pass removes one vertex; `m` passes is the hard ceiling.
    for _ in 0..m {
        if poly.len() == 3 {
            break;
        }
        let n = poly.len();
        let mut clipped = false;
        for i in 0..n {
            let ip = poly[(i + n - 1) % n];
            let ic = poly[i];
            let inx = poly[(i + 1) % n];
            let convex = matches!(
                (orient2d(proj[ip], proj[ic], proj[inx]), ccw),
                (Sign::Positive, true) | (Sign::Negative, false)
            );
            if !convex {
                continue; // reflex or collinear corner is never an ear
            }
            let empty = poly.iter().all(|&k| {
                k == ip
                    || k == ic
                    || k == inx
                    || !in_triangle(proj[k], proj[ip], proj[ic], proj[inx], ccw)
            });
            if empty {
                tris.push([loop_verts[ip], loop_verts[ic], loop_verts[inx]]);
                poly.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            return None; // no ear found → not a simple polygon
        }
    }
    if poly.len() != 3 {
        return None;
    }
    tris.push([
        loop_verts[poly[0]],
        loop_verts[poly[1]],
        loop_verts[poly[2]],
    ]);
    Some(tris)
}

/// Coplanar mesh faces that TILE the triangular facet `loop_verts`,
/// whichever diagonals the kernel chose.
///
/// The bisection driver above asks for one particular triangulation of
/// the facet (its own sub-triangles). That is a SUFFICIENT condition,
/// not the definition: a facet is recovered when SOME set of mesh faces
/// in its plane tiles it. The two differ exactly on co-circular ties —
/// an axis-aligned rectangle's four corners share a circle, the
/// kernel's symbolic perturbation picks one diagonal, and midpoint
/// bisection only manufactures smaller squares with the same tie, so
/// the old test could starve at the round cap on geometry the mesh had
/// in fact conformed to. Every facet edge is a recovered segment
/// (a chain of mesh edges), so no mesh face in the plane can straddle
/// the facet boundary; hence the faces with all three vertices inside
/// or on the facet tile it iff every edge used by exactly one of them
/// lies on the facet boundary. Vertex membership is by provenance and
/// the crate's segment tolerance (see the classifier below); a vertex
/// that is not recognised simply does not count, which can only delay
/// recognition, never fake it. Simple polygonal loops additionally require
/// exact projected containment of each face and edge; vertices alone cannot
/// distinguish a tile from a triangle that bridges a non-convex notch.
/// A vertex IN the facet's plane and STRICTLY inside its triangle, by the
/// same relative tolerance the segment classifier uses (1e-12 of the facet
/// scale). Constrained refinement inserts facet split points that no facet
/// minted; a valid PLC has no other vertex there, so recognising such a
/// point by geometry lets the next recovery pass adopt it into the tiling
/// instead of calling the facet broken.
fn inside_facet_interior(p: [f64; 3], corners: &[[f64; 3]; 3]) -> bool {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let u = sub(corners[1], corners[0]);
    let v = sub(corners[2], corners[0]);
    let w = sub(p, corners[0]);
    let n = cross(u, v);
    let nn = dot(n, n);
    if nn == 0.0 || !nn.is_finite() {
        return false;
    }
    let scale2 = dot(u, u).max(dot(v, v));
    let h = dot(n, w);
    if h * h > 1e-24 * nn * scale2 {
        return false;
    }
    let inv = 1.0 / nn;
    let s = dot(cross(w, v), n) * inv;
    let t = dot(cross(u, w), n) * inv;
    let eps = 1e-12;
    s > eps && t > eps && s + t < 1.0 - eps
}

/// Diagnostic twin of [`coplanar_tiling`] (trace only): lists the faces whose
/// three vertices are geometrically in the facet's plane and within its
/// triangle (loose test), each vertex's classification, and the free edges
/// that stop the tiling from closing.
fn explain_tiling(
    points: &[[f64; 3]],
    faces: &FaceApexes,
    loop_verts: &[u32],
    interior: &BTreeSet<u32>,
) -> String {
    if loop_verts.len() != 3 {
        return "non-triangular loop".to_string();
    }
    let corners = [loop_verts[0], loop_verts[1], loop_verts[2]];
    let cp = [
        points[corners[0] as usize],
        points[corners[1] as usize],
        points[corners[2] as usize],
    ];
    let classify = |i: u32| -> Option<u8> {
        let mut bits = 0u8;
        for k in 0..3 {
            let a = corners[k];
            let b = corners[(k + 1) % 3];
            if i == a
                || i == b
                || parameter_on_segment(points[i as usize], cp[k], cp[(k + 1) % 3]).is_some()
            {
                bits |= 1 << k;
            }
        }
        if bits != 0 {
            Some(bits)
        } else if interior.contains(&i) || inside_facet_interior(points[i as usize], &cp) {
            Some(0)
        } else {
            None
        }
    };
    // Loose geometric membership: in the plane (1e-9 relative) and inside the
    // triangle (barycentric within 1e-6).
    let loose = |i: u32| -> bool {
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let u = sub(cp[1], cp[0]);
        let v = sub(cp[2], cp[0]);
        let w = sub(points[i as usize], cp[0]);
        let n = cross(u, v);
        let nn = dot(n, n);
        let scale2 = dot(u, u).max(dot(v, v));
        let h = dot(n, w);
        if h * h > 1e-18 * nn * scale2 {
            return false;
        }
        let s = dot(cross(w, v), n) / nn;
        let tt = dot(cross(u, w), n) / nn;
        s > -1e-6 && tt > -1e-6 && s + tt < 1.0 + 1e-6
    };
    let mut out = String::new();
    let mut tiles = 0usize;
    let mut edge_use: std::collections::BTreeMap<[u32; 2], (u32, u8)> =
        std::collections::BTreeMap::new();
    for face in faces.keys() {
        if !(loose(face[0]) && loose(face[1]) && loose(face[2])) {
            continue;
        }
        let c = [classify(face[0]), classify(face[1]), classify(face[2])];
        if c.iter().any(Option::is_none) {
            write!(out, " face{face:?} unclassified {c:?};")
                .expect("String formatting is infallible");
            continue;
        }
        tiles += 1;
        for (x, bx, y, by) in [
            (face[0], c[0].unwrap(), face[1], c[1].unwrap()),
            (face[1], c[1].unwrap(), face[2], c[2].unwrap()),
            (face[0], c[0].unwrap(), face[2], c[2].unwrap()),
        ] {
            let key = if x < y { [x, y] } else { [y, x] };
            let e = edge_use.entry(key).or_insert((0, bx & by));
            e.0 += 1;
        }
    }
    let free: Vec<String> = edge_use
        .iter()
        .filter(|(_, (uses, bits))| *uses == 1 && *bits == 0)
        .map(|(k, _)| format!("{k:?}"))
        .collect();
    let over: Vec<String> = edge_use
        .iter()
        .filter(|(_, (uses, _))| *uses > 2)
        .map(|(k, (uses, _))| format!("{k:?}x{uses}"))
        .collect();
    format!("{tiles} in-plane tiles; free-off-boundary edges {free:?}; overused {over:?};{out}")
}

/// The tiles of the facet's plane on `side`: the in-plane faces with
/// exactly one incident tet whose apex lies strictly on that side. That is
/// the boundary of the tets on that side, restricted to the plane — a
/// manifold sheet by construction, whatever stack of zero-volume tets the
/// kernel left between the two triangulations of each co-circular quad.
fn sheet_on_side(
    tiles: &[([u32; 3], [u32; 2])],
    side: Sign,
    plane_side: &dyn Fn(u32) -> Option<Sign>,
) -> Vec<[u32; 3]> {
    tiles
        .iter()
        .filter(|(_, apexes)| {
            (plane_side(apexes[0]) == Some(side)) != (plane_side(apexes[1]) == Some(side))
        })
        .map(|(face, _)| *face)
        .collect()
}

fn tiling_on_plane_side(
    points: &[[f64; 3]],
    corner_points: &[[f64; 3]; 3],
    tiles: &[([u32; 3], [u32; 2])],
    required: &BTreeSet<[u32; 2]>,
    trace: bool,
) -> Option<Vec<[u32; 3]>> {
    let normal = {
        let u = [
            corner_points[1][0] - corner_points[0][0],
            corner_points[1][1] - corner_points[0][1],
            corner_points[1][2] - corner_points[0][2],
        ];
        let v = [
            corner_points[2][0] - corner_points[0][0],
            corner_points[2][1] - corner_points[0][1],
            corner_points[2][2] - corner_points[0][2],
        ];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        let scale2 =
            (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).max(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        (n, nn * scale2 * 1e-24)
    };
    let plane_side = |q: u32| -> Option<Sign> {
        if q == GHOST {
            return None;
        }
        let p = points[q as usize];
        let (n, tol2) = normal;
        let h = n[0] * (p[0] - corner_points[0][0])
            + n[1] * (p[1] - corner_points[0][1])
            + n[2] * (p[2] - corner_points[0][2]);
        if h * h <= tol2 {
            None
        } else if h > 0.0 {
            Some(Sign::Positive)
        } else {
            Some(Sign::Negative)
        }
    };
    for side in [Sign::Positive, Sign::Negative] {
        let sheet = sheet_on_side(tiles, side, &plane_side);
        if sheet.is_empty() {
            continue;
        }
        match free_edges(&sheet) {
            Some(free) if free == *required => return Some(sheet),
            outcome => {
                if trace {
                    let free_len = outcome.as_ref().map_or(0, BTreeSet::len);
                    let off: Vec<[u32; 2]> = outcome
                        .as_ref()
                        .map(|f| f.symmetric_difference(required).copied().take(8).collect())
                        .unwrap_or_default();
                    eprintln!(
                        "TRACE sheet: side {side:?}: {} tiles, {} free edges vs {} required (overused: {}); first differences {off:?}{}",
                        sheet.len(),
                        free_len,
                        required.len(),
                        outcome.is_none(),
                        if required.len() <= 20 {
                            format!(
                                "; free {:?} required {:?} tiles {:?}",
                                outcome
                                    .as_ref()
                                    .map(|f| f.iter().copied().collect::<Vec<_>>()),
                                required.iter().copied().collect::<Vec<_>>(),
                                sheet
                            )
                        } else {
                            String::new()
                        }
                    );
                }
            }
        }
    }
    None
}

fn coplanar_face_candidates(
    points: &[[f64; 3]],
    index: &MeshIndex,
    corner_points: &[[f64; 3]; 3],
    classify: &mut impl FnMut(u32) -> Option<u8>,
) -> BTreeSet<[u32; 3]> {
    let mut lo = corner_points[0];
    let mut hi = corner_points[0];
    for p in &corner_points[1..] {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let pad = 1e-12 * (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let mut on_facet: BTreeSet<u32> = BTreeSet::new();
    for &(_, i) in index.in_x_range(lo[0] - pad, hi[0] + pad) {
        let p = points[i as usize];
        if p[1] < lo[1] - pad || p[1] > hi[1] + pad || p[2] < lo[2] - pad || p[2] > hi[2] + pad {
            continue;
        }
        if classify(i).is_some() {
            on_facet.insert(i);
        }
    }
    let mut candidates: BTreeSet<[u32; 3]> = BTreeSet::new();
    for v in &on_facet {
        let Some(incident) = index.vertex_faces.get(v) else {
            continue;
        };
        for face in incident {
            if face.iter().all(|w| on_facet.contains(w)) {
                candidates.insert(*face);
            }
        }
    }
    candidates
}

fn triangular_coplanar_tiling(
    points: &[[f64; 3]],
    index: &MeshIndex,
    loop_verts: &[u32],
    interior: &BTreeSet<u32>,
    required: &BTreeSet<[u32; 2]>,
    trace: bool,
) -> Option<Vec<[u32; 3]>> {
    if loop_verts.len() != 3 {
        return None;
    }
    let corners = [loop_verts[0], loop_verts[1], loop_verts[2]];
    let corner_points = [
        points[corners[0] as usize],
        points[corners[1] as usize],
        points[corners[2] as usize],
    ];
    // Vertex → edge-incidence bits (bit k = on facet edge k, between
    // corner k and corner k+1) for vertices ON the facet; `None` for
    // every other vertex. Membership is by PROVENANCE and the crate's
    // segment tolerance, not by exact predicates: boundary Steiner
    // points on non-dyadic coordinates are collinear with their chord
    // only to an ulp, and an exact `orient2d` would call them outside.
    // Corners are corners; a vertex within the 1e-12 chord residual of
    // edge k (`parameter_on_segment`) is on edge k; a vertex this facet
    // minted on one of its own interior edges is interior; nothing
    // else is on the facet (a valid PLC has no foreign vertex inside a
    // facet, and other facets' Steiner points lie in their own facets).
    let mut cache: std::collections::BTreeMap<u32, Option<u8>> = std::collections::BTreeMap::new();
    let mut classify = |i: u32| -> Option<u8> {
        if let Some(&known) = cache.get(&i) {
            return known;
        }
        let mut bits = 0u8;
        for k in 0..3 {
            let a = corners[k];
            let b = corners[(k + 1) % 3];
            if i == a || i == b || on_chord(points, i, a, b) {
                bits |= 1 << k;
            }
        }
        let verdict = if bits != 0 {
            Some(bits)
        } else if interior.contains(&i) || inside_facet_interior(points[i as usize], &corner_points)
        {
            Some(0)
        } else {
            None
        };
        cache.insert(i, verdict);
        verdict
    };
    // Candidate faces. Only a face whose three vertices ALL classify onto
    // this facet can be one of its tiles, and every such vertex lies in the
    // facet's bounding box, so the facet's vertex set is found in an x slab
    // and the candidates are gathered from the vertex → faces index. Scanning
    // the whole face map here made a pass O(facets × faces) — MEASURED
    // 2026-09-03: on the vented enclosure that is 188 facets against ~4.5k
    // faces, every pass.
    let candidates = coplanar_face_candidates(points, index, &corner_points, &mut classify);
    let mut tiles: Vec<([u32; 3], [u32; 2])> = Vec::new();
    let mut edge_use: std::collections::BTreeMap<[u32; 2], (u32, u8)> =
        std::collections::BTreeMap::new();
    for face in &candidates {
        let apexes = index.faces.get(face).expect("candidate came from the map");
        let (Some(b0), Some(b1), Some(b2)) =
            (classify(face[0]), classify(face[1]), classify(face[2]))
        else {
            continue;
        };
        let edges = [
            (face[0], b0, face[1], b1),
            (face[1], b1, face[2], b2),
            (face[0], b0, face[2], b2),
        ];
        // A face with an edge along a facet edge that is not one of that
        // edge's chain sub-edges skips a vertex sitting on the segment (a
        // midpoint a rounding hair off its chord, kept alive beside the
        // edge by a needle tet). The facet across the segment is tiled
        // through that vertex, so this face would leave a hole between
        // the two tilings: it is not a tile of anything.
        if edges
            .iter()
            .any(|&(x, bx, y, by)| bx & by != 0 && !required.contains(&sorted2(x, y)))
        {
            continue;
        }
        tiles.push((*face, *apexes));
        for (x, bx, y, by) in edges {
            let entry = edge_use.entry(sorted2(x, y)).or_insert((0, bx & by));
            entry.0 += 1;
        }
    }
    if tiles.is_empty() {
        return None;
    }
    // Fast path — the in-plane faces are already one tiling: every free
    // edge (used once) lies on ONE facet edge (both endpoints on that
    // edge, inside the facet ⇒ the edge is on it), no edge is used more
    // than twice, and the free edges together are exactly the boundary
    // chains — fewer is a hole on the boundary, a different set a skipped
    // vertex. This is the historical answer, byte-identical.
    let mut free = BTreeSet::new();
    let mut single_cover = true;
    for (&edge, &(uses, shared_bits)) in &edge_use {
        match uses {
            2 => {}
            1 => {
                if shared_bits == 0 {
                    single_cover = false;
                    break;
                }
                free.insert(edge);
            }
            _ => {
                single_cover = false;
                break;
            }
        }
    }
    if single_cover && free == *required {
        return Some(tiles.iter().map(|(face, _)| *face).collect());
    }
    // Otherwise the plane holds both triangulations of some quads (the
    // kernel's zero-volume tets between them, `repair_flat_tets`): take
    // the sheet on one side of the plane — the boundary of that side's
    // tets. Either side is a tiling of a conformed facet; a hull layer has
    // real tets on one side only, so both are tried.
    tiling_on_plane_side(points, &corner_points, &tiles, required, trace)
}

/// Exact closed-segment membership in the facet's drop-axis projection.
fn on_segment_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    (0..2).all(|k| p[k] >= a[k].min(b[k]) && p[k] <= a[k].max(b[k]))
        && orient2d(a, b, p) == Sign::Zero
}

fn segments_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    // Nearly all pairs of a large face lie apart, which the boxes round them tell exactly.
    if (0..2).any(|k| a[k].max(b[k]) < c[k].min(d[k]) || c[k].max(d[k]) < a[k].min(b[k])) {
        return false;
    }
    let opposite = |x, y| {
        matches!(
            (x, y),
            (Sign::Positive, Sign::Negative) | (Sign::Negative, Sign::Positive)
        )
    };
    (opposite(orient2d(a, b, c), orient2d(a, b, d))
        && opposite(orient2d(c, d, a), orient2d(c, d, b)))
        || on_segment_2d(a, c, d)
        || on_segment_2d(b, c, d)
        || on_segment_2d(c, a, b)
        || on_segment_2d(d, a, b)
}

/// Ear clipping and the polygon tiling route share the same SIMPLE-loop
/// precondition. Crossing edges, repeated vertices, and a backtracking
/// collinear edge refuse; ordinary collinear boundary subdivisions remain legal.
fn simple_polygon(proj: &[[f64; 2]], cx: &Cx<'_>) -> Result<bool, MeshError> {
    if proj.len() < 3 || proj.iter().flatten().any(|x| !x.is_finite()) {
        return Ok(false);
    }
    let n = proj.len();
    let mut non_collinear = false;
    for i in 0..n {
        cx.checkpoint()?;
        let (a, b, c) = (proj[i], proj[(i + 1) % n], proj[(i + 2) % n]);
        if a.into_iter()
            .zip(b)
            .all(|(x, y)| x.partial_cmp(&y) == Some(std::cmp::Ordering::Equal))
        {
            return Ok(false);
        }
        if orient2d(a, b, c) == Sign::Zero {
            if on_segment_2d(c, a, b) || on_segment_2d(a, b, c) {
                return Ok(false);
            }
        } else {
            non_collinear = true;
        }
        for j in (i + 1)..n {
            if j % 64 == 0 {
                cx.checkpoint()?;
            }
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if segments_intersect_2d(a, b, proj[j], proj[(j + 1) % n]) {
                return Ok(false);
            }
        }
    }
    Ok(non_collinear)
}

/// Half-open ray crossing avoids counting a polygon vertex twice. Exact
/// orientation decides crossings without divisions or a slope tolerance.
fn in_polygon(proj: &[[f64; 2]], p: [f64; 2], cx: &Cx<'_>) -> Result<bool, MeshError> {
    if p.iter().any(|x| !x.is_finite()) {
        return Ok(false);
    }
    let mut inside = false;
    for i in 0..proj.len() {
        if i % 64 == 0 {
            cx.checkpoint()?;
        }
        let (a, b) = (proj[i], proj[(i + 1) % proj.len()]);
        let side = orient2d(a, b, p);
        if side == Sign::Zero && on_segment_2d(p, a, b) {
            return Ok(true);
        }
        if (a[1] <= p[1] && p[1] < b[1] && side == Sign::Positive)
            || (b[1] <= p[1] && p[1] < a[1] && side == Sign::Negative)
        {
            inside = !inside;
        }
    }
    Ok(inside)
}

fn on_polygon_boundary(proj: &[[f64; 2]], p: [f64; 2]) -> bool {
    (0..proj.len()).any(|i| on_segment_2d(p, proj[i], proj[(i + 1) % proj.len()]))
}

fn required_facet_boundary(
    points: &[[f64; 3]],
    index: Option<&MeshIndex>,
    facet: &PolygonalFacet,
) -> BTreeSet<[u32; 2]> {
    let mut required = required_boundary(points, index, &facet.outer);
    for hole in &facet.holes {
        required.extend(required_boundary(points, index, hole));
    }
    required
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn admit_holes(
    points: &[[f64; 3]],
    outer: &[u32],
    outer_proj: &[[f64; 2]],
    holes: &[Vec<u32>],
    holes_proj: &[Vec<[f64; 2]>],
    origin: [f64; 3],
    normal: [f64; 3],
    tolerance2: f64,
    cx: &Cx<'_>,
) -> Result<bool, MeshError> {
    if holes.is_empty() {
        return Ok(true);
    }
    if !simple_polygon(outer_proj, cx)? {
        return Ok(false);
    }
    let mut seen = BTreeSet::new();
    for boundary in std::iter::once(outer).chain(holes.iter().map(Vec::as_slice)) {
        cx.checkpoint()?;
        if boundary.len() < 3 {
            return Ok(false);
        }
        for &id in boundary {
            if (id as usize) >= points.len() || !seen.insert(id) {
                return Ok(false);
            }
            let p = points[id as usize];
            let dist: f64 = (0..3).map(|k| normal[k] * (p[k] - origin[k])).sum();
            if !dist.is_finite() || dist * dist > tolerance2 {
                return Ok(false);
            }
        }
    }
    for h_proj in holes_proj {
        if !simple_polygon(h_proj, cx)? {
            return Ok(false);
        }
        for &q in h_proj {
            if on_polygon_boundary(outer_proj, q) || !in_polygon(outer_proj, q, cx)? {
                return Ok(false);
            }
        }
        for i in 0..h_proj.len() {
            cx.checkpoint()?;
            let (ha, hb) = (h_proj[i], h_proj[(i + 1) % h_proj.len()]);
            for j in 0..outer_proj.len() {
                if segments_intersect_2d(
                    ha,
                    hb,
                    outer_proj[j],
                    outer_proj[(j + 1) % outer_proj.len()],
                ) {
                    return Ok(false);
                }
            }
        }
        for &p in outer_proj {
            if in_polygon(h_proj, p, cx)? {
                return Ok(false);
            }
        }
    }
    for j1 in 0..holes_proj.len() {
        for j2 in (j1 + 1)..holes_proj.len() {
            cx.checkpoint()?;
            let (h1, h2) = (&holes_proj[j1], &holes_proj[j2]);
            for a in 0..h1.len() {
                cx.checkpoint()?;
                let (p1, q1) = (h1[a], h1[(a + 1) % h1.len()]);
                for b in 0..h2.len() {
                    if segments_intersect_2d(p1, q1, h2[b], h2[(b + 1) % h2.len()]) {
                        return Ok(false);
                    }
                }
            }
            if in_polygon(h1, h2[0], cx)? || in_polygon(h2, h1[0], cx)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether the segment from the rim corner `a` to `b` starts inside the
/// polygon, which lies left of the walk from the corner before `a` to the one
/// after it. Exact: where a rim runs nearly straight, the rounded midpoint of
/// a segment lands on either side of it.
fn starts_inside((before, after): ([f64; 2], [f64; 2]), a: [f64; 2], b: [f64; 2]) -> bool {
    let left = |p, q, r| orient2d(p, q, r) == Sign::Positive;
    let (of_first, of_second) = (left(before, a, b), left(a, after, b));
    if orient2d(before, a, after) == Sign::Negative {
        of_first || of_second
    } else {
        of_first && of_second
    }
}

#[allow(clippy::too_many_lines)]
fn admit_and_triangulate_holed_polygon(
    points: &[[f64; 3]],
    outer: &[u32],
    holes: &[Vec<u32>],
    cx: &Cx<'_>,
) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
    type Diagonal = (f64, [u32; 2], [f64; 2], [f64; 2]);
    if outer.len() < 3 || outer.iter().any(|&v| (v as usize) >= points.len()) {
        return Ok(None);
    }
    let normal = newell_normal(points, outer);
    let (u, v) = plane_axes(normal);
    let project = |i: u32| [points[i as usize][u], points[i as usize][v]];
    let outer_proj: Vec<[f64; 2]> = outer.iter().map(|&i| project(i)).collect();
    let holes_proj: Vec<Vec<[f64; 2]>> = holes
        .iter()
        .map(|h| {
            if h.iter().any(|&i| (i as usize) >= points.len()) {
                Vec::new()
            } else {
                h.iter().map(|&i| project(i)).collect()
            }
        })
        .collect();
    let origin = points[outer[0] as usize];
    let mut lo = origin;
    let mut hi = origin;
    for &i in outer {
        for k in 0..3 {
            lo[k] = lo[k].min(points[i as usize][k]);
            hi[k] = hi[k].max(points[i as usize][k]);
        }
    }
    let scale = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let norm2: f64 = normal.iter().map(|x| x * x).sum();
    let tolerance2 = 1e-24 * norm2 * scale * scale;
    if norm2 == 0.0 || !norm2.is_finite() || !tolerance2.is_finite() {
        return Ok(None);
    }
    if !admit_holes(
        points,
        outer,
        &outer_proj,
        holes,
        &holes_proj,
        origin,
        normal,
        tolerance2,
        cx,
    )? {
        return Ok(None);
    }

    // Collect all vertices and boundary edges of the holed polygon.
    let mut verts: Vec<(u32, [f64; 2])> = outer
        .iter()
        .copied()
        .zip(outer_proj.iter().copied())
        .collect();
    for (h, h_proj) in holes.iter().zip(&holes_proj) {
        verts.extend(h.iter().copied().zip(h_proj.iter().copied()));
    }
    let pos_of: BTreeMap<u32, [f64; 2]> = verts.iter().copied().collect();
    let mut boundary_edges: Vec<([u32; 2], [f64; 2], [f64; 2])> = Vec::new();
    let mut boundary_set: BTreeSet<[u32; 2]> = BTreeSet::new();
    // The rim corners before and after each of `verts`, walked with the
    // polygon on the left.
    let mut around: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(verts.len());
    for (loop_verts, loop_proj) in std::iter::once((outer, outer_proj.as_slice())).chain(
        holes
            .iter()
            .map(Vec::as_slice)
            .zip(holes_proj.iter().map(Vec::as_slice)),
    ) {
        let n = loop_proj.len();
        let beside = |i: usize| (loop_proj[(i + n - 1) % n], loop_proj[(i + 1) % n]);
        let lowest = (0..n).min_by(|&i, &j| {
            let (p, q) = (loop_proj[i], loop_proj[j]);
            p[0].total_cmp(&q[0]).then(p[1].total_cmp(&q[1]))
        });
        let lowest = lowest.expect("a loop has corners");
        let turn = orient2d(beside(lowest).0, loop_proj[lowest], beside(lowest).1);
        let inside_on_left = (turn == Sign::Positive) == around.is_empty();
        around.extend((0..n).map(|i| {
            let (before, after) = beside(i);
            if inside_on_left {
                (before, after)
            } else {
                (after, before)
            }
        }));
        for i in 0..loop_verts.len() {
            let a = loop_verts[i];
            let b = loop_verts[(i + 1) % loop_verts.len()];
            let key = sorted2(a, b);
            boundary_set.insert(key);
            boundary_edges.push((key, loop_proj[i], loop_proj[(i + 1) % loop_verts.len()]));
        }
    }

    let mut active_edges = boundary_edges;
    let mut adj: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for &([a, b], _, _) in &active_edges {
        adj.entry(a).or_default().insert(b);
        adj.entry(b).or_default().insert(a);
    }

    // The interior diagonals, shortest first; each is taken that meets neither the rims nor one
    // taken before it. They are looked for by growing length, because a face of thousands of
    // corners is full, with this many diagonals, long before its longest pairs come up.
    let mut wanted = verts.len() + 3 * holes.len() - 3;
    let (mut shorter, mut longest) = (-1.0, scale * scale / verts.len() as f64);
    while wanted > 0 {
        let mut candidates: Vec<Diagonal> = Vec::new();
        let mut longer_ones = false;
        for (i, &(va, pa)) in verts.iter().enumerate() {
            cx.checkpoint()?;
            for &(vb, pb) in &verts[(i + 1)..] {
                let d2 = (pa[0] - pb[0]).mul_add(pa[0] - pb[0], (pa[1] - pb[1]) * (pa[1] - pb[1]));
                longer_ones |= d2 > longest;
                if d2 <= shorter || d2 > longest {
                    continue;
                }
                let key = sorted2(va, vb);
                if !boundary_set.contains(&key) && starts_inside(around[i], pa, pb) {
                    candidates.push((d2, key, pa, pb));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, key, pa, pb) in candidates {
            cx.checkpoint()?;
            let [va, vb] = key;
            if active_edges.iter().any(|&([ea, eb], pea, peb)| {
                ea != va
                    && ea != vb
                    && eb != va
                    && eb != vb
                    && segments_intersect_2d(pa, pb, pea, peb)
            }) || verts
                .iter()
                .any(|&(vw, pw)| vw != va && vw != vb && on_segment_2d(pw, pa, pb))
            {
                continue;
            }
            active_edges.push((key, pa, pb));
            adj.entry(va).or_default().insert(vb);
            adj.entry(vb).or_default().insert(va);
            wanted -= 1;
            if wanted == 0 {
                break;
            }
        }
        if !longer_ones {
            break;
        }
        (shorter, longest) = (longest, 4.0 * longest);
    }

    let mut tris: Vec<[u32; 3]> = Vec::new();
    for (&a, nb_a) in &adj {
        let pa = pos_of[&a];
        for &b in nb_a.range((a + 1)..) {
            let pb = pos_of[&b];
            let Some(nb_b) = adj.get(&b) else { continue };
            for &c in nb_a.intersection(nb_b) {
                if c <= b {
                    continue;
                }
                let pc = pos_of[&c];
                let orient = orient2d(pa, pb, pc);
                if orient == Sign::Zero {
                    continue;
                }
                let ccw = orient == Sign::Positive;
                if verts
                    .iter()
                    .any(|&(w, pw)| w != a && w != b && w != c && in_triangle(pw, pa, pb, pc, ccw))
                {
                    continue;
                }
                // Nothing crosses it and a diagonal runs inside the polygon, so
                // a triangle with one is inside too. One without is a hole.
                let rim = [[a, b], [b, c], [a, c]];
                if !rim.iter().all(|edge| boundary_set.contains(edge)) {
                    tris.push([a, b, c]);
                }
            }
        }
    }
    if tris.is_empty() || free_edges(&tris).as_ref() != Some(&boundary_set) {
        return Ok(None);
    }
    Ok(Some(tris))
}

/// The general-loop path keeps the same measured plane/chord tolerance as
/// triangular recovery. Projected membership and boundary intersections use
/// exact predicates, without adding a looser tolerance for non-convex notches
/// or inner hole loops.
#[allow(clippy::too_many_lines)] // one polygon's plane, edge and sheet coverage checks
fn polygon_coplanar_tiling_with_holes(
    points: &[[f64; 3]],
    index: &MeshIndex,
    loop_verts: &[u32],
    holes: &[Vec<u32>],
    required: &BTreeSet<[u32; 2]>,
    trace: bool,
    cx: &Cx<'_>,
) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
    cx.checkpoint()?;
    let normal = newell_normal(points, loop_verts);
    let (u, v) = plane_axes(normal);
    let project = |i: u32| [points[i as usize][u], points[i as usize][v]];
    let proj: Vec<_> = loop_verts.iter().map(|&i| project(i)).collect();
    let holes_proj: Vec<Vec<[f64; 2]>> = holes
        .iter()
        .map(|h| h.iter().map(|&i| project(i)).collect())
        .collect();
    let origin = points[loop_verts[0] as usize];
    let mut lo = origin;
    let mut hi = origin;
    for &i in loop_verts {
        for k in 0..3 {
            lo[k] = lo[k].min(points[i as usize][k]);
            hi[k] = hi[k].max(points[i as usize][k]);
        }
    }
    let scale = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let norm2: f64 = normal.iter().map(|x| x * x).sum();
    let tolerance2 = 1e-24 * norm2 * scale * scale;
    if norm2 == 0.0 || !norm2.is_finite() || !tolerance2.is_finite() {
        return Ok(None);
    }
    if !admit_holes(
        points,
        loop_verts,
        &proj,
        holes,
        &holes_proj,
        origin,
        normal,
        tolerance2,
        cx,
    )? {
        return Ok(None);
    }
    // The plane its tiles lie on, through far-apart corners: three neighbours
    // on a many-cornered rim magnify their rounding across the whole face.
    let spread = |i: usize, j: usize| {
        let (a, b) = (
            points[loop_verts[i] as usize],
            points[loop_verts[j] as usize],
        );
        let (u, v) = (
            [0, 1, 2].map(|k| a[k] - origin[k]),
            [0, 1, 2].map(|k| b[k] - origin[k]),
        );
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        n[0] * n[0] + n[1] * n[1] + n[2] * n[2]
    };
    let away = |i: usize| {
        let p = points[loop_verts[i] as usize];
        (0..3)
            .map(|k| (p[k] - origin[k]) * (p[k] - origin[k]))
            .sum::<f64>()
    };
    let far = (1..loop_verts.len()).max_by(|&i, &j| away(i).total_cmp(&away(j)));
    let far = far.expect("a facet has three corners");
    let wide = (1..loop_verts.len()).max_by(|&i, &j| spread(far, i).total_cmp(&spread(far, j)));
    let wide = wide.expect("a facet has three corners");
    if orient2d(proj[0], proj[far], proj[wide]) == Sign::Zero {
        return Ok(None);
    }
    let corners = [
        origin,
        points[loop_verts[far.min(wide)] as usize],
        points[loop_verts[far.max(wide)] as usize],
    ];

    let mut boundary_edges: Vec<(u32, u32, [f64; 2], [f64; 2])> =
        Vec::with_capacity(loop_verts.len() + holes.iter().map(Vec::len).sum::<usize>());
    for (lv, lp) in std::iter::once((loop_verts, proj.as_slice())).chain(
        holes
            .iter()
            .map(Vec::as_slice)
            .zip(holes_proj.iter().map(Vec::as_slice)),
    ) {
        for k in 0..lv.len() {
            let next = (k + 1) % lv.len();
            boundary_edges.push((lv[k], lv[next], lp[k], lp[next]));
        }
    }

    // Retain the boundary-edge memberships themselves, rather than a bit
    // mask: a polygon is not limited to eight edges, and a loop corner belongs
    // to both incident chains. Interior points need actual containment even
    // when they came from an earlier triangulation's provenance.
    let mut members = BTreeMap::<u32, Vec<usize>>::new();
    let pad = 1e-12 * scale;
    for &(_, id) in index.in_x_range(lo[0] - pad, hi[0] + pad) {
        cx.checkpoint()?;
        let p = points[id as usize];
        if (1..3).any(|k| p[k] < lo[k] - pad || p[k] > hi[k] + pad) {
            continue;
        }
        let mut boundary = Vec::new();
        for (k, &(a, b, _, _)) in boundary_edges.iter().enumerate() {
            if k % 64 == 0 {
                cx.checkpoint()?;
            }
            if id == a || id == b || on_chord(points, id, a, b) {
                boundary.push(k);
            }
        }
        let h: f64 = (0..3).map(|k| normal[k] * (p[k] - origin[k])).sum();
        let proj_p = project(id);
        let mut strictly_outside_holes = true;
        if boundary.is_empty() && !holes_proj.is_empty() {
            for h_proj in &holes_proj {
                if in_polygon(h_proj, proj_p, cx)? {
                    strictly_outside_holes = false;
                    break;
                }
            }
        }
        if !boundary.is_empty()
            || (h.is_finite()
                && h * h <= tolerance2
                && strictly_outside_holes
                && in_polygon(&proj, proj_p, cx)?)
        {
            members.insert(id, boundary);
        }
    }
    let mut candidates = BTreeSet::new();
    for &id in members.keys() {
        cx.checkpoint()?;
        if let Some(incident) = index.vertex_faces.get(&id) {
            for (k, face) in incident.iter().enumerate() {
                if k % 64 == 0 {
                    cx.checkpoint()?;
                }
                if face.iter().all(|v| members.contains_key(v)) {
                    candidates.insert(*face);
                }
            }
        }
    }
    let mut tiles = Vec::new();
    'faces: for face in candidates {
        cx.checkpoint()?;
        let xy = face.map(project);
        let orientation = orient2d(xy[0], xy[1], xy[2]);
        if orientation == Sign::Zero {
            continue;
        }
        for (x, y) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let shared_boundary = members[&x].iter().any(|k| members[&y].contains(k));
            if shared_boundary {
                if !required.contains(&sorted2(x, y)) {
                    continue 'faces;
                }
                continue;
            }
            let (px, py) = (project(x), project(y));
            let midpoint = [f64::midpoint(px[0], py[0]), f64::midpoint(px[1], py[1])];
            if (!holes_proj.is_empty() && on_polygon_boundary(&proj, midpoint))
                || !in_polygon(&proj, midpoint, cx)?
            {
                continue 'faces;
            }
            for h_proj in &holes_proj {
                if in_polygon(h_proj, midpoint, cx)? {
                    continue 'faces;
                }
            }
            for (k, &(a, _, pa, pb)) in boundary_edges.iter().enumerate() {
                if k % 64 == 0 {
                    cx.checkpoint()?;
                }
                // A boundary vertex inside a face edge is an unclosed
                // T-junction, even when a notch or hole tip merely touches the edge.
                if a != x && a != y && on_chord(points, a, x, y) {
                    continue 'faces;
                }
                if !members[&x].contains(&k)
                    && !members[&y].contains(&k)
                    && segments_intersect_2d(px, py, pa, pb)
                {
                    continue 'faces;
                }
            }
        }
        // A triangle cannot contain a reflex or hole boundary vertex in its
        // strict interior: that would cover part of the complement of the polygon.
        for (k, &(_, _, p, _)) in boundary_edges.iter().enumerate() {
            if k % 64 == 0 {
                cx.checkpoint()?;
            }
            if (0..3).all(|j| orient2d(xy[j], xy[(j + 1) % 3], p) == orientation) {
                continue 'faces;
            }
        }
        if !holes_proj.is_empty() {
            let centroid = [
                (xy[0][0] + xy[1][0] + xy[2][0]) / 3.0,
                (xy[0][1] + xy[1][1] + xy[2][1]) / 3.0,
            ];
            for h_proj in &holes_proj {
                if in_polygon(h_proj, centroid, cx)? {
                    continue 'faces;
                }
            }
        }
        tiles.push((face, index.faces[&face]));
    }
    // Take an actual incident-tet side before testing boundary closure. A
    // disconnected collection of flat-tet faces can have no free edges while
    // double-covering an interior patch; edge counts alone would retain it.
    Ok(tiling_on_plane_side(
        points, &corners, &tiles, required, trace,
    ))
}

#[allow(clippy::too_many_arguments)]
fn coplanar_tiling(
    points: &[[f64; 3]],
    index: &MeshIndex,
    loop_verts: &[u32],
    interior: &BTreeSet<u32>,
    required: &BTreeSet<[u32; 2]>,
    trace: bool,
    cx: &Cx<'_>,
) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
    if loop_verts.len() == 3 {
        Ok(triangular_coplanar_tiling(
            points, index, loop_verts, interior, required, trace,
        ))
    } else {
        polygon_coplanar_tiling_with_holes(points, index, loop_verts, &[], required, trace, cx)
    }
}

#[allow(clippy::too_many_arguments)]
fn facet_coplanar_tiling(
    points: &[[f64; 3]],
    index: &MeshIndex,
    facet: &PolygonalFacet,
    interior: &BTreeSet<u32>,
    required: &BTreeSet<[u32; 2]>,
    trace: bool,
    cx: &Cx<'_>,
) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
    if facet.holes.is_empty() {
        coplanar_tiling(points, index, &facet.outer, interior, required, trace, cx)
    } else {
        polygon_coplanar_tiling_with_holes(
            points,
            index,
            &facet.outer,
            &facet.holes,
            required,
            trace,
            cx,
        )
    }
}

/// Recover every SIMPLE planar PLC facet (vertex loop into the
/// ORIGINAL points) as a union of mesh faces. Passes repeat until a
/// whole sweep changes nothing (later insertions can undo earlier
/// facets); only the verification against the finished mesh decides.
///
/// # Errors
/// [`MeshError::Cancelled`] between insertions.
///
/// # Panics
/// Only on kernel programmer contracts (and facets with < 3 vertices).
pub fn recover_facets(
    tetra: &mut Tetrahedralization,
    facets: &[Vec<u32>],
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    recover_facets_with_points(tetra, facets, &[], &[], opts, cx)
}

/// Recover every planar [`PolygonalFacet`] (outer boundary loop plus zero or
/// more inner hole loops) as a union of mesh faces.
///
/// # Errors
/// [`MeshError::Cancelled`] between insertions.
///
/// # Panics
/// Only on kernel programmer contracts (and outer loops with < 3 vertices).
pub fn recover_polygonal_facets(
    tetra: &mut Tetrahedralization,
    facets: &[PolygonalFacet],
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    recover_polygonal_facets_with_points(tetra, facets, &[], &[], opts, cx)
}

/// Split `tris` (a facet's own triangulation) at mesh vertex `v`, which
/// lies in the facet's plane: strictly inside one triangle → that triangle
/// becomes three; on an edge shared by two → both become two. A vertex the
/// tolerant test places in no triangle leaves `tris` alone (the coplanar
/// tiling classifier still recognises it by geometry). Returns whether the
/// triangulation changed.
fn split_tris_at_vertex(points: &[[f64; 3]], tris: &mut Vec<[u32; 3]>, v: u32) -> bool {
    let p = points[v as usize];
    let bary = |t: [u32; 3]| -> Option<(f64, f64)> {
        let a = points[t[0] as usize];
        let b = points[t[1] as usize];
        let c = points[t[2] as usize];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let q = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if nn == 0.0 || !nn.is_finite() {
            return None;
        }
        let cross = |x: [f64; 3], y: [f64; 3]| {
            [
                x[1] * y[2] - x[2] * y[1],
                x[2] * y[0] - x[0] * y[2],
                x[0] * y[1] - x[1] * y[0],
            ]
        };
        let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        Some((dot(cross(q, w), n) / nn, dot(cross(u, q), n) / nn))
    };
    let eps = 1e-9;
    // Strictly inside one triangle.
    for i in 0..tris.len() {
        let t = tris[i];
        if t.contains(&v) {
            return false;
        }
        if let Some((s, r)) = bary(t)
            && s > eps
            && r > eps
            && s + r < 1.0 - eps
        {
            tris.swap_remove(i);
            tris.push([t[0], t[1], v]);
            tris.push([t[1], t[2], v]);
            tris.push([t[2], t[0], v]);
            return true;
        }
    }
    // On an edge: split every triangle that has it.
    for i in 0..tris.len() {
        let t = tris[i];
        let Some((s, r)) = bary(t) else {
            continue;
        };
        if s < -eps || r < -eps || s + r > 1.0 + eps {
            continue;
        }
        let edge = if r.abs() <= eps {
            Some([t[0], t[1]])
        } else if (1.0 - s - r).abs() <= eps {
            Some([t[1], t[2]])
        } else if s.abs() <= eps {
            Some([t[2], t[0]])
        } else {
            None
        };
        let Some(edge) = edge else {
            continue;
        };
        let key = if edge[0] < edge[1] {
            [edge[0], edge[1]]
        } else {
            [edge[1], edge[0]]
        };
        let mut next = Vec::with_capacity(tris.len() + 2);
        let mut changed = false;
        for tt in tris.iter() {
            let has = |x: u32, y: u32| {
                let k = if x < y { [x, y] } else { [y, x] };
                k == key
            };
            if has(tt[0], tt[1]) {
                next.push([tt[0], v, tt[2]]);
                next.push([v, tt[1], tt[2]]);
                changed = true;
            } else if has(tt[1], tt[2]) {
                next.push([tt[0], tt[1], v]);
                next.push([tt[0], v, tt[2]]);
                changed = true;
            } else if has(tt[2], tt[0]) {
                next.push([tt[0], tt[1], v]);
                next.push([v, tt[1], tt[2]]);
                changed = true;
            } else {
                next.push(*tt);
            }
        }
        if changed {
            *tris = next;
            return true;
        }
    }
    false
}

/// INCREMENTAL [`recover_facets`]: a facet whose sub-faces from an earlier
/// recovery are given in `seed_tiles` (`(sorted sub-face, facet index)`,
/// i.e. the previous correspondence rows) starts from THAT triangulation
/// rather than from its loop triangle, and vertices that already lie inside
/// a facet (constrained refinement's wall split points,
/// `(facet index, vertex)`) are stitched into it before the passes begin and
/// counted as interior. Bisection then repairs only the sub-faces an
/// insertion actually destroyed. MEASURED 2026-09-02: restarting from the
/// loop triangle after 23 wall splits on the two-fin comb burned the whole
/// 4,000-point recovery budget and left 30 of 60 facets open.
///
/// # Errors
/// [`MeshError::Cancelled`] between insertions.
pub fn recover_facets_with_points(
    tetra: &mut Tetrahedralization,
    facets: &[Vec<u32>],
    points_on_facets: &[(u32, u32)],
    seed_tiles: &[([u32; 3], u32)],
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    let poly_facets: Vec<PolygonalFacet> =
        facets.iter().cloned().map(PolygonalFacet::simple).collect();
    recover_polygonal_facets_with_points(
        tetra,
        &poly_facets,
        points_on_facets,
        seed_tiles,
        opts,
        cx,
    )
}

/// Incremental [`recover_polygonal_facets`] with seeded tiles and wall split points.
///
/// # Errors
/// [`MeshError::Cancelled`] between insertions.
pub fn recover_polygonal_facets_with_points(
    tetra: &mut Tetrahedralization,
    facets: &[PolygonalFacet],
    points_on_facets: &[(u32, u32)],
    seed_tiles: &[([u32; 3], u32)],
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    recover_facets_from(
        tetra,
        facets,
        (points_on_facets, seed_tiles),
        false,
        opts,
        cx,
    )
}

/// Turns the diagonals inside a facet's own triangulation until it is Delaunay,
/// as its faces in the mesh are. Of two diagonals of four corners on a circle,
/// both of which are, it takes the one with more triangles in the mesh.
fn turn_diagonals(
    points: &[[f64; 3]],
    index: &MeshIndex,
    fixed: &BTreeSet<[u32; 2]>,
    tris: &mut [[u32; 3]],
) {
    /// Each turn makes the triangulation better, so this only bounds rounding.
    const ROUNDS: usize = 100;
    let sub = |a: u32, b: u32| {
        let (a, b) = (points[a as usize], points[b as usize]);
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    };
    let in_mesh = |mut face: [u32; 3]| {
        face.sort_unstable();
        usize::from(index.faces.contains_key(&face))
    };
    for _ in 0..ROUNDS {
        let mut beside: BTreeMap<[u32; 2], Vec<usize>> = BTreeMap::new();
        for (i, t) in tris.iter().enumerate() {
            for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                beside.entry(sorted2(u, v)).or_default().push(i);
            }
        }
        let mut turned = BTreeSet::new();
        for ([u, v], pair) in beside {
            let &[i, j] = pair.as_slice() else { continue };
            if fixed.contains(&[u, v]) || turned.contains(&i) || turned.contains(&j) {
                continue;
            }
            let apex = |t: [u32; 3]| t.into_iter().find(|&corner| corner != u && corner != v);
            let (Some(a), Some(b)) = (apex(tris[i]), apex(tris[j])) else {
                continue;
            };
            let now = in_mesh([u, v, a]) + in_mesh([u, v, b]);
            if a == b || now == 2 {
                continue;
            }
            // Four corners without a second diagonal inside them keep the first.
            let (left, right) = (cross(sub(b, a), sub(u, a)), cross(sub(b, a), sub(v, a)));
            if dot(left, right) >= 0.0 {
                continue;
            }
            let cotangent = |at: u32| {
                let (p, q) = (sub(u, at), sub(v, at));
                let n = cross(p, q);
                dot(p, q) / dot(n, n).sqrt()
            };
            let (at_a, at_b) = (cotangent(a), cotangent(b));
            let sum = at_a + at_b;
            let level = 1e-6 * (1.0 + at_a.abs() + at_b.abs());
            let then = in_mesh([a, b, u]) + in_mesh([a, b, v]);
            if sum < -level || (sum <= level && then > now) {
                (tris[i], tris[j]) = ([a, b, u], [a, b, v]);
                turned.extend([i, j]);
            }
        }
        if turned.is_empty() {
            break;
        }
    }
}

/// The edge at which triangle `t` of a strip is halved: its longer rim, unless
/// that is no longer than about the strip is wide, and otherwise `longest`.
///
/// Along a strip the longest edge is the diagonal. A point on it lies so near
/// both rims that they need points of their own, which the next strips do not
/// have. Strips side by side that are cut at their rims stay cut at the same
/// places.
fn rim_or(
    points: &[[f64; 3]],
    rims: &BTreeSet<[u32; 2]>,
    t: [u32; 3],
    longest: [u32; 2],
) -> [u32; 2] {
    if rims.contains(&longest) {
        return longest;
    }
    let side = |[u, v]: [u32; 2]| {
        let (p, q) = (points[u as usize], points[v as usize]);
        [q[0] - p[0], q[1] - p[1], q[2] - p[2]]
    };
    let square = |edge: [u32; 2]| dot(side(edge), side(edge));
    let twice_area = cross(side([t[0], t[1]]), side([t[0], t[2]]));
    let width2 = dot(twice_area, twice_area) / square(longest);
    let (mut chosen, mut most) = (longest, 2.25 * width2);
    for edge in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
        let edge = sorted2(edge[0], edge[1]);
        if rims.contains(&edge) && square(edge) > most {
            (chosen, most) = (edge, square(edge));
        }
    }
    chosen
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

/// [`recover_polygonal_facets_with_points`]; with `strips`, for a body whose
/// facets may be much longer than wide ([`turn_diagonals`], [`rim_or`]).
#[allow(clippy::too_many_lines)] // one facet-recovery narrative: rounds loop + verification
pub(crate) fn recover_facets_from(
    tetra: &mut Tetrahedralization,
    facets: &[PolygonalFacet],
    (points_on_facets, seed_tiles): (&[(u32, u32)], &[([u32; 3], u32)]),
    strips: bool,
    opts: RecoveryOptions,
    cx: &Cx<'_>,
) -> Result<(FacetRecoveryStats, FacetCorrespondence), MeshError> {
    /// Per-facet refinement state, persistent across passes.
    struct FacetWork {
        /// The facet's own edge-conforming triangulation (fan or ear
        /// clip, bisected as recovery proceeds).
        tris: Vec<[u32; 3]>,
        /// The original loop edges and every bisection descendant.
        constraint_edges: BTreeSet<[u32; 2]>,
        /// Steiner vertices this facet minted on its own interior edges.
        interior: BTreeSet<u32>,
        origin: [f64; 3],
        normal: [f64; 3],
        rounds: u32,
        failed: bool,
    }

    /// Rows proving the facet is a union of CURRENT mesh faces: its own
    /// sub-triangles when they are all faces (the historical rows,
    /// byte-identical), else any coplanar tiling.
    fn satisfied(
        points: &[[f64; 3]],
        index: &MeshIndex,
        facet: &PolygonalFacet,
        work: &FacetWork,
        cx: &Cx<'_>,
    ) -> Result<Option<Vec<[u32; 3]>>, MeshError> {
        let required = required_facet_boundary(points, Some(index), facet);
        let own: Vec<[u32; 3]> = work
            .tris
            .iter()
            .map(|t| {
                let mut k = *t;
                k.sort_unstable();
                k
            })
            .collect();
        // The facet's own sub-triangles count only while their boundary is
        // the current chains: a neighbour may have minted a vertex on a
        // shared edge that the mesh kept beside the edge (see
        // `chain_on_chord`), and a tiling that skips it is not closed
        // against the neighbour's.
        if own.iter().all(|k| index.faces.contains_key(k))
            && free_edges(&own).as_ref() == Some(&required)
        {
            return Ok(Some(own));
        }
        facet_coplanar_tiling(points, index, facet, &work.interior, &required, false, cx)
    }

    let mut stats = FacetRecoveryStats {
        facets_in: facets.len() as u64,
        ..FacetRecoveryStats::default()
    };
    let mut table = FacetCorrespondence::default();
    let mut by_bits: std::collections::BTreeMap<[u64; 3], u32> = tetra
        .mesh
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()],
                u32::try_from(i).expect("point count fits u32"),
            )
        })
        .collect();

    let mut work: Vec<Option<FacetWork>> = Vec::with_capacity(facets.len());
    for (fid, facet) in facets.iter().enumerate() {
        cx.checkpoint()?;
        let loop_verts = &facet.outer;
        assert!(loop_verts.len() >= 3, "facet needs at least 3 vertices");
        let tris: Vec<[u32; 3]> = if facet.holes.is_empty() {
            // Triangulate the facet: CONVEX → the exact fan (unchanged — cheapest,
            // and keeps the axis-aligned convex path bit-for-bit); NON-CONVEX →
            // exact-predicate ear-clipping in the facet plane (bead iw3l item (a)).
            // A loop that is not a simple non-degenerate polygon is counted
            // `unrecovered`, never faked.
            let proj = project_facet(&tetra.mesh.points, loop_verts);
            if loop_verts.len() > 3 && !simple_polygon(&proj, cx)? {
                work.push(None);
                continue;
            }
            if is_convex(&proj) {
                (1..loop_verts.len() - 1)
                    .map(|i| [loop_verts[0], loop_verts[i], loop_verts[i + 1]])
                    .collect()
            } else if let Some(t) = ear_clip(&proj, loop_verts) {
                t
            } else {
                work.push(None);
                continue;
            }
        } else if let Some(t) =
            admit_and_triangulate_holed_polygon(&tetra.mesh.points, loop_verts, &facet.holes, cx)?
        {
            t
        } else {
            work.push(None);
            continue;
        };
        let origin = tetra.mesh.points[loop_verts[0] as usize];
        let normal = newell_normal(&tetra.mesh.points, loop_verts);
        let mut constraint_edges: BTreeSet<[u32; 2]> = BTreeSet::new();
        for lv in facet.boundary_loops() {
            let nloop = lv.len();
            for i in 0..nloop {
                let a = lv[i];
                let b = lv[(i + 1) % nloop];
                constraint_edges.insert(if a < b { [a, b] } else { [b, a] });
            }
        }
        let mut interior = BTreeSet::new();
        let mut tris = tris;
        // Incremental start: the previous recovery's sub-faces of this facet,
        // their boundary edges (used once) as the constraint edges, and every
        // vertex not on the loop boundary as interior.
        let seeded: Vec<[u32; 3]> = seed_tiles
            .iter()
            .filter(|(_, parent)| *parent as usize == fid)
            .map(|(face, _)| *face)
            .collect();
        if !seeded.is_empty() {
            let mut edge_use: std::collections::BTreeMap<[u32; 2], u32> =
                std::collections::BTreeMap::new();
            for t in &seeded {
                for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edge_use
                        .entry(if x < y { [x, y] } else { [y, x] })
                        .or_insert(0) += 1;
                }
            }
            constraint_edges = edge_use
                .into_iter()
                .filter(|(_, uses)| *uses == 1)
                .map(|(edge, _)| edge)
                .collect();
            let on_loop = |v: u32| {
                facet.boundary_loops().any(|lv| {
                    let nloop = lv.len();
                    lv.contains(&v)
                        || (0..nloop).any(|i| {
                            parameter_on_segment(
                                tetra.mesh.points[v as usize],
                                tetra.mesh.points[lv[i] as usize],
                                tetra.mesh.points[lv[(i + 1) % nloop] as usize],
                            )
                            .is_some()
                        })
                })
            };
            for t in &seeded {
                for &v in t {
                    if !on_loop(v) {
                        interior.insert(v);
                    }
                }
            }
            tris = seeded;
        }
        for &(facet_id, v) in points_on_facets {
            if facet_id as usize == fid {
                split_tris_at_vertex(&tetra.mesh.points, &mut tris, v);
                interior.insert(v);
            }
        }
        work.push(Some(FacetWork {
            tris,
            constraint_edges,
            interior,
            origin,
            normal,
            rounds: 0,
            failed: false,
        }));
    }

    // PASSES. One pass gives every unsatisfied facet one batch round of
    // longest-edge bisection against the current mesh. A single sweep
    // is not a proof: a later insertion re-tetrahedralizes its cavity
    // and can flip away faces an earlier facet had already conformed
    // to, so sweeps repeat until every facet is satisfied or no facet
    // can take another round (the per-facet round cap and the Steiner
    // budget are the honest caps; MEASURED: a four-fin comb needed 13+
    // passes but only 8 rounds on its worst facet), and only the
    // verification against the FINISHED mesh below decides.
    // Trace bookkeeping: where the Steiner points went.
    let mut constraint_splits = 0u64;
    let mut interior_splits = 0u64;
    'passes: loop {
        cx.checkpoint()?;
        let mut index = MeshIndex::build(tetra);
        let mut pending = Vec::new();
        for (fid, w) in work.iter().enumerate() {
            let Some(w) = w.as_ref() else { continue };
            if !w.failed && satisfied(&tetra.mesh.points, &index, &facets[fid], w, cx)?.is_none() {
                pending.push(fid);
            }
        }
        if pending.is_empty() {
            break;
        }
        if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
            let detail: Vec<String> = pending
                .iter()
                .take(6)
                .map(|&fid| -> Result<String, MeshError> {
                    let w = work[fid].as_ref().expect("pending facet has work");
                    let missing = w
                        .tris
                        .iter()
                        .filter(|t| {
                            let mut k = **t;
                            k.sort_unstable();
                            !index.faces.contains_key(&k)
                        })
                        .count();
                    Ok(format!(
                        "f{fid}(r{} tris{} miss{} int{} pts{} tile:{})",
                        w.rounds,
                        w.tris.len(),
                        missing,
                        w.interior.len(),
                        points_on_facets
                            .iter()
                            .filter(|(f, _)| *f as usize == fid)
                            .count(),
                        facet_coplanar_tiling(
                            &tetra.mesh.points,
                            &index,
                            &facets[fid],
                            &w.interior,
                            &required_facet_boundary(
                                &tetra.mesh.points,
                                Some(&index),
                                &facets[fid]
                            ),
                            false,
                            cx,
                        )?
                        .map_or("none", |_| "found")
                    ))
                })
                .collect::<Result<_, _>>()?;
            eprintln!(
                "TRACE recovery pass: pending {} steiner {} (constraint {} interior {}) :: {}",
                pending.len(),
                stats.steiner_inserted,
                constraint_splits,
                interior_splits,
                detail.join(" ")
            );
            if let Some(&fid) = pending
                .iter()
                .find(|&&fid| points_on_facets.iter().any(|(f, _)| *f as usize == fid))
            {
                let w = work[fid].as_ref().expect("pending facet has work");
                eprintln!(
                    "TRACE recovery explain f{fid}: {}",
                    explain_tiling(
                        &tetra.mesh.points,
                        &index.faces,
                        &facets[fid].outer,
                        &w.interior,
                    )
                );
            }
        }
        // A pass that gives no facet a round has nothing left to try
        // (every pending facet is capped); stop rather than spin. Total
        // passes are bounded by facets × `max_depth` rounds.
        let mut progressed = false;
        // The face set is rebuilt only when the mesh has actually changed:
        // a facet's round either inserts Steiner points (invalidating it) or
        // leaves the mesh alone. Rebuilding per facet made the pass
        // O(facets x tets) — MEASURED 2026-09-03 on the vented enclosure,
        // 188 facets over 1137 tets, one Steiner point inserted and 188 full
        // face maps built per pass for it.
        let mut mesh_dirty = false;
        let mut deltas: Vec<InsertionDelta> = Vec::new();
        for fid in pending {
            let facet = &facets[fid];
            let Some(w) = work[fid].as_mut() else {
                continue;
            };
            if mesh_dirty {
                index.apply(tetra, &mut deltas);
                mesh_dirty = false;
            }
            if satisfied(&tetra.mesh.points, &index, facet, w, cx)?.is_some() {
                continue; // a neighbour's round conformed it meanwhile
            }
            if w.rounds >= opts.max_depth {
                w.failed = true;
                if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
                    let missing = w
                        .tris
                        .iter()
                        .filter(|t| {
                            let mut k = **t;
                            k.sort_unstable();
                            !index.faces.contains_key(&k)
                        })
                        .count();
                    eprintln!(
                        "TRACE recovery: facet {fid} FAILED at round cap {}: {} own tris, {} missing, {} interior points, {} stitched split points, tiling {}",
                        w.rounds,
                        w.tris.len(),
                        missing,
                        w.interior.len(),
                        points_on_facets
                            .iter()
                            .filter(|(f, _)| *f as usize == fid)
                            .count(),
                        facet_coplanar_tiling(
                            &tetra.mesh.points,
                            &index,
                            facet,
                            &w.interior,
                            &required_facet_boundary(&tetra.mesh.points, Some(&index), facet),
                            false,
                            cx,
                        )?
                        .map_or("none", |_| "found")
                    );
                }
                continue;
            }
            if stats.steiner_inserted >= u64::from(opts.max_steiner) {
                w.failed = true;
                break 'passes;
            }
            w.rounds += 1;
            progressed = true;
            stats.rounds_used = stats.rounds_used.max(w.rounds);
            // Own sub-triangles to refine: those that are not mesh faces,
            // and those that ARE faces but skip a vertex a neighbour put on
            // one of this facet's edges (a midpoint the mesh kept beside its
            // edge in a needle tet, see `chain_on_chord`): such a face exists
            // but no tiling through it closes against the neighbour's.
            // Longest-edge bisection then adopts the vertex when its edge
            // comes up — raw midpoints of dyadic chains coincide bitwise and
            // `adopt_near` covers the ulp — while keeping the sub-triangles
            // balanced (MEASURED 2026-09-02: fanning a triangle over a long
            // chain instead made interior splits run away, 3393 of 3703
            // Steiner points on the four-fin comb that needs 136).
            let chains: Vec<std::collections::BTreeMap<u32, usize>> = facet
                .boundary_loops()
                .flat_map(|lv| (0..lv.len()).map(move |k| (lv[k], lv[(k + 1) % lv.len()])))
                .map(|(a, b)| {
                    chain_on_chord(&tetra.mesh.points, Some(&index), a, b)
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| (v, i))
                        .collect()
                })
                .collect();
            let skips_chain = |t: &[u32; 3]| -> bool {
                chains.iter().any(|position| {
                    [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
                        .iter()
                        .any(|&(x, y)| {
                            matches!(
                                (position.get(&x), position.get(&y)),
                                (Some(&i), Some(&j)) if i.abs_diff(j) > 1
                            )
                        })
                })
            };
            if strips {
                turn_diagonals(&tetra.mesh.points, &index, &w.constraint_edges, &mut w.tris);
            }
            let missing: Vec<usize> = w
                .tris
                .iter()
                .enumerate()
                .filter(|(_, t)| {
                    let mut k = **t;
                    k.sort_unstable();
                    !index.faces.contains_key(&k) || skips_chain(t)
                })
                .map(|(i, _)| i)
                .collect();
            // Batch: the LONGEST edge of EVERY missing triangle
            // (deterministic: BTreeSet of sorted pairs), split at
            // midpoints this round. One-split-per-round was MEASURED
            // to starve at the rounds cap (12 rounds, facet still
            // open); batching converges in a handful of rounds.
            let mut split_edges: BTreeSet<[u32; 2]> = BTreeSet::new();
            for &mi in &missing {
                let t = w.tris[mi];
                let pts = &tetra.mesh.points;
                let mut best: Option<([u32; 2], f64)> = None;
                for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    let (pu, pv) = (pts[u as usize], pts[v as usize]);
                    let d2 =
                        (pu[0] - pv[0]).powi(2) + (pu[1] - pv[1]).powi(2) + (pu[2] - pv[2]).powi(2);
                    let key = if u < v { [u, v] } else { [v, u] };
                    let better = match &best {
                        None => true,
                        Some((bk, bd)) => d2 > *bd || (d2.to_bits() == bd.to_bits() && key < *bk),
                    };
                    if better {
                        best = Some((key, d2));
                    }
                }
                let (longest, _) = best.expect("triangle has edges");
                split_edges.insert(if strips {
                    rim_or(pts, &w.constraint_edges, t, longest)
                } else {
                    longest
                });
            }
            for [u, v] in split_edges {
                if stats.steiner_inserted >= u64::from(opts.max_steiner) {
                    w.failed = true;
                    break 'passes;
                }
                let (pu, pv) = (tetra.mesh.points[u as usize], tetra.mesh.points[v as usize]);
                let raw = [
                    f64::midpoint(pu[0], pv[0]),
                    f64::midpoint(pu[1], pv[1]),
                    f64::midpoint(pu[2], pv[2]),
                ];
                let edge = if u < v { [u, v] } else { [v, u] };
                let on_constraint = w.constraint_edges.contains(&edge);
                let mid = if on_constraint {
                    // Shared crease edges must agree across parent
                    // planes; the raw midpoint of two constraint
                    // vertices is the twin key.
                    raw
                } else {
                    snap_to_plane(raw, w.origin, w.normal)
                };
                let bits = [mid[0].to_bits(), mid[1].to_bits(), mid[2].to_bits()];
                let m = if let Some(&twin) = by_bits.get(&bits) {
                    twin
                } else if let Some(near) = adopt_near(&tetra.mesh.points, pu, pv, mid) {
                    // The same geometric point reached by a different
                    // bisection path (e.g. a segment-recovery midpoint of
                    // non-dyadic endpoints) differs by an ulp; minting a
                    // twin an ulp away breeds sliver tets and breaks the
                    // boundary chain, so adopt it exactly as segment
                    // recovery does.
                    near
                } else {
                    let new_idx =
                        u32::try_from(tetra.mesh.points.len()).expect("point count fits u32");
                    tetra.mesh.points.push(mid);
                    if tetra.mesh.insert(new_idx) {
                        stats.steiner_inserted += 1;
                        by_bits.insert(bits, new_idx);
                        // The next facet needs a fresh face set.
                        deltas.push(InsertionDelta::capture(tetra));
                        mesh_dirty = true;
                        if on_constraint {
                            constraint_splits += 1;
                        } else {
                            interior_splits += 1;
                        }
                        // Rebuilding the edge set per insertion is O(tets): its
                        // own switch, so the pass trace stays usable on big runs.
                        if std::env::var_os("FS_MESH_TRACE_MIDPOINTS").is_some()
                            && edge_set(tetra).contains(&edge)
                        {
                            eprintln!(
                                "TRACE recovery: facet {fid} midpoint {new_idx} of edge {edge:?} (constraint {on_constraint}) left the edge alive"
                            );
                        }
                        new_idx
                    } else {
                        w.failed = true;
                        break;
                    }
                };
                if on_constraint {
                    w.constraint_edges
                        .insert(if u < m { [u, m] } else { [m, u] });
                    w.constraint_edges
                        .insert(if v < m { [v, m] } else { [m, v] });
                } else {
                    w.interior.insert(m);
                }
                // Split EVERY facet triangle sharing edge (u, v) so
                // the facet triangulation stays edge-conforming.
                let mut next: Vec<[u32; 3]> = Vec::with_capacity(w.tris.len() + 2);
                for tt in &w.tris {
                    if tt.contains(&u) && tt.contains(&v) {
                        let third = *tt
                            .iter()
                            .find(|&&x| x != u && x != v)
                            .expect("third vertex");
                        next.push([u, m, third]);
                        next.push([m, v, third]);
                    } else {
                        next.push(*tt);
                    }
                }
                w.tris = next;
            }
            cx.checkpoint()?;
        }
        if !progressed {
            break;
        }
    }

    // Verify against the FINISHED mesh and record correspondence.
    let index = MeshIndex::build(tetra);
    if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
        let report = tetra.audit(false);
        eprintln!(
            "TRACE recovery: finished mesh: {} points, kernel stats {}, exact audit violations {} (first: {:?})",
            tetra.mesh.points.len(),
            tetra.mesh.stats.to_json(),
            report.violations.len(),
            report.violations.first()
        );
        if let Some(path) = std::env::var_os("FS_MESH_DUMP_MESH") {
            // Debug aid: the finished mesh as text (`p x y z` per point in
            // index order, `t a b c d` per live real tet, `f v0 v1 v2 ...`
            // per facet loop) for offline analysis of a failed recovery.
            let mut out = String::new();
            for p in &tetra.mesh.points {
                writeln!(out, "p {:?} {:?} {:?}", p[0], p[1], p[2])
                    .expect("String formatting is infallible");
            }
            for tet in tetra.tets() {
                if tet[3] != GHOST {
                    writeln!(out, "t {} {} {} {}", tet[0], tet[1], tet[2], tet[3])
                        .expect("String formatting is infallible");
                }
            }
            for facet in facets {
                let ids: Vec<String> = facet.outer.iter().map(u32::to_string).collect();
                writeln!(out, "f {}", ids.join(" ")).expect("String formatting is infallible");
            }
            if let Err(err) = std::fs::write(&path, out) {
                eprintln!(
                    "TRACE recovery: mesh dump to {} failed: {err}",
                    RecoveryDumpPath(&path)
                );
            }
        }
    }
    for (fid, facet) in facets.iter().enumerate() {
        let fid32 = u32::try_from(fid).expect("facet count fits u32");
        let rows = work[fid]
            .as_ref()
            .map(|w| satisfied(&tetra.mesh.points, &index, facet, w, cx))
            .transpose()?
            .flatten();
        if let Some(rows) = rows {
            for k in rows {
                table.rows.push((k, fid32));
                stats.sub_faces += 1;
            }
            stats.recovered += 1;
        } else {
            stats.unrecovered += 1;
            if std::env::var_os("FS_MESH_TRACE_RECOVERY").is_some() {
                let loop_verts = &facet.outer;
                let corners: Vec<[f64; 3]> = loop_verts
                    .iter()
                    .map(|&v| tetra.mesh.points[v as usize])
                    .collect();
                let (rounds, tris, missing, interior) =
                    work[fid].as_ref().map_or((0, 0, 0, 0), |w| {
                        let missing = w
                            .tris
                            .iter()
                            .filter(|t| {
                                let mut k = **t;
                                k.sort_unstable();
                                !index.faces.contains_key(&k)
                            })
                            .count();
                        (w.rounds, w.tris.len(), missing, w.interior.len())
                    });
                let explain = work[fid].as_ref().map_or_else(String::new, |w| {
                    explain_tiling(&tetra.mesh.points, &index.faces, loop_verts, &w.interior)
                });
                let explain: String = explain.chars().take(700).collect();
                eprintln!(
                    "TRACE recovery: facet {fid} UNRECOVERED {loop_verts:?} corners {corners:?}: rounds {rounds} own tris {tris} missing {missing} interior {interior}; {explain}"
                );
                if let Some(w) = work[fid].as_ref() {
                    // The sheet extraction's own account of the failure.
                    let _ = facet_coplanar_tiling(
                        &tetra.mesh.points,
                        &index,
                        facet,
                        &w.interior,
                        &required_facet_boundary(&tetra.mesh.points, Some(&index), facet),
                        true,
                        cx,
                    )?;
                }
            }
        }
    }
    Ok((stats, table))
}

#[cfg(test)]
mod tests {
    use super::{
        MeshIndex, PolygonalFacet, admit_and_triangulate_holed_polygon, coplanar_tiling, ear_clip,
        in_polygon, is_convex, polygon_coplanar_tiling_with_holes, project_facet,
        required_boundary, required_facet_boundary, sheet_on_side, simple_polygon,
    };
    use crate::delaunay::{GHOST, MeshError};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ivl::Sign;
    use std::collections::{BTreeMap, BTreeSet};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>, &CancelGate) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default()).scope(|arena| {
            f(
                &Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: 46,
                        kernel_id: 21,
                        tile: 0,
                        iteration: 0,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                ),
                &gate,
            )
        })
    }

    /// An independently supplied coplanar face set, indexed exactly as the
    /// production mesh. The tests choose face diagonals, not the ear clipper.
    fn face_index(points: &[[f64; 3]], tiles: &[([u32; 3], [u32; 2])]) -> MeshIndex {
        let mut faces = BTreeMap::new();
        let mut vertex_faces = BTreeMap::<_, Vec<_>>::new();
        for &(mut face, apexes) in tiles {
            face.sort_unstable();
            faces.insert(face, apexes);
            for v in face {
                vertex_faces.entry(v).or_default().push(face);
            }
        }
        let mut by_x: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(i, p)| (p[0], u32::try_from(i).unwrap()))
            .collect();
        by_x.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        MeshIndex {
            faces,
            vertex_faces,
            by_x,
            points_seen: points.len(),
        }
    }

    /// G0/G3: notch-bridging triangles have their vertices on the loop too.
    /// They must be excluded so the real six tiles still close the U-shaped
    /// boundary, in either winding and on a general-position supporting plane.
    #[test]
    fn polygon_tiling_excludes_notch_bridges_in_both_windings() {
        with_cx(|cx, _| {
            let original = vec![
                [0., 0., 0.],
                [3., 0., 0.],
                [3., 3., 0.],
                [2., 3., 0.],
                [2., 1., 0.],
                [1., 1., 0.],
                [1., 3., 0.],
                [0., 3., 0.],
                [0., 0., 2.],
                [0., 0., -2.],
            ];
            let mut expected = vec![
                [0, 1, 5],
                [1, 4, 5],
                [0, 5, 7],
                [5, 6, 7],
                [1, 2, 4],
                [2, 3, 4],
            ];
            expected.sort_unstable();
            let mut tiles: Vec<_> = expected.iter().map(|&face| (face, [8, 9])).collect();
            // These two faces cover the excluded notch. All of their vertices
            // pass point containment, which is not enough to admit a face.
            tiles.extend([([4, 5, 6], [8, 9]), ([3, 4, 6], [8, 9])]);
            let transforms: [fn([f64; 3]) -> [f64; 3]; 3] = [
                |p| p,
                |[x, y, z]| [z + 2., x - 4., y + 1.],
                |[x, y, z]| [0.6 * x + 0.8 * z, y, -0.8 * x + 0.6 * z],
            ];
            for transform in transforms {
                let points: Vec<_> = original.iter().copied().map(transform).collect();
                let index = face_index(&points, &tiles);
                for reverse in [false, true] {
                    let mut boundary: Vec<_> = (0..8).collect();
                    if reverse {
                        boundary.reverse();
                    }
                    let required = required_boundary(&points, Some(&index), &boundary);
                    let actual = coplanar_tiling(
                        &points,
                        &index,
                        &boundary,
                        &BTreeSet::new(),
                        &required,
                        false,
                        cx,
                    )
                    .unwrap()
                    .unwrap();
                    assert_eq!(
                        actual, expected,
                        "notch faces must not displace the real tiling"
                    );
                }
            }
        });
    }

    /// G0: choose one of two co-circular diagonal sheets, require every
    /// boundary sub-edge, and never accept an incomplete patch.
    #[test]
    fn polygon_tiling_requires_one_complete_sheet_and_all_boundary_vertices() {
        with_cx(|cx, _| {
            let mut points = vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., 0., -1.],
            ];
            let tiles = [
                ([0, 1, 2], [4, 3]),
                ([0, 2, 3], [4, 1]),
                ([0, 1, 3], [2, 5]),
                ([1, 2, 3], [0, 5]),
            ];
            let boundary = [0, 1, 2, 3];
            let recover = |points: &[[f64; 3]], tiles: &[([u32; 3], [u32; 2])]| {
                let index = face_index(points, tiles);
                let required = required_boundary(points, Some(&index), &boundary);
                coplanar_tiling(
                    points,
                    &index,
                    &boundary,
                    &BTreeSet::new(),
                    &required,
                    false,
                    cx,
                )
                .unwrap()
            };
            assert_eq!(recover(&points, &tiles), Some(vec![[0, 1, 2], [0, 2, 3]]));
            assert!(
                recover(&points, &[tiles[1], tiles[3]]).is_none(),
                "both sheets have a gap"
            );
            points.push([0.5, 0., 0.]);
            assert!(
                recover(&points, &tiles).is_none(),
                "no sheet can skip boundary vertex 6"
            );
            let split = [
                ([0, 2, 6], [4, 5]),
                ([1, 2, 6], [4, 5]),
                ([0, 2, 3], [4, 5]),
            ];
            assert_eq!(
                recover(&points, &split),
                Some(vec![[0, 2, 3], [0, 2, 6], [1, 2, 6]])
            );
        });
    }

    /// G0/G4: exact crossing works with more than eight edges and near notch
    /// tips; self intersections and cancellation cannot become a recovered loop.
    #[test]
    fn polygon_membership_admission_and_cancellation() {
        with_cx(|cx, gate| {
            let comb = [
                [0., 0.],
                [5., 0.],
                [5., 3.],
                [4., 3.],
                [4., 1.],
                [3., 1.],
                [3., 3.],
                [2., 3.],
                [2., 1.],
                [1., 1.],
                [1., 3.],
                [0., 3.],
            ];
            assert!(simple_polygon(&comb, cx).unwrap());
            assert!(in_polygon(&comb, [2.5, 2.], cx).unwrap());
            assert!(!in_polygon(&comb, [1.5, 2.], cx).unwrap());
            assert!(in_polygon(&comb, [1., 1.], cx).unwrap());
            assert!(in_polygon(&comb, [1.5, 1.0_f64.next_down()], cx).unwrap());
            assert!(!in_polygon(&comb, [1.5, 1.0_f64.next_up()], cx).unwrap());
            assert!(!simple_polygon(&[[0., 0.], [2., 2.], [0., 2.], [2., 0.]], cx).unwrap());
            assert!(!simple_polygon(&[[0., 0.], [2., 0.], [1., 0.], [1., 1.]], cx).unwrap());
            gate.request();
            assert!(matches!(
                in_polygon(&comb, [2.5, 2.], cx),
                Err(MeshError::Cancelled)
            ));
            assert!(matches!(
                simple_polygon(&comb, cx),
                Err(MeshError::Cancelled)
            ));
        });
    }

    /// The sheet on one side of a facet's plane is the boundary of that
    /// side's tets: a square carrying both triangulations (a zero-volume
    /// tet between them, apexes in the plane) contributes exactly the
    /// diagonal facing that side, a face with real tets on both sides is in
    /// both sheets, and a hull face is in the sheet of its one real tet.
    #[test]
    fn sheet_on_side_is_the_boundary_of_that_sides_tets() {
        // Vertices 0..=8 in the plane; 9 above, 10 below.
        let plane_side = |q: u32| -> Option<Sign> {
            match q {
                9 => Some(Sign::Positive),
                10 => Some(Sign::Negative),
                _ => None,
            }
        };
        let tiles: Vec<([u32; 3], [u32; 2])> = vec![
            ([5, 6, 7], [9, 8]),     // top of the flat [5,6,7,8]
            ([5, 7, 8], [9, 6]),     // top of the flat
            ([5, 6, 8], [7, 10]),    // bottom of the flat
            ([6, 7, 8], [5, 10]),    // bottom of the flat
            ([0, 3, 5], [9, 10]),    // ordinary sheet face
            ([1, 2, 7], [9, GHOST]), // hull face, real tet above
        ];
        let above = sheet_on_side(&tiles, Sign::Positive, &plane_side);
        assert_eq!(above, vec![[5, 6, 7], [5, 7, 8], [0, 3, 5], [1, 2, 7]]);
        let below = sheet_on_side(&tiles, Sign::Negative, &plane_side);
        assert_eq!(below, vec![[5, 6, 8], [6, 7, 8], [0, 3, 5]]);
    }

    fn poly_area(p: &[[f64; 2]]) -> f64 {
        let m = p.len();
        let mut a = 0.0;
        for i in 0..m {
            let u = p[i];
            let v = p[(i + 1) % m];
            a += u[0].mul_add(v[1], -(v[0] * u[1]));
        }
        a.abs() * 0.5
    }

    fn tri_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
        ((b[0] - a[0]).mul_add(c[1] - a[1], -((c[0] - a[0]) * (b[1] - a[1])))).abs() * 0.5
    }

    /// Ear-clipping tiles simple polygons EXACTLY: `m − 2` triangles built only
    /// from original vertices whose areas sum to the polygon area (no overlap,
    /// no gap, nothing outside the boundary). Covers a non-convex, NON-star
    /// U-shape (the fan triangulation is wrong here — ear-clipping is required),
    /// a non-convex star-shaped L, and a convex pentagon.
    #[test]
    fn ear_clip_tiles_simple_polygons() {
        let u_shape = vec![
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 3.0],
            [2.0, 3.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
        ];
        let l_shape = vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let convex = vec![[0.0, 0.0], [2.0, 0.0], [3.0, 1.0], [1.5, 2.5], [0.0, 1.5]];
        assert!(!is_convex(&u_shape), "U-shape is non-convex");
        assert!(!is_convex(&l_shape), "L-shape is non-convex");
        assert!(is_convex(&convex), "pentagon is convex");
        for poly in [&u_shape, &l_shape, &convex] {
            let m = poly.len();
            let loop_verts: Vec<u32> = (0..m as u32).collect();
            let tris = ear_clip(poly, &loop_verts).expect("simple polygon triangulates");
            assert_eq!(tris.len(), m - 2, "a simple m-gon yields m − 2 triangles");
            let want = poly_area(poly);
            let got: f64 = tris
                .iter()
                .map(|t| {
                    tri_area(
                        poly[t[0] as usize],
                        poly[t[1] as usize],
                        poly[t[2] as usize],
                    )
                })
                .sum();
            assert!(
                (got - want).abs() < 1e-12,
                "triangulation area {got} != polygon area {want}"
            );
            // Only original loop vertices — ear-clipping adds no Steiner points.
            assert!(tris.iter().flatten().all(|&v| (v as usize) < m));
        }
        // A degenerate all-collinear loop is refused, not faked.
        let line = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let lv: Vec<u32> = (0..4).collect();
        assert!(
            ear_clip(&line, &lv).is_none(),
            "collinear loop is not a polygon"
        );
    }

    /// The 3D projection keeps the dominant-normal axis dropped so the loop
    /// stays a non-degenerate 2D polygon, and convexity survives projection.
    #[test]
    fn project_facet_drops_dominant_axis() {
        // A convex quad in the z = 0.5 plane → projects to the (x, y) plane.
        let points = vec![
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [1.0, 1.0, 0.5],
            [0.0, 1.0, 0.5],
        ];
        let proj = project_facet(&points, &[0, 1, 2, 3]);
        assert_eq!(proj, vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        assert!(is_convex(&proj));
        // A quad in the x = 2 plane → dominant axis is x, projects to (y, z).
        let yz = vec![
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [2.0, 2.0, 2.0],
            [2.0, 0.0, 2.0],
        ];
        let projx = project_facet(&yz, &[0, 1, 2, 3]);
        assert_eq!(projx, vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]);
    }

    /// Rim corners in a row stop being in line once a part is turned: each
    /// lands a rounding error inside or outside the line of its neighbours,
    /// closer than a midpoint or a centroid can be computed.
    #[test]
    fn a_holed_polygon_with_corners_nearly_in_a_row_triangulates_at_any_angle() {
        with_cx(|cx, _gate| {
            for step in 0..24u32 {
                let (sin, cos) = (0.11 * f64::from(step)).sin_cos();
                let mut points = Vec::new();
                for (half, count) in [(2.0, 8u32), (1.0, 4)] {
                    for side in 0..4u32 {
                        for k in 0..count {
                            let along = half * (2.0 * f64::from(k) / f64::from(count) - 1.0);
                            let [x, y] = match side {
                                0 => [along, -half],
                                1 => [half, along],
                                2 => [-along, half],
                                _ => [-half, -along],
                            };
                            points.push([cos * x - sin * y, sin * x + cos * y, 0.0]);
                        }
                    }
                }
                let outer: Vec<u32> = (0..32).collect();
                for hole in [(32..48).collect::<Vec<u32>>(), (32..48).rev().collect()] {
                    let tris = admit_and_triangulate_holed_polygon(&points, &outer, &[hole], cx)
                        .unwrap()
                        .unwrap_or_else(|| panic!("turned by {step} steps: refused"));
                    let area: f64 = tris
                        .iter()
                        .map(|t| {
                            let [a, b, c] = t.map(|v| points[v as usize]);
                            tri_area([a[0], a[1]], [b[0], b[1]], [c[0], c[1]])
                        })
                        .sum();
                    assert_eq!(tris.len(), 48, "turned by {step} steps");
                    assert!((area - 12.0).abs() < 1e-12, "area {area} at step {step}");
                }
            }
        });
    }

    /// A perforated plate. Its 1204 corners have three quarters of a million pairs; looking at each
    /// one against every rim took minutes for a face like this.
    #[test]
    fn a_plate_with_a_hundred_holes_is_cut_into_triangles() {
        with_cx(|cx, _gate| {
            let mut points: Vec<[f64; 3]> = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
                .map(|[x, y]| [x, y, 0.0])
                .to_vec();
            let mut holes = Vec::new();
            for hole in 0..100u32 {
                let middle = [hole % 10, hole / 10].map(|k| f64::from(k) + 0.5);
                let first = u32::try_from(points.len()).unwrap();
                points.extend((0..12u32).map(|k| {
                    let (sin, cos) = (std::f64::consts::TAU * f64::from(k) / 12.0).sin_cos();
                    [middle[0] + 0.3 * cos, middle[1] + 0.3 * sin, 0.0]
                }));
                holes.push((first..first + 12).collect::<Vec<u32>>());
            }
            let tris = admit_and_triangulate_holed_polygon(&points, &[0, 1, 2, 3], &holes, cx)
                .unwrap()
                .expect("a plate with holes");
            assert_eq!(tris.len(), 1204 + 2 * 100 - 2);
            let area: f64 = tris
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|v| points[v as usize]);
                    tri_area([a[0], a[1]], [b[0], b[1]], [c[0], c[1]])
                })
                .sum();
            // A regular twelve-sided hole of radius r covers 3 r^2.
            let left = 100.0 - 100.0 * 3.0 * 0.3 * 0.3;
            assert!((area - left).abs() < 1e-9, "area {area} instead of {left}");
        });
    }

    #[test]
    fn holed_polygon_triangulation_and_coplanar_tiling_exclude_hole_interior() {
        with_cx(|cx, _gate| {
            let points = [
                [0.0, 0.0, 0.0],  // 0
                [4.0, 0.0, 0.0],  // 1
                [4.0, 4.0, 0.0],  // 2
                [0.0, 4.0, 0.0],  // 3
                [1.0, 1.0, 0.0],  // 4 hole
                [3.0, 1.0, 0.0],  // 5 hole
                [3.0, 3.0, 0.0],  // 6 hole
                [1.0, 3.0, 0.0],  // 7 hole
                [2.0, 2.0, 1.0],  // 8 above
                [2.0, 2.0, -1.0], // 9 below
            ];
            let outer = vec![0, 1, 2, 3];
            let hole = vec![4, 5, 6, 7];
            let tris = admit_and_triangulate_holed_polygon(&points, &outer, &[hole.clone()], cx)
                .unwrap()
                .expect("valid holed square triangulates");
            assert_eq!(
                tris.len(),
                8,
                "4 outer + 2*(4 hole) - 2 = 8 annular triangles"
            );
            let area: f64 = tris
                .iter()
                .map(|t| {
                    let a = points[t[0] as usize];
                    let b = points[t[1] as usize];
                    let c = points[t[2] as usize];
                    tri_area([a[0], a[1]], [b[0], b[1]], [c[0], c[1]])
                })
                .sum();
            assert!((area - 12.0).abs() < 1e-12, "annular area {area} != 12.0");

            // Even if the mesh also contains the two triangles filling the hole ([4,5,6] and [4,6,7]),
            // polygon_coplanar_tiling_with_holes must exclude them and return only the 8 annular tiles.
            let mut face_entries: Vec<([u32; 3], [u32; 2])> =
                tris.iter().map(|&f| (f, [8, 9])).collect();
            face_entries.push(([4, 5, 6], [8, 9]));
            face_entries.push(([4, 6, 7], [8, 9]));
            let index = face_index(&points, &face_entries);
            let facet = PolygonalFacet::with_holes(outer.clone(), vec![hole]);
            let req = required_facet_boundary(&points, Some(&index), &facet);
            let recovered = polygon_coplanar_tiling_with_holes(
                &points,
                &index,
                &facet.outer,
                &facet.holes,
                &req,
                false,
                cx,
            )
            .unwrap()
            .expect("annular coplanar tiling recognized");
            assert_eq!(recovered.len(), 8);
            assert!(!recovered.contains(&[4, 5, 6]));
            assert!(!recovered.contains(&[4, 6, 7]));

            // Alternating displacements keep the Newell normal along z.
            // Projecting without checking the outer loop would admit this saddle.
            let mut warped = points.to_vec();
            warped[1][2] = 0.1;
            warped[3][2] = 0.1;
            assert!(
                admit_and_triangulate_holed_polygon(&warped, &outer, &facet.holes, cx)
                    .unwrap()
                    .is_none()
            );
            // Invalid holes: touching boundary, crossing boundary, outside, nested holes.
            let touching = vec![vec![0, 5, 6, 7]];
            assert!(
                admit_and_triangulate_holed_polygon(&points, &outer, &touching, cx)
                    .unwrap()
                    .is_none(),
                "hole sharing an outer vertex must refuse"
            );
            let mut outside_pts = points.to_vec();
            outside_pts.extend([[5.0, 1.0, 0.0], [6.0, 1.0, 0.0], [5.5, 2.0, 0.0]]);
            assert!(
                admit_and_triangulate_holed_polygon(&outside_pts, &outer, &[vec![10, 11, 12]], cx)
                    .unwrap()
                    .is_none(),
                "hole outside outer loop must refuse"
            );
            let mut nested_pts = points.to_vec();
            nested_pts.extend([[1.5, 1.5, 0.0], [2.5, 1.5, 0.0], [2.0, 2.5, 0.0]]);
            assert!(
                admit_and_triangulate_holed_polygon(
                    &nested_pts,
                    &outer,
                    &[vec![4, 5, 6, 7], vec![10, 11, 12]],
                    cx
                )
                .unwrap()
                .is_none(),
                "nested holes must refuse"
            );
        });
    }
}
