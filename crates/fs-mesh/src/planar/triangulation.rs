//! Exact-sign topology; f64 only chooses metric refinement points.
use super::*;
use fs_ivl::incircle;

/// The triangles on each edge by rising number, each with its opposite vertex.
pub(super) type Edges = BTreeMap<(usize, usize), Vec<(usize, usize)>>;

pub(super) fn edges(tris: &[[usize; 3]]) -> Edges {
    let mut out = BTreeMap::new();
    for (t, tri) in tris.iter().enumerate() {
        for i in 0..3 {
            out.entry(edge(tri[i], tri[(i + 1) % 3]))
                .or_insert_with(Vec::new)
                .push((t, tri[(i + 2) % 3]));
        }
    }
    out
}
pub(super) fn ccw(p: &[[f64; 2]], mut t: [usize; 3]) -> Result<[usize; 3], PlanarError> {
    match orient2d(p[t[0]], p[t[1]], p[t[2]]) {
        Sign::Zero => Err(PlanarError::Precision("zero-area triangulation cell")),
        Sign::Negative => {
            t.swap(1, 2);
            Ok(t)
        }
        Sign::Positive => Ok(t),
    }
}
/// Whether a counterclockwise triangle holds a point, its boundary included.
pub(super) fn contains(p: &[[f64; 2]], t: [usize; 3], q: [f64; 2]) -> bool {
    // Most triangles are far away, which their extremes show without an exact sign.
    let beyond = |k: usize| {
        let c = t.map(|i| p[i][k]);
        c.iter().all(|x| *x < q[k]) || c.iter().all(|x| *x > q[k])
    };
    !beyond(0)
        && !beyond(1)
        && (0..3).all(|i| orient2d(p[t[i]], p[t[(i + 1) % 3]], q) != Sign::Negative)
}
fn ear_clip(p: &[[f64; 2]], mut polygon: Vec<usize>) -> Result<Vec<[usize; 3]>, PlanarError> {
    if polygon.len() < 3 {
        return Ok(Vec::new());
    }
    if area(&polygon.iter().map(|&i| p[i]).collect::<Vec<_>>()) < 0.0 {
        polygon.reverse();
    }
    let mut out = Vec::new();
    while polygon.len() > 3 {
        let n = polygon.len();
        let ear = (0..n)
            .find(|&i| {
                let t = [polygon[(i + n - 1) % n], polygon[i], polygon[(i + 1) % n]];
                orient2d(p[t[0]], p[t[1]], p[t[2]]) == Sign::Positive
                    && !polygon
                        .iter()
                        .any(|&v| !t.contains(&v) && contains(p, t, p[v]))
            })
            .ok_or(PlanarError::Topology(
                "constraint cavity has no exact convex ear",
            ))?;
        out.push([
            polygon[(ear + n - 1) % n],
            polygon[ear],
            polygon[(ear + 1) % n],
        ]);
        polygon.remove(ear);
    }
    out.push(ccw(p, [polygon[0], polygon[1], polygon[2]])?);
    Ok(out)
}

pub(super) fn initial(
    input: &[[f64; 2]],
    segments: &[Segment],
    rings: &[Vec<[f64; 2]>],
    cx: &Cx<'_>,
) -> Result<Vec<[usize; 3]>, PlanarError> {
    let mut p = input.to_vec();
    let mut low = input[0];
    let mut high = low;
    for point in input {
        for k in 0..2 {
            low[k] = low[k].min(point[k]);
            high[k] = high[k].max(point[k]);
        }
    }
    let centre = [
        f64::midpoint(low[0], high[0]),
        f64::midpoint(low[1], high[1]),
    ];
    let size = (high[0] - low[0]).max(high[1] - low[1]);
    if !size.is_finite() || size <= 0.0 {
        return Err(PlanarError::InvalidInput("zero geometric scale"));
    }
    let n = input.len();
    p.extend([
        [centre[0] - 64.0 * size, centre[1] - 32.0 * size],
        [centre[0] + 64.0 * size, centre[1] - 32.0 * size],
        [centre[0], centre[1] + 64.0 * size],
    ]);
    let mut tris = vec![[n, n + 1, n + 2]];
    for id in 0..n {
        checkpoint(cx)?;
        let cavity: BTreeSet<_> = tris
            .iter()
            .enumerate()
            .filter(|(_, t)| incircle(p[t[0]], p[t[1]], p[t[2]], p[id]) == Sign::Positive)
            .map(|(i, _)| i)
            .collect();
        if cavity.is_empty() {
            return Err(PlanarError::Precision(
                "Delaunay insertion has an empty cavity",
            ));
        }
        let mut boundary = BTreeMap::<(usize, usize), (usize, (usize, usize))>::new();
        for &i in &cavity {
            for k in 0..3 {
                let a = tris[i][k];
                let b = tris[i][(k + 1) % 3];
                let e = boundary.entry(edge(a, b)).or_insert((0, (a, b)));
                e.0 += 1;
            }
        }
        tris = tris
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !cavity.contains(i))
            .map(|(_, t)| t)
            .collect();
        for (_, (count, (a, b))) in boundary {
            if count == 1 && orient2d(p[a], p[b], p[id]) != Sign::Zero {
                tris.push(ccw(&p, [a, b, id])?);
            }
        }
    }
    tris.retain(|t| t.iter().all(|&i| i < n));
    // Recover a segment by deleting its crossed triangle strip and ear-clipping
    // the two resulting polygons. No flip heuristic can strand a nonconvex
    // strip; already recovered, noncrossing constraints remain on its boundary.
    let mut adj = edges(&tris);
    for s in segments {
        checkpoint(cx)?;
        if adj.contains_key(&edge(s.a, s.b)) {
            continue;
        }
        let mut cavity = BTreeSet::new();
        for (&(a, b), incident) in &adj {
            if opposite(
                orient2d(p[s.a], p[s.b], p[a]),
                orient2d(p[s.a], p[s.b], p[b]),
            ) && opposite(orient2d(p[a], p[b], p[s.a]), orient2d(p[a], p[b], p[s.b]))
            {
                cavity.extend(incident.iter().map(|&(t, _)| t));
            }
        }
        if cavity.is_empty() {
            return Err(PlanarError::Topology("constraint strip is empty"));
        }
        let selected: Vec<_> = cavity.iter().map(|&i| tris[i]).collect();
        let strip_edges = edges(&selected);
        let mut graph = BTreeMap::<usize, Vec<usize>>::new();
        for ((a, b), inc) in strip_edges {
            if inc.len() == 1 {
                graph.entry(a).or_default().push(b);
                graph.entry(b).or_default().push(a);
            }
        }
        if graph.values().any(|v| v.len() != 2)
            || !graph.contains_key(&s.a)
            || !graph.contains_key(&s.b)
        {
            return Err(PlanarError::Topology(
                "constraint strip boundary is not a simple cycle",
            ));
        }
        let mut cycle = vec![s.a];
        let mut previous = s.a;
        let mut current = graph[&s.a][0];
        while current != s.a {
            cycle.push(current);
            if cycle.len() > graph.len() {
                return Err(PlanarError::Topology("constraint strip boundary cycles"));
            }
            let next = *graph[&current].iter().find(|&&i| i != previous).unwrap();
            previous = current;
            current = next;
        }
        let at = cycle
            .iter()
            .position(|&i| i == s.b)
            .ok_or(PlanarError::Topology("constraint endpoint missing"))?;
        let first = cycle[..=at].to_vec();
        let second = std::iter::once(s.a)
            .chain(cycle[at..].iter().rev().copied())
            .collect();
        let mut replacement = ear_clip(&p, first)?;
        replacement.extend(ear_clip(&p, second)?);
        tris = tris
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !cavity.contains(i))
            .map(|(_, t)| t)
            .collect();
        tris.extend(replacement);
        adj = edges(&tris);
    }
    let protected: BTreeSet<_> = segments.iter().map(|s| edge(s.a, s.b)).collect();
    let mut whole = Triangulation::new(tris);
    whole.legalize(&p, &protected, cx)?;
    let tris = whole.triangles;
    // Seed each exterior/hole component by its winding classification, then
    // flood ONLY through unconstrained edges. This retains concave boundaries.
    let adj = edges(&tris);
    let mut removed = vec![false; tris.len()];
    let mut stack = Vec::new();
    for (i, t) in tris.iter().enumerate() {
        let q = [
            (p[t[0]][0] + p[t[1]][0] + p[t[2]][0]) / 3.0,
            (p[t[0]][1] + p[t[1]][1] + p[t[2]][1]) / 3.0,
        ];
        if !inside(q, &rings[0]) || rings.iter().skip(1).any(|r| inside(q, r)) {
            removed[i] = true;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        for k in 0..3 {
            let e = edge(tris[i][k], tris[i][(k + 1) % 3]);
            if !protected.contains(&e) {
                for &(j, _) in &adj[&e] {
                    if !removed[j] {
                        removed[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
    }
    let tris: Vec<_> = tris
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !removed[*i])
        .map(|(_, t)| t)
        .collect();
    if tris.is_empty() {
        return Err(PlanarError::Topology("empty retained domain"));
    }
    Ok(tris)
}

/// A triangulation with its edges. A change touches only its own triangles, and
/// only the edges and triangles it touched are examined again.
pub(super) struct Triangulation {
    triangles: Vec<[usize; 3]>,
    edges: Edges,
    /// Every edge that may fail the Delaunay test, and some that no longer exist.
    suspect: BTreeSet<(usize, usize)>,
    /// Triangles [`Self::first_rejected`] has accepted since they last changed.
    accepted: Vec<bool>,
}

fn sides(t: [usize; 3]) -> [((usize, usize), usize); 3] {
    [0, 1, 2].map(|i| (edge(t[i], t[(i + 1) % 3]), t[(i + 2) % 3]))
}

impl Triangulation {
    pub(super) fn new(triangles: Vec<[usize; 3]>) -> Self {
        let edges = edges(&triangles);
        Self {
            suspect: edges.keys().copied().collect(),
            accepted: vec![false; triangles.len()],
            triangles,
            edges,
        }
    }
    pub(super) fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }
    pub(super) fn edges(&self) -> &Edges {
        &self.edges
    }
    pub(super) fn into_triangles(self) -> Vec<[usize; 3]> {
        self.triangles
    }

    fn link(&mut self, t: usize) {
        for (e, across) in sides(self.triangles[t]) {
            let on = self.edges.entry(e).or_default();
            let at = on.partition_point(|&(other, _)| other < t);
            on.insert(at, (t, across));
            self.suspect.insert(e);
        }
        self.accepted[t] = false;
    }
    fn replace(&mut self, t: usize, by: [usize; 3]) {
        for (e, _) in sides(self.triangles[t]) {
            if let Some(on) = self.edges.get_mut(&e) {
                on.retain(|&(other, _)| other != t);
                if on.is_empty() {
                    self.edges.remove(&e);
                }
            }
        }
        self.triangles[t] = by;
        self.link(t);
    }
    fn push(&mut self, t: [usize; 3]) {
        self.triangles.push(t);
        self.accepted.push(false);
        self.link(self.triangles.len() - 1);
    }

    /// The first triangle `accept` turns down. `accept` must depend on nothing
    /// but the triangle, because one it accepted is not asked about again.
    pub(super) fn first_rejected(
        &mut self,
        accept: impl Fn([usize; 3]) -> Result<bool, PlanarError>,
    ) -> Result<Option<usize>, PlanarError> {
        for t in 0..self.triangles.len() {
            if !self.accepted[t] {
                if !accept(self.triangles[t])? {
                    return Ok(Some(t));
                }
                self.accepted[t] = true;
            }
        }
        Ok(None)
    }

    /// Add vertex `id` inside a triangle or on an edge.
    pub(super) fn insert(
        &mut self,
        p: &[[f64; 2]],
        id: usize,
        cx: &Cx<'_>,
    ) -> Result<(), PlanarError> {
        checkpoint(cx)?;
        let t = self
            .triangles
            .iter()
            .position(|&t| contains(p, t, p[id]))
            .ok_or(PlanarError::Precision(
                "refinement point is outside material",
            ))?;
        let original = self.triangles[t];
        let on = (0..3)
            .find(|&i| orient2d(p[original[i]], p[original[(i + 1) % 3]], p[id]) == Sign::Zero);
        let Some(i) = on else {
            let [a, b, c] = original;
            self.replace(t, ccw(p, [a, b, id])?);
            self.push(ccw(p, [b, c, id])?);
            self.push(ccw(p, [c, a, id])?);
            return Ok(());
        };
        let (a, b) = (original[i], original[(i + 1) % 3]);
        let incident = self.edges[&edge(a, b)].clone();
        let gone = |t: usize| incident.iter().any(|&(other, _)| other == t);
        let mut triangles = Vec::with_capacity(self.triangles.len() + incident.len());
        let mut accepted = Vec::with_capacity(self.triangles.len() + incident.len());
        for (t, &tri) in self.triangles.iter().enumerate() {
            if !gone(t) {
                triangles.push(tri);
                accepted.push(self.accepted[t]);
            }
        }
        for &(_, c) in &incident {
            for tri in [ccw(p, [a, id, c])?, ccw(p, [id, b, c])?] {
                self.suspect.extend(sides(tri).map(|(e, _)| e));
                triangles.push(tri);
                accepted.push(false);
            }
        }
        // The later triangles have new numbers, so every edge is listed again.
        self.edges = edges(&triangles);
        self.triangles = triangles;
        self.accepted = accepted;
        Ok(())
    }

    /// Flip edges until every one that is not protected passes the Delaunay test,
    /// always the lowest that fails.
    pub(super) fn legalize(
        &mut self,
        p: &[[f64; 2]],
        protected: &BTreeSet<(usize, usize)>,
        cx: &Cx<'_>,
    ) -> Result<(), PlanarError> {
        let limit = self
            .triangles
            .len()
            .saturating_mul(self.triangles.len())
            .saturating_mul(8)
            .max(1);
        let mut flips = 0_usize;
        while let Some(&(a, b)) = self.suspect.first() {
            checkpoint(cx)?;
            let Some((i, c, j, d)) = self.failing((a, b), p, protected)? else {
                self.suspect.remove(&(a, b));
                continue;
            };
            flips += 1;
            if flips >= limit {
                return Err(PlanarError::Topology(
                    "Delaunay legalization exceeded its finite flip bound",
                ));
            }
            self.replace(i, ccw(p, [c, d, a])?);
            self.replace(j, ccw(p, [d, c, b])?);
        }
        Ok(())
    }

    /// The two triangles on an edge that must be flipped, each with its opposite
    /// vertex. Exact cocircular Zero is never flipped, preventing tie cycles.
    fn failing(
        &self,
        (a, b): (usize, usize),
        p: &[[f64; 2]],
        protected: &BTreeSet<(usize, usize)>,
    ) -> Result<Option<(usize, usize, usize, usize)>, PlanarError> {
        let Some(&[(i, c), (j, d)]) = self.edges.get(&(a, b)).map(Vec::as_slice) else {
            return Ok(None);
        };
        if protected.contains(&(a, b))
            || !opposite(orient2d(p[c], p[d], p[a]), orient2d(p[c], p[d], p[b]))
        {
            return Ok(None);
        }
        let t = ccw(p, [a, b, c])?;
        let fails = incircle(p[t[0]], p[t[1]], p[t[2]], p[d]) == Sign::Positive;
        Ok(fails.then_some((i, c, j, d)))
    }
}
pub(super) fn circumcentre(p: [[f64; 2]; 3]) -> Result<[f64; 2], PlanarError> {
    let a = sub(p[1], p[0]);
    let b = sub(p[2], p[0]);
    let d = 2.0 * (a[0] * b[1] - a[1] * b[0]);
    if !d.is_finite() || d == 0.0 {
        return Err(PlanarError::Precision("unrepresentable circumcentre"));
    }
    let aa = dot(a, a);
    let bb = dot(b, b);
    Ok([
        p[0][0] + (aa * b[1] - bb * a[1]) / d,
        p[0][1] + (a[0] * bb - b[0] * aa) / d,
    ])
}
