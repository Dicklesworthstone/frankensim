//! Zero-thickness oriented open screens: the unknown is [p], never two
//! coincident closed faces. In H00^(1/2) the free-edge trace vanishes and the
//! physical jump behaves as sqrt(distance). Mesh grading is a declared axis.
//! The weak hypersingular form and singular triangle moments share geometry.rs;
//! Real and Laplace solves share helmholtz::WaveNumber. The bounded pole chart
//! analytically continues the real cosine/angular-Gram operator separately.
use super::*;
use crate::helmholtz::{
    MAX_DENSE_PANELS, WaveNumber,
    bc::{Admittance, SurfaceBc},
    green_remainder,
    laplace::DampedWaveNumber,
};
use std::collections::{BTreeMap, BTreeSet};

mod ports;
pub use ports::{ScreenPortLimits, ScreenVelocityPortSolution};
mod receivers;
pub use receivers::{PreparedScreenPortReceivers, PreparedScreenReceivers};
mod scattering;
pub use scattering::{
    PreparedScreenScatteringReceivers, ScreenScattering, ScreenScatteringLimits,
};
/// Pressure-release finite screens use a single-layer density, not a pressure
/// jump or the infinite-admittance limit of an impermeable sheet.
pub mod soft;
mod complex;
pub use complex::{ScreenComplexLimits, ScreenComplexOperator, ScreenComplexValueLimits};
mod molecular;
pub use molecular::{
    MolecularScreenIllumination, MolecularScreenIlluminationLimits, MolecularScreenPortLimits,
    MolecularScreenPower, MolecularScreenVelocityPortSolution,
    PreparedMolecularScreenIlluminationReceivers, PreparedMolecularScreenReceivers,
};

/// A conforming indexed, oriented open two-manifold. Every component must have
/// a free edge. No closure, thickness or orientation repair is synthesized.
pub struct OpenPanels {
    vertices: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    boundary: Vec<bool>,
    resolution_length: f64,
}
impl OpenPanels {
    /// Reject closed components, duplicate faces, inconsistent orientation,
    /// nonmanifold edges/vertices, unused vertices and degenerate triangles.
    pub fn new(vertices: Vec<Point>, triangles: Vec<[usize; 3]>) -> Result<Self, HelmholtzError> {
        if vertices.is_empty()
            || triangles.is_empty()
            || vertices
                .iter()
                .flatten()
                .any(|v| !v.is_finite() || v.abs() > 1e9)
        {
            return Err(bad("open screen requires finite indexed triangles"));
        }
        let mut edges = BTreeMap::<(usize, usize), Vec<(usize, usize, usize)>>::new();
        let mut faces = BTreeSet::new();
        let mut incident = vec![Vec::new(); vertices.len()];
        let mut resolution_length = 0.0_f64;
        for (f, t) in triangles.iter().enumerate() {
            if t.iter().any(|&i| i >= vertices.len()) {
                return Err(bad("open screen vertex index"));
            }
            let mut key = *t;
            key.sort();
            if key[0] == key[1]
                || key[1] == key[2]
                || !faces.insert(key)
                || norm(cross(
                    sub(vertices[t[1]], vertices[t[0]]),
                    sub(vertices[t[2]], vertices[t[0]]),
                )) <= 0.0
            {
                return Err(bad("degenerate or duplicate open screen face"));
            }
            resolution_length = resolution_length.max(crate::panel3d::triangle_diameter(
                t.map(|index| vertices[index]),
            ));
            for a in 0..3 {
                let i = t[a];
                let j = t[(a + 1) % 3];
                edges
                    .entry((i.min(j), i.max(j)))
                    .or_default()
                    .push((i, j, f));
                incident[i].push(f);
            }
        }
        let mut boundary = vec![false; vertices.len()];
        let mut adjacent = vec![Vec::new(); triangles.len()];
        for uses in edges.values() {
            match uses.as_slice() {
                &[(i, j, _)] => {
                    boundary[i] = true;
                    boundary[j] = true;
                }
                &[(i, j, f), (u, v, g)] if i == v && j == u => {
                    adjacent[f].push(g);
                    adjacent[g].push(f);
                }
                _ => {
                    return Err(bad(
                        "nonmanifold or inconsistently oriented open screen edge",
                    ));
                }
            }
        }
        // The link of each vertex is one connected fan, with zero or two
        // boundary spokes. Edge incidence alone misses pinched surfaces.
        for (vertex, fan) in incident.iter().enumerate() {
            if fan.is_empty() {
                return Err(bad("unused open screen vertex"));
            }
            let mut link = BTreeMap::<usize, Vec<usize>>::new();
            for &f in fan {
                let other: Vec<_> = triangles[f]
                    .iter()
                    .copied()
                    .filter(|&v| v != vertex)
                    .collect();
                link.entry(other[0]).or_default().push(other[1]);
                link.entry(other[1]).or_default().push(other[0]);
            }
            let ends = link.values().filter(|v| v.len() == 1).count();
            if link.values().any(|v| v.len() > 2) || ends != if boundary[vertex] { 2 } else { 0 } {
                return Err(bad("nonmanifold open screen vertex link"));
            }
            let start = *link.keys().next().ok_or_else(|| bad("empty vertex link"))?;
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(v) = stack.pop() {
                if seen.insert(v) {
                    stack.extend(&link[&v]);
                }
            }
            if seen.len() != link.len() {
                return Err(bad("disconnected open screen vertex link"));
            }
        }
        let mut seen = vec![false; triangles.len()];
        for start in 0..triangles.len() {
            if !seen[start] {
                let mut stack = vec![start];
                let mut open = false;
                while let Some(f) = stack.pop() {
                    if !seen[f] {
                        seen[f] = true;
                        open |= triangles[f].iter().any(|&v| boundary[v]);
                        stack.extend(&adjacent[f]);
                    }
                }
                if !open {
                    return Err(bad("closed component passed to open screen solver"));
                }
            }
        }
        Ok(Self {
            vertices,
            triangles,
            boundary,
            resolution_length,
        })
    }
    pub fn vertices(&self) -> &[Point] {
        &self.vertices
    }
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }
    /// Greatest triangle edge, cached from the original geometry. Wavelength
    /// admission uses this span even for highly graded or slender cells.
    pub const fn resolution_length(&self) -> f64 {
        self.resolution_length
    }
    pub fn is_free_edge_vertex(&self, i: usize) -> bool {
        self.boundary[i]
    }
    pub fn unknowns(&self) -> usize {
        self.boundary.iter().filter(|&&b| !b).count()
    }
}

/// Independent mesh-edge, triangle-quadrature and angular ladder axes. The
/// caller supplies the mesh at edge_level; that declaration never remeshes or
/// silently truncates geometry. Logical storage/work bounds are not RSS caps.
#[derive(Clone, Copy)]
pub struct OpenOptions {
    pub edge_level: u32,
    pub maximum_edge_level: u32,
    /// 4 or 8 Gauss points per Duffy coordinate.
    pub triangle_order: usize,
    /// 0..=2: accuracy rung of the `k * diameter`-scaled antipodal spherical
    /// Gauss-Legendre angular rule (`r = 0` baseline <= 4e-6, `r = 1` tight <= 5e-10,
    /// `r = 2` machine-grade <= 2e-15 across `k * diameter <= MAX_ANGULAR_BAND`).
    pub angular_refinement: u32,
    pub maximum_unknowns: usize,
    pub maximum_cache_bytes: usize,
    pub maximum_work: u64,
    /// Workers for the pair assembly, the outgoing Gram form and the LU
    /// factor. Results are bitwise identical at every count. One worker keeps
    /// the serial loops and their per-pair poll points; more poll per block.
    pub workers: usize,
}

/// The k * diameter that `geometry::directions(r)` resolves, per 2^r. The
/// real-frequency Im N is a Gram form of plane waves exp(ik s.(x-y)) on that
/// rule, and no two points of the screen are farther apart than its vertex
/// diameter, so `PreparedScreen::new` refuses a band above ANGULAR_REACH * 2^r.
/// Up to that chart the rule's worst error on sin(kR)/(kR) is 6.5e-4, 2.8e-3,
/// 2.9e-2 and 2.1e-2 at r = 0, 1, 2 and 3.
///
/// The check at r = 2: a rigid translating free disc over the baffled piston,
/// in dB on axis / 19.8 degrees off axis, on the tests' edge-graded unit
/// discs disc(nr, nt), prepared at kD 35:
///
/// ```text
/// mesh     kD 25            kD 30            kD 35
/// 16x128   +0.159 / +1.102  +0.253 / +0.242  +1.062 / +1.152
/// 20x160   +0.163 / +1.111  +0.267 / +0.260  +1.083 / +1.137
/// 24x160   +0.164 / +1.115  +0.273 / +0.268  +1.092 / +1.130
/// 28x144   +0.164 / +1.115  +0.276 / +0.271  +1.096 / +1.127
/// ```
///
/// The 1.1 dB is converged to 0.04 dB and is there at kD 25, well inside the
/// chart: it is the free disc's edge diffraction, not the rule, and the test
/// admits 1.5 dB. Unguarded, kD 45 solved 24 to 29 dB high at a backward
/// residual near 1e-15, so past the chart nothing else refuses.
/// Legacy reach per `2^r` of the former fixed-ladder composite `mu` angular rule
/// (retained for API compatibility; open screens now scale the spherical
/// Gauss-Legendre rule directly with `k * diameter` up to [`MAX_ANGULAR_BAND`]).
pub const ANGULAR_REACH: f64 = 9.0;

/// Declared `highest_k * vertex_diameter` ceiling of the `kD`-scaled antipodal
/// spherical Gauss-Legendre angular rule (covers `kD <= 256`, e.g. >30 kHz on
/// an 18-inch cymbal, with `<= 164^2 = 26,896` antipodal directions at `r = 2`).
/// Higher bands refuse before any allocation or assembly.
pub const MAX_ANGULAR_BAND: f64 = 256.0;

/// Choose the antipodal spherical Gauss-Legendre polar order `N` (`N^2` antipodal
/// direction pairs) from the screen's acoustic diameter `band = highest_k * D`
/// and declared accuracy rung `refinement` (`0..=2`).
///
/// Uses the Rokhlin excess-bandwidth degree `L(kD, r)` plus `+2` for the dipole
/// normal factor `(n_i . s)(n_j . s)` so product Gauss-Legendre of order `N`
/// (`2N - 1 >= L + 2`) resolves `cos(k s.(x-y))` and `|far_field(s)|^2` across
/// all orientations without the polar `sqrt(1 - mu^2)` boundary-layer loss of
/// uniform `mu`-block rules:
/// - `r = 0`: worst plane-wave kernel error `<= 4e-6` over `kD in [0, 256]` (floor `N = 8`, 64 dirs)
/// - `r = 1`: worst plane-wave kernel error `<= 5e-10` over `kD in [0, 256]` (floor `N = 12`, 144 dirs)
/// - `r = 2`: worst plane-wave kernel error `<= 2e-15` over `kD in [0, 256]` (floor `N = 16`, 256 dirs)
pub(super) fn angular_order_for_band(
    band: f64,
    refinement: u32,
) -> Result<usize, HelmholtzError> {
    if !band.is_finite() || band < 0.0 || band > MAX_ANGULAR_BAND {
        return Err(bad("open screen band exceeds its angular-resolution chart"));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let kd_ceil = band.ceil() as u64;
    let mut cbrt = 0_u64;
    while cbrt.saturating_mul(cbrt).saturating_mul(cbrt) < kd_ceil {
        cbrt += 1;
    }
    let (l_req, floor) = match refinement {
        0 => (kd_ceil + (5 * cbrt).div_ceil(2) + 10, 8_usize),
        1 => (kd_ceil + (9 * cbrt).div_ceil(2) + 14, 12_usize),
        2 => (kd_ceil + 7 * cbrt + 20, 16_usize),
        _ => {
            return Err(bad(
                "invalid open screen frequency or quadrature/work declaration",
            ));
        }
    };
    #[allow(clippy::cast_possible_truncation)]
    Ok(((l_req as usize + 3) / 2).max(floor))
}

/// The largest distance between two vertices. It bounds every pair of
/// points on the triangles.
fn vertex_diameter(vertices: &[Point]) -> f64 {
    let mut widest = 0.0_f64;
    for (i, &a) in vertices.iter().enumerate() {
        for &b in &vertices[i + 1..] {
            widest = widest.max(norm(sub(a, b)));
        }
    }
    widest
}

/// Facet rows per worker in one parallel block; a block's pair values are
/// held until they are scattered in the serial order.
const ROWS_PER_WORKER: usize = 4;

/// `work(row)` for every row of `rows` on `workers` threads (row `start + t`
/// goes to thread `t mod workers`), returned in row order. Scattering the
/// values in that order reproduces the serial loop's bits.
fn rows_on_workers<T: Send>(
    rows: core::ops::Range<usize>,
    workers: usize,
    work: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let (start, count) = (rows.start, rows.len());
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = (0..workers.min(count))
            .map(|t| {
                scope.spawn(move || {
                    (t..count)
                        .step_by(workers)
                        .map(|r| (r, work(start + r)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            for (r, value) in handle.join().expect("open screen worker panicked") {
                out[r] = Some(value);
            }
        }
    });
    out.into_iter()
        .map(|v| v.expect("every row is computed"))
        .collect()
}
/// Dense open P1 owner. Over-cap open P1 needs a P1 hypersingular iterative
/// route; the closed P0 .109 route is not mislabeled as that implementation.
pub struct PreparedScreen<'a> {
    surface: &'a OpenPanels,
    facets: Vec<Facet>,
    samples: Vec<Vec<Sample>>,
    dof: Vec<Option<usize>>,
    n: usize,
    options: OpenOptions,
    angular_order: usize,
    highest_k: f64,
    static_curl: Vec<f64>,
    static_normal: Vec<f64>,
    bytes: usize,
}
impl<'a> PreparedScreen<'a> {
    pub fn new(
        surface: &'a OpenPanels,
        highest_k: f64,
        options: OpenOptions,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, HelmholtzError> {
        poll(&mut cancelled)?;
        if options.edge_level > options.maximum_edge_level {
            return Err(bad("open edge-grading work cap exceeded"));
        }
        let n = surface.unknowns();
        let nf = surface.triangles.len();
        if n == 0 || n > MAX_DENSE_PANELS || nf > MAX_DENSE_PANELS || n > options.maximum_unknowns {
            return Err(HelmholtzError::WorkCap { panels: n.max(nf) });
        }
        if !highest_k.is_finite()
            || highest_k <= 0.0
            || ![4, 8].contains(&options.triangle_order)
            || options.angular_refinement > 2
            || options.maximum_work == 0
            || options.workers == 0
        {
            return Err(bad(
                "invalid open screen frequency or quadrature/work declaration",
            ));
        }
        let mut next = 0;
        let dof = surface
            .boundary
            .iter()
            .map(|&b| {
                if b {
                    None
                } else {
                    let i = next;
                    next += 1;
                    Some(i)
                }
            })
            .collect();
        let mut facets = Vec::with_capacity(nf);
        for &ids in &surface.triangles {
            poll(&mut cancelled)?;
            let triangle = ids.map(|v| surface.vertices[v]);
            let normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
            let area2 = norm(normal);
            facets.push(Facet::new(
                triangle,
                ids,
                area2 / 2.0,
                normal.map(|v| v / area2),
            )?);
        }
        let size = surface.resolution_length();
        let ppw = TAU / highest_k / size;
        // Compare the frequency to the declared boundary directly: an exact
        // f6 input must not refuse after a reciprocal round-trip loses an ulp.
        if highest_k > TAU / (MIN_PANELS_PER_WAVELENGTH * size) {
            return Err(HelmholtzError::TooCoarse {
                panels_per_wavelength: ppw,
            });
        }
        // Scale the antipodal spherical Gauss-Legendre rule directly with
        // highest_k * vertex_diameter; refuse above MAX_ANGULAR_BAND before
        // any storage allocation or assembly.
        let band = highest_k * vertex_diameter(&surface.vertices);
        let angular_order = angular_order_for_band(band, options.angular_refinement)?;
        let count = n
            .checked_mul(n)
            .ok_or_else(|| bad("open screen storage overflow"))?;
        let bytes = count
            .checked_mul(16)
            .and_then(|v| {
                v.checked_add(
                    nf * (options.triangle_order.pow(2) * core::mem::size_of::<Sample>()
                        + core::mem::size_of::<Facet>()
                        + core::mem::size_of::<Vec<Sample>>())
                        + surface.vertices.len() * core::mem::size_of::<Option<usize>>(),
                )
            })
            .ok_or_else(|| bad("open screen storage overflow"))?;
        if bytes > options.maximum_cache_bytes {
            return Err(HelmholtzError::CacheBudget {
                required_bytes: bytes,
                maximum_bytes: options.maximum_cache_bytes,
            });
        }
        if work(n, nf, options, angular_order) > u128::from(options.maximum_work) {
            return Err(bad("open hypersingular frequency work cap exceeded"));
        }
        let samples = facets
            .iter()
            .map(|f| samples(f, options.triangle_order))
            .collect();
        let mut out = Self {
            surface,
            facets,
            samples,
            dof,
            n,
            options,
            angular_order,
            highest_k,
            static_curl: zeroed(count, 0.0)?,
            static_normal: zeroed(count, 0.0)?,
            bytes,
        };
        out.admit_work()?;
        let both = |out: &Self, i: usize, j: usize| {
            let forward = out.static_pair(i, j);
            let back = if i == j {
                forward
            } else {
                out.static_pair(j, i)
            };
            (forward, back)
        };
        if options.workers <= 1 {
            for i in 0..nf {
                for j in i..nf {
                    poll(&mut cancelled)?;
                    let (forward, back) = both(&out, i, j);
                    out.add_static(i, j, forward, back);
                }
            }
        } else {
            let block = ROWS_PER_WORKER * options.workers;
            for first in (0..nf).step_by(block) {
                poll(&mut cancelled)?;
                let rows = first..nf.min(first + block);
                let pairs = rows_on_workers(rows.clone(), options.workers, |i| {
                    (i..nf).map(|j| both(&out, i, j)).collect::<Vec<_>>()
                });
                for (i, row) in rows.zip(pairs) {
                    for (j, (forward, back)) in (i..nf).zip(row) {
                        out.add_static(i, j, forward, back);
                    }
                }
            }
        }
        poll(&mut cancelled)?;
        Ok(out)
    }
    fn add_static(&mut self, i: usize, j: usize, forward: Pair, back: Pair) {
        let n = self.n;
        let single = 0.5 * (forward.single + back.single);
        for a in 0..3 {
            for b in 0..3 {
                let moment = 0.5 * (forward.shape[a][b] + back.shape[b][a]);
                let curl = -dot(self.facets[i].curl[a], self.facets[j].curl[b]) * single;
                let normal = dot(self.facets[i].normal, self.facets[j].normal) * moment;
                if let (Some(u), Some(v)) = (
                    self.dof[self.facets[i].ids[a]],
                    self.dof[self.facets[j].ids[b]],
                ) {
                    self.static_curl[u * n + v] += curl;
                    self.static_normal[u * n + v] += normal;
                    if i != j {
                        self.static_curl[v * n + u] += curl;
                        self.static_normal[v * n + u] += normal;
                    }
                }
            }
        }
    }
    pub fn unknowns(&self) -> usize {
        self.n
    }
    /// Original vertex-to-pressure-unknown map. Free-edge vertices have no
    /// pressure degree of freedom; their physical velocity need not vanish.
    pub fn pressure_dof_map(&self) -> &[Option<usize>] {
        &self.dof
    }
    pub fn cache_bytes(&self) -> usize {
        self.bytes
    }
    /// Polar order `N` of the `k * diameter`-scaled spherical Gauss-Legendre rule.
    pub const fn angular_order(&self) -> usize {
        self.angular_order
    }
    /// Antipodal direction-pair count (`N^2`) of the outgoing Gram and power rule.
    pub const fn angular_directions(&self) -> usize {
        self.angular_order * self.angular_order
    }
    pub fn frequency_work(&self) -> u128 {
        work(self.n, self.facets.len(), self.options, self.angular_order)
    }
    fn admit_work(&self) -> Result<(), HelmholtzError> {
        if self.frequency_work() > u128::from(self.options.maximum_work) {
            Err(bad("open hypersingular frequency work cap exceeded"))
        } else {
            Ok(())
        }
    }
    fn static_pair(&self, i: usize, j: usize) -> Pair {
        let mut pair = Pair {
            single: 0.0,
            shape: [[0.0; 3]; 3],
        };
        for x in &self.samples[i] {
            let (s, u, _) = static_moments(x.point, &self.facets[j], i == j);
            pair.single += x.weight * s;
            for a in 0..3 {
                for b in 0..3 {
                    pair.shape[a][b] += x.weight * x.shape[a] * u[b];
                }
            }
        }
        pair
    }
    /// The dynamic remainder's single-layer and shape moments of a facet pair.
    fn dynamic_pair<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        i: usize,
        j: usize,
    ) -> (C64, [[C64; 3]; 3]) {
        let mut single = C64::ZERO;
        let mut shape = [[C64::ZERO; 3]; 3];
        for x in &self.samples[i] {
            for y in &self.samples[j] {
                let mut g =
                    green_remainder(wave, norm(sub(x.point, y.point))).scale(x.weight * y.weight);
                if real_frequency {
                    g.im = 0.0;
                }
                single = single + g;
                for a in 0..3 {
                    for b in 0..3 {
                        shape[a][b] = shape[a][b] + g.scale(x.shape[a] * y.shape[b]);
                    }
                }
            }
        }
        (single, shape)
    }
    fn add_dynamic(
        &self,
        h: &mut [C64],
        k2: C64,
        i: usize,
        j: usize,
        single: C64,
        shape: [[C64; 3]; 3],
    ) {
        let n = self.n;
        for a in 0..3 {
            for b in 0..3 {
                if let (Some(u), Some(v)) = (
                    self.dof[self.facets[i].ids[a]],
                    self.dof[self.facets[j].ids[b]],
                ) {
                    let value = k2
                        * shape[a][b].scale(dot(self.facets[i].normal, self.facets[j].normal))
                        - single.scale(dot(self.facets[i].curl[a], self.facets[j].curl[b]));
                    h[u * n + v] = h[u * n + v] + value;
                    if i != j {
                        h[v * n + u] = h[v * n + u] + value;
                    }
                }
            }
        }
    }
    fn coefficients(&self, k: f64, direction: Point) -> Vec<C64> {
        let mut out = vec![C64::ZERO; self.n];
        for (f, samples) in self.facets.iter().zip(&self.samples) {
            let derivative = C64::new(0.0, -k * dot(f.normal, direction));
            for sample in samples {
                let phase = -k * dot(direction, sample.point);
                let value = C64::new(det::cos(phase), det::sin(phase)) * derivative;
                for a in 0..3 {
                    if let Some(u) = self.dof[f.ids[a]] {
                        out[u] = out[u] + value.scale(sample.weight * sample.shape[a]);
                    }
                }
            }
        }
        out
    }
    fn assemble<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<C64>, HelmholtzError> {
        let k = wave.value();
        let k2 = k * k;
        let n = self.n;
        let mut h = zeroed(n * n, C64::ZERO)?;
        for i in 0..n * n {
            h[i] = C64::from_re(self.static_curl[i]) + k2.scale(self.static_normal[i]);
        }
        let nf = self.facets.len();
        let workers = self.options.workers;
        if workers <= 1 {
            for i in 0..nf {
                for j in i..nf {
                    poll(cancelled)?;
                    let (single, shape) = self.dynamic_pair(wave, real_frequency, i, j);
                    self.add_dynamic(&mut h, k2, i, j, single, shape);
                }
            }
        } else {
            let block = ROWS_PER_WORKER * workers;
            for first in (0..nf).step_by(block) {
                poll(cancelled)?;
                let rows = first..nf.min(first + block);
                let pairs = rows_on_workers(rows.clone(), workers, |i| {
                    (i..nf)
                        .map(|j| self.dynamic_pair(wave, real_frequency, i, j))
                        .collect::<Vec<_>>()
                });
                for (i, row) in rows.zip(pairs) {
                    for (j, (single, shape)) in (i..nf).zip(row) {
                        self.add_dynamic(&mut h, k2, i, j, single, shape);
                    }
                }
            }
        }
        if real_frequency {
            // Im N is the exact plane-wave identity discretized as a Gram
            // form. No clipping of a resistance or of an eigenvalue occurs.
            if workers <= 1 {
                for (direction, weight) in spherical_gl_directions(self.angular_order) {
                    poll(cancelled)?;
                    let c = self.coefficients(k.re, direction);
                    let scale = k.re * weight / (8.0 * PI * PI);
                    for i in 0..n {
                        for j in 0..n {
                            h[i * n + j].im += scale * (c[i].conj() * c[j]).re;
                        }
                    }
                }
            } else {
                // Each entry still takes its directions in the serial order.
                poll(cancelled)?;
                let terms: Vec<(f64, Vec<C64>)> = spherical_gl_directions(self.angular_order)
                    .into_iter()
                    .map(|(direction, weight)| {
                        (
                            k.re * weight / (8.0 * PI * PI),
                            self.coefficients(k.re, direction),
                        )
                    })
                    .collect();
                let mut rows: Vec<Vec<(usize, &mut [C64])>> =
                    (0..workers).map(|_| Vec::new()).collect();
                for (i, row) in h.chunks_mut(n).enumerate() {
                    rows[i % workers].push((i, row));
                }
                std::thread::scope(|scope| {
                    for share in rows {
                        let terms = &terms;
                        scope.spawn(move || {
                            for (i, row) in share {
                                for (scale, c) in terms {
                                    for j in 0..n {
                                        row[j].im += scale * (c[i].conj() * c[j]).re;
                                    }
                                }
                            }
                        });
                    }
                });
                poll(cancelled)?;
            }
        }
        if h.iter().any(|v| !finite(*v)) {
            return Err(bad("nonfinite open hypersingular operator"));
        }
        Ok(h)
    }
    fn weak_image(&self, law: Admittance<'_>, p: &[C64]) -> Result<Vec<C64>, HelmholtzError> {
        let image = law.image(p)?;
        let mut out = vec![C64::ZERO; self.n];
        match law {
            Admittance::Local { beta, .. } => {
                // Integrate beta(x)*p(x)*test(x); M*diag(beta) would lose
                // passivity for a spatially varying nodal law.
                for (f, samples) in self.facets.iter().zip(&self.samples) {
                    for x in samples {
                        let b = (0..3).fold(C64::ZERO, |v, a| v + beta[f.ids[a]].scale(x.shape[a]));
                        let value =
                            (0..3).fold(C64::ZERO, |v, a| v + p[f.ids[a]].scale(x.shape[a]));
                        for a in 0..3 {
                            if let Some(u) = self.dof[f.ids[a]] {
                                out[u] = out[u] + (b * value).scale(x.weight * x.shape[a]);
                            }
                        }
                    }
                }
            }
            _ => {
                for f in &self.facets {
                    for a in 0..3 {
                        if let Some(u) = self.dof[f.ids[a]] {
                            for b in 0..3 {
                                out[u] = out[u]
                                    + image[f.ids[b]].scale(
                                        f.area * if a == b { 1.0 / 6.0 } else { 1.0 / 12.0 },
                                    );
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
    /// Passive sheet law v=v_drive-Y[p]; beta=rho*c*Y. This does not pretend
    /// to model two independently coated faces (which need a second trace).
    pub fn solve(
        &self,
        k: f64,
        medium: Medium,
        bc: SurfaceBc<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<JumpSolution<'_, 'a>, HelmholtzError> {
        if !k.is_finite() || k <= 0.0 || k > self.highest_k {
            return Err(bad("open screen frequency exceeds prepared band"));
        }
        self.solve_wave(k, true, medium, bc, &mut cancelled)
    }
    /// Damped continuation through the SAME WaveNumber seam, k=i*s/c.
    /// No outgoing-power claim is made at a complex frequency.
    pub fn solve_laplace(
        &self,
        s: C64,
        medium: Medium,
        bc: SurfaceBc<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<JumpSolution<'_, 'a>, HelmholtzError> {
        if !finite(s)
            || s.re < 0.0
            || s.abs() == 0.0
            || !medium.sound_speed.is_finite()
            || medium.sound_speed <= 0.0
        {
            return Err(bad("open Laplace solve requires nonzero Re(s)>=0"));
        }
        let k = C64::new(-s.im / medium.sound_speed, s.re / medium.sound_speed);
        if k.abs() > self.highest_k {
            return Err(bad("open Laplace wave exceeds prepared band"));
        }
        self.solve_wave(
            DampedWaveNumber {
                k,
                phase_origin_m: 0.0,
            },
            false,
            medium,
            bc,
            &mut cancelled,
        )
    }
    /// Several real-frequency drives against ONE assembly and LU at `k`: the
    /// results are bitwise those of `drives.len()` separate [`Self::solve`]
    /// calls with the same `admittance`. Each drive passes `solve`'s own
    /// backward-residual and passive-work checks; any failure refuses the whole
    /// call, with no partial results. At most `max_drives` drives, a declared
    /// ceiling (each result keeps only its nodal jump; the factor is n^2).
    pub fn solve_many(
        &self,
        k: f64,
        medium: Medium,
        admittance: Admittance<'_>,
        drives: &[&[C64]],
        max_drives: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<JumpSolution<'_, 'a>>, HelmholtzError> {
        if !k.is_finite() || k <= 0.0 || k > self.highest_k {
            return Err(bad("open screen frequency exceeds prepared band"));
        }
        if drives.is_empty() || drives.len() > max_drives {
            return Err(bad("open multi-drive solve needs 1..=max_drives drives"));
        }
        poll(&mut cancelled)?;
        self.admit_work()?;
        for drive in drives {
            self.validate_drive(
                medium,
                SurfaceBc {
                    drive_velocity: drive,
                    admittance,
                },
            )?;
        }
        let (h, lu) = self.factor_wave(k, true, admittance, &mut cancelled)?;
        let mut out = Vec::with_capacity(drives.len());
        for drive in drives {
            poll(&mut cancelled)?;
            let bc = SurfaceBc {
                drive_velocity: drive,
                admittance,
            };
            out.push(self.finish_drive(k, true, medium, bc, &h, &lu, &mut cancelled)?);
        }
        Ok(out)
    }
    fn validate_drive(&self, medium: Medium, bc: SurfaceBc<'_>) -> Result<(), HelmholtzError> {
        let nv = self.surface.vertices.len();
        bc.admittance.validate(nv)?;
        if bc.drive_velocity.len() != nv
            || bc.drive_velocity.iter().any(|v| !finite(*v))
            || !medium.density.is_finite()
            || medium.density <= 0.0
            || !medium.sound_speed.is_finite()
            || medium.sound_speed <= 0.0
        {
            return Err(bad(
                "open boundary requires finite nodal drive and positive medium",
            ));
        }
        Ok(())
    }
    /// The assembled operator with its admittance columns, and its LU: the
    /// drive-independent part of a solve, shared by `solve_wave` and
    /// `solve_many` so both carry the same bits.
    fn factor_wave<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        admittance: Admittance<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<C64>, fs_la::eigen_complex::LuComplex), HelmholtzError> {
        let nv = self.surface.vertices.len();
        let n = self.n;
        let mut h = self.assemble(wave, real_frequency, cancelled)?;
        let ik = C64::new(0.0, 1.0) * wave.value();
        if !admittance.is_zero() {
            for j in 0..n {
                poll(cancelled)?;
                let mut unit = vec![C64::ZERO; nv];
                for (v, &dof) in self.dof.iter().enumerate() {
                    if dof == Some(j) {
                        unit[v] = C64::ONE;
                    }
                }
                let col = self.weak_image(admittance, &unit)?;
                for i in 0..n {
                    h[i * n + j] = h[i * n + j] + ik * col[i];
                }
            }
        }
        let lu = fs_la::eigen_complex::with_lu_workers(self.options.workers, || {
            lu_complex_with_cancel(&h, n, &mut *cancelled)
        })
        .map_err(lu_error)?;
        Ok((h, lu))
    }
    /// Back-substitute one drive against a shared factor, with the drive's own
    /// backward-residual and passive-work checks.
    #[allow(clippy::too_many_arguments)]
    fn finish_drive<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        medium: Medium,
        bc: SurfaceBc<'_>,
        h: &[C64],
        lu: &fs_la::eigen_complex::LuComplex,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<JumpSolution<'_, 'a>, HelmholtzError> {
        let mut drive_work = vec![C64::ZERO; self.n];
        for f in &self.facets {
            for a in 0..3 {
                if let Some(u) = self.dof[f.ids[a]] {
                    for b in 0..3 {
                        drive_work[u] = drive_work[u]
                            + bc.drive_velocity[f.ids[b]]
                                .scale(f.area * if a == b { 1.0 / 6.0 } else { 1.0 / 12.0 });
                    }
                }
            }
        }
        self.finish_weak_drive(
            wave,
            real_frequency,
            medium,
            bc.admittance,
            &drive_work,
            h,
            lu,
            cancelled,
        )
    }

    /// Integrate the local conductive weak form directly, using the original
    /// P1 law and pressure interpolation. Shared by individual sources and
    /// coherent mechanical ports; reactive current never enters this heat.
    fn local_wall_work(
        &self,
        beta: &[C64],
        jump: &[C64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<f64, HelmholtzError> {
        let mut work = crate::ComplexSum::default();
        for (facet, samples) in self.facets.iter().zip(&self.samples) {
            poll(cancelled)?;
            for sample in samples {
                let conductance = (0..3)
                    .map(|a| beta[facet.ids[a]].re * sample.shape[a])
                    .sum::<f64>();
                let pressure = (0..3).fold(C64::ZERO, |p, a| {
                    p + jump[facet.ids[a]].scale(sample.shape[a])
                });
                work.add(C64::from_re(
                    conductance * pressure.norm_sq() * sample.weight,
                ));
            }
        }
        Ok(work.finish().re)
    }

    /// The pressure-test/velocity work pairing is the RHS and its transpose.
    /// A facet-local shell trace and a continuous nodal drive share this solve.
    #[allow(clippy::too_many_arguments)]
    fn finish_weak_drive<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        medium: Medium,
        admittance: Admittance<'_>,
        drive_work: &[C64],
        h: &[C64],
        lu: &fs_la::eigen_complex::LuComplex,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<JumpSolution<'_, 'a>, HelmholtzError> {
        let n = self.n;
        let ik = C64::new(0.0, 1.0) * wave.value();
        let mut rhs = vec![C64::ZERO; n];
        for i in 0..n {
            rhs[i] = ik.scale(medium.density * medium.sound_speed) * drive_work[i];
        }
        let mut x = rhs.clone();
        lu.solve_with_cancel(&mut x, &mut *cancelled)
            .map_err(lu_error)?;
        let mut residual = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..n {
            poll(cancelled)?;
            let mut value = C64::ZERO;
            let mut row = rhs[i].abs();
            for j in 0..n {
                value = value + h[i * n + j] * x[j];
                row += h[i * n + j].abs() * x[j].abs();
            }
            residual = residual.max((value - rhs[i]).abs());
            scale = scale.max(row);
        }
        let backward_residual = residual / scale.max(f64::MIN_POSITIVE);
        if !backward_residual.is_finite()
            || backward_residual > 1e-10
            || x.iter().any(|v| !finite(*v))
        {
            return Err(bad("open hypersingular solve backward residual"));
        }
        let jump: Vec<_> = self
            .dof
            .iter()
            .map(|d| d.map_or(C64::ZERO, |i| x[i]))
            .collect();
        let mut wall_work = crate::ComplexSum::default();
        match admittance {
            Admittance::Rigid => {}
            Admittance::Local { beta, .. } => {
                wall_work.add(C64::from_re(self.local_wall_work(beta, &jump, cancelled)?));
            }
            Admittance::NonLocal { .. } => {
                let weak = self.weak_image(admittance, &jump)?;
                for i in 0..n {
                    wall_work.add_product(x[i].conj(), weak[i]);
                }
            }
        }
        let absorption = 0.5 / (medium.density * medium.sound_speed) * wall_work.finish().re;
        let driving = 0.5
            * (0..n)
                .map(|i| (x[i] * drive_work[i].conj()).re)
                .sum::<f64>();
        if !absorption.is_finite() || !driving.is_finite() {
            return Err(bad("nonfinite open boundary work"));
        }
        if real_frequency
            && !admittance.declared_active()
            && absorption < -1e-10 * driving.abs().max(f64::MIN_POSITIVE)
        {
            return Err(bad("open nonlocal boundary failed passive-work check"));
        }
        Ok(JumpSolution {
            prepared: self,
            jump,
            k: wave.value(),
            medium,
            real_frequency,
            absorbed_power_w: absorption,
            driving_power_w: driving,
            backward_residual,
            declared_active: admittance.declared_active(),
        })
    }
    fn solve_wave<K: WaveNumber>(
        &self,
        wave: K,
        real_frequency: bool,
        medium: Medium,
        bc: SurfaceBc<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<JumpSolution<'_, 'a>, HelmholtzError> {
        poll(cancelled)?;
        self.admit_work()?;
        self.validate_drive(medium, bc)?;
        let (h, lu) = self.factor_wave(wave, real_frequency, bc.admittance, cancelled)?;
        self.finish_drive(wave, real_frequency, medium, bc, &h, &lu, cancelled)
    }
}

fn work(n: usize, facets: usize, options: OpenOptions, angular_order: usize) -> u128 {
    let n = n as u128;
    let f = facets as u128;
    let q = options.triangle_order as u128;
    let directions = (angular_order as u128) * (angular_order as u128);
    n * n * n + f * f * q.pow(4) * 96 + directions * (n * n + f * q * q * 24)
}

/// Pressure jump in Pa, with zero free-edge nodal values. A field borrows its
/// prepared geometry, preventing receiver/source cross-wiring.
pub struct JumpSolution<'p, 's> {
    prepared: &'p PreparedScreen<'s>,
    jump: Vec<C64>,
    k: C64,
    medium: Medium,
    real_frequency: bool,
    pub absorbed_power_w: f64,
    pub driving_power_w: f64,
    pub backward_residual: f64,
    pub declared_active: bool,
}
impl JumpSolution<'_, '_> {
    pub fn pressure_jump_pa(&self) -> &[C64] {
        &self.jump
    }
    /// Integral [p] dS [N]; divide by a declared uniform drive [m/s] for Z.
    pub fn force_n(&self) -> C64 {
        self.prepared.facets.iter().fold(C64::ZERO, |sum, f| {
            sum + (self.jump[f.ids[0]] + self.jump[f.ids[1]] + self.jump[f.ids[2]])
                .scale(f.area / 3.0)
        })
    }
    /// r exp(-ikr) p(r*d), in Pa*m. Both sides are represented by D[p].
    pub fn far_field(&self, direction: Point) -> Result<C64, HelmholtzError> {
        self.far_field_with_jump(&self.jump, direction)
    }
    fn far_field_with_jump(&self, jump: &[C64], direction: Point) -> Result<C64, HelmholtzError> {
        if !self.real_frequency
            || direction.iter().any(|v| !v.is_finite())
            || (norm(direction) - 1.0).abs() > 1e-10
        {
            return Err(bad(
                "open far field requires real frequency and unit direction",
            ));
        }
        let c = self.prepared.coefficients(self.k.re, direction);
        Ok(self
            .prepared
            .dof
            .iter()
            .enumerate()
            .fold(C64::ZERO, |sum, (v, d)| {
                sum + d.map_or(C64::ZERO, |u| c[u] * jump[v])
            })
            .scale(1.0 / (4.0 * PI)))
    }
    pub fn radiated_power_w(&self) -> Result<f64, HelmholtzError> {
        let mut sum = 0.0;
        for (d, w) in spherical_gl_directions(self.prepared.angular_order) {
            sum += w
                * (self.far_field(d)?.abs().powi(2) + self.far_field(d.map(|v| -v))?.abs().powi(2));
        }
        Ok(sum / (2.0 * self.medium.density * self.medium.sound_speed))
    }
    /// Existing adaptive near-field P1 quadrature; a point on either face or
    /// edge refuses at the declared geometric separation.
    pub fn pressure_at(
        &self,
        points: &[Point],
        separation: f64,
        options: crate::near_field::Options,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<C64>, HelmholtzError> {
        self.pressure_at_with_jump(&self.jump, points, separation, options, cancelled)
    }
    fn pressure_at_with_jump(
        &self,
        jump: &[C64],
        points: &[Point],
        separation: f64,
        options: crate::near_field::Options,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<C64>, HelmholtzError> {
        if !self.real_frequency {
            return Err(bad("open adaptive receivers require real frequency"));
        }
        let triangles: Vec<_> = self.prepared.facets.iter().map(|f| f.triangle).collect();
        let normals: Vec<_> = self.prepared.facets.iter().map(|f| f.normal).collect();
        let jumps: Vec<_> = self
            .prepared
            .facets
            .iter()
            .map(|f| f.ids.map(|v| jump[v]))
            .collect();
        crate::near_field::linear::open_pressure(
            self.k.re, &triangles, &normals, &jumps, points, separation, options, cancelled,
        )
    }
}

#[cfg(test)]
mod angular_scaling_tests {
    use super::*;

    fn rectangular_ribbon(length_m: f64, width_m: f64, nx: usize, ny: usize) -> OpenPanels {
        let mut vertices = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            let y = -0.5 * width_m + width_m * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = -0.5 * length_m + length_m * (ix as f64) / (nx as f64);
                vertices.push([x, y, 0.0]);
            }
        }
        let idx = |ix: usize, iy: usize| iy * (nx + 1) + ix;
        let mut triangles = Vec::with_capacity(2 * nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                let a = idx(ix, iy);
                let b = idx(ix + 1, iy);
                let c = idx(ix + 1, iy + 1);
                let d = idx(ix, iy + 1);
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
        OpenPanels::new(vertices, triangles).expect("valid rectangular open ribbon")
    }

    #[test]
    fn spherical_gl_rule_resolves_plane_wave_and_dipole_kernels_across_kd_band() {
        for bad_band in [-1.0, f64::NAN, f64::INFINITY, MAX_ANGULAR_BAND + 1.0e-6] {
            assert!(matches!(
                angular_order_for_band(bad_band, 2),
                Err(HelmholtzError::BadParameter {
                    what: "open screen band exceeds its angular-resolution chart"
                })
            ));
        }

        let tolerances = [1.0e-5, 1.0e-9, 1.0e-13];
        for kd in [0.5, 5.0, 18.0, 35.0, 45.0, 59.0, 72.0, 100.0, 150.0] {
            let exact_sinc = det::sin(kd) / kd;
            // Exact 1/(4*pi) int_{S^2} s_z^2 cos(k s.R) dOmega for R perpendicular to z:
            // equals j_1(kD)/(kD) = (sin(kD)/(kD)^2 - cos(kD)/kD) / kD.
            let exact_dip = (det::sin(kd) / (kd * kd) - det::cos(kd) / kd) / kd;
            let mut prev_order = 0usize;
            for r in 0..=2_u32 {
                let order = angular_order_for_band(kd, r).expect("admitted kD band");
                assert!(
                    order > prev_order,
                    "refinement order must strictly grow across r=0..=2 at kD={kd}"
                );
                prev_order = order;
                let dirs = spherical_gl_directions(order);
                assert_eq!(dirs.len(), order * order);

                let area: f64 = dirs.iter().map(|(_, w)| 2.0 * w).sum();
                assert!(
                    (area - 4.0 * PI).abs() < 1.0e-12,
                    "sphere quadrature area at order={order}: {area}"
                );

                let mut worst_sinc = 0.0_f64;
                let mut worst_dip = 0.0_f64;
                let dphi = PI / (order as f64);
                for theta in [0.0, 0.35, 0.25 * PI, 1.15, 0.5 * PI] {
                    for phi0 in [0.0, 0.5 * dphi] {
                        let r_vec = [
                            kd * det::sin(theta) * det::cos(phi0),
                            kd * det::sin(theta) * det::sin(phi0),
                            kd * det::cos(theta),
                        ];
                        let mut acc = 0.0_f64;
                        let mut acc_dip = 0.0_f64;
                        for &(s, w) in &dirs {
                            let c = det::cos(dot(s, r_vec));
                            acc += w * c;
                            acc_dip += w * (s[2] * s[2]) * c;
                        }
                        worst_sinc = worst_sinc.max((acc / (2.0 * PI) - exact_sinc).abs());
                        if (theta - 0.5 * PI).abs() < 1.0e-12 {
                            worst_dip = worst_dip.max((acc_dip / (2.0 * PI) - exact_dip).abs());
                        }
                    }
                }
                let tol = tolerances[r as usize];
                assert!(
                    worst_sinc < tol,
                    "kD={kd} r={r} order={order}: plane-wave kernel err {worst_sinc:.3e} >= {tol:.1e}"
                );
                assert!(
                    worst_dip < tol,
                    "kD={kd} r={r} order={order}: dipole kernel err {worst_dip:.3e} >= {tol:.1e}"
                );
            }
        }
    }

    #[test]
    fn open_screen_solves_high_kd_bands_past_legacy_reach_with_optical_power_closure() {
        // Slim open ribbon (L = 4.5 m, W = 0.06 m, 48x2 quads -> 47 interior unknowns):
        // max edge ~ 0.0984 m -> ppw >= 6 up to k = 10.64 (kD = 47.9), exceeding the
        // legacy fixed-ladder reach kD = 36 while staying fast in debug builds.
        let ribbon45 = rectangular_ribbon(4.5, 0.06, 48, 2);
        let medium = Medium::air();
        let drive45 = vec![C64::ONE; ribbon45.vertices().len()];
        let rigid45 = SurfaceBc {
            drive_velocity: &drive45,
            admittance: Admittance::Rigid,
        };
        let off_axis = [0.3, 0.2, 1.0].map(|c: f64| c / 1.13_f64.sqrt());

        // kD = 45.0 (the exact band where the legacy r = 2 rule blew up by +29 dB):
        let k45 = 10.0;
        let mut far_fields = Vec::new();
        let mut prev_order = 0usize;
        for r in 0..=2_u32 {
            let options = OpenOptions {
                edge_level: 0,
                maximum_edge_level: 2,
                triangle_order: 4,
                angular_refinement: r,
                maximum_unknowns: 1024,
                maximum_cache_bytes: 256_000_000,
                maximum_work: u64::MAX,
                workers: 2,
            };
            let prepared = PreparedScreen::new(&ribbon45, k45, options, || false)
                .expect("kD-scaled open screen must admit kD=45 at all rungs");
            assert!(prepared.angular_order() > prev_order);
            prev_order = prepared.angular_order();
            let sol = prepared
                .solve(k45, medium, rigid45, || false)
                .expect("kD=45 open screen solve must succeed");
            assert!(
                sol.backward_residual < 1.0e-12,
                "kD=45 r={r}: backward residual {:.3e}",
                sol.backward_residual
            );
            let radiated = sol.radiated_power_w().expect("radiated power");
            assert!(
                sol.driving_power_w > 0.0 && radiated > 0.0,
                "kD=45 r={r}: non-positive power driving={} radiated={}",
                sol.driving_power_w,
                radiated
            );
            let rel_power = (sol.driving_power_w - radiated).abs() / sol.driving_power_w;
            assert!(
                rel_power < 1.0e-10,
                "kD=45 r={r}: optical power balance mismatch {rel_power:.3e}"
            );
            far_fields.push((
                sol.far_field([0.0, 0.0, 1.0]).expect("axis far field"),
                sol.far_field(off_axis).expect("off-axis far field"),
            ));
        }
        // r=0, r=1, r=2 must agree tightly in far-field amplitude and phase at kD=45.
        for (label, idx) in [("r0-vs-r2", 0), ("r1-vs-r2", 1)] {
            let tol = if idx == 0 { 1.0e-4 } else { 1.0e-8 };
            let err_ax = (far_fields[idx].0 - far_fields[2].0).abs()
                / far_fields[2].0.abs().max(1.0e-12);
            let err_off = (far_fields[idx].1 - far_fields[2].1).abs()
                / far_fields[2].1.abs().max(1.0e-12);
            assert!(
                err_ax < tol && err_off < tol,
                "kD=45 {label}: far-field angular drift axis={err_ax:.3e} off={err_off:.3e}"
            );
        }

        // kD = 72.0 (2x legacy r=2 ceiling): verify preparation, solve, and power closure.
        // 76x2 quads on L = 4.5 m, W = 0.04 m -> max edge 0.0625 m -> ppw = 6.28 >= 6.0.
        let ribbon72 = rectangular_ribbon(4.5, 0.04, 76, 2);
        let drive72 = vec![C64::ONE; ribbon72.vertices().len()];
        let rigid72 = SurfaceBc {
            drive_velocity: &drive72,
            admittance: Admittance::Rigid,
        };
        let opts72 = OpenOptions {
            edge_level: 0,
            maximum_edge_level: 2,
            triangle_order: 4,
            angular_refinement: 1,
            maximum_unknowns: 1024,
            maximum_cache_bytes: 256_000_000,
            maximum_work: u64::MAX,
            workers: 2,
        };
        let prep72 = PreparedScreen::new(&ribbon72, 16.0, opts72, || false)
            .expect("kD-scaled open screen must admit kD=72");
        assert!(prep72.angular_order() >= 54);
        let sol72 = prep72
            .solve(16.0, medium, rigid72, || false)
            .expect("kD=72 open screen solve must succeed");
        assert!(sol72.backward_residual < 1.0e-12);
        let rad72 = sol72.radiated_power_w().expect("kD=72 radiated power");
        let rel72 = (sol72.driving_power_w - rad72).abs() / sol72.driving_power_w;
        assert!(
            rel72 < 1.0e-10,
            "kD=72 optical power balance mismatch {rel72:.3e}"
        );

        // Soft screen also scales past legacy kD=36 and refuses above MAX_ANGULAR_BAND.
        let soft45 = soft::PreparedSoftScreen::new(
            &ribbon45,
            k45,
            OpenOptions {
                edge_level: 0,
                maximum_edge_level: 2,
                triangle_order: 4,
                angular_refinement: 0,
                maximum_unknowns: 1024,
                maximum_cache_bytes: 256_000_000,
                maximum_work: u64::MAX,
                workers: 2,
            },
            || false,
        )
        .expect("kD-scaled soft screen must admit kD=45");
        assert!(soft45.angular_order() >= 33);

        // Above MAX_ANGULAR_BAND (kD = 270 > 256) with valid ppw must refuse at the angular chart.
        let long_ribbon = rectangular_ribbon(18.0, 0.06, 360, 2);
        let over_opts = OpenOptions {
            edge_level: 0,
            maximum_edge_level: 2,
            triangle_order: 4,
            angular_refinement: 2,
            maximum_unknowns: 2048,
            maximum_cache_bytes: 256_000_000,
            maximum_work: u64::MAX,
            workers: 1,
        };
        assert!(matches!(
            PreparedScreen::new(&long_ribbon, 15.0, over_opts, || false),
            Err(HelmholtzError::BadParameter {
                what: "open screen band exceeds its angular-resolution chart"
            })
        ));
        assert!(matches!(
            soft::PreparedSoftScreen::new(&long_ribbon, 15.0, over_opts, || false),
            Err(HelmholtzError::BadParameter {
                what: "soft-screen band exceeds its angular-resolution chart"
            })
        ));
    }
}
