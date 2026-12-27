//! The standing pressure waves of the gas inside a rigid wall of revolution.
//!
//! A flask, the bowl of a mixer, a bell jar, a tapering resonator, the space
//! over a dished piston and the shell behind a stretched film are one case: a
//! wall `r = R(z)` turned about an axis, closed at the near plane `z = 0` by a
//! flat moving surface, and at the far end by a flat plate, an opening or its
//! own pole. [`crate::cylinder`] is the straight wall, where the waves are
//! known in closed form; here the wall may taper or curve.
//!
//! The rigid-wall eigenproblem `grad^2 psi + k^2 psi = 0` separates only in
//! the angle, `psi = f(r, z) cos(m theta)`. For each `m` the function `f` is a
//! polynomial in the stretched coordinates `rho = r / R(z)` and `z` between two
//! stations of the wall, continuous across them, and its coefficients make the
//! Rayleigh quotient
//!
//! ```text
//! int (f_r^2 + f_z^2 + m^2 f^2 / r^2) r dr dz  /  int f^2 r dr dz
//! ```
//!
//! stationary. The rigid wall is the natural boundary condition, so nothing is
//! imposed there. The frequencies come from above and close on the exact ones
//! faster than any power of the degree while the wall has no corner; a corner
//! at a station slows this down to a power.
//!
//! An open far end is a rigid wall for this expansion and lets the waves out
//! all the same: those that move a net volume through the vent, the others
//! through [`crate::opening_waves`].
//!
//! No claim: a wall that gives way, a flow through the vessel, a waist narrow
//! enough for the layers on the wall to fill it.

use crate::Instrument;
use crate::opening_waves::{Grip, Mouth, MouthShape};
use crate::pressure_basis::{MAX_MODES, PressureBasis, PressureMode, WallIntegrals};
use fs_la::chol_update::{chol_factor_dense_f64, chol_solve_dense_f64};
use fs_la::eigen::householder_eigh;
use fs_math::det;
use fs_math::quadrature::gauss_legendre;
use std::f64::consts::PI;

/// Largest number of unknowns in one angular order.
const MAX_UNKNOWNS: usize = 1200;
/// Largest number of angular orders that are searched.
const MAX_ORDERS: usize = 200;

/// Stations `(depth below the near plane, radius)` of a rigid wall, joined by
/// straight lines, from the near plane down. A last radius of zero closes the
/// wall at its pole; otherwise a flat plate or an opening ends it there.
#[derive(Clone, Debug, PartialEq)]
pub struct RevolvedWall {
    stations: Vec<(f64, f64)>,
}

/// One standing wave `f(r, z) cos(m theta)` or `f(r, z) sin(m theta)`, scaled
/// to a volume mean of one for its square.
#[derive(Clone, Debug)]
pub struct RevolvedMode {
    pub m: usize,
    pub sine: bool,
    /// Angular frequency in the gas that was asked for [rad/s].
    pub omega: f64,
    /// The mean of the wave over the far end's plane, zero for `m >= 1` and
    /// for a wall that ends at its pole.
    pub end_mean: f64,
    /// Wall integrals over the near plane, the side wall and, unless it is
    /// open, the far end.
    pub walls: WallIntegrals,
    field: Field,
}

/// `f` as values at the nodes of the stretched mesh.
#[derive(Clone, Debug)]
struct Field {
    radial: Vec<f64>,
    /// Per segment: its two stations and its axial nodes on [-1, 1].
    segments: Vec<Segment>,
    /// Row-major: radial node by axial node of the whole wall.
    values: Vec<f64>,
}

#[derive(Clone, Debug)]
struct Segment {
    top: (f64, f64),
    bottom: (f64, f64),
    nodes: Vec<f64>,
    /// Index of the segment's first axial node in the whole wall.
    first: usize,
}

/// Chebyshev-Lobatto points on [-1, 1], ascending.
fn lobatto(degree: usize) -> Vec<f64> {
    (0..=degree).map(|j| -det::cos(PI * j as f64 / degree as f64)).collect()
}

/// The least degree of a polynomial that follows a wave of `phase` radians
/// across half its interval to about one part in a million: the first term of
/// the wave's Chebyshev series that is left out, `2 J_(p+1)(phase)`. It ends
/// where no mesh is admitted any more.
fn degree(phase: f64) -> usize {
    let (mut term, mut p) = (phase, 0);
    while (term > 1e-6 || (p as f64) < phase) && p < MAX_UNKNOWNS {
        p += 1;
        term *= 0.5 * phase / (p + 1) as f64;
    }
    p.max(2)
}

/// Every Lagrange polynomial of `nodes` at `x`, with its derivative.
fn lagrange(nodes: &[f64], x: f64) -> Vec<(f64, f64)> {
    (0..nodes.len())
        .map(|j| {
            let (mut value, mut slope) = (1.0, 0.0);
            for (k, &node) in nodes.iter().enumerate() {
                if k != j {
                    let step = 1.0 / (nodes[j] - node);
                    slope = slope * (x - node) * step + value * step;
                    value *= (x - node) * step;
                }
            }
            (value, slope)
        })
        .collect()
}

/// `L^-1 K L^-T` of a symmetric `K`, made exactly symmetric at the end. Whole
/// rows are eliminated along memory, once for each side with a transposition
/// between. Every entry meets the same subtractions in the same order as it
/// would alone, so the way through memory does not show in the bits.
fn reduced(mut c: Vec<f64>, lower: &[f64], n: usize) -> Vec<f64> {
    for side in 0..2 {
        if side == 1 {
            for i in 0..n {
                for j in 0..i {
                    c.swap(i * n + j, j * n + i);
                }
            }
        }
        for row in 0..n {
            let (above, rest) = c.split_at_mut(row * n);
            let line = &mut rest[..n];
            for (l, done) in lower[row * n..row * n + row].iter().zip(above.chunks_exact(n)) {
                for (v, a) in line.iter_mut().zip(done) {
                    *v -= l * a;
                }
            }
            let pivot = lower[row * n + row];
            for v in line {
                *v /= pivot;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (c[i * n + j] + c[j * n + i]);
            c[i * n + j] = v;
            c[j * n + i] = v;
        }
    }
    c
}

impl RevolvedWall {
    /// # Errors
    /// Refuses fewer than two stations, a first station off the near plane,
    /// depths that do not increase, and radii that are not positive before the
    /// last one.
    pub fn new(stations: Vec<(f64, f64)>) -> Result<RevolvedWall, String> {
        let last = stations.len().saturating_sub(1);
        let sound = stations.len() >= 2
            && stations[0].0 == 0.0
            && stations.windows(2).all(|w| w[1].0 > w[0].0)
            && stations.iter().enumerate().all(|(i, s)| {
                s.0.is_finite() && s.1.is_finite() && (s.1 > 0.0 || (i == last && s.1 == 0.0))
            });
        if !sound {
            return Err(
                "revolved wall: need stations from depth 0 downwards with positive radii, the last one zero at a pole"
                    .into(),
            );
        }
        Ok(RevolvedWall { stations })
    }

    #[must_use]
    pub fn stations(&self) -> &[(f64, f64)] {
        &self.stations
    }

    #[must_use]
    pub fn depth(&self) -> f64 {
        self.stations[self.stations.len() - 1].0
    }

    /// Radius of the near plane [m].
    #[must_use]
    pub fn near_radius(&self) -> f64 {
        self.stations[0].1
    }

    /// Radius of the far end [m], zero at a pole.
    #[must_use]
    pub fn far_radius(&self) -> f64 {
        self.stations[self.stations.len() - 1].1
    }

    /// Enclosed volume [m^3].
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.stations
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0].1, w[1].1);
                PI * (w[1].0 - w[0].0) * (a * a + a * b + b * b) / 3.0
            })
            .sum()
    }

    /// The standing waves up to `f_max` [Hz], by frequency, both angular
    /// partners for `m >= 1`. `far_end_open` leaves the far plane out of the
    /// wall integrals.
    ///
    /// # Errors
    /// Refuses a band without a finite positive top, and one that needs more
    /// unknowns or angular orders than this module admits.
    pub fn modes(&self, sound_speed: f64, f_max: f64, far_end_open: bool) -> Result<Vec<RevolvedMode>, String> {
        let k_max = 2.0 * PI * f_max / sound_speed;
        if !(k_max.is_finite() && k_max > 0.0 && sound_speed > 0.0) {
            return Err("revolved wall: the band's top and the sound speed must be finite and positive".into());
        }
        let (radial, segments, axial) = self.mesh(k_max, f_max)?;
        let volume = self.volume();
        let mut out: Vec<RevolvedMode> = vec![];
        for m in 0..=MAX_ORDERS {
            if m == MAX_ORDERS {
                return Err("revolved wall: the band needs too many angular orders".into());
            }
            let found = self.order(m, k_max, (&radial, &segments, axial), volume, far_end_open)?;
            // The lowest wave of an order rises with the order.
            if m > 0 && found.is_empty() {
                break;
            }
            for (k, field, end_mean, walls) in found {
                for &sine in if m == 0 { &[false][..] } else { &[false, true][..] } {
                    if out.len() == MAX_MODES {
                        return Err("revolved wall: mode budget exceeded".into());
                    }
                    out.push(RevolvedMode { m, sine, omega: sound_speed * k, end_mean, walls, field: field.clone() });
                }
            }
        }
        out.sort_by(|a, b| a.omega.total_cmp(&b.omega).then(a.m.cmp(&b.m)).then(a.sine.cmp(&b.sine)));
        Ok(out)
    }

    /// Radial nodes, segments with their axial nodes, and the number of axial
    /// nodes, fine enough for waves up to `f_max` [Hz], `k_max` [1/m].
    fn mesh(&self, k_max: f64, f_max: f64) -> Result<(Vec<f64>, Vec<Segment>, usize), String> {
        let widest = self.stations.iter().fold(0.0f64, |a, s| a.max(s.1));
        let radial = lobatto(degree(0.5 * k_max * widest));
        let mut segments = vec![];
        let mut first = 0;
        for w in self.stations.windows(2) {
            let length = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
            let nodes = lobatto(degree(0.5 * k_max * length));
            let next = first + nodes.len() - 1;
            segments.push(Segment { top: w[0], bottom: w[1], nodes, first });
            first = next;
        }
        let axial = first + 1;
        if radial.len() * axial > MAX_UNKNOWNS {
            return Err(format!(
                "revolved wall: {f_max} Hz needs {} unknowns per angular order, over {MAX_UNKNOWNS}",
                radial.len() * axial
            ));
        }
        Ok((radial, segments, axial))
    }

    /// The index of every node's unknown, their number, and the matrices of
    /// `int (f_r^2 + f_z^2 + m^2 f^2 / r^2) r dr dz` and `int f^2 r dr dz`.
    #[allow(clippy::type_complexity)]
    fn matrices(
        &self,
        m: usize,
        (radial, segments, axial): (&[f64], &[Segment], usize),
    ) -> (Vec<usize>, usize, Vec<f64>, Vec<f64>) {
        let nr = radial.len();
        let pole = self.far_radius() == 0.0;
        // Unknowns: on the axis every order but the zeroth vanishes, and at a
        // pole the whole radial line is one point.
        let mut index = vec![usize::MAX; nr * axial];
        let mut n = 0;
        for i in 0..nr {
            for j in 0..axial {
                let at_pole = pole && j + 1 == axial;
                if m > 0 && (i == 0 || at_pole) {
                    continue;
                }
                index[i * axial + j] = if at_pole && i > 0 {
                    index[j]
                } else {
                    n += 1;
                    n - 1
                };
            }
        }
        let (mut stiff, mut mass) = (vec![0.0; n * n], vec![0.0; n * n]);
        let (xr, wr) = gauss_legendre(nr + 2);
        let across: Vec<Vec<(f64, f64)>> = xr.iter().map(|&x| lagrange(radial, x)).collect();
        for segment in segments {
            let na = segment.nodes.len();
            let half = 0.5 * (segment.bottom.0 - segment.top.0);
            let taper = 0.5 * (segment.bottom.1 - segment.top.1) / half;
            let (xz, wz) = gauss_legendre(na + 2);
            for (&z, &weight_z) in xz.iter().zip(&wz) {
                let along = lagrange(&segment.nodes, z);
                let wall = 0.5 * (segment.top.1 + segment.bottom.1) + 0.5 * z * (segment.bottom.1 - segment.top.1);
                for (q, (&x, &weight_r)) in xr.iter().zip(&wr).enumerate() {
                    let rho = 0.5 * (x + 1.0);
                    let r = rho * wall;
                    let weight = weight_z * weight_r * half * 0.5 * wall * r;
                    // Value, radial and axial slope of every local polynomial.
                    let mut local = Vec::with_capacity(nr * na);
                    for (i, &(a, da)) in across[q].iter().enumerate() {
                        for (j, &(b, db)) in along.iter().enumerate() {
                            let at = index[i * axial + segment.first + j];
                            if at != usize::MAX {
                                let slope_r = 2.0 * da * b / wall;
                                local.push((at, a * b, slope_r, a * db / half - rho * taper * slope_r));
                            }
                        }
                    }
                    let turn = (m as f64 / r).powi(2);
                    for &(p, v, vr, vz) in &local {
                        for &(q, u, ur, uz) in &local {
                            stiff[p * n + q] += weight * (vr * ur + vz * uz + turn * v * u);
                            mass[p * n + q] += weight * v * u;
                        }
                    }
                }
            }
        }
        (index, n, stiff, mass)
    }

    /// The mass that the whole gas opposes to a slow sway of the open far end,
    /// over its density [m^3]: `int phi f dS` for the still flow's potential
    /// `phi`, with `d phi / dz = f` there and a rigid wall everywhere else.
    fn still(
        &self,
        shape: &MouthShape,
        k_max: f64,
        (radial, segments, axial): (&[f64], &[Segment], usize),
    ) -> Result<f64, String> {
        let (index, n, mut stiff, mass) = self.matrices(shape.order, (radial, segments, axial));
        if shape.order == 0 {
            // A uniform potential costs nothing. The shape has no mean, so
            // holding the potential's mean down changes nothing else.
            for (k, m) in stiff.iter_mut().zip(&mass) {
                *k += 1e-9 * k_max * k_max * m;
            }
        }
        let far = self.far_radius();
        let mut push = vec![0.0; n];
        let (x, w) = gauss_legendre(radial.len() + 8);
        for (&x, &w) in x.iter().zip(&w) {
            let rho = 0.5 * (x + 1.0);
            for (i, (value, _)) in lagrange(radial, x).into_iter().enumerate() {
                let at = index[i * axial + axial - 1];
                if at != usize::MAX {
                    push[at] += 0.5 * w * far * far * rho * shape.at(rho) * value;
                }
            }
        }
        let mut lower = vec![0.0; n * n];
        let floor = 1e-15 * (0..n).fold(0.0f64, |a, i| a.max(stiff[i * n + i]));
        let mut field = push.clone();
        if chol_factor_dense_f64(&stiff, n, floor, &mut lower) != Ok(n)
            || chol_solve_dense_f64(&lower, n, &mut field).is_err()
        {
            return Err(format!("revolved wall: the still gas of order {} does not solve", shape.order));
        }
        let theta = if shape.order == 0 { 2.0 * PI } else { PI };
        Ok(theta * push.iter().zip(&field).map(|(b, x)| b * x).sum::<f64>())
    }

    /// What the waves do on the sideways shapes of the open far end.
    fn grips(&self, modes: &[RevolvedMode], sound_speed: f64, f_max: f64) -> Result<Vec<Grip>, String> {
        let (depth, far) = (self.depth(), self.far_radius());
        let k_max = 2.0 * PI * f_max / sound_speed;
        let (radial, segments, axial) = self.mesh(k_max, f_max)?;
        let highest = modes.iter().fold(0.0f64, |w, md| w.max(md.omega)) * far / sound_speed;
        let orders = modes.iter().map(|md| md.m + 1).max().unwrap_or(0);
        let mut grips = vec![];
        for order in 0..orders {
            for shape in MouthShape::below(order, highest)? {
                let on: Vec<f64> = modes
                    .iter()
                    .map(|md| if md.m == order { shape.over(far, |r| md.meridian(r, depth)) } else { 0.0 })
                    .collect();
                if on.iter().all(|g| g.abs() < 1e-6 * shape.area() * far * far) {
                    continue; // plane waves alone: nothing would drive the shape
                }
                let still = self.still(&shape, k_max, (&radial, &segments, axial))?;
                for &sine in if order == 0 { &[false][..] } else { &[false, true][..] } {
                    let waves = modes.iter().zip(&on).map(|(md, &g)| if md.sine == sine { g } else { 0.0 }).collect();
                    grips.push(Grip { shape, sine, waves, still });
                }
            }
        }
        Ok(grips)
    }

    #[allow(clippy::type_complexity)]
    fn order(
        &self,
        m: usize,
        k_max: f64,
        (radial, segments, axial): (&[f64], &[Segment], usize),
        volume: f64,
        far_end_open: bool,
    ) -> Result<Vec<(f64, Field, f64, WallIntegrals)>, String> {
        let pole = self.far_radius() == 0.0;
        let (index, n, stiff, mass) = self.matrices(m, (radial, segments, axial));
        // C = L^-1 K L^-T with M = L L'
        let mut lower = vec![0.0; n * n];
        let floor = 1e-15 * (0..n).fold(0.0f64, |a, i| a.max(mass[i * n + i]));
        if chol_factor_dense_f64(&mass, n, floor, &mut lower) != Ok(n) {
            return Err(format!("revolved wall: order {m}'s mass matrix does not factor"));
        }
        let c = reduced(stiff, &lower, n);
        let (values, vectors) = householder_eigh(&c, n);
        let theta = if m == 0 { 2.0 * PI } else { PI };
        let mut found = vec![];
        for (e, &k2) in values.iter().enumerate() {
            if k2 > k_max * k_max {
                break;
            }
            if k2 <= 1e-9 * k_max * k_max {
                if m > 0 {
                    return Err(format!("revolved wall: order {m} has a wave without a frequency"));
                }
                continue; // the uniform pressure belongs to the volume's own spring
            }
            // Back to nodal values: L' x = y, with the square's volume mean one.
            let mut x: Vec<f64> = (0..n).map(|i| vectors[i * n + e]).collect();
            for i in (0..n).rev() {
                for k in i + 1..n {
                    x[i] -= lower[k * n + i] * x[k];
                }
                x[i] /= lower[i * n + i];
            }
            let largest = x.iter().fold(0.0f64, |a, &b| if b.abs() > a.abs() { b } else { a });
            let scale = (volume / theta).sqrt() * if largest < 0.0 { -1.0 } else { 1.0 };
            let values = index.iter().map(|&i| if i == usize::MAX { 0.0 } else { scale * x[i] }).collect();
            let field = Field { radial: radial.to_vec(), segments: segments.to_vec(), values };
            let (walls, end_mean) = field.surfaces(m, volume, pole, far_end_open);
            found.push((k2.sqrt(), field, end_mean, walls));
        }
        Ok(found)
    }

    /// Connect the gas to the outward displacement of the flat surface that
    /// closes the near plane, and to the vent across the far end if the cavity
    /// has one. Parts of the surface that reach over the wall's rim see the
    /// pressure at the rim. Returns the [`crate::AirModes`] index and the waves
    /// in the solver's order. Must precede the first step.
    ///
    /// # Errors
    /// Refuses a surface that does not lie in the near plane with its outward
    /// normal away from the vessel, a vent that does not match the far end, and
    /// what [`PressureBasis::attach`] refuses.
    pub fn attach(
        &self,
        ins: &mut Instrument,
        index: usize,
        f_max: f64,
        wall_loss: bool,
    ) -> Result<(usize, Vec<RevolvedMode>), String> {
        let volume = self.volume();
        let cavity = PressureBasis::cavity(ins, index, volume)?;
        if !ins.rate.is_finite() || f_max >= 0.5 * ins.rate {
            return Err("cavity modes: cutoff must be below the solver Nyquist frequency".into());
        }
        let vented = cavity.port.is_some();
        let near = cavity.heads.iter().all(|&body| {
            let b = &ins.bodies[body];
            b.facing == 1.0 && b.origin.iter().all(|x| x.abs() <= 64.0 * f64::EPSILON * self.depth()) && b.xy.len() == b.n
        });
        if !near {
            return Err("revolved wall: the moving surface must close the near plane, facing out".into());
        }
        if let Some(port) = &cavity.port {
            let far = self.far_radius();
            if !((port.area / (PI * far * far) - 1.0).abs() < 1e-9
                && (port.pos[2] + self.depth()).abs() <= 64.0 * f64::EPSILON * self.depth()
                && port.pos[0] == 0.0
                && port.pos[1] == 0.0)
            {
                return Err("revolved wall: the vent must be the whole far end".into());
            }
        }
        let modes = self.modes(ins.gas.sound_speed, f_max, vented)?;
        if modes.is_empty() {
            return Err(format!("cavity modes: none below {f_max} Hz"));
        }
        let grips = if vented { self.grips(&modes, ins.gas.sound_speed, f_max)? } else { vec![] };
        let basis = PressureBasis {
            volume,
            modes: modes
                .iter()
                .enumerate()
                .map(|(shape, md)| PressureMode { omega: md.omega, mean_square: 1.0, shape })
                .collect(),
            aperture: vented.then(|| modes.iter().map(|md| md.end_mean).collect()),
            walls: wall_loss.then(|| modes.iter().map(|md| md.walls).collect()),
        };
        let slot = basis.attach(ins, index, |b, s, i| b.h * b.h * modes[s].near(b.xy[i][0], b.xy[i][1]), |_, _| 1.0)?;
        if vented {
            let mouth = Mouth { radius: self.far_radius(), center: [0.0, 0.0, -self.depth()], facing: -1.0 };
            ins.attach_opening_waves(slot, mouth, grips)?;
        }
        Ok((slot, modes))
    }
}

impl RevolvedMode {
    /// The wave on the near plane.
    #[must_use]
    pub fn near(&self, x: f64, y: f64) -> f64 {
        self.at(x, y, 0.0)
    }

    /// The wave at a point of the vessel, `depth` below the near plane. A
    /// point beyond the wall takes the value at the wall.
    #[must_use]
    pub fn at(&self, x: f64, y: f64, depth: f64) -> f64 {
        let angle = y.atan2(x);
        let turn = if self.m == 0 {
            1.0
        } else if self.sine {
            det::sin(self.m as f64 * angle)
        } else {
            det::cos(self.m as f64 * angle)
        };
        self.field.at(x.hypot(y), depth) * turn
    }

    /// `f(r, z)`, the wave without its angle.
    #[must_use]
    pub fn meridian(&self, r: f64, depth: f64) -> f64 {
        self.field.at(r, depth)
    }
}

impl Field {
    /// Values and slopes at `rho` along `across`, summed over the axial nodes.
    fn at(&self, r: f64, depth: f64) -> f64 {
        let last = self.segments.len() - 1;
        let segment = self.segments.iter().find(|s| depth <= s.bottom.0).unwrap_or(&self.segments[last]);
        let half = 0.5 * (segment.bottom.0 - segment.top.0);
        let z = ((depth - segment.top.0) / half - 1.0).clamp(-1.0, 1.0);
        let wall = 0.5 * (segment.top.1 + segment.bottom.1) + 0.5 * z * (segment.bottom.1 - segment.top.1);
        let rho = if wall > 0.0 { (r / wall).min(1.0) } else { 0.0 };
        self.local(segment, 2.0 * rho - 1.0, z).0
    }

    /// `f` and its slopes along the two local coordinates.
    fn local(&self, segment: &Segment, x: f64, z: f64) -> (f64, f64, f64) {
        let axial = self.values.len() / self.radial.len();
        let along = lagrange(&segment.nodes, z);
        let (mut value, mut slope_x, mut slope_z) = (0.0, 0.0, 0.0);
        for (i, (a, da)) in lagrange(&self.radial, x).into_iter().enumerate() {
            let row = &self.values[i * axial + segment.first..];
            let (mut v, mut dv) = (0.0, 0.0);
            for (&(b, db), &f) in along.iter().zip(row) {
                v += b * f;
                dv += db * f;
            }
            value += a * v;
            slope_x += da * v;
            slope_z += a * dv;
        }
        (value, slope_x, slope_z)
    }

    /// The wall integrals and the mean over the far end's plane.
    fn surfaces(&self, m: usize, volume: f64, pole: bool, far_end_open: bool) -> (WallIntegrals, f64) {
        let theta = if m == 0 { 2.0 * PI } else { PI };
        let order = m as f64;
        let (mut sq, mut grad) = (0.0, 0.0);
        for segment in &self.segments {
            let half = 0.5 * (segment.bottom.0 - segment.top.0);
            let taper = 0.5 * (segment.bottom.1 - segment.top.1) / half;
            let stretch = (1.0 + taper * taper).sqrt();
            let (xz, wz) = gauss_legendre(segment.nodes.len() + 2);
            for (z, w) in xz.into_iter().zip(wz) {
                let wall = 0.5 * (segment.top.1 + segment.bottom.1) + 0.5 * z * (segment.bottom.1 - segment.top.1);
                let (f, _, along) = self.local(segment, 1.0, z);
                let area = w * half * stretch * wall * theta;
                sq += area * f * f;
                grad += area * ((along / half / stretch).powi(2) + (order * f / wall).powi(2));
            }
        }
        let mut end_mean = 0.0;
        let (xr, wr) = gauss_legendre(self.radial.len() + 2);
        let last = self.segments.len() - 1;
        for (segment, z, radius, is_wall) in [
            (&self.segments[0], -1.0, self.segments[0].top.1, true),
            (&self.segments[last], 1.0, self.segments[last].bottom.1, !far_end_open),
        ] {
            if radius == 0.0 {
                continue;
            }
            for (&x, &w) in xr.iter().zip(&wr) {
                let rho = 0.5 * (x + 1.0);
                let (f, across, _) = self.local(segment, x, z);
                let area = 0.5 * w * rho * radius * radius;
                if is_wall {
                    sq += area * theta * f * f;
                    grad += area * theta * ((2.0 * across / radius).powi(2) + (order * f / (rho * radius)).powi(2));
                }
                if z > 0.0 && m == 0 && !pole {
                    end_mean += 2.0 * area * f / (radius * radius);
                }
            }
        }
        (WallIntegrals { volume_sq: volume, surface_sq: sq, surface_grad: grad }, end_mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cylinder::{Cylinder, cylinder_mode_wall_sigma_parts, wall_integrals};
    use crate::{Body, Cavity, Edge, Nonlinear, PlateSpec, Port};

    const C: f64 = 343.0;

    /// Oracle: at the open end of a straight wall each sideways shape meets the
    /// waves of its own radial number alone, with `int psi f cos dS =
    /// A / sqrt(mean square of f cos and of the axial cosine)`, and all of the
    /// gas opposes it as `rho A a / (alpha tanh(alpha l / a))`.
    #[test]
    fn a_straight_walls_open_end_sways_as_the_closed_form_says() {
        let (a, l, top) = (0.08, 0.15, 4000.0);
        let wall = RevolvedWall::new(vec![(0.0, a), (0.06, a), (l, a)]).unwrap();
        let modes = wall.modes(C, top, true).unwrap();
        let grips = wall.grips(&modes, C, top).unwrap();
        let mut met = 0;
        for grip in &grips {
            let (order, alpha) = (grip.shape.order, grip.shape.alpha);
            let area = grip.shape.area() * a * a;
            let still = area * a / (alpha * (alpha * l / a).tanh());
            assert!((grip.still / still - 1.0).abs() < 1e-6, "order {order}: {} against {still}", grip.still);
            let across = if order == 0 { 1.0 } else { 0.5 * (1.0 - (order as f64 / alpha).powi(2)) };
            let own = (0..)
                .take_while(|&p| (alpha / a).hypot(f64::from(p) * PI / l) <= 2.0 * PI * top / C)
                .count();
            let felt: Vec<(usize, f64)> =
                grip.waves.iter().copied().enumerate().filter(|(_, g)| g.abs() > 1e-3 * area).collect();
            assert_eq!(felt.len(), own, "order {order}, alpha {alpha}");
            for (j, g) in felt {
                assert_eq!((modes[j].m, modes[j].sine), (order, grip.sine));
                let plane = (modes[j].omega * a / C / alpha - 1.0).abs() < 1e-4;
                let exact = area / (across * if plane { 1.0 } else { 0.5 }).sqrt();
                assert!((g.abs() / exact - 1.0).abs() < 1e-4, "order {order}: {g} against {exact}");
                met += 1;
            }
        }
        // Every wave but the plane ones moves exactly one shape.
        assert_eq!(met, modes.iter().filter(|md| md.end_mean.abs() < 1e-3).count());
    }

    /// The rows' way through memory against each entry solved alone, on the
    /// matrices of a bottle: the same bits. A wrong order of the subtractions
    /// must show.
    #[test]
    fn the_reduced_matrix_does_not_depend_on_the_way_through_memory() {
        let wall = RevolvedWall::new(vec![(0.0, 0.05), (0.06, 0.05), (0.10, 0.01), (0.15, 0.01)]).unwrap();
        let top = 6000.0;
        let (radial, segments, axial) = wall.mesh(2.0 * PI * top / C, top).unwrap();
        for m in 0..3 {
            let (_, n, stiff, mass) = wall.matrices(m, (&radial, &segments, axial));
            let mut lower = vec![0.0; n * n];
            assert_eq!(chol_factor_dense_f64(&mass, n, f64::MIN_POSITIVE, &mut lower), Ok(n));
            let alone = |backwards: bool| -> Vec<f64> {
                let mut c = stiff.clone();
                let steps = |to: usize| -> Vec<usize> { if backwards { (0..to).rev().collect() } else { (0..to).collect() } };
                for col in 0..n {
                    for row in 0..n {
                        let mut v = c[row * n + col];
                        for k in steps(row) {
                            v -= lower[row * n + k] * c[k * n + col];
                        }
                        c[row * n + col] = v / lower[row * n + row];
                    }
                }
                for row in 0..n {
                    for col in 0..n {
                        let mut v = c[row * n + col];
                        for k in steps(col) {
                            v -= lower[col * n + k] * c[row * n + k];
                        }
                        c[row * n + col] = v / lower[col * n + col];
                    }
                }
                let half = |i: usize, j: usize| 0.5 * (c[i * n + j] + c[j * n + i]);
                (0..n * n).map(|at| if at % (n + 1) == 0 { c[at] } else { half(at / n, at % n) }).collect()
            };
            let bits = |c: Vec<f64>| -> Vec<u64> { c.into_iter().map(f64::to_bits).collect() };
            let rows = bits(reduced(stiff.clone(), &lower, n));
            assert_eq!(rows, bits(alone(false)), "order {m}, {n} unknowns");
            assert_ne!(rows, bits(alone(true)), "order {m}: the comparison cannot see an order of subtraction");
        }
    }

    /// Oracle: the straight wall's waves are Bessel functions times cosines.
    /// Frequencies, wall losses, the wave on the near plane and its mean over
    /// the far end all come from the closed form in `crate::cylinder`.
    #[test]
    fn a_straight_wall_has_the_cylinders_waves() {
        let (radius, depth, top) = (0.11, 0.17, 4000.0);
        // Stations inside the wall must change nothing.
        let wall = RevolvedWall::new(vec![(0.0, radius), (0.06, radius), (depth, radius)]).unwrap();
        let exact = Cylinder { radius, depth }.modes(C, top).unwrap();
        let found = wall.modes(C, top, false).unwrap();
        assert_eq!(found.len(), exact.len());
        let gas = crate::standard_gas();
        for (a, b) in found.iter().zip(&exact) {
            assert!((a.omega / b.omega - 1.0).abs() < 1e-7, "{} against {}", a.omega, b.omega);
            assert_eq!(a.m, b.m);
            let (viscous, thermal, scale) = a.walls.terms(a.omega, &gas).unwrap();
            let want = cylinder_mode_wall_sigma_parts(b, radius, depth, &gas).unwrap();
            assert!((viscous / scale / want.0 - 1.0).abs() < 1e-4, "m {} viscous {} {}", a.m, viscous / scale, want.0);
            assert!((thermal / scale / want.1 - 1.0).abs() < 1e-4, "m {} thermal {} {}", a.m, thermal / scale, want.1);
            // Same shape on the near plane, up to one factor of either sign.
            let norm = b.lambda.sqrt();
            let shape = |r: f64| crate::radiation::bessel_j(b.m, b.alpha * r / radius) / norm;
            let sign = if a.meridian(radius, 0.0) * shape(radius) < 0.0 { -1.0 } else { 1.0 };
            for r in [0.0, 0.3 * radius, 0.71 * radius, radius] {
                assert!((sign * a.meridian(r, 0.0) - shape(r)).abs() < 1e-5, "m {} at {r}", a.m);
            }
            // Only a wave without a radial node has a mean over the end.
            let mean = if b.m == 0 && b.n == 0 { if b.p % 2 == 0 { 1.0 / norm } else { -1.0 / norm } } else { 0.0 };
            assert!((sign * a.end_mean - mean).abs() < 1e-5, "m {} n {} p {}: {}", b.m, b.n, b.p, a.end_mean);
        }
        // Where the far end is open, both leave its wall out.
        for (a, b) in wall.modes(C, top, true).unwrap().iter().zip(&exact) {
            let got = a.walls.terms(a.omega, &gas).unwrap();
            let want = wall_integrals(b, radius, depth, 1.0).unwrap().terms(b.omega, &gas).unwrap();
            for (g, w) in [(got.0 / got.2, want.0 / want.2), (got.1 / got.2, want.1 / want.2)] {
                assert!((g / w - 1.0).abs() < 1e-4, "m {} p {}: {g} against {w}", b.m, b.p);
            }
        }
    }

    /// Oracle: the waves of a rigid hemispherical bowl under a flat lid are the
    /// sphere's that are even across the lid, `j_l'(k a) = 0` with `l - m`
    /// even. Lord Rayleigh, Theory of Sound, section 331.
    #[test]
    fn a_bowl_has_the_spheres_even_waves() {
        let (radius, sides) = (0.05, 16);
        let stations = (0..=sides)
            .map(|i| {
                let angle = 0.5 * PI * f64::from(i) / f64::from(sides);
                (radius * det::sin(angle), if i == sides { 0.0 } else { radius * det::cos(angle) })
            })
            .collect();
        let wall = RevolvedWall::new(stations).unwrap();
        // The inscribed polygon is smaller than the sphere by a known share.
        let shrink = (wall.volume() / (2.0 / 3.0 * PI * radius.powi(3))).cbrt();
        let top = 4.6 * C / (2.0 * PI * radius);
        let mut found: Vec<(usize, f64)> =
            wall.modes(C, top, false).unwrap().iter().filter(|w| !w.sine).map(|w| (w.m, w.omega * radius * shrink / C)).collect();
        found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let want = [(0, 3.342_094), (0, 4.493_409), (1, 2.081_576), (1, 4.514_100), (2, 3.342_094), (3, 4.514_100)];
        assert_eq!(found.len(), want.len(), "{found:?}");
        for (a, b) in found.iter().zip(want) {
            assert!(a.0 == b.0 && (a.1 / b.1 - 1.0).abs() < 1e-3, "{a:?} against {b:?}");
        }
    }

    /// A flask whose neck narrows: the neck holds the lowest wave of the open
    /// flask down, as it does Helmholtz's resonator, and the wall that tapers
    /// evenly between the same ends does so less. The frequency is that of the
    /// stepped instrument with its film held still, so the vent, the uniform
    /// spring and the waves work together.
    #[test]
    fn an_open_flask_breathes_at_the_frequency_of_its_neck() {
        let gas = crate::standard_gas();
        let breath = |stations: Vec<(f64, f64)>| -> f64 {
            let wall = RevolvedWall::new(stations).unwrap();
            let mut ins = Instrument::new(96_000.0);
            let c = ins.gas.sound_speed;
            let spec = PlateSpec {
                radius: wall.near_radius(),
                hole: 0.0,
                grid: wall.near_radius() / 8.0,
                edge: Edge::Clamped,
                thickness: &|_| 0.05,
                rest_height: &|_| 0.0,
                young: 2e11,
                poisson: 0.3,
                density: 1e6,
                tension: 0.0,
                bending: false,
                nonlinear: Nonlinear::None,
                t60: [(0.0, 0.0); 2],
                support: None,
                muffle: None,
            };
            let lid = ins.add(Body::plate_without_surface_loss("lid", &spec).unwrap());
            let radius = wall.far_radius();
            let mut port = Port::new(radius, 0.0, [0.0, 0.0, -wall.depth()], -1.0);
            port.exterior_end_correction = 0.6133 * radius;
            port.length = port.interior_end_correction + port.exterior_end_correction;
            port.x = 1e-9;
            ins.cavities.push(Cavity { heads: vec![lid], volume: wall.volume(), port: Some(port) });
            // Sideways waves of the belly up to order 7: an opening's outside load is tabulated up to order 8.
            let belly = wall.near_radius();
            wall.attach(&mut ins, 0, 9.0 * c / (2.0 * PI * belly), false).unwrap();
            let motion: Vec<f64> = (0..96_000)
                .map(|_| {
                    ins.step(&mut []);
                    ins.cavities[0].port.as_ref().unwrap().x
                })
                .collect();
            // The plug at the mouth also rattles on the gas right behind it,
            // so the breathing is its strongest line in the low band.
            let line = |hz: f64| {
                let turn = 2.0 * PI * hz / 96_000.0;
                let (re, im) = motion.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, x)| {
                    let window = 1.0 - (2.0 * PI * i as f64 / 96_000.0).cos();
                    let (sin, cos) = (turn * i as f64).sin_cos();
                    (re + window * x * cos, im + window * x * sin)
                });
                re.hypot(im)
            };
            let best = (80..600).max_by(|a, b| line(f64::from(*a)).total_cmp(&line(f64::from(*b)))).unwrap();
            let (a, b, c) = (line(f64::from(best - 1)), line(f64::from(best)), line(f64::from(best + 1)));
            f64::from(best) + 0.5 * (a - c) / (a - 2.0 * b + c)
        };
        // The gas in the belly is the spring. The gas in the neck, in the
        // shoulder (a cone of 45 degrees, so a spherical wave between its two
        // ends) and at the mouth is the mass; all are short against the wave.
        let (belly, neck, body, shoulder, throat) = (0.05, 0.01, 0.06, 0.04, 0.05);
        let flask = breath(vec![(0.0, belly), (body, belly), (body + shoulder, neck), (body + shoulder + throat, neck)]);
        let cone_angle = 2.0 * PI * (1.0 - 0.5f64.sqrt());
        let inertance = (throat + 0.6133 * neck) / (PI * neck * neck)
            + (1.0 / neck - 1.0 / belly) * 0.5f64.sqrt() / cone_angle;
        let volume = PI * (belly * belly * body + shoulder / 3.0 * (belly * belly + belly * neck + neck * neck));
        let want = gas.sound_speed / (2.0 * PI * (volume * inertance).sqrt());
        assert!((flask / want - 1.0).abs() < 0.03, "{flask} Hz against {want} Hz");
        let cone = breath(vec![(0.0, belly), (body + shoulder + throat, neck)]);
        assert!(cone > 1.3 * flask, "{cone} Hz against {flask} Hz");
    }

    #[test]
    fn refuses_walls_it_cannot_describe() {
        for bad in [
            vec![(0.0, 0.1)],
            vec![(0.01, 0.1), (0.1, 0.1)],
            vec![(0.0, 0.1), (0.1, 0.0), (0.2, 0.1)],
            vec![(0.0, 0.1), (0.0, 0.05)],
            vec![(0.0, 0.0), (0.1, 0.1)],
            vec![(0.0, 0.1), (0.1, f64::NAN)],
        ] {
            assert!(RevolvedWall::new(bad).is_err());
        }
        let wall = RevolvedWall::new(vec![(0.0, 0.1), (0.1, 0.1)]).unwrap();
        assert!(wall.modes(C, f64::NAN, false).is_err());
        assert!(wall.modes(C, 1e6, false).is_err());
        // A flange so wide that the search for its mesh would run past the largest number.
        let flange = RevolvedWall::new(vec![(0.0, 0.05), (0.05, 60.0)]).unwrap();
        assert!(flange.modes(C, 4000.0, false).unwrap_err().contains("unknowns"));
    }
}
