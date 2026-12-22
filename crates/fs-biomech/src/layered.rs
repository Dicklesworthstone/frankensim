//! A bonded pad meeting a plane or an annular seat, or carrying a
//! distributed load. Examples include a fingertip over a pushbutton,
//! a tool grip and a soft seal in a pressure mask. Total Lagrangian
//! tetrahedra, lumped mass, relative damping and unilateral contact.
//! Coordinates relative to the backing, z positive towards the seat.
//!
//! Study geometry and elastic coefficients are estimates. Each step is
//! four 1/24000 s substeps, no allocation. Stop between steps. Discard
//! the state on inversion. No convergence or patient-specific claim.

include!("../../../data/anatomy/human/contact_patch.rs");
/// Effective mass (kg) when velocity varies linearly from zero at the
/// backing to the face velocity. Integral of the squared profile is 1/3.
pub(crate) fn column_mass(area_m2: f64, thickness_m: f64) -> f64 {
    DENSITY * area_m2 * thickness_m / 3.
}
const HEIGHT: f64 = FAT + SKIN;
const SUB: usize = 4;
const H: f64 = 1. / 24000.;
pub const STEP_S: f64 = H * SUB as f64;
const N: usize = 9;
type V = [f64; 3];

#[inline(always)]
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline(always)]
fn add(x: &mut V, y: V, k: f64) {
    for i in 0..3 {
        x[i] += k * y[i];
    }
}

struct Tet {
    nodes: [usize; 4],
    grad: [V; 3],
    mu_v: f64,
    lambda_v: f64,
}
/// Rest geometry, mass weights and contact plane shared by identical pads.
pub struct Mesh {
    rest: [V; 3 * N],
    elements: Vec<Tet>,
    accel: [f64; 3 * N],
    tilt: [f64; N],
    relief: f64,
}

impl Mesh {
    /// Signed rise at the +x edge relative to the centre, in metres.
    pub fn new(edge_rise_m: f64) -> Self {
        assert!(edge_rise_m.is_finite());
        let mut rest = [[0.; 3]; 3 * N];
        let mut tilt = [0.; N];
        // The perimeter is the effective contact strip.
        for (j, z) in [0., FAT, HEIGHT].into_iter().enumerate() {
            rest[j * N] = [0., 0., z];
            for i in 0..8 {
                let (s, c) = (i as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                rest[j * N + 1 + i] = [RADIUS * c, RADIUS * s, z];
                tilt[i + 1] = edge_rise_m * c;
            }
        }
        let mut elements = Vec::with_capacity(48);
        let mut mass = [0.; 3 * N];
        for (layer, (mu, lambda)) in ELASTIC.into_iter().enumerate() {
            for i in 0..8 {
                let a = layer * N;
                let b = a + 1 + i;
                let c = a + 1 + (i + 1) % 8;
                for nodes in [
                    [a, b, c, c + N],
                    [a, b, b + N, c + N],
                    [a, a + N, b + N, c + N],
                ] {
                    let [x, y, z, w] = nodes.map(|k| rest[k]);
                    let (u, v, t) = (sub(y, x), sub(z, x), sub(w, x));
                    let determinant = dot(u, cross(v, t));
                    let volume = determinant.abs() / 6.;
                    let grad =
                        [cross(v, t), cross(t, u), cross(u, v)].map(|g| g.map(|x| x / determinant));
                    elements.push(Tet {
                        nodes,
                        grad,
                        mu_v: mu * volume,
                        lambda_v: lambda * volume,
                    });
                    for k in nodes {
                        mass[k] += volume * DENSITY / 4.;
                    }
                }
            }
        }
        Self {
            rest,
            elements,
            accel: mass.map(|m| H * H / m),
            tilt,
            relief: edge_rise_m.abs(),
        }
    }
}

/// One evolving pad. Use the same mesh throughout its lifetime.
pub struct Pad {
    x: [V; 3 * N],
    step: [V; 3 * N],
    previous: f64,
    quiet: Option<(bool, Contact)>,
    relaxed: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Contact {
    pub force: f64,
    pub gap: f64,
    pub skin: f64,
    pub fat: f64,
    pub sectors: [f64; 8],
    pub spread: f64,
}

impl Pad {
    pub fn new(mesh: &Mesh) -> Self {
        Self::unloaded(mesh, mesh.relief.max(0.001))
    }

    /// Resting pad with the seat clear of the entire surface. Use the
    /// same mesh throughout the life of this pad. No time elapses here.
    pub fn unloaded(mesh: &Mesh, mean_gap_m: f64) -> Self {
        assert!(mean_gap_m.is_finite() && mean_gap_m >= mesh.relief);
        Self {
            x: mesh.rest,
            step: [[0.; 3]; 3 * N],
            previous: -mean_gap_m,
            quiet: None,
            relaxed: true,
        }
    }

    /// Move the seat to depth d (m). An annular seat leaves the centre
    /// unsupported. Force is mean normal reaction (N) over the step.
    pub fn press(&mut self, m: &Mesh, d: f64, ring: bool) -> Option<Contact> {
        self.advance(m, d, ring, None)
    }

    /// Signed normal force (N), uniformly distributed over the free face.
    /// Returns the reaction carried through the tissue to the backing.
    pub fn support(&mut self, m: &Mesh, load: f64) -> Option<Contact> {
        self.advance(m, 0., false, Some(load))
    }

    /// At rest or after `press`, sample the eight material columns
    /// starting at +x. Each row gives the backing-to-interface
    /// depth, superficial thickness and clearance to the seat, along z
    /// in metres. These are the same nodes that determine the mean gap.
    pub fn perimeter(&self, m: &Mesh) -> [[f64; 3]; 8] {
        std::array::from_fn(|sector| {
            let i = sector + 1;
            let u = self.x[N + i][2];
            let z = self.x[2 * N + i][2];
            [u, z - u, (HEIGHT - self.previous + m.tilt[i] - z).max(0.)]
        })
    }

    fn advance(&mut self, m: &Mesh, d: f64, ring: bool, load: Option<f64>) -> Option<Contact> {
        if !d.is_finite() || load.is_some_and(|f| !f.is_finite()) {
            return None;
        }
        let mut contact = Contact::default();
        if load.is_none() && self.relaxed && d <= -m.relief {
            self.previous = d;
            contact.gap = -d;
            return Some(contact);
        }
        if let Some((annular, last)) = self.quiet {
            // Compare with the original equilibrium so a slow drift wakes it.
            if load.is_none() && ring == annular && (self.previous - d).abs() < 1e-11 {
                return Some(last);
            }
        }
        self.quiet = None;
        self.relaxed = false;
        let mut moving = false;
        let start = self.previous;
        self.previous = d;
        for tick in 1..=SUB {
            let mut force = [[0.; 3]; 3 * N];
            for tet in &m.elements {
                let [a, b, c, e] = tet.nodes;
                let edge = [b, c, e].map(|j| sub(self.x[j], self.x[a]));
                let mut f = [[0.; 3]; 3];
                for j in 0..3 {
                    for k in 0..3 {
                        add(&mut f[k], edge[j], tet.grad[j][k]);
                    }
                }
                // W = mu/2 (F:F - 3) - mu ln J + lambda (J - 1 - ln J).
                // dW/dF of compressible neo-Hookean energy. Columns of
                // cof(F) are also the derivatives of relative volume J.
                let cof = [cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])];
                let j = dot(f[0], cof[0]);
                if !(j > 0. && j.is_finite()) {
                    return None;
                }
                let p = (tet.lambda_v * (j - 1.) - tet.mu_v) / j;
                for k in 0..3 {
                    for t in 0..3 {
                        f[k][t] = tet.mu_v * f[k][t] + p * cof[k][t];
                    }
                }
                for (k, g) in [b, c, e].into_iter().zip(tet.grad) {
                    let mut r = [0.; 3];
                    for t in 0..3 {
                        add(&mut r, f[t], g[t]);
                    }
                    add(&mut force[k], r, -1.);
                    add(&mut force[a], r, 1.);
                }
            }
            if let Some(load) = load {
                // Eight equal triangles. The centre belongs to all eight.
                force[2 * N][2] -= load / 3.;
                for f in &mut force[2 * N + 1..] {
                    f[2] -= load / 12.;
                }
                for f in &force[..N] {
                    contact.force -= f[2] / SUB as f64;
                }
            }
            let plane = HEIGHT - start - (d - start) * tick as f64 / SUB as f64;
            for k in N..3 * N {
                let mut dx = self.step[k].map(|x| x * (1. - H * LOSS_RATE));
                add(&mut dx, force[k], m.accel[k]);
                if load.is_some() {
                    // Equal and opposite force of damping relative to the backing.
                    contact.force -= self.step[k][2] * H * LOSS_RATE / (m.accel[k] * SUB as f64);
                } else if k >= 2 * N + usize::from(ring) {
                    let i = k - 2 * N;
                    let penetration = self.x[k][2] + dx[2] - plane - m.tilt[i];
                    if penetration > 0. {
                        let reaction = penetration / (m.accel[k] * SUB as f64);
                        contact.force += reaction;
                        if i > 0 {
                            contact.sectors[i - 1] += reaction;
                        }
                        dx[2] -= penetration;
                    }
                }
                add(&mut self.x[k], dx, 1.);
                self.step[k] = dx;
                moving |= dot(dx, dx) > 1e-22;
            }
        }
        if load.is_none() && !moving && d <= -m.relief && contact.force == 0. {
            *self = Self::new(m);
            self.previous = d;
            contact.gap = -d;
            return Some(contact);
        }
        for i in 1..N {
            let u = self.x[N + i][2];
            let [x, y, z] = self.x[2 * N + i];
            contact.gap += (HEIGHT - d + m.tilt[i] - z).max(0.) / 8.;
            contact.skin += (SKIN - (z - u)) / 8.;
            contact.fat += (FAT - u) / 8.;
            contact.spread += ((x * x + y * y).sqrt() - RADIUS) / 8.;
        }
        if contact.gap < 1e-14 {
            contact.gap = 0.;
        }
        if load.is_none() && !moving && (start - d).abs() < 1e-11 {
            self.quiet = Some((ring, contact));
        }
        Some(contact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_annular_pushbutton_first_edge_and_final_seal() {
        let m = Mesh::new(0.00018);
        let mut pad = Pad::new(&m);
        let free = pad.press(&m, -0.001, true).unwrap();
        assert_eq!(free.force, 0.);
        for (i, [fat, skin, gap]) in pad.perimeter(&m).into_iter().enumerate() {
            let expected = 0.001 + 0.00018 * (i as f64 * std::f64::consts::FRAC_PI_4).cos();
            assert!((fat - FAT).abs() + (skin - SKIN).abs() + (gap - expected).abs() < 1e-15);
        }
        // A rigid seat advanced 10 µm per step first reaches the low
        // edge at -180 µm, while the opposite edge is 360 µm away.
        let mut first = None;
        for i in -99..=90 {
            let depth = i as f64 * 1e-5;
            let contact = pad.press(&m, depth, true).unwrap();
            let rim = pad.perimeter(&m);
            if first.is_none() && contact.force > 1e-8 {
                first = Some(i);
                assert!(contact.sectors[4] > 0. && rim[0][2] > 0.0003);
            }
            let gap = rim.iter().map(|s| s[2]).sum::<f64>() / 8.;
            assert!((contact.gap - gap).abs() < 1e-14);
            assert!((contact.force - contact.sectors.iter().sum::<f64>()).abs() < 1e-12);
        }
        assert_eq!(first, Some(-17));
        assert!(pad.perimeter(&m).iter().all(|s| s[2] < 1e-14));
    }

    #[test]
    fn g1_uniform_pressure_on_a_cushioned_support() {
        let m = Mesh::new(0.);
        let mut pad = Pad::new(&m);
        let mut reaction = 0.;
        for _ in 0..400 {
            reaction = pad.support(&m, 0.16).unwrap().force;
        }
        assert!((reaction - 0.16).abs() < 1e-9, "{reaction}");
    }
}
