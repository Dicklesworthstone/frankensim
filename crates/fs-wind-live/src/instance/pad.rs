//! Two bonded octagonal layers between distal phalanx and instrument.
//! Total Lagrangian linear tetrahedra, lumped mass, unilateral contacts.
//! Coordinates relative to the bone, z positive towards the instrument.
use super::Refusal;
use super::grip::DT;

const FAT: f64 = 0.0045;
const SKIN: f64 = 0.0015;
const HEIGHT: f64 = FAT + SKIN;
const SUB: usize = 4;
const H: f64 = DT / SUB as f64;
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
pub(super) struct Mesh {
    rest: [V; 3 * N],
    elements: Vec<Tet>,
    accel: [f64; 3 * N],
    tilt: [f64; N],
}

impl Mesh {
    pub(super) fn new() -> Self {
        let mut rest = [[0.; 3]; 3 * N];
        let mut tilt = [0.; N];
        // The perimeter is the effective contact strip. An oblique
        // landing first meets one edge of the ring (about two degrees).
        for (j, z) in [0., FAT, HEIGHT].into_iter().enumerate() {
            rest[j * N] = [0., 0., z];
            for i in 0..8 {
                let (s, c) = (i as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                rest[j * N + 1 + i] = [0.005 * c, 0.005 * s, z];
                tilt[i + 1] = 0.00018 * c;
            }
        }
        let mut elements = Vec::with_capacity(48);
        let mut mass = [0.; 3 * N];
        for layer in 0..2 {
            let (mu, lambda) = if layer == 0 {
                (7400., 18000.)
            } else {
                (29000., 55000.)
            };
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
                        mass[k] += volume * 1000. / 4.;
                    }
                }
            }
        }
        Self {
            rest,
            elements,
            accel: mass.map(|m| H * H / m),
            tilt,
        }
    }
}

pub(super) struct Pad {
    x: [V; 3 * N],
    step: [V; 3 * N],
    previous: f64,
    quiet: Option<Contact>,
    relaxed: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Contact {
    pub force: f64,
    pub gap: f64,
    pub skin: f64,
    pub fat: f64,
    pub sectors: [f64; 8],
    pub spread: f64,
}

impl Pad {
    pub(super) fn new(mesh: &Mesh) -> Self {
        Self {
            x: mesh.rest,
            step: [[0.; 3]; 3 * N],
            previous: -0.001,
            quiet: None,
            relaxed: true,
        }
    }

    pub(super) fn press(&mut self, m: &Mesh, d: f64, ring: bool) -> Result<Contact, Refusal> {
        self.advance(m, d, ring, None)
    }

    /// Deep lip support in jaw coordinates. The reed owns the contact
    /// patch. Apply its dynamic resultant as a uniform traction, and
    /// return the force carried through the tissue to the mandible.
    pub(super) fn support(&mut self, m: &Mesh, load: f64) -> Result<Contact, Refusal> {
        self.advance(m, 0., false, Some(load))
    }

    fn advance(
        &mut self,
        m: &Mesh,
        d: f64,
        ring: bool,
        load: Option<f64>,
    ) -> Result<Contact, Refusal> {
        let mut contact = Contact::default();
        if self.relaxed && d <= -0.00018 {
            self.previous = d;
            contact.gap = -d;
            return Ok(contact);
        }
        if let Some(last) = self.quiet {
            // Compare with the original equilibrium so a slow drift wakes it.
            if (self.previous - d).abs() < 1e-11 {
                return Ok(last);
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
                    return Err(Refusal::NonConvergent);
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
                let mut dx = self.step[k].map(|x| x * (1. - H * 1650.));
                add(&mut dx, force[k], m.accel[k]);
                if load.is_some() {
                    // Equal and opposite force of damping relative to the jaw.
                    contact.force -= self.step[k][2] * H * 1650. / (m.accel[k] * SUB as f64);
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
        if !moving && d <= -0.00018 && contact.force == 0. {
            *self = Self::new(m);
            self.previous = d;
            contact.gap = -d;
            return Ok(contact);
        }
        for i in 1..N {
            let u = self.x[N + i][2];
            let [x, y, z] = self.x[2 * N + i];
            contact.gap += (HEIGHT - d + m.tilt[i] - z).max(0.) / 8.;
            contact.skin += (SKIN - (z - u)) / 8.;
            contact.fat += (FAT - u) / 8.;
            contact.spread += ((x * x + y * y).sqrt() - 0.005) / 8.;
        }
        if contact.gap < 1e-14 {
            contact.gap = 0.;
        }
        if load.is_none() && !moving && (start - d).abs() < 1e-11 {
            self.quiet = Some(contact);
        }
        Ok(contact)
    }
}
