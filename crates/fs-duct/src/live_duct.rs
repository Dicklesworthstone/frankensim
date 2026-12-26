//! Generic time-domain staggered finite-volume viscothermal branched acoustic
//! duct solver and coherent retarded-time multi-aperture exterior receiver.
//!
//! Completely device-agnostic: arbitrary axial area profile `A(x)` (e.g.
//! integrated directly from an `fs-rep-frep` 3D fluid cavity), arbitrary gas
//! properties, arbitrary count (`0..=32`) of continuous-opening side branches
//! with unconditionally A-stable 2x2 implicit Lefebvre–Scavone chimney cells,
//! optional upstream dead-end stub cavity, and configurable far-end termination.

use fs_math::det;
use std::f64::consts::{PI, TAU};

const WALL_POLES: usize = 5;
const FIR_TAPS: usize = 65;
#[path = "covered_vent.rs"]
mod covered_vent;
#[path = "feed_line.rs"]
mod feed_line;
pub use feed_line::{MatchedRestriction, StagedValve, SupplyLine, ValveStroke};
#[path = "flow_receiver.rs"]
mod flow_receiver;
pub use flow_receiver::{Capsule, FlowReceiver, ReflectionBox};
#[path = "open_end.rs"]
mod open_end;
/// Lines that carry tall waves, joined by ports that move.
#[path = "finite_line.rs"]
pub mod finite_line;
/// Flaps that open and shut on the pressure across them.
#[path = "flap_valve.rs"]
pub mod flap_valve;

/// Thermodynamic and transport properties of a compressible acoustic gas medium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasMedium {
    /// Mass density `[kg/m^3]`.
    pub density: f64,
    /// Adiabatic bulk modulus `gamma * P0` `[Pa]`.
    pub bulk_modulus: f64,
    /// Kinematic viscosity `[m^2/s]`.
    pub kinematic_viscosity: f64,
    /// Prandtl number `[-]`.
    pub prandtl: f64,
    /// Ratio of specific heats `gamma` `[-]`.
    pub gamma: f64,
}

impl GasMedium {
    /// Speed of sound `sqrt(bulk_modulus / density)` `[m/s]`.
    #[must_use]
    pub fn sound_speed(self) -> f64 {
        (self.bulk_modulus / self.density).sqrt()
    }

    /// Linearly interpolate thermodynamic properties between two axial endpoints.
    #[must_use]
    pub fn lerp(a: Self, b: Self, frac: f64) -> Self {
        let t = frac.clamp(0.0, 1.0);
        Self {
            density: a.density + t * (b.density - a.density),
            bulk_modulus: a.bulk_modulus + t * (b.bulk_modulus - a.bulk_modulus),
            kinematic_viscosity: a.kinematic_viscosity
                + t * (b.kinematic_viscosity - a.kinematic_viscosity),
            prandtl: a.prandtl + t * (b.prandtl - a.prandtl),
            gamma: a.gamma + t * (b.gamma - a.gamma),
        }
    }
}

/// Far-end acoustic termination of a duct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminationKind {
    /// Thin-walled unflanged open end (Levine–Schwinger: `delta = 0.6133 a`, `coeff = 0.25`).
    Unflanged,
    /// Infinite-baffle flanged open end (`delta = 0.8216 a`, `coeff = 0.50`).
    Flanged,
    /// Rigid closed termination (`Q_end = 0`).
    Closed,
}

/// Specification of one side-branch orifice / chimney port along a duct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SideBranchPortSpec {
    /// Axial center position from the duct inlet `[m]`.
    pub x_m: f64,
    /// Circular orifice radius `[m]`.
    pub radius_m: f64,
    /// Physical wall / chimney length `[m]`.
    pub chimney_m: f64,
    /// Local main-duct inner radius `[m]`.
    pub main_radius_m: f64,
    /// Exterior radiation resistance coefficient (`0.25` unflanged .. `0.50` baffled).
    pub radiation_coeff: f64,
}

/// Optional closed dead-end upstream stub cavity branching from the inlet junction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StubCavitySpec {
    /// Total axial length of the dead-end stub `[m]`.
    pub length_m: f64,
    /// Mean cross-sectional area of the upstream half `[m^2]`.
    pub area_near_m2: f64,
    /// Mean cross-sectional area of the closed-end half `[m^2]`.
    pub area_far_m2: f64,
}

impl StubCavitySpec {
    fn mesh(self) -> (f64, [f64; 2]) {
        let dx = (0.5 * self.length_m).max(0.002);
        (dx, [self.area_near_m2.max(2.0e-5), self.area_far_m2.max(2.0e-5)])
    }
}

/// Complete declarative specification of a generic time-domain branched duct.
#[derive(Clone, Debug)]
pub struct BranchedDuctSpec {
    /// Acoustic length from inlet node (`x = 0`) to far termination (`x = length_m`) `[m]`.
    pub length_m: f64,
    /// Number of staggered finite-volume cells along the main duct.
    pub cells: usize,
    /// Cross-sectional area sampled at every node `0..=cells` `[m^2]`.
    pub node_areas_m2: Vec<f64>,
    /// Interior gas medium at the inlet (`x = 0`).
    pub gas_inlet: GasMedium,
    /// Interior gas medium at the far end (`x = length_m`).
    pub gas_outlet: GasMedium,
    /// Exterior ambient gas medium surrounding radiation apertures.
    pub gas_exterior: GasMedium,
    /// Arbitrary list of side-branch ports along the duct (`0..=32`).
    pub side_ports: Vec<SideBranchPortSpec>,
    /// Apply Lefebvre–Scavone inner, outer, matching, and series mass corrections.
    pub corrected_branches: bool,
    /// Optional closed dead-end stub cavity connected at the inlet node.
    pub upstream_stub: Option<StubCavitySpec>,
    /// Far-end acoustic termination condition.
    pub termination: TerminationKind,
}

impl BranchedDuctSpec {
    fn node_area(&self, i: usize) -> f64 {
        self.node_areas_m2
            .get(i)
            .or_else(|| self.node_areas_m2.last())
            .copied()
            .unwrap_or(1.0e-4)
            .max(1.0e-6)
    }
}

/// Solve `quad * q * |q| + linear * q = force` exactly and stably for signed `q`.
#[inline]
#[must_use]
pub fn solve_quadratic_flow(force: f64, linear: f64, quad: f64) -> f64 {
    if quad <= 0.0 {
        return force / linear;
    }
    let abs_f = force.abs();
    let disc = (linear * linear + 4.0 * quad * abs_f).sqrt();
    let mag = (2.0 * abs_f) / (linear + disc);
    force.signum() * mag
}

/// Positive-real 5-pole diffusive quadrature of `sqrt(s)` for Kirchhoff
/// wide-tube thermoviscous wall boundary layers spanning `5 Hz .. 50 kHz`.
struct WallQuadrature {
    rate: [f64; WALL_POLES],
    weight: [f64; WALL_POLES],
    sum: f64,
}

impl WallQuadrature {
    fn new(dt: f64) -> Self {
        let mut w = Self {
            rate: [0.0; WALL_POLES],
            weight: [0.0; WALL_POLES],
            sum: 0.0,
        };
        let mut decade = 1.0;
        for j in 0..WALL_POLES {
            let pole = TAU * 5.0 * decade;
            let g = 1.0 / (1.0 + 0.5 * dt * pole);
            w.rate[j] = dt * pole * g;
            w.weight[j] = g * pole.sqrt() * det::ln(10.0) / PI;
            w.sum += w.weight[j];
            decade *= 10.0;
        }
        w
    }

    /// Five poles and weights with the least greatest error against
    /// `sqrt(s)` itself between 60 Hz and 16 kHz: 1.4 % of its magnitude,
    /// where the decade rule of [`Self::new`] errs by up to 21 % and takes
    /// a tenth too little from a tone of 250 Hz.
    fn fitted(dt: f64) -> Self {
        const LAGS: [[f64; 2]; WALL_POLES] = [
            // Hz, sqrt(rad/s)
            [17.747, 12.9201],
            [175.851, 18.6776],
            [979.782, 42.5308],
            [5459.03, 104.066],
            [54_092.3, 713.299],
        ];
        let mut w = Self {
            rate: [0.0; WALL_POLES],
            weight: [0.0; WALL_POLES],
            sum: 0.0,
        };
        for (j, [hz, weight]) in LAGS.into_iter().enumerate() {
            let pole = TAU * hz;
            let g = 1.0 / (1.0 + 0.5 * dt * pole);
            w.rate[j] = dt * pole * g;
            w.weight[j] = g * weight;
            w.sum += w.weight[j];
        }
        w
    }
}

struct StorageCell {
    y: f64,
    gain: f64,
    drag: f64,
    memories: [f64; WALL_POLES],
}

impl StorageCell {
    fn new(size: f64, factor: f64, wall: &WallQuadrature, dt: f64) -> Self {
        let scale = dt / (1.0 + 0.5 * dt * factor * wall.sum);
        Self {
            y: 0.0,
            gain: scale / size,
            drag: factor * scale,
            memories: [0.0; WALL_POLES],
        }
    }

    #[inline(always)]
    fn loss(&self, wall: &WallQuadrature) -> f64 {
        let y = self.y;
        let m = &self.memories;
        let w = &wall.weight;
        let sum = w[0] * (m[0] - y)
            + w[1] * (m[1] - y)
            + w[2] * (m[2] - y)
            + w[3] * (m[3] - y)
            + w[4] * (m[4] - y);
        self.drag * sum
    }

    #[inline(always)]
    fn advance(&mut self, dy: f64, wall: &WallQuadrature) {
        let mid = self.y + 0.5 * dy;
        let m = &mut self.memories;
        let r = &wall.rate;
        m[0] += r[0] * (mid - m[0]);
        m[1] += r[1] * (mid - m[1]);
        m[2] += r[2] * (mid - m[2]);
        m[3] += r[3] * (mid - m[3]);
        m[4] += r[4] * (mid - m[4]);
        self.y += dy;
    }

    #[inline(always)]
    fn step_forced(&mut self, forcing: f64, wall: &WallQuadrature) {
        let y = self.y;
        let m = &mut self.memories;
        let w = &wall.weight;
        let r = &wall.rate;
        let m0 = m[0];
        let m1 = m[1];
        let m2 = m[2];
        let m3 = m[3];
        let m4 = m[4];
        let sum = w[0] * (m0 - y)
            + w[1] * (m1 - y)
            + w[2] * (m2 - y)
            + w[3] * (m3 - y)
            + w[4] * (m4 - y);
        let dy = self.gain * forcing + self.drag * sum;
        let mid = y + 0.5 * dy;
        m[0] = m0 + r[0] * (mid - m0);
        m[1] = m1 + r[1] * (mid - m1);
        m[2] = m2 + r[2] * (mid - m2);
        m[3] = m3 + r[3] * (mid - m3);
        m[4] = m4 + r[4] * (mid - m4);
        self.y = y + dy;
    }
}

/// Low-`ka` parallel-RL compact aperture radiation load.
#[derive(Clone, Copy, Debug)]
pub struct RadiationRim {
    /// Inertance update factor `dt * A / (rho * end_correction)`.
    pub mass_step: f64,
    /// Radiation resistance `[Pa*s/m^3]`.
    pub resistance: f64,
    /// Inertive shunt branch volume flow `[m^3/s]`.
    pub flow: f64,
}

impl RadiationRim {
    /// Construct a low-`ka` radiation load matching `Im(Z/Zc) = end*k` and `Re(Z/Zc) = coeff*(kr)^2`.
    #[must_use]
    pub fn new(radius_m: f64, end_correction_m: f64, coeff: f64, exterior: GasMedium, dt: f64) -> Self {
        let area = PI * radius_m * radius_m;
        let ratio = end_correction_m / radius_m;
        Self {
            mass_step: dt * area / (exterior.density * end_correction_m),
            resistance: exterior.sound_speed() * exterior.density / area * (ratio * ratio) / coeff,
            flow: 0.0,
        }
    }

    /// Effective discrete one-step parallel impedance `[Pa*s/m^3]`.
    #[inline]
    #[must_use]
    pub fn step_impedance(&self) -> f64 {
        self.resistance / (1.0 + 0.5 * self.mass_step * self.resistance)
    }
}

/// Optional geometry of a disk above a circular side outlet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VentCover {
    /// Outer radius of the moving disk [m].
    pub radius_m: f64,
    /// Radial width of the fixed annular land [m].
    pub rim_width_m: f64,
}

struct CoverLoad {
    geometry: VentCover,
    free_length: f64,
    last: f64,
    extra: f64,
}

struct SideBranchCell {
    node: usize,
    fraction: f64,
    incoming: f64,
    pressure: f64,
    out: f64,
    mass: f64,
    neck: f64,
    radius: f64,
    exterior_per_m: f64,
    cover: Option<CoverLoad>,
    compress: f64,
    aperture_loss: f64,
    inner_drag: f64,
    rim: RadiationRim,
    impedance: f64,
}

impl SideBranchCell {
    fn new(
        spec: SideBranchPortSpec,
        gas_int: GasMedium,
        gas_ext: GasMedium,
        dx: f64,
        dt: f64,
        corrected: bool,
        series: &mut [f64],
    ) -> Self {
        let (b, t, a) = (spec.radius_m, spec.chimney_m, spec.main_radius_m);
        let area = PI * b * b;
        let pos = spec.x_m / dx;
        let max_node = series.len().saturating_sub(2).max(1);
        let node = (pos.floor() as usize).clamp(1, max_node);
        let frac = (pos - node as f64).clamp(0.0, 1.0);
        let d = b / a;
        let d2 = d * d;
        let d3 = d2 * d;

        let (matching, inner, end) = if corrected {
            // Lefebvre & Scavone (2012) JASA 131(5), Eqs. 8, 11, 31, 34.
            let series_m = (-0.12 - 0.17 * det::tanh(2.4 * t / b)) * b * d2;
            let correction = gas_int.density * series_m / (PI * a * a);
            for (idx, weight) in [
                (node - 1, 0.5 * (1.0 - frac)),
                (node, 0.5),
                (node + 1, 0.5 * frac),
            ] {
                if idx < series.len() {
                    series[idx] += correction * weight;
                }
            }
            let tm = b * d * (1.0 + 0.207 * d3) / 8.0;
            let ti = b * (0.822
                + d * (-0.095 + d * (-1.566 + d * (2.138 + d * (-1.64 + d * 0.502)))));
            let tr = b * (0.822 - 0.47 * (b / (a + t)).powf(0.8));
            (tm, ti, tr)
        } else {
            (0.0, 0.0, 0.8216 * b)
        };

        let length = (t + matching).max(0.0002);
        let rim = RadiationRim::new(b, end, spec.radiation_coeff, gas_ext, dt);
        let impedance = rim.step_impedance();
        let mass = dt * area / (gas_int.density * (0.5 * length + inner));

        Self {
            node,
            fraction: frac,
            incoming: 0.0,
            pressure: 0.0,
            out: 0.0,
            mass,
            neck: gas_int.density * 0.5 * length / (dt * area),
            radius: b,
            exterior_per_m: gas_ext.density / (dt * area),
            cover: None,
            compress: dt * gas_int.bulk_modulus / (area * length),
            aperture_loss: 0.5 * 2.69 * gas_int.density / (area * area),
            inner_drag: 8.0 * gas_int.kinematic_viscosity * gas_int.density * length / (b * b * area),
            rim,
            impedance,
        }
    }

    // An area fraction F represents an equivalent annular curtain
    // 2πbh = Fπb². It saturates at h = b/2. Retain the free radiation
    // boundary there and add only the excess inertia below that height.
    fn outlet_inertia(&mut self, opening: f64) -> f64 {
        let Some(c) = &mut self.cover else {
            return self.neck;
        };
        if c.last != opening {
            let length = covered_vent::added_length(
                self.radius,
                0.5 * self.radius * opening,
                c.geometry.radius_m,
                c.geometry.rim_width_m,
            );
            let next = self.exterior_per_m * (length - c.free_length).max(0.);
            covered_vent::entrain(&mut self.out, self.neck, c.extra, next);
            c.extra = next;
            c.last = opening;
        }
        self.neck + c.extra
    }

    #[inline]
    fn step(&mut self, p_duct: f64, opening: f64, walls: Option<&mut (BoundaryMode, BoundaryMode)>) {
        // Unconditionally A-stable simultaneous 2x2 trapezoidal T-cell solve.
        let two_l_in = 2.0 / self.mass;
        let z_in = two_l_in + self.inner_drag;
        let q_in_0 = (two_l_in * self.incoming + p_duct) / z_in;

        let half_c = 0.5 * self.compress;
        // The two moving surfaces draw volume from the same storage cell.
        // Eliminate both velocities before solving the nonlinear outlet.
        let covered = 1.0 - opening.clamp(0.0, 1.0);
        let (bias, slope) = walls.as_deref().map_or((0.0, 0.0), |(ring, cover)| {
            let (a, b) = ring.pressure_load(1.0);
            let (c, d) = cover.pressure_load(covered);
            (a + c, b + d)
        });
        let alpha = 1.0 / (1.0 + half_c / z_in + slope);
        let p_th = alpha * (self.pressure + half_c * q_in_0 - bias);
        let z_th = alpha * half_c;

        let q_out_mid = if opening > 1e-4 {
            let neck = self.outlet_inertia(opening);
            let force = 2.0 * neck * self.out + p_th + self.impedance * self.rim.flow;
            let mean = solve_quadratic_flow(
                force,
                2.0 * neck + z_th + self.impedance,
                self.aperture_loss / (opening * opening),
            );
            self.rim.flow += self.rim.mass_step * self.impedance * (mean - self.rim.flow);
            self.out = 2.0 * mean - self.out;
            mean
        } else {
            self.out = 0.0;
            self.rim.flow = 0.0;
            0.0
        };

        let p_mid = p_th - z_th * q_out_mid;
        let q_in_mid = q_in_0 - p_mid / z_in;
        self.incoming = 2.0 * q_in_mid - self.incoming;
        self.pressure += self.compress * (q_in_mid - q_out_mid);
        if let Some((ring, cover)) = walls {
            self.pressure -= 2.0 * (bias + slope * p_mid);
            ring.finish(p_mid, 1.0);
            cover.finish(p_mid, covered);
        }
    }
}

struct StubCavity {
    nodes: [StorageCell; 2],
    edges: [StorageCell; 2],
}

impl StubCavity {
    fn new(spec: StubCavitySpec, gas: GasMedium, dt: f64, wall: &WallQuadrature) -> Self {
        let (dx, areas) = spec.mesh();
        let nodes = std::array::from_fn(|i| {
            let a = areas[i];
            let r = (a / PI).sqrt();
            let visc = 2.0 * gas.kinematic_viscosity.sqrt() / r;
            let therm = visc * (gas.gamma - 1.0) / gas.prandtl.sqrt();
            StorageCell::new(a * dx / gas.bulk_modulus, therm, wall, dt)
        });
        let edges = std::array::from_fn(|i| {
            let a = if i == 0 {
                areas[0]
            } else {
                0.5 * (areas[0] + areas[1])
            };
            let r = (a / PI).sqrt();
            let visc = 2.0 * gas.kinematic_viscosity.sqrt() / r;
            StorageCell::new(gas.density * dx / a, visc, wall, dt)
        });
        Self { nodes, edges }
    }

    #[inline]
    fn step(
        &mut self,
        p_junction: f64,
        wall: &WallQuadrature,
        mut surfaces: Option<&mut ([BoundaryMode; 2], BoundaryMode)>,
    ) -> f64 {
        let mut p_up = p_junction;
        for i in 0..2 {
            let dq = self.edges[i].gain * (p_up - self.nodes[i].y) + self.edges[i].loss(wall);
            self.edges[i].advance(dq, wall);
            p_up = self.nodes[i].y;
        }
        for i in 0..2 {
            let q_in = self.edges[i].y;
            let q_out = if i == 0 { self.edges[1].y } else { 0.0 };
            let mut dp = self.nodes[i].gain * (q_in - q_out) + self.nodes[i].loss(wall);
            if let Some((rings, end)) = surfaces.as_deref_mut() {
                let (mut bias, mut slope) = rings[i].pressure_load(1.0);
                if i == 1 {
                    let (a, b) = end.pressure_load(1.0);
                    bias += a;
                    slope += b;
                }
                // Wall memory has already divided the free increment by
                // 1 + dt * factor * sum / 2. Apply the same inverse to
                // the volume swept by the side and end of the pocket.
                let scale = 1.0 - 0.5 * self.nodes[i].drag * wall.sum;
                let old = self.nodes[i].y;
                dp = (dp - 2.0 * scale * (bias + slope * old)) / (1.0 + scale * slope);
                let mid = old + 0.5 * dp;
                rings[i].finish(mid, 1.0);
                if i == 1 {
                    end.finish(mid, 1.0);
                }
            }
            self.nodes[i].advance(dp, wall);
        }
        self.edges[0].y
    }
}

/// One isotropic sheet stock for a duct, its blind end and its port covers.
/// Plane stress in the open-ended cylindrical strips. The loss factor
/// specifies viscous damping at each strip's own breathing resonance.
#[derive(Clone, Copy, Debug)]
pub struct ElasticSheet {
    /// Volume density in kg/m³.
    pub density: f64,
    /// Young's modulus in Pa.
    pub young: f64,
    /// Poisson ratio.
    pub poisson: f64,
    /// Inverse modal Q.
    pub loss: f64,
    /// Wall and cover gauge in metres.
    pub thickness: f64,
}

// Small-signal counterpart of nonlinear/bore/shell.rs. Split the local
// pressure/volume exchange from gas transport. Solve both sides of that
// exchange at the SAME midpoint. With exposed fraction a,
//    v' m = a p - k x - c v,   p' = -g a v,   x' = v.
// m, k, c are per unit moving area. g = bulk modulus * area / gas volume.
// Delta( (p²/g + m v² + k x²)/2 ) = -dt c v_mid², even as a changes.
struct BoundaryMode {
    x: f64,
    v: f64,
    inertia: f64,
    stiffness: f64,
    impedance: f64,
    coupling: f64,
    dt: f64,
    full_admittance: f64,
}

impl BoundaryMode {
    fn new(sheet: ElasticSheet, r: f64, g: f64, dt: f64, plate: bool) -> Self {
        let t = sheet.thickness;
        let mut m = sheet.density * t;
        let k = if plate {
            // Clamped circular plate, mean displacement coordinate.
            // Shape 3(1-rho²)² has mean 1 and mean square 9/5.
            m *= 1.8;
            let rigidity = sheet.young * t.powi(3) / (12.0 * (1.0 - sheet.poisson.powi(2)));
            192.0 * rigidity / r.powi(4)
        } else {
            sheet.young * t / (r * r)
        };
        let inertia = 2.0 * m / dt;
        let impedance = inertia + sheet.loss * (m * k).sqrt() + 0.5 * dt * k;
        Self {
            x: 0.0,
            v: 0.0,
            inertia,
            stiffness: k,
            impedance,
            coupling: g,
            dt,
            full_admittance: (impedance + 0.5 * dt * g).recip(),
        }
    }

    // Half of the pressure drop due to the swept volume is affine in
    // the common pressure midpoint. Exposure acts on both force and flow.
    #[inline]
    fn pressure_load(&self, fraction: f64) -> (f64, f64) {
        let gain = 0.5 * self.dt * self.coupling * fraction / self.impedance;
        (gain * (self.inertia * self.v - self.stiffness * self.x), gain * fraction)
    }

    #[inline]
    fn finish(&mut self, pressure_mid: f64, fraction: f64) {
        let mid = (self.inertia * self.v - self.stiffness * self.x + fraction * pressure_mid)
            / self.impedance;
        self.v = 2.0 * mid - self.v;
        self.x += self.dt * mid;
    }

    #[inline]
    fn exchange(&mut self, p: &mut f64, fraction: f64) {
        let admittance = if fraction == 1.0 {
            self.full_admittance
        } else {
            (self.impedance + 0.5 * self.dt * self.coupling * fraction.powi(2)).recip()
        };
        let mid = (self.inertia * self.v + fraction * *p - self.stiffness * self.x) * admittance;
        self.v = 2.0 * mid - self.v;
        self.x += self.dt * mid;
        *p -= self.coupling * fraction * (self.dt * mid);
    }
}

struct Boundaries {
    tube: Vec<BoundaryMode>,
    sides: Vec<(BoundaryMode, BoundaryMode)>,
    stub: Option<([BoundaryMode; 2], BoundaryMode)>,
    // In the unsplit scheme, (moving area / impedance, history pressure).
    simultaneous: Vec<(f64, f64)>,
}

#[cfg(test)]
mod sheet_tests {
    use super::*;

    fn vented_line() -> BranchedDuctSpec {
        let gas = GasMedium {
            density: 1.2,
            bulk_modulus: 141_855.,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        BranchedDuctSpec {
            length_m: 0.4,
            cells: 32,
            node_areas_m2: vec![PI * 0.02_f64.powi(2); 33],
            gas_inlet: gas,
            gas_outlet: gas,
            gas_exterior: gas,
            termination: TerminationKind::Closed,
            side_ports: vec![SideBranchPortSpec {
                x_m: 0.2,
                radius_m: 0.003,
                chimney_m: 0.006,
                main_radius_m: 0.02,
                radiation_coeff: 0.25,
            }],
            corrected_branches: false,
            upstream_stub: None,
        }
    }

    #[test]
    fn g1_valve_pulse_load_and_momentum() {
        let spec = vented_line();
        let gas = spec.gas_inlet;
        let dt = 1. / 96_000.;
        let mut duct = BranchedDuct::new(&spec, dt);
        let mut bare = BranchedDuct::new(&spec, dt);
        let disk = VentCover {
            radius_m: 0.0075,
            rim_width_m: 0.0006,
        };
        assert!(
            duct.set_vent_covers(VentCover {
                radius_m: 0.003,
                ..disk
            })
            .is_err()
        );
        duct.set_vent_covers(disk).unwrap();
        for i in 0..120 {
            let q = if i < 10 { -1.0e-5 } else { 0. };
            assert_eq!(duct.step(&[1.], |_, _| q), bare.step(&[1.], |_, _| q));
            assert_eq!(duct.port_flow(0), bare.port_flow(0));
        }
        let port = &mut duct.branches[0];
        let initial = port.out;
        assert!(initial.abs() > 0.);
        let loaded = port.outlet_inertia(0.25);
        // Eq. 48 at h/b = 1/8 and 1/2, w/b = 1/5 and disk/b = 5/2.
        let excess = 0.003_913_462_313_357_709 - 0.001_254_231_097_341_353;
        let expected = gas.density * (0.003 + excess) / (dt * PI * 0.003_f64.powi(2));
        assert!((loaded / expected - 1.).abs() < 1e-13);
        assert!((port.out * loaded / (initial * port.neck) - 1.).abs() < 1e-13);
        let entrained = port.out;
        assert!(entrained.abs() < initial.abs());
        assert_eq!(port.outlet_inertia(1.), port.neck);
        assert_eq!(port.out, entrained);
        port.step(3., 0., None);
        assert_eq!(port.out, 0.);
        assert_eq!(port.rim.flow, 0.);
    }

    #[test]
    fn g0_vent_and_blind_pocket_balance_local_swept_volume_and_work() {
        let mut spec = vented_line();
        let dt = 1.0 / 96_000.0;
        let sheet = ElasticSheet {
            density: 1200., young: 2e9, poisson: 0.35, thickness: 0.0002, loss: 0.02,
        };
        let pocket = StubCavitySpec {
            length_m: 0.06, area_near_m2: 0.0002, area_far_m2: 0.00045,
        };
        spec.upstream_stub = Some(pocket);
        let vent = spec.side_ports[0];
        for opening in [0., 0.4, 1.] {
            let mut duct = BranchedDuct::elastic_midpoint(&spec, dt, sheet).unwrap();
            duct.branches[0].pressure = 60.;
            let stub = duct.stub.as_mut().unwrap();
            stub.nodes[1].y = 90.;
            let loss = stub.nodes[1].loss(&duct.wall);
            duct.step(&[opening], |_, _| 0.);
            let boundary = duct.elastic.as_ref().unwrap();
            let (ring, cover) = &boundary.sides[0];
            let branch = &duct.branches[0];
            let a = PI * vent.radius_m.powi(2);
            let swept = 2. * PI * vent.radius_m * vent.chimney_m * ring.x
                + (1. - opening) * a * cover.x;
            let net = 0.5 * (branch.incoming - branch.out) - swept / dt;
            assert!((branch.pressure - 60. - branch.compress * net).abs() < 1e-12);
            let check_work = |mode: &BoundaryMode, p: f64, mass_factor: f64| {
                let m = mass_factor * sheet.density * sheet.thickness;
                let k = mode.stiffness;
                let heat = sheet.loss * (m * k).sqrt() * mode.x.powi(2) / dt;
                let energy = 0.5 * (m * mode.v.powi(2) + k * mode.x.powi(2));
                assert!((energy + heat - p * mode.x).abs() <= 1e-12 * energy);
            };
            let mid = 0.5 * (branch.pressure + 60.);
            assert!(ring.x > 0.);
            assert_eq!(cover.x > 0., opening < 1.);
            check_work(ring, mid, 1.);
            check_work(cover, (1. - opening) * mid, 1.8);
            let (rings, end) = boundary.stub.as_ref().unwrap();
            let stub = duct.stub.as_ref().unwrap();
            let far = &stub.nodes[1];
            let area = pocket.area_far_m2;
            let swept = (PI * area).sqrt() * pocket.length_m * rings[1].x + area * end.x;
            let inflow = stub.edges[1].y;
            assert!((far.y - 90. - loss - far.gain * (inflow - swept / dt)).abs() < 1e-12);
            assert!(end.x > 0. && rings[1].x > 0.);
            check_work(&rings[1], 0.5 * (90. + far.y), 1.);
            check_work(end, 0.5 * (90. + far.y), 1.8);

            // On the next step the axial cell has both a moving wall
            // history and a branch flow. Neither may overwrite the other.
            let i = branch.node;
            let p = duct.nodes[i].y;
            let loss = duct.nodes[i].loss(&duct.wall);
            let x = boundary.tube[i].x;
            let gas = spec.gas_inlet;
            let dx = spec.length_m / spec.cells as f64;
            let area = 2. * PI * vent.main_radius_m * dx;
            let thermal = 2. * (gas.kinematic_viscosity / gas.prandtl).sqrt()
                * (gas.gamma - 1.) / vent.main_radius_m;
            let gain = gas.bulk_modulus * dt
                / (spec.node_areas_m2[i] * dx * (1. + 0.5 * dt * thermal * duct.wall.sum));
            let free_loss = loss * gain / duct.nodes[i].gain;
            duct.step(&[opening], |_, _| 0.);
            let wall_flow = area * (duct.radial_displacement(i).unwrap() - x) / dt;
            let q = duct.edges[i - 1].y - duct.edges[i].y - duct.branches[0].incoming - wall_flow;
            assert!((duct.nodes[i].y - p - free_loss - gain * q).abs() < 1e-12);
            for _ in 0..9600 {
                assert!(duct.step(&[opening], |_, _| 0.).abs() <= 90.);
            }
        }
        spec.upstream_stub.as_mut().unwrap().length_m = 0.003;
        assert!(BranchedDuct::elastic_midpoint(&spec, dt, sheet).is_err());
    }

    #[test]
    fn g3_wide_unbranched_tube_does_not_self_excite_after_release() {
        let gas = GasMedium {
            density: 1.204,
            bulk_modulus: 141_855.0,
            kinematic_viscosity: 1.5e-5,
            prandtl: 0.71,
            gamma: 1.4,
        };
        let spec = BranchedDuctSpec {
            length_m: 0.403,
            cells: 48,
            node_areas_m2: vec![PI * 0.0315_f64.powi(2); 49],
            gas_inlet: gas,
            gas_outlet: gas,
            gas_exterior: gas,
            termination: TerminationKind::Unflanged,
            side_ports: vec![],
            corrected_branches: true,
            upstream_stub: None,
        };
        let sheet = ElasticSheet {
            density: 7300.0,
            young: 50e9,
            poisson: 0.36,
            thickness: 0.000707,
            loss: 0.001,
        };
        let mut bore = BranchedDuct::elastic_midpoint(&spec, 1.0 / 96_000.0, sheet).unwrap();
        bore.step(&[], |_, _| -1.0e-4);
        let impulse = bore.pressure(0);
        assert!(impulse > 0.0 && bore.radial_displacement(0).unwrap() > 0.0);
        for step in 0..96_000 {
            let p = bore.step(&[], |_, _| 0.0);
            assert!(p.abs() <= impulse);
            if step > 90_000 {
                assert!(p.abs() < 0.01 * impulse);
            }
        }
    }

    #[test]
    fn g0_variable_coverage_exchanges_work_and_only_damping_removes_it() {
        let sheet = ElasticSheet {
            density: 13600.0,
            young: 80e9,
            poisson: 0.35,
            loss: 0.001,
            thickness: 0.0004,
        };
        let dt = 1.0 / 192000.0;
        for plate in [false, true] {
            let g = 3e7;
            let mut mode = BoundaryMode::new(sheet, 0.007, g, dt, plate);
            let m = sheet.density * sheet.thickness * if plate { 1.8 } else { 1.0 };
            let k = mode.stiffness;
            let mut pressure = 250.0;
            let start = 0.5 * pressure * pressure / g;
            let mut heat = 0.0;
            for i in 0..1000 {
                let old = mode.v;
                mode.exchange(&mut pressure, (i % 17) as f64 / 16.0);
                heat += sheet.loss * (k * m).sqrt() * dt * (0.5 * (old + mode.v)).powi(2);
            }
            let end = 0.5 * (pressure * pressure / g + k * mode.x.powi(2) + m * mode.v.powi(2));
            assert!(heat > 0.0 && (start - end - heat).abs() < 1e-12 * start);
        }
    }
}

/// Generic real-time finite-volume viscothermal branched acoustic duct.
pub struct BranchedDuct {
    elastic: Option<Boundaries>,
    nodes: Vec<StorageCell>,
    edges: Vec<StorageCell>,
    shunt: Vec<f64>,
    branches: Vec<SideBranchCell>,
    stub: Option<StubCavity>,
    wall: WallQuadrature,
    termination: TerminationKind,
    end_rim: RadiationRim,
    end_flow: f64,
    inlet_area: f64,
}

impl BranchedDuct {
    /// Add an air load on the side outlets. Each opening is an
    /// independent curtain area divided by its own port area.
    ///
    /// # Errors
    /// Requires a disk larger than every outlet and a nonnegative rim width.
    pub fn set_vent_covers(&mut self, cover: VentCover) -> Result<(), &'static str> {
        if !cover.radius_m.is_finite()
            || cover.radius_m <= 0.
            || !cover.rim_width_m.is_finite()
            || cover.rim_width_m < 0.
            || self.branches.iter().any(|p| p.radius >= cover.radius_m)
        {
            return Err("invalid vent cover radius or rim width");
        }
        for port in &mut self.branches {
            port.cover = Some(CoverLoad {
                geometry: cover,
                free_length: covered_vent::added_length(
                    port.radius,
                    0.5 * port.radius,
                    cover.radius_m,
                    cover.rim_width_m,
                ),
                last: 1.,
                extra: 0.,
            });
        }
        Ok(())
    }

    /// Bind radial shell modes to the live gas storage nodes and flexural
    /// modes to the covered portions of the side ports and blind stub end.
    /// No axial bending, joint compliance, key dynamics or shell radiation.
    ///
    /// # Errors
    /// Rejects nonphysical sheet constants and inconsistent acoustic geometry.
    pub fn elastic(
        spec: &BranchedDuctSpec,
        dt: f64,
        sheet: ElasticSheet,
    ) -> Result<Self, &'static str> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let valid_gas = |gas: GasMedium| {
            positive(gas.density)
                && positive(gas.bulk_modulus)
                && positive(gas.prandtl)
                && gas.gamma.is_finite()
                && gas.gamma >= 1.0
                && gas.kinematic_viscosity.is_finite()
                && gas.kinematic_viscosity >= 0.0
        };
        if ![
            sheet.density,
            sheet.young,
            sheet.thickness,
            dt,
            spec.length_m,
        ]
        .into_iter()
        .all(positive)
            || !valid_gas(spec.gas_inlet)
            || !valid_gas(spec.gas_outlet)
            || !positive(spec.gas_exterior.density)
            || !positive(spec.gas_exterior.bulk_modulus)
            || !(sheet.poisson > -1.0 && sheet.poisson < 0.5)
            || !(0.0..=1.0).contains(&sheet.loss)
            || spec.cells < 8
            || spec.node_areas_m2.len().checked_sub(1) != Some(spec.cells)
            || spec
                .node_areas_m2
                .iter()
                .any(|&a| !positive(a) || a < 1.0e-6)
            || spec.side_ports.len() > 32
            || spec.side_ports.iter().any(|p| {
                !(0.0..=spec.length_m).contains(&p.x_m)
                    || !positive(p.radius_m)
                    || !positive(p.chimney_m)
                    || !positive(p.radiation_coeff)
                    || (spec.corrected_branches && !positive(p.main_radius_m))
            })
            || spec.upstream_stub.is_some_and(|s| {
                ![s.length_m, s.area_near_m2, s.area_far_m2]
                    .into_iter()
                    .all(positive)
            })
        {
            return Err("invalid elastic duct or sheet");
        }
        let mut duct = Self::new(spec, dt);
        let ring = |a: f64, bulk: f64| {
            let r = (a / PI).sqrt();
            BoundaryMode::new(sheet, r, 2.0 * bulk / r, dt, false)
        };
        let tube = spec
            .node_areas_m2
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let gas = GasMedium::lerp(
                    spec.gas_inlet,
                    spec.gas_outlet,
                    i as f64 / spec.cells as f64,
                );
                ring(a, gas.bulk_modulus)
            })
            .collect();
        let sides = spec
            .side_ports
            .iter()
            .zip(&duct.branches)
            .map(|(port, branch)| {
                let r = port.radius_m;
                let area = PI * r * r;
                // The branch capacitance includes the acoustic matching volume.
                let g = branch.compress * area / dt;
                (
                    BoundaryMode::new(sheet, r, g * 2.0 * port.chimney_m / r, dt, false),
                    BoundaryMode::new(sheet, r, g, dt, true),
                )
            })
            .collect();
        let stub = spec.upstream_stub.map(|s| {
            let bulk = spec.gas_inlet.bulk_modulus;
            let a = s.area_far_m2.max(2.0e-5);
            (
                [ring(s.area_near_m2.max(2.0e-5), bulk), ring(a, bulk)],
                BoundaryMode::new(
                    sheet,
                    (a / PI).sqrt(),
                    bulk / (0.5 * s.length_m).max(0.002),
                    dt,
                    true,
                ),
            )
        });
        duct.elastic = Some(Boundaries { tube, sides, stub, simultaneous: Vec::new() });
        Ok(duct)
    }

    /// Couple each gas storage update, including the two terminal half
    /// volumes, to its radial strip at the same pressure midpoint. This
    /// avoids a split-step instability when a longitudinal mode of a
    /// wide duct approaches the breathing frequency. The axial wave
    /// still obeys the staggered grid's Courant limit.
    ///
    /// Side-port barrels and exposed covers share their local gas pressure.
    /// Both pocket cells share pressure with their own walls, including
    /// the end plate of the last cell. Axial transport stays staggered.
    ///
    /// # Errors
    /// Rejects invalid elastic inputs or an unresolved blind pocket.
    pub fn elastic_midpoint(
        spec: &BranchedDuctSpec,
        dt: f64,
        sheet: ElasticSheet,
    ) -> Result<Self, &'static str> {
        if spec.upstream_stub.is_some_and(|s| {
            spec.gas_inlet.sound_speed() * dt >= (0.5 * s.length_m).max(0.002)
        })
        {
            return Err("unresolved axial step in blind pocket");
        }
        let mut duct = Self::elastic(spec, dt, sheet)?;
        let dx = spec.length_m / spec.cells as f64;
        let modes = duct.elastic.as_mut().ok_or("missing shell")?;
        for (i, (node, mode)) in duct.nodes.iter_mut().zip(&mut modes.tube).enumerate() {
            let span = if i == 0 || i == spec.cells { 0.5 * dx } else { dx };
            let area = 2.0 * (PI * spec.node_areas_m2[i]).sqrt() * span;
            // v_mid = (p_old + 0.5 dp + 2m v_old/dt - k x_old) / Z.
            // Eliminate the term in dp from the storage equation once,
            // including the wall-memory contribution. The same effective
            // gain then reaches both the exciter and radiation solves.
            mode.full_admittance = mode.impedance.recip();
            let y = area * mode.full_admittance;
            let scale = (1.0 + 0.5 * node.gain * y).recip();
            node.gain *= scale;
            node.drag *= scale;
            modes.simultaneous.push((y, 0.0));
        }
        Ok(duct)
    }

    /// Signed radial displacement at a main tube node, in metres.
    #[must_use]
    pub fn radial_displacement(&self, node: usize) -> Option<f64> {
        self.elastic.as_ref()?.tube.get(node).map(|m| m.x)
    }

    /// Signed mean flexure of a side port cover, in metres.
    #[must_use]
    pub fn cover_displacement(&self, port: usize) -> Option<f64> {
        self.elastic.as_ref()?.sides.get(port).map(|(_, m)| m.x)
    }

    /// Construct a branched duct from a generic declarative [`BranchedDuctSpec`].
    #[must_use]
    pub fn new(spec: &BranchedDuctSpec, dt: f64) -> Self {
        let cells = spec.cells.max(8);
        let dx = spec.length_m / cells as f64;
        let wall = WallQuadrature::new(dt);

        let area_at = |i| spec.node_area(i);

        let mut edge_inertance = vec![0.0; cells];
        let mut edge_viscous = vec![0.0; cells];
        for i in 0..cells {
            let frac = (i as f64 + 0.5) / cells as f64;
            let area = 0.5 * (area_at(i) + area_at(i + 1));
            let r = (area / PI).sqrt();
            let gas = GasMedium::lerp(spec.gas_inlet, spec.gas_outlet, frac);
            edge_inertance[i] = gas.density * dx / area;
            edge_viscous[i] = 2.0 * gas.kinematic_viscosity.sqrt() / r;
        }

        let branches: Vec<SideBranchCell> = spec
            .side_ports
            .iter()
            .map(|&p| {
                let gas_int = GasMedium::lerp(spec.gas_inlet, spec.gas_outlet, p.x_m / spec.length_m);
                SideBranchCell::new(
                    p,
                    gas_int,
                    spec.gas_exterior,
                    dx,
                    dt,
                    spec.corrected_branches,
                    &mut edge_inertance,
                )
            })
            .collect();

        let mut nodes = Vec::with_capacity(cells + 1);
        for i in 0..=cells {
            let frac = i as f64 / cells as f64;
            let area = area_at(i);
            let r = (area / PI).sqrt();
            let gas = GasMedium::lerp(spec.gas_inlet, spec.gas_outlet, frac);
            let span = if i == 0 || i == cells { 0.5 * dx } else { dx };
            let visc = 2.0 * gas.kinematic_viscosity.sqrt() / r;
            let therm = visc * (gas.gamma - 1.0) / gas.prandtl.sqrt();
            nodes.push(StorageCell::new(area * span / gas.bulk_modulus, therm, &wall, dt));
        }

        let mut edges = Vec::with_capacity(cells);
        for i in 0..cells {
            edges.push(StorageCell::new(edge_inertance[i], edge_viscous[i], &wall, dt));
        }

        let end_r = (area_at(cells) / PI).sqrt();
        let (end_corr, end_coeff) = match spec.termination {
            TerminationKind::Unflanged => (0.6133 * end_r, 0.25),
            TerminationKind::Flanged => (0.8216 * end_r, 0.50),
            TerminationKind::Closed => (0.6133 * end_r, 0.25),
        };
        let end_rim = RadiationRim::new(end_r, end_corr, end_coeff, spec.gas_exterior, dt);
        let stub = spec
            .upstream_stub
            .map(|s| StubCavity::new(s, spec.gas_inlet, dt, &wall));

        Self {
            elastic: None,
            nodes,
            edges,
            shunt: vec![0.0; cells + 1],
            branches,
            stub,
            wall,
            termination: spec.termination,
            end_rim,
            end_flow: 0.0,
            inlet_area: area_at(0),
        }
    }

    /// Advance the duct by one sub-step, invoking `inlet_solve(p0_mid_free, z0_mid)` to
    /// obtain the outward midpoint volume flow leaving the inlet aperture (`node 0`).
    /// Returns the updated inlet acoustic pressure `[Pa]`.
    #[inline]
    pub fn step<F>(&mut self, port_openings: &[f64], mut inlet_solve: F) -> f64
    where
        F: FnMut(f64, f64) -> f64,
    {
        let n = self.edges.len();
        let wall = &self.wall;
        for (edge, pair) in self.edges.iter_mut().zip(self.nodes.windows(2)) {
            edge.step_forced(pair[0].y - pair[1].y, wall);
        }

        let coupled = self.elastic.as_mut().is_some_and(|b| {
            for (i, (mode, (y, history))) in b.tube.iter().zip(&mut b.simultaneous).enumerate() {
                *history = mode.inertia * mode.v - mode.stiffness * mode.x + 0.5 * self.nodes[i].y;
                self.shunt[i] = *y * (*history + 0.5 * self.nodes[i].y);
            }
            !b.simultaneous.is_empty()
        });
        if !self.branches.is_empty() {
            if !coupled {
                self.shunt.fill(0.0);
            }
            for (j, branch) in self.branches.iter_mut().enumerate() {
                let opening = port_openings.get(j).copied().unwrap_or(0.0);
                let p_interp = (1.0 - branch.fraction) * self.nodes[branch.node].y
                    + branch.fraction * self.nodes[branch.node + 1].y;
                let walls = self.elastic.as_mut().filter(|_| coupled).map(|b| &mut b.sides[j]);
                branch.step(p_interp, opening, walls);
                self.shunt[branch.node] += (1.0 - branch.fraction) * branch.incoming;
                self.shunt[branch.node + 1] += branch.fraction * branch.incoming;
            }
        }

        let pocket = self.elastic.as_mut().filter(|_| coupled).and_then(|b| b.stub.as_mut());
        let q_stub = self.stub.as_mut().map_or(0.0, |s| s.step(self.nodes[0].y, wall, pocket));

        // Far-end boundary at node `n`
        let p_end_prev = self.nodes[n].y;
        let q_end_in = self.edges[n - 1].y - self.shunt[n];
        let dp_end_free = self.nodes[n].gain * q_end_in + self.nodes[n].loss(wall);
        match self.termination {
            TerminationKind::Closed => {
                self.end_flow = 0.0;
                self.nodes[n].advance(dp_end_free, wall);
            }
            TerminationKind::Unflanged | TerminationKind::Flanged => {
                let imp = self.end_rim.step_impedance();
                let denom = 1.0 + self.nodes[n].gain / imp;
                let p_n_new = (p_end_prev + dp_end_free - self.nodes[n].gain * self.end_rim.flow) / denom;
                let q_end = self.end_rim.flow + p_n_new / imp;
                self.end_rim.flow += self.end_rim.mass_step * imp * (q_end - self.end_rim.flow);
                self.end_flow = q_end;
                self.nodes[n].advance(p_n_new - p_end_prev, wall);
            }
        }

        // Interior pressure nodes `1..n` (bounds-check-free fused slice traversal)
        if self.branches.is_empty() && !coupled {
            for (node, pair) in self.nodes[1..n].iter_mut().zip(self.edges.windows(2)) {
                node.step_forced(pair[0].y - pair[1].y, wall);
            }
        } else {
            for ((node, pair), &shunt) in self.nodes[1..n]
                .iter_mut()
                .zip(self.edges.windows(2))
                .zip(&self.shunt[1..n])
            {
                node.step_forced(pair[0].y - pair[1].y - shunt, wall);
            }
        }

        // Implicit midpoint coupling with inlet exciter at node 0
        let q_down = self.edges[0].y + q_stub + self.shunt[0];
        let dp0_free = -self.nodes[0].gain * q_down + self.nodes[0].loss(wall);
        let z0 = self.nodes[0].gain;
        let p0_mid_free = self.nodes[0].y + 0.5 * dp0_free;
        let q_inlet_mid = inlet_solve(p0_mid_free, 0.5 * z0);
        let dp0 = dp0_free - z0 * q_inlet_mid;
        self.nodes[0].advance(dp0, wall);
        if let Some(boundary) = &mut self.elastic {
            if coupled {
                for ((mode, node), &(_, history)) in boundary.tube.iter_mut().zip(&self.nodes)
                    .zip(&boundary.simultaneous)
                {
                    let mid = (history + 0.5 * node.y) * mode.full_admittance;
                    mode.v = 2.0 * mid - mode.v;
                    mode.x += mode.dt * mid;
                }
                return self.nodes[0].y;
            }
            for (mode, node) in boundary.tube.iter_mut().zip(&mut self.nodes) {
                mode.exchange(&mut node.y, 1.0);
            }
            for (j, ((ring, cover), branch)) in boundary
                .sides
                .iter_mut()
                .zip(&mut self.branches)
                .enumerate()
            {
                ring.exchange(&mut branch.pressure, 1.0);
                let open = port_openings.get(j).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                cover.exchange(&mut branch.pressure, 1.0 - open);
            }
            if let (Some((rings, end)), Some(stub)) = (&mut boundary.stub, &mut self.stub) {
                for (ring, node) in rings.iter_mut().zip(&mut stub.nodes) {
                    ring.exchange(&mut node.y, 1.0);
                }
                end.exchange(&mut stub.nodes[1].y, 1.0);
            }
        }
        self.nodes[0].y
    }

    /// Number of pressure nodes (`cells + 1`).
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of side-branch ports.
    #[inline]
    #[must_use]
    pub fn port_count(&self) -> usize {
        self.branches.len()
    }

    /// Acoustic pressure at duct node `index` `[Pa]`.
    #[inline]
    #[must_use]
    pub fn pressure(&self, index: usize) -> f64 {
        self.nodes.get(index).map_or(0.0, |c| c.y)
    }

    /// Axial particle velocity at edge `index` `[m/s]`.
    #[inline]
    #[must_use]
    pub fn velocity(&self, index: usize) -> f64 {
        let q = self.edges.get(index).map_or(self.end_flow, |e| e.y);
        q / self.inlet_area
    }

    /// Radiated exterior volume flow out of side port `port` `[m^3/s]`.
    #[inline]
    #[must_use]
    pub fn port_flow(&self, port: usize) -> f64 {
        self.branches.get(port).map_or(0.0, |b| b.out)
    }

    /// Radiated exterior volume flow out of the far duct termination `[m^3/s]`.
    #[inline]
    #[must_use]
    pub fn end_flow(&self) -> f64 {
        self.end_flow
    }
}

/// 3D exterior retarded-time receiver configuration.
#[derive(Clone, Debug)]
pub struct ApertureReceiverSpec {
    /// Listener microphone 3D position `[m]`.
    pub mic_position_m: [f64; 3],
    /// Inlet radiation aperture 3D position `[m]`.
    pub inlet_position_m: [f64; 3],
    /// Far-end radiation aperture 3D position `[m]`.
    pub end_position_m: [f64; 3],
    /// Side-branch aperture 3D positions `[m]`.
    pub port_positions_m: Vec<[f64; 3]>,
    /// Ambient exterior gas medium.
    pub exterior: GasMedium,
    /// Include side ports and far-end radiation coherently (when `false`, inlet aperture only).
    pub multi_aperture: bool,
    /// First-order specular paths, or free field when absent.
    pub enclosure: Option<ReflectionBox>,
}

/// Coherent retarded-time multi-aperture exterior microphone receiver with
/// anti-aliasing decimation FIR.
pub struct ApertureReceiver {
    receiver: FlowReceiver,
    history: [f64; FIR_TAPS],
    filter: [f64; FIR_TAPS],
    pos: usize,
}

impl ApertureReceiver {
    /// Construct a multi-aperture receiver decimating from `1/dt` to `output_rate_hz`.
    pub fn new(
        spec: &ApertureReceiverSpec,
        dt: f64,
        output_rate_hz: usize,
    ) -> Result<Self, &'static str> {
        if output_rate_hz == 0 || dt * output_rate_hz as f64 > 1. {
            return Err("invalid receiver decimation rate");
        }
        let mut sources = vec![spec.inlet_position_m];
        if spec.multi_aperture {
            sources.push(spec.end_position_m);
            sources.extend_from_slice(&spec.port_positions_m);
        }
        let receiver = FlowReceiver::new(
            &sources,
            Capsule {
                position_m: spec.mic_position_m,
                look: None,
            },
            spec.enclosure,
            spec.exterior.density,
            spec.exterior.sound_speed(),
            1. / dt,
        )?;

        let mut filter = [0.0; FIR_TAPS];
        let cutoff = 0.40 * output_rate_hz as f64 * dt;
        for (i, c) in filter.iter_mut().enumerate() {
            let k = i as f64 - (FIR_TAPS / 2) as f64;
            let a = TAU * i as f64 / (FIR_TAPS - 1) as f64;
            let sinc = if k == 0.0 {
                2.0 * cutoff
            } else {
                det::sin(TAU * k * cutoff) / (PI * k)
            };
            *c = sinc * (0.42 - 0.5 * det::cos(a) + 0.08 * det::cos(2.0 * a));
        }
        let dc: f64 = filter.iter().sum();
        for c in &mut filter {
            *c /= dc;
        }

        Ok(Self {
            receiver,
            history: [0.0; FIR_TAPS],
            filter,
            pos: 0,
        })
    }

    /// Accumulate one sub-step of retarded-time aperture flows.
    #[inline]
    pub fn step(&mut self, duct: &BranchedDuct, inlet_flow: f64) {
        self.history[self.pos] = self.receiver.advance(|i| match i {
            0 => inlet_flow,
            1 => duct.end_flow(),
            _ => duct.port_flow(i - 2),
        });
        self.pos = (self.pos + 1) % FIR_TAPS;
    }

    /// Return the decimated acoustic pressure at the exterior receiver `[Pa]`.
    #[inline]
    pub fn decimated_pressure(&self) -> f64 {
        let (older, newer) = self.history.split_at(self.pos);
        newer
            .iter()
            .chain(older.iter())
            .zip(self.filter.iter())
            .map(|(a, b)| a * b)
            .sum()
    }
}
