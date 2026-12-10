//! Closed-cavity polytropic gas membrane law for pneumatic robotics, soft
//! bellows, inflatable grippers, tires, and balloons (Round-2 K7).
//!
//! Computes exact enclosed volume and outward area-weighted nodal gradients via
//! the 3D divergence theorem on a validated closed orientable triangle surface:
//!
//! ```text
//! V(x)     = (1/6) * sum_{(i,j,k)} r_i · (r_j × r_k),   r_a = x_a - x_ref
//! p_abs(V) = p_0 * (V_0 / V)^gamma
//! p(V)     = p_abs(V) - p_atm
//! f_a(x)   = p(V) * (dV / dx_a) = -dU / dx_a
//! ```
//!
//! with exact isothermal (`gamma = 1`) and polytropic (`gamma != 1`) Helmholtz
//! / internal PV potential energy `U(V)`, exact linear and angular momentum
//! neutrality (`sum f_a = 0`, `sum x_a × f_a = 0`), and exact symmetric tangent
//! stiffness action `K dx = (gamma * p_abs / V) (g · dx) g - p(V) (d^2 V / dx^2) dx`.
//!
//! Key guarantees:
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` (cross-ISA deterministic `f64`),
//!   zero `HashMap`/`HashSet`.
//! - Topological closed-manifold verification rejects open or flipped meshes
//!   before force assembly so non-conservative net thrust can never occur.
//! - Uses deterministic `fs_math::det::{ln, exp}` for polytropic exponentiation.

#![forbid(unsafe_code)]

use core::fmt;
use fs_math::det;

const ISOTHERMAL_EPS: f64 = 1.0e-12;

/// Errors returned by closed-cavity polytropic gas validation and evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum CavityGasError {
    /// Invalid physical gas card parameter.
    InvalidGasCard {
        /// Machine-stable reason.
        reason: &'static str,
    },
    /// Invalid surface mesh topology or vertex index.
    InvalidMesh {
        /// Machine-stable reason.
        reason: &'static str,
    },
    /// Surface mesh is not closed and consistently oriented at undirected edge `(u, v)`.
    OpenOrNonManifoldEdge {
        /// Lower vertex index of offending edge.
        u: usize,
        /// Higher vertex index of offending edge.
        v: usize,
    },
    /// Buffer length mismatch.
    LengthMismatch {
        /// Human-readable buffer label.
        label: &'static str,
        /// Expected count.
        expected: usize,
        /// Actual count provided.
        actual: usize,
    },
    /// Non-finite coordinate or perturbation encountered.
    NonFinite {
        /// Role of buffer containing the non-finite entry.
        label: &'static str,
        /// Vertex index.
        vertex: usize,
    },
    /// Enclosed volume collapsed or inverted (`V <= 0`).
    NonPositiveVolume {
        /// Computed signed volume `[m^3]`.
        volume_m3: f64,
    },
}

impl fmt::Display for CavityGasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGasCard { reason } => write!(f, "invalid polytropic gas card: {reason}"),
            Self::InvalidMesh { reason } => write!(f, "invalid cavity mesh: {reason}"),
            Self::OpenOrNonManifoldEdge { u, v } => write!(
                f,
                "cavity surface mesh is open or inconsistently oriented on edge ({u}, {v})"
            ),
            Self::LengthMismatch {
                label,
                expected,
                actual,
            } => write!(
                f,
                "cavity gas '{label}' length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFinite { label, vertex } => {
                write!(f, "non-finite value in '{label}' at vertex {vertex}")
            }
            Self::NonPositiveVolume { volume_m3 } => {
                write!(f, "cavity enclosed volume must be positive, got {volume_m3}")
            }
        }
    }
}

impl std::error::Error for CavityGasError {}

/// Physical parameters of a closed polytropic gas cavity (`p * V^gamma = const`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolytropicGasCard {
    /// Absolute internal gas pressure `p_0` at `reference_volume_m3` `[Pa]` (`> 0`).
    pub reference_pressure_pa: f64,
    /// External ambient pressure `p_atm` `[Pa]` (`>= 0`, e.g. `101_325.0`).
    pub ambient_pressure_pa: f64,
    /// Polytropic exponent `gamma` (`> 0`; `1.0` = isothermal, `1.4` = adiabatic air).
    pub polytropic_index: f64,
    /// Reference enclosed volume `V_0` `[m^3]` (`> 0`).
    pub reference_volume_m3: f64,
}

impl PolytropicGasCard {
    /// Validate physical positivity and finiteness of all gas parameters.
    pub fn validate(&self) -> Result<(), CavityGasError> {
        if !(self.reference_pressure_pa.is_finite() && self.reference_pressure_pa > 0.0) {
            return Err(CavityGasError::InvalidGasCard {
                reason: "reference_pressure_pa must be finite and positive",
            });
        }
        if !(self.ambient_pressure_pa.is_finite() && self.ambient_pressure_pa >= 0.0) {
            return Err(CavityGasError::InvalidGasCard {
                reason: "ambient_pressure_pa must be finite and nonnegative",
            });
        }
        if !(self.polytropic_index.is_finite() && self.polytropic_index > 0.0) {
            return Err(CavityGasError::InvalidGasCard {
                reason: "polytropic_index (gamma) must be finite and positive",
            });
        }
        if !(self.reference_volume_m3.is_finite() && self.reference_volume_m3 > 0.0) {
            return Err(CavityGasError::InvalidGasCard {
                reason: "reference_volume_m3 must be finite and positive",
            });
        }
        Ok(())
    }

    /// Evaluate `(absolute_pressure_pa, gauge_pressure_pa, potential_energy_j, bulk_modulus_pa)`
    /// at enclosed volume `volume_m3 > 0`.
    pub fn evaluate_at_volume(&self, volume_m3: f64) -> Result<(f64, f64, f64, f64), CavityGasError> {
        self.validate()?;
        if !(volume_m3.is_finite() && volume_m3 > 0.0) {
            return Err(CavityGasError::NonPositiveVolume { volume_m3 });
        }
        let v0 = self.reference_volume_m3;
        let p0 = self.reference_pressure_pa;
        let p_atm = self.ambient_pressure_pa;
        let gamma = self.polytropic_index;

        let ln_v0_over_v = det::ln(v0 / volume_m3);
        let p_abs = p0 * det::exp(gamma * ln_v0_over_v);
        let p_gauge = p_abs - p_atm;
        let bulk_modulus = gamma * p_abs;

        let u_gas = if (gamma - 1.0).abs() < ISOTHERMAL_EPS {
            // Isothermal limit: U_gas = -p0 * V0 * ln(V / V0) = +p0 * V0 * ln(V0 / V).
            p0 * v0 * ln_v0_over_v
        } else {
            let gm1 = gamma - 1.0;
            (p0 * v0 / gm1) * (det::exp(gm1 * ln_v0_over_v) - 1.0)
        };
        let potential_energy = u_gas + p_atm * (volume_m3 - v0);

        Ok((p_abs, p_gauge, potential_energy, bulk_modulus))
    }
}

/// Validated closed orientable triangular surface topology of a gas cavity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosedCavityMesh {
    vertex_count: usize,
    triangles: Vec<[usize; 3]>,
}

impl ClosedCavityMesh {
    /// Admit a closed, consistently oriented triangle surface mesh.
    ///
    /// Verifies that every triangle has three distinct in-bounds vertex indices
    /// and that every undirected edge is shared by an equal number of forward
    /// and reverse half-edges (closed orientable surface, guaranteeing exact
    /// translation/rotation invariance of enclosed volume and zero net thrust).
    pub fn new(vertex_count: usize, triangles: Vec<[usize; 3]>) -> Result<Self, CavityGasError> {
        if vertex_count < 4 || triangles.len() < 4 {
            return Err(CavityGasError::InvalidMesh {
                reason: "closed 3D cavity requires at least 4 vertices and 4 triangles",
            });
        }

        let mut half_edges: Vec<(usize, usize, bool)> = Vec::with_capacity(triangles.len() * 3);
        for &[i, j, k] in &triangles {
            if i >= vertex_count || j >= vertex_count || k >= vertex_count {
                return Err(CavityGasError::InvalidMesh {
                    reason: "triangle vertex index out of bounds",
                });
            }
            if i == j || j == k || k == i {
                return Err(CavityGasError::InvalidMesh {
                    reason: "degenerate triangle with repeated vertex index",
                });
            }
            for (a, b) in [(i, j), (j, k), (k, i)] {
                if a < b {
                    half_edges.push((a, b, true));
                } else {
                    half_edges.push((b, a, false));
                }
            }
        }

        half_edges.sort_unstable();
        let mut idx = 0usize;
        while idx < half_edges.len() {
            let (u, v, _) = half_edges[idx];
            let mut fwd = 0usize;
            let mut rev = 0usize;
            while idx < half_edges.len() && half_edges[idx].0 == u && half_edges[idx].1 == v {
                if half_edges[idx].2 {
                    fwd += 1;
                } else {
                    rev += 1;
                }
                idx += 1;
            }
            if fwd != rev {
                return Err(CavityGasError::OpenOrNonManifoldEdge { u, v });
            }
        }

        Ok(Self {
            vertex_count,
            triangles,
        })
    }

    /// Number of surface vertices.
    #[inline]
    #[must_use]
    pub const fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Outward-oriented (CCW) surface triangles.
    #[inline]
    #[must_use]
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }
}

/// Thermodynamic and mechanical evaluation receipt for a closed gas cavity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CavityGasState {
    /// Enclosed cavity volume `V(x)` `[m^3]`.
    pub volume_m3: f64,
    /// Absolute internal gas pressure `p_abs(V)` `[Pa]`.
    pub absolute_pressure_pa: f64,
    /// Gauge pressure `p_abs(V) - p_atm` acting across the membrane `[Pa]`.
    pub gauge_pressure_pa: f64,
    /// Conservative PV potential energy `U(V)` relative to `V_0` `[J]`.
    pub potential_energy_j: f64,
    /// Instantaneous polytropic bulk modulus `gamma * p_abs(V)` `[Pa]`.
    pub bulk_modulus_pa: f64,
}

/// Reusable scratch buffer for zero-allocation warm cavity evaluations.
#[derive(Debug, Clone, Default)]
pub struct CavityGasWorkspace {
    volume_grad: Vec<[f64; 3]>,
}

impl CavityGasWorkspace {
    /// Pre-allocate workspace for `vertex_count` surface vertices.
    #[must_use]
    pub fn with_vertex_capacity(vertex_count: usize) -> Self {
        Self {
            volume_grad: vec![[0.0; 3]; vertex_count],
        }
    }

    /// Most recently computed volume gradient `dV / dx_a` `[m^2]`.
    #[inline]
    #[must_use]
    pub fn volume_grad(&self) -> &[[f64; 3]] {
        &self.volume_grad
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn check_positions(
    mesh: &ClosedCavityMesh,
    positions: &[[f64; 3]],
    label: &'static str,
) -> Result<(), CavityGasError> {
    if positions.len() != mesh.vertex_count {
        return Err(CavityGasError::LengthMismatch {
            label,
            expected: mesh.vertex_count,
            actual: positions.len(),
        });
    }
    for (v, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(CavityGasError::NonFinite { label, vertex: v });
        }
    }
    Ok(())
}

/// Compute enclosed signed volume `V(x)` `[m^3]` and nodal volume gradient
/// `dV / dx_a` `[m^2]` into `grad_out` (zeroed first).
pub fn cavity_volume_and_grad_into(
    mesh: &ClosedCavityMesh,
    positions: &[[f64; 3]],
    grad_out: &mut [[f64; 3]],
) -> Result<f64, CavityGasError> {
    check_positions(mesh, positions, "positions")?;
    if grad_out.len() != mesh.vertex_count {
        return Err(CavityGasError::LengthMismatch {
            label: "grad_out",
            expected: mesh.vertex_count,
            actual: grad_out.len(),
        });
    }
    for g in grad_out.iter_mut() {
        *g = [0.0; 3];
    }

    let anchor = positions[mesh.triangles[0][0]];
    let mut vol6 = 0.0_f64;
    let inv6 = 1.0 / 6.0;

    for &[i, j, k] in &mesh.triangles {
        let ri = sub3(positions[i], anchor);
        let rj = sub3(positions[j], anchor);
        let rk = sub3(positions[k], anchor);

        let gj_xk = cross3(rj, rk);
        let gk_xi = cross3(rk, ri);
        let gi_xj = cross3(ri, rj);

        vol6 += dot3(ri, gj_xk);

        for c in 0..3 {
            grad_out[i][c] += gj_xk[c] * inv6;
            grad_out[j][c] += gk_xi[c] * inv6;
            grad_out[k][c] += gi_xj[c] * inv6;
        }
    }

    let volume = vol6 * inv6;
    if !(volume.is_finite() && volume > 0.0) {
        return Err(CavityGasError::NonPositiveVolume { volume_m3: volume });
    }
    Ok(volume)
}

/// Evaluate the thermodynamic and geometric state of a closed polytropic gas cavity
/// without accumulating forces into an external buffer.
///
/// Warm calls with a pre-sized `ws` perform zero heap allocations and leave
/// `ws.volume_grad()` populated with `dV / dx_a`.
pub fn evaluate_cavity_gas_state(
    mesh: &ClosedCavityMesh,
    card: &PolytropicGasCard,
    positions: &[[f64; 3]],
    ws: &mut CavityGasWorkspace,
) -> Result<CavityGasState, CavityGasError> {
    ws.volume_grad.resize(mesh.vertex_count, [0.0; 3]);
    let volume_m3 = cavity_volume_and_grad_into(mesh, positions, &mut ws.volume_grad)?;
    let (absolute_pressure_pa, gauge_pressure_pa, potential_energy_j, bulk_modulus_pa) =
        card.evaluate_at_volume(volume_m3)?;
    Ok(CavityGasState {
        volume_m3,
        absolute_pressure_pa,
        gauge_pressure_pa,
        potential_energy_j,
        bulk_modulus_pa,
    })
}

/// Evaluate polytropic gas cavity state and **accumulate** conservative nodal
/// pressure forces `f_a += p_gauge(V) * (dV / dx_a)` into `forces_accum`.
///
/// Warm calls with a pre-sized `ws` perform zero heap allocations.
pub fn accumulate_cavity_gas_forces_into(
    mesh: &ClosedCavityMesh,
    card: &PolytropicGasCard,
    positions: &[[f64; 3]],
    ws: &mut CavityGasWorkspace,
    forces_accum: &mut [[f64; 3]],
) -> Result<CavityGasState, CavityGasError> {
    if forces_accum.len() != mesh.vertex_count {
        return Err(CavityGasError::LengthMismatch {
            label: "forces_accum",
            expected: mesh.vertex_count,
            actual: forces_accum.len(),
        });
    }
    ws.volume_grad.resize(mesh.vertex_count, [0.0; 3]);

    let volume_m3 = cavity_volume_and_grad_into(mesh, positions, &mut ws.volume_grad)?;
    let (absolute_pressure_pa, gauge_pressure_pa, potential_energy_j, bulk_modulus_pa) =
        card.evaluate_at_volume(volume_m3)?;

    for (f, g) in forces_accum.iter_mut().zip(ws.volume_grad.iter()) {
        f[0] += gauge_pressure_pa * g[0];
        f[1] += gauge_pressure_pa * g[1];
        f[2] += gauge_pressure_pa * g[2];
    }

    Ok(CavityGasState {
        volume_m3,
        absolute_pressure_pa,
        gauge_pressure_pa,
        potential_energy_j,
        bulk_modulus_pa,
    })
}

/// Apply the exact symmetric tangent stiffness matrix `K = -df / dx = d^2 U / dx^2`
/// to a nodal displacement perturbation `dx`, **accumulating** `K * dx` into `kdx_accum`.
///
/// ```text
/// (K * dx)_a = (gamma * p_abs / V) * (g · dx) * g_a  -  p_gauge * ((d^2 V / dx^2) * dx)_a
/// ```
///
/// When `include_geometric` is `false`, accumulates only the guaranteed-PSD
/// rank-1 bulk gas stiffness term `(gamma * p_abs / V) * (g · dx) * g_a`.
pub fn accumulate_cavity_stiffness_matvec_into(
    mesh: &ClosedCavityMesh,
    card: &PolytropicGasCard,
    positions: &[[f64; 3]],
    dx: &[[f64; 3]],
    include_geometric: bool,
    ws: &mut CavityGasWorkspace,
    kdx_accum: &mut [[f64; 3]],
) -> Result<CavityGasState, CavityGasError> {
    check_positions(mesh, dx, "dx")?;
    if kdx_accum.len() != mesh.vertex_count {
        return Err(CavityGasError::LengthMismatch {
            label: "kdx_accum",
            expected: mesh.vertex_count,
            actual: kdx_accum.len(),
        });
    }
    ws.volume_grad.resize(mesh.vertex_count, [0.0; 3]);

    let volume_m3 = cavity_volume_and_grad_into(mesh, positions, &mut ws.volume_grad)?;
    let (absolute_pressure_pa, gauge_pressure_pa, potential_energy_j, bulk_modulus_pa) =
        card.evaluate_at_volume(volume_m3)?;

    // 1. Rank-1 PSD bulk gas stiffness: (gamma * p_abs / V) * (g · dx) * g.
    let mut g_dot_dx = 0.0_f64;
    for (g, d) in ws.volume_grad.iter().zip(dx.iter()) {
        g_dot_dx += dot3(*g, *d);
    }
    let bulk_coeff = (bulk_modulus_pa / volume_m3) * g_dot_dx;
    for (out, g) in kdx_accum.iter_mut().zip(ws.volume_grad.iter()) {
        out[0] += bulk_coeff * g[0];
        out[1] += bulk_coeff * g[1];
        out[2] += bulk_coeff * g[2];
    }

    // 2. Exact symmetric geometric load stiffness: -p_gauge * (d^2 V / dx^2) * dx.
    if include_geometric && gauge_pressure_pa != 0.0 {
        let anchor = positions[mesh.triangles[0][0]];
        let scale = -gauge_pressure_pa / 6.0;
        for &[i, j, k] in &mesh.triangles {
            let ri = sub3(positions[i], anchor);
            let rj = sub3(positions[j], anchor);
            let rk = sub3(positions[k], anchor);

            let dxi = dx[i];
            let dxj = dx[j];
            let dxk = dx[k];

            // dg_i = (1/6) * (dx_j x r_k + r_j x dx_k)
            let dgi_a = cross3(dxj, rk);
            let dgi_b = cross3(rj, dxk);
            // dg_j = (1/6) * (dx_k x r_i + r_k x dx_i)
            let dgj_a = cross3(dxk, ri);
            let dgj_b = cross3(rk, dxi);
            // dg_k = (1/6) * (dx_i x r_j + r_i x dx_j)
            let dgk_a = cross3(dxi, rj);
            let dgk_b = cross3(ri, dxj);

            for c in 0..3 {
                kdx_accum[i][c] += scale * (dgi_a[c] + dgi_b[c]);
                kdx_accum[j][c] += scale * (dgj_a[c] + dgj_b[c]);
                kdx_accum[k][c] += scale * (dgk_a[c] + dgk_b[c]);
            }
        }
    }

    Ok(CavityGasState {
        volume_m3,
        absolute_pressure_pa,
        gauge_pressure_pa,
        potential_energy_j,
        bulk_modulus_pa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed outward-oriented octahedron centered at `origin` with semi-axes `[sx, sy, sz]`.
    /// Exact enclosed volume is `(4 / 3) * sx * sy * sz`.
    fn make_octahedron(origin: [f64; 3], scales: [f64; 3]) -> (ClosedCavityMesh, Vec<[f64; 3]>) {
        let verts = vec![
            [origin[0] + scales[0], origin[1], origin[2]], // 0: +x
            [origin[0] - scales[0], origin[1], origin[2]], // 1: -x
            [origin[0], origin[1] + scales[1], origin[2]], // 2: +y
            [origin[0], origin[1] - scales[1], origin[2]], // 3: -y
            [origin[0], origin[1], origin[2] + scales[2]], // 4: +z
            [origin[0], origin[1], origin[2] - scales[2]], // 5: -z
        ];
        let tris = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let mesh = ClosedCavityMesh::new(verts.len(), tris).expect("closed octahedron");
        (mesh, verts)
    }

    #[test]
    fn closed_cavity_polytropic_gas_satisfies_pv_work_momentum_and_exact_tangent_stiffness() {
        // Place cavity far from origin to verify exact translation invariance!
        let (mesh, mut verts) = make_octahedron([125.0, -42.0, 8.5], [0.15, 0.12, 0.10]);
        let v0_exact = (4.0 / 3.0) * 0.15 * 0.12 * 0.10;
        let mut ws = CavityGasWorkspace::with_vertex_capacity(mesh.vertex_count());

        // Test both adiabatic (gamma = 1.4) and isothermal (gamma = 1.0) laws.
        for gamma in [1.4_f64, 1.0_f64] {
            let card = PolytropicGasCard {
                reference_pressure_pa: 180_000.0,
                ambient_pressure_pa: 101_325.0,
                polytropic_index: gamma,
                reference_volume_m3: v0_exact,
            };

            // Deform asymmetrically so gauge pressure, bulk stiffness, and geometric stiffness are all active.
            verts[0][0] += 0.015;
            verts[2][1] -= 0.009;
            verts[4][2] += 0.011;
            verts[1][2] -= 0.005;

            let mut forces = vec![[0.0; 3]; mesh.vertex_count()];
            let state =
                accumulate_cavity_gas_forces_into(&mesh, &card, &verts, &mut ws, &mut forces)
                    .expect("evaluate gas");

            // 1. Exact linear and angular momentum conservation (zero net thrust / torque).
            let mut sum_f = [0.0; 3];
            let mut sum_tau = [0.0; 3];
            for (x, f) in verts.iter().zip(forces.iter()) {
                for c in 0..3 {
                    sum_f[c] += f[c];
                }
                let t = cross3(*x, *f);
                for c in 0..3 {
                    sum_tau[c] += t[c];
                }
            }
            assert!(
                dot3(sum_f, sum_f).sqrt() < 1e-11,
                "net force nonzero: {sum_f:?}"
            );
            assert!(
                dot3(sum_tau, sum_tau).sqrt() < 1e-9,
                "net torque nonzero: {sum_tau:?}"
            );

            // 2. Exact First-Law energy consistency: f_a == -dU / dx_a via central FD!
            let h = 1.0e-7;
            for a in 0..mesh.vertex_count() {
                for c in 0..3 {
                    let mut vp = verts.clone();
                    let mut vm = verts.clone();
                    vp[a][c] += h;
                    vm[a][c] -= h;
                    let mut fp = vec![[0.0; 3]; mesh.vertex_count()];
                    let mut fm = vec![[0.0; 3]; mesh.vertex_count()];
                    let sp = accumulate_cavity_gas_forces_into(&mesh, &card, &vp, &mut ws, &mut fp)
                        .unwrap();
                    let sm = accumulate_cavity_gas_forces_into(&mesh, &card, &vm, &mut ws, &mut fm)
                        .unwrap();
                    let fd_f = -(sp.potential_energy_j - sm.potential_energy_j) / (2.0 * h);
                    let err = (forces[a][c] - fd_f).abs();
                    assert!(
                        err < 1e-6 * (1.0 + forces[a][c].abs()),
                        "gamma={gamma} f[{a}][{c}] mismatch: analytic={} vs fd={fd_f}",
                        forces[a][c]
                    );
                }
            }

            // 3. Exact tangent stiffness K * dx == -df / dx * dx AND symmetry u^T K v == v^T K u!
            let dx: Vec<[f64; 3]> = (0..mesh.vertex_count())
                .map(|i| {
                    let k = i as f64 + 1.0;
                    [0.3 * k.sin(), -0.2 * k.cos(), 0.15 * (2.0 * k).sin()]
                })
                .collect();
            let dy: Vec<[f64; 3]> = (0..mesh.vertex_count())
                .map(|i| {
                    let k = i as f64 + 2.5;
                    [-0.25 * k.cos(), 0.35 * k.sin(), -0.1 * (3.0 * k).cos()]
                })
                .collect();

            let mut kdx = vec![[0.0; 3]; mesh.vertex_count()];
            let mut kdy = vec![[0.0; 3]; mesh.vertex_count()];
            accumulate_cavity_stiffness_matvec_into(
                &mesh, &card, &verts, &dx, true, &mut ws, &mut kdx,
            )
            .unwrap();
            accumulate_cavity_stiffness_matvec_into(
                &mesh, &card, &verts, &dy, true, &mut ws, &mut kdy,
            )
            .unwrap();

            // Symmetry check: dy · (K dx) == dx · (K dy).
            let mut y_k_x = 0.0;
            let mut x_k_y = 0.0;
            for i in 0..mesh.vertex_count() {
                y_k_x += dot3(dy[i], kdx[i]);
                x_k_y += dot3(dx[i], kdy[i]);
            }
            assert!(
                (y_k_x - x_k_y).abs() < 1e-11 * (1.0 + y_k_x.abs()),
                "tangent stiffness asymmetry: {y_k_x} vs {x_k_y}"
            );

            // Directional FD check of K * dx == -(f(x + h*dx) - f(x - h*dx)) / (2h).
            let mut vp = verts.clone();
            let mut vm = verts.clone();
            for i in 0..mesh.vertex_count() {
                for c in 0..3 {
                    vp[i][c] += h * dx[i][c];
                    vm[i][c] -= h * dx[i][c];
                }
            }
            let mut fp = vec![[0.0; 3]; mesh.vertex_count()];
            let mut fm = vec![[0.0; 3]; mesh.vertex_count()];
            accumulate_cavity_gas_forces_into(&mesh, &card, &vp, &mut ws, &mut fp).unwrap();
            accumulate_cavity_gas_forces_into(&mesh, &card, &vm, &mut ws, &mut fm).unwrap();
            for i in 0..mesh.vertex_count() {
                for c in 0..3 {
                    let fd_k = -(fp[i][c] - fm[i][c]) / (2.0 * h);
                    let err = (kdx[i][c] - fd_k).abs();
                    assert!(
                        err < 1e-5 * (1.0 + kdx[i][c].abs()),
                        "gamma={gamma} K*dx[{i}][{c}] mismatch: analytic={} vs fd={fd_k}",
                        kdx[i][c]
                    );
                }
            }

            // Bulk modulus check: K_bulk = gamma * p_abs > 0.
            assert!(
                (state.bulk_modulus_pa - gamma * state.absolute_pressure_pa).abs() < 1e-10
            );
        }

        // 4. Open mesh (drop one face) MUST fail closed!
        let open_tris = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
        ];
        assert!(matches!(
            ClosedCavityMesh::new(6, open_tris),
            Err(CavityGasError::OpenOrNonManifoldEdge { .. })
        ));
    }
}
