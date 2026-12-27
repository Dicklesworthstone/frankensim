//! # fs-vkplate: struck thin plates and membranes in the time domain
//!
//! One explicit finite-difference solver for every vibrating surface of a drum kit.
//! A body is a thin plate on a square grid (spacing `h`) with
//!
//! `rho t w_tt = T Lap(w) - div div (D curv) + vK(w, F) - 2 rho t s0 w_t + 2 s1 div(rho t grad(w_t)) + p + f_contact`
//!
//! - **membranes** (drum heads): clamped rim, in-plane pretension `T`, optional bending,
//!   Berger tension modulation (the mean stretch raises the tension: pitch glide);
//! - **plates and shallow shells** (cymbals): free edges, bending with variable thickness,
//!   full von Karman coupling through the Airy stress function `F`, including a rest shape
//!   `z0(r)` (shallow shell): `Lap^2 F = -E t [l(w + z0) - l(z0)]`, `l(u) = u_xx u_yy - u_xy^2`.
//!
//! The discrete operators come from discrete ENERGIES (bending energy summed over 3x3
//! curvature stencils, membrane energy over grid edges, Airy energy over the grid), so the
//! linear part is symmetric and the nonlinear force is the exact gradient of the discrete
//! von Karman potential. Free edges are the natural boundary condition of that energy.
//!
//! Time stepping is leapfrog. Structural loss is either the legacy `s0 + s1 beta^2`
//! prescription from two (frequency, T60) points or an explicitly selected, source-bound
//! plane-stress Kelvin--Voigt bending tensor. Its backward-velocity force requires the
//! damping CFL and its physical loss uses centered velocity; see `Body::discrete_energy`.
//! Contacts (stick, felt beater, snare wires, hi-hat plates) are
//! solved IMPLICITLY per contact as monotone scalar equations, so stiff Hertz contacts are
//! stable at audio rates. The enclosed air of a drum couples its two heads (lumped adiabatic
//! cavity); each head's volume velocity sees a small-ka monopole radiation resistance. Sound
//! is the baffled Rayleigh integral of surface acceleration at each microphone.
//!
//! Honest scope: square-grid (staircase) boundaries; moderate rotations (von Karman); preset
//! loss parameters are declared estimates, while sourced bending loss retains its admitted
//! fixed-state/band limits; lumped cavity (no cavity modes); baffled
//! radiation (no diffraction around a cymbal's edge).

use std::collections::BTreeMap;
use std::f64::consts::PI;

mod annular_membrane;
pub use annular_membrane::MembraneTerm;

/// Lumped vent inertia and passive pressure/flow loss.
pub mod port;
pub use port::Port;
mod port_receiver;

/// Rigid cylindrical pressure modes, aperture averages and wall dissipation.
pub mod cylinder;
pub mod pressure_basis;
/// Standing pressure waves inside a rigid wall of revolution that tapers or curves.
pub mod revolved_air;
/// Gas swaying sideways through an opening as wide as its vessel.
pub mod opening_waves;
pub mod absorbing_face;
pub mod blunt_entry;
/// The give of a sheet under a patch smaller than its grid's cell.
pub mod unresolved_dimple;
pub mod short_waves;
/// A tensioned film closing a gas-filled vessel, with an optional probe and resting pad.
pub mod vessel;

pub use fs_material::gas::GasState;
pub use fs_material::plane_stress_viscosity::PlaneStressViscosity;

/// Immutable source-bound elastic data and physical striker geometry for kit builders.
pub mod materials;

/// Provenance-classified Salamander drum-kit preset card loader (`salamander-kit.preset.tsv`).
pub mod kit_card;

/// Spatial original density for the same plate inertia, dynamics and couplings.
pub mod reference_inertia;
pub use reference_inertia::PlateReferenceDensity;

/// Baked exterior modal loading of drum heads' motion beyond their compact volume model.
pub mod radiation;
/// Row sums in `Iterator::sum`'s order, eight rows at a time (the radiation load's column and modal products).
mod ordered_sums;
mod mirror_fold;
mod mirror_solve;
mod strain_grid;
mod delayed_sums;
mod uneven_flux;
/// Worker threads that share one pass over a matrix's rows, each row on one thread (the head loads' shape passes).
mod pool;

/// Full reciprocal narrowband resistance between work-conjugate body ports.
pub mod mutual_radiation;

/// A moving surface and the vent behind it as two sources in one free field.
pub mod paired_radiation;

/// The flat ends of a rigid body that stands free, heard round its rims.
pub mod end_shadow;

/// Sound from elsewhere passing over a surface and pushing it.
pub mod passing_wave;

/// Mounts of felt, rubber or cork: the same share of the work lost in every cycle, at any frequency.
pub mod lossy_mount;
/// Bending waves that run at the sheet's own speed on a coarse square lattice.
pub mod wave_speed;
/// A few shapes too fast for the clock, slowed by inertia of their own.
pub mod slowed_shapes;
pub mod swung_rod;

/// What an overhead microphone hears from a drum as one closed body on its floor (pexfp.378): an
/// fs-bem observation table replayed outside the loop, the baffled path above its band.
pub mod closed_body;

/// Air loss laws read from the gas record: oscillating-cylinder drag and the
/// viscous layer on a plate's faces.
pub mod air_loss;

/// Coiled steel snare wires from a declared geometry, two material cards and the gas.
pub mod coil;

/// Elliptical Hertz contact of two elastic bodies.
pub mod hertz;

/// A head film's generalized-Maxwell law on a plate's bending operator, fitted to the film card's
/// loss-tangent curve (every grid mode carries the film loss).
pub mod film;
/// A stretched film's loss at an edge that yields a little under its pull.
pub mod edge_loss;
pub mod carried_frame;
pub mod uneven_stretch;
mod held_stretch;
/// A drum pillow as a porous layer on the heads, from a measured JCAL card: its surface resistance
/// as a dashpot plus Maxwell branches on the patch nodes (opt-in).
pub mod pillow;

/// A cymbal struck with the stick's shaft across its edge: the shaft's effective mass and its
/// elastic contact across the grain from the stick card.
pub mod shaft;

/// A cymbal shell's loss from print (opt-in): B20 bronze's thermoelastic damping and a borrowed
/// anelastic loss factor in place of a preset's two declared T60 points.
pub mod shell_loss;

/// A free shell's radiation loss on its own rest modes (opt-in, MB 14574 (d)): `Body::attach_shell_radiation`.
mod shell_radiation;

mod contact_condensed;
mod contact_island;
mod contact_response;
pub use contact_island::{Controls as ContactSolveControls, RefusalSite as ContactRefusalSite, SolveError as ContactSolveError, SolveReport as ContactSolveReport};
mod friction_island;
mod friction_response;
mod contact_sweeps;
pub use contact_sweeps::ContactSweeps;
pub use friction_island::{Controls as FrictionSolveControls, SolveError as FrictionSolveError, SolveReport as FrictionSolveReport};

/// Sourced fixed-preload shear memory and microslip loss on the body response.
pub mod mindlin_contact;
pub use mindlin_contact::{MindlinContact, MindlinContactReport};

mod face_contact;
pub use face_contact::{FacePatch, places_round, round_the_rim};
pub mod suspended;

mod annular_support;
pub use annular_support::AnnularSupport;

/// Strictly opt-in H-matrix Airy stress solver adapter and paired A/B benchmark.
pub mod airy_hmatrix;
pub use airy_hmatrix::{
    AiryHMatrixError, AiryHMatrixSolver, AiryPairedAbReport, DEFAULT_AIRY_HMATRIX_MAX_BYTES,
    run_paired_ab_benchmark,
};

#[cfg(test)]
mod contact_island_tests;

#[cfg(test)]
mod friction_contact_tests;

#[cfg(test)]
mod friction_joint_tests;

#[cfg(test)]
mod mindlin_contact_tests;

/// Default environmental datum; all coefficients come from the shared gas law.
/// Custom atmospheres enter through `Instrument::with_gas`.
pub fn standard_gas() -> GasState {
    GasState::try_new_moist_air(293.15, 101_325.0, 0.0)
        .expect("the standard dry-air state is in the material model's domain")
}

#[cfg(test)]
mod material_gas_tests;

#[cfg(test)]
mod microphone_delay_tests;

#[cfg(test)]
mod microphone_directional_tests;

#[cfg(test)]
mod material_tests;

#[cfg(test)]
mod radiation_tests;

#[cfg(test)]
mod air_loss_tests;

#[cfg(test)]
mod bending_quadrature_tests;

#[cfg(test)]
mod film_tests;

#[cfg(test)]
mod flux_tests;

#[cfg(test)]
mod shape_damping_tests;

#[cfg(test)]
mod shell_radiation_tests;

/// Four quarter-cell quadrature points, each with three tensor-root rows.
/// Shared with consumers of `BodyImage::viscous_root`.
pub const BENDING_ROOT_ROWS_PER_NODE: usize = 12;

// ----------------------------------------------------------------------------- sparse
#[derive(Clone, Debug, Default)]
pub struct Csr {
    pub n: usize,
    pub ptr: Vec<usize>,
    pub col: Vec<usize>,
    pub val: Vec<f64>,
    /// The grid interior as stencils: rows that `mul_add` computes without the column indices.
    /// Built from `ptr`/`col`/`val` once, in `from_rows` (nothing edits a matrix afterwards).
    runs: Vec<Run>,
}

/// Consecutive rows `r0..r0 + len` whose entries sit at the same offsets from the diagonal (one
/// grid row of a stencil's interior). Offsets are ascending, so a row sums in its CSR order.
#[derive(Clone, Debug)]
struct Run {
    r0: usize,
    len: usize,
    /// Column minus row, per entry.
    off: Vec<isize>,
    /// One coefficient per entry when every row has the same ones; otherwise every row's, entry-major
    /// (`val[k * len + t]` belongs to row `r0 + t`).
    uniform: bool,
    val: Vec<f64>,
}

/// Shortest run worth a stencil loop.
const MIN_RUN: usize = 4;

impl Csr {
    fn from_rows(rows: &[BTreeMap<usize, f64>]) -> Csr {
        let mut c = Csr { n: rows.len(), ptr: vec![0], col: vec![], val: vec![], runs: vec![] };
        for r in rows {
            for (&j, &v) in r {
                if v != 0.0 {
                    c.col.push(j);
                    c.val.push(v);
                }
            }
            c.ptr.push(c.col.len());
        }
        c.runs = c.find_runs();
        c
    }

    /// Maximal runs of rows sharing one stencil shape with 1, 3, 5, 13, 17 or 25 entries (a spring for each
    /// node, a string, the Laplacian, the bending operator, the same with its waves matched to the sheet's speed).
    fn find_runs(&self) -> Vec<Run> {
        let (ptr, col) = (&self.ptr, &self.col);
        let off = |i: usize| col[ptr[i]..ptr[i + 1]].iter().map(move |&j| j as isize - i as isize);
        let mut runs = vec![];
        let mut i = 0;
        while i < self.n {
            let k = ptr[i + 1] - ptr[i];
            let mut e = i + 1;
            if matches!(k, 1 | 3 | 5 | 13 | 17 | 25) {
                while e < self.n && ptr[e + 1] - ptr[e] == k && off(e).eq(off(i)) {
                    e += 1;
                }
            }
            let len = e - i;
            if len >= MIN_RUN && matches!(k, 1 | 3 | 5 | 13 | 17 | 25) {
                let row = |t: usize| &self.val[ptr[i + t]..ptr[i + t + 1]];
                let uniform = (1..len).all(|t| row(t).iter().zip(row(0)).all(|(a, b)| a.to_bits() == b.to_bits()));
                let val = if uniform { row(0).to_vec() } else { (0..k).flat_map(|q| (0..len).map(move |t| row(t)[q])).collect() };
                runs.push(Run { r0: i, len, off: off(i).collect(), uniform, val });
            }
            i = e;
        }
        runs
    }

    /// y += s * A x
    #[inline]
    pub fn mul_add(&self, x: &[f64], s: f64, y: &mut [f64]) {
        if self.n == 0 {
            return; // no rows (and a `Csr::default()` has no `ptr[0]` for `rows_add` to slice)
        }
        let y = &mut y[..self.n];
        let mut i = 0;
        for r in &self.runs {
            self.rows_add(i, r.r0, x, s, y);
            match r.off.len() {
                1 => r.mul_add::<1>(x, s, y),
                3 => r.mul_add::<3>(x, s, y),
                5 => r.mul_add::<5>(x, s, y),
                13 => r.mul_add::<13>(x, s, y),
                17 => r.mul_add::<17>(x, s, y),
                25 => r.mul_add::<25>(x, s, y),
                _ => self.rows_add(r.r0, r.r0 + r.len, x, s, y),
            }
            i = r.r0 + r.len;
        }
        self.rows_add(i, self.n, x, s, y);
    }

    /// y += s * A x on rows `a..b`, from the CSR arrays.
    #[inline]
    fn rows_add(&self, a: usize, b: usize, x: &[f64], s: f64, y: &mut [f64]) {
        // Interleave independent rows; each accumulator still follows its own ascending columns.
        let mut row = a;
        let mut pairs = y[a..b].chunks_exact_mut(2);
        for pair in pairs.by_ref() {
            let (start, middle, end) = (self.ptr[row], self.ptr[row + 1], self.ptr[row + 2]);
            let (cols0, vals0) = (&self.col[start..middle], &self.val[start..middle]);
            let (cols1, vals1) = (&self.col[middle..end], &self.val[middle..end]);
            let common = cols0.len().min(cols1.len());
            let (mut acc0, mut acc1) = (0.0, 0.0);
            for ((&j0, &v0), (&j1, &v1)) in cols0[..common]
                .iter()
                .zip(&vals0[..common])
                .zip(cols1[..common].iter().zip(&vals1[..common]))
            {
                acc0 += v0 * x[j0];
                acc1 += v1 * x[j1];
            }
            for (&j, &v) in cols0[common..].iter().zip(&vals0[common..]) {
                acc0 += v * x[j];
            }
            for (&j, &v) in cols1[common..].iter().zip(&vals1[common..]) {
                acc1 += v * x[j];
            }
            pair[0] += s * acc0;
            pair[1] += s * acc1;
            row += 2;
        }
        for yi in pairs.into_remainder() {
            let (start, end) = (self.ptr[row], self.ptr[row + 1]);
            let (cols, vals) = (&self.col[start..end], &self.val[start..end]);
            let mut acc = 0.0;
            for (&j, &v) in cols.iter().zip(vals) {
                acc += v * x[j];
            }
            *yi += s * acc;
        }
    }
    pub fn quad(&self, x: &[f64]) -> f64 {
        let mut q = 0.0;
        for i in 0..self.n {
            let mut acc = 0.0;
            for p in self.ptr[i]..self.ptr[i + 1] {
                acc += self.val[p] * x[self.col[p]];
            }
            q += x[i] * acc;
        }
        q
    }

    /// Correction from M L to the symmetric edge-flux Laplacian L_M,
    /// evaluated on w-wp. Each edge carries the arithmetic-mean nodal mass:
    /// (L_M x)_i = m_i (L x)_i + sum_j L_ij (m_j-m_i)(x_j-x_i)/2.
    /// Thus -L_M is an internal dissipative force even on a tapered plate.
    /// Dirichlet boundary edges keep their existing m_i weight. Constant mass
    /// gives exactly zero correction, preserving the uniform-body operator.
    fn mass_flux_correction(&self, i: usize, w: &[f64], wp: &[f64], mass: &[f64]) -> f64 {
        let xi = w[i] - wp[i];
        let mut correction = 0.0;
        for p in self.ptr[i]..self.ptr[i + 1] {
            let j = self.col[p];
            correction += 0.5 * self.val[p] * (mass[j] - mass[i]) * ((w[j] - wp[j]) - xi);
        }
        correction
    }

    /// x' L_M x for this graph Laplacian, as nonnegative edge and boundary
    /// squares. Internal edges carry the same mean mass as the force; a
    /// Dirichlet edge carries its retained node's mass. Counting each edge
    /// once avoids cancellation along rigid translations on free surfaces.
    fn mass_flux_quadratic(&self, x: &[f64], mass: &[f64]) -> f64 {
        let mut value = 0.0;
        for i in 0..self.n {
            let mut boundary = 0.0;
            for p in self.ptr[i]..self.ptr[i + 1] {
                let j = self.col[p];
                let weight = self.val[p];
                boundary += weight;
                if j > i {
                    let difference = x[i] - x[j];
                    value += -weight * (0.5 * mass[i] + 0.5 * mass[j])
                        * difference * difference;
                }
            }
            value += boundary * mass[i] * x[i] * x[i];
        }
        value
    }

    /// Whether row `i` of `mass_flux_correction` adds only signed zeros on a finite state, and its
    /// mass is positive: every entry has a finite weight 0.5 val and a mass difference that
    /// compares equal to zero. Then each term is (finite x +-0) x finite = +-0, and +0.0 plus +-0
    /// is +0.0 under round to nearest, so the row's correction is exactly +0.0 whenever every
    /// (w_j - wp_j) - xi is finite; and m_i > 0 (which a NaN fails) makes +0.0 / m_i = +0.0 too.
    fn flux_zero_row(&self, i: usize, mass: &[f64]) -> bool {
        mass[i] > 0.0
            && (self.ptr[i]..self.ptr[i + 1])
                .all(|p| mass[self.col[p]] - mass[i] == 0.0 && (0.5 * self.val[p]).is_finite())
    }
}

impl Run {
    /// y += s * A x on this run's rows: each row's products are summed in the CSR row's order
    /// (ascending column), from 0, then scaled and added, exactly as `Csr::rows_add` does. Rows are
    /// independent, so the compiler may compute several at once (SIMD across rows) without
    /// changing any row's sum.
    #[inline(always)]
    fn mul_add<const K: usize>(&self, x: &[f64], s: f64, y: &mut [f64]) {
        let len = self.len;
        let y = &mut y[self.r0..self.r0 + len];
        let xs: [&[f64]; K] = std::array::from_fn(|k| {
            let a = (self.r0 as isize + self.off[k]) as usize;
            &x[a..a + len]
        });
        if self.uniform {
            let v: [f64; K] = std::array::from_fn(|k| self.val[k]);
            for t in 0..len {
                let mut acc = 0.0;
                for k in 0..K {
                    acc += v[k] * xs[k][t];
                }
                y[t] += s * acc;
            }
        } else {
            let v: [&[f64]; K] = std::array::from_fn(|k| &self.val[k * len..k * len + len]);
            for t in 0..len {
                let mut acc = 0.0;
                for k in 0..K {
                    acc += v[k][t] * xs[k][t];
                }
                y[t] += s * acc;
            }
        }
    }
}

fn add(rows: &mut [BTreeMap<usize, f64>], i: usize, j: usize, v: f64) {
    *rows[i].entry(j).or_insert(0.0) += v;
}

// ------------------------------------------------------------------ banded Cholesky
/// Symmetric positive definite band matrix, factored once (the Airy operator is constant).
#[derive(Clone, Debug)]
pub struct Band {
    n: usize,
    b: usize,
    l: Vec<f64>, // L(i, j) at l[i*(b+1) + (j + b - i)], j in [i-b, i]
}

/// Dot product with eight independent accumulators (a fixed, deterministic summation order that
/// keeps several SIMD lanes and FMA pipes busy).
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    let mut t = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
    for (x, y) in ra.iter().zip(rb) {
        t += x * y;
    }
    t
}

impl Band {
    pub fn factor(a: &[BTreeMap<usize, f64>]) -> Result<Band, String> {
        let n = a.len();
        let mut b = 0;
        for (i, r) in a.iter().enumerate() {
            for &j in r.keys() {
                b = b.max(i.abs_diff(j));
            }
        }
        let w = b + 1;
        let mut l = vec![0.0; n * w];
        for (i, r) in a.iter().enumerate() {
            for (&j, &v) in r.range(i.saturating_sub(b)..=i) {
                l[i * w + (j + b - i)] = v;
            }
        }
        for i in 0..n {
            for j in i.saturating_sub(b)..=i {
                let mut s = l[i * w + (j + b - i)];
                let k0 = i.saturating_sub(b).max(j.saturating_sub(b));
                for k in k0..j {
                    s -= l[i * w + (k + b - i)] * l[j * w + (k + b - j)];
                }
                if i == j {
                    if s <= 0.0 {
                        return Err(format!("Airy operator not positive definite at row {i}"));
                    }
                    l[i * w + b] = s.sqrt();
                } else {
                    l[i * w + (j + b - i)] = s / l[j * w + b];
                }
            }
        }
        Ok(Band { n, b, l })
    }
    pub fn solve(&self, x: &mut [f64]) {
        let (n, b, w) = (self.n, self.b, self.b + 1);
        for i in 0..n {
            let lo = i.saturating_sub(b);
            let row = &self.l[i * w + (lo + b - i)..i * w + b + 1];
            let s = x[i] - dot(&row[..i - lo], &x[lo..i]);
            x[i] = s / row[i - lo];
        }
        self.backward(x);
    }
    /// `solve` for the right-hand side `rhs(0), rhs(1), ...`, each entry built inside the forward
    /// sweep just before its row is eliminated (`x` is only written). Every row of that sweep waits
    /// on the previous row's division, so the right-hand side's independent loads and arithmetic
    /// fill that wait instead of costing a pass of their own. Same operations, same order, same
    /// bits as filling `x` first and calling `solve`.
    #[inline]
    pub fn solve_with(&self, x: &mut [f64], mut rhs: impl FnMut(usize) -> f64) {
        let (n, b, w) = (self.n, self.b, self.b + 1);
        for i in 0..n {
            let lo = i.saturating_sub(b);
            let row = &self.l[i * w + (lo + b - i)..i * w + b + 1];
            let s = rhs(i) - dot(&row[..i - lo], &x[lo..i]);
            x[i] = s / row[i - lo];
        }
        self.backward(x);
    }
    #[inline]
    fn backward(&self, x: &mut [f64]) {
        let (n, b, w) = (self.n, self.b, self.b + 1);
        // Eliminate two adjacent columns together. Each destination still sees
        // exactly the descending-row subtraction order; only its load/store is
        // shared. Solve the second pivot after the first column updates it.
        let mut end = n;
        while end >= 2 && b > 0 {
            let i = end - 1;
            let j = i - 1;
            let lo = i.saturating_sub(b);
            let lower = j.saturating_sub(b);
            let row = &self.l[i * w + (lo + b - i)..i * w + b + 1];
            let previous = &self.l[j * w + (lower + b - j)..j * w + b + 1];
            let xi = x[i] / row[i - lo];
            x[i] = xi;
            x[j] -= row[j - lo] * xi;
            let xj = x[j] / previous[j - lower];
            x[j] = xj;
            for ((value, li), lj) in x[lo..j].iter_mut()
                .zip(&row[..j - lo])
                .zip(&previous[lo - lower..j - lower]) {
                *value -= li * xi;
                *value -= lj * xj;
            }
            // The earlier column may reach one extra node at the lower edge.
            for (value, lij) in x[lower..lo].iter_mut().zip(&previous[..lo - lower]) {
                *value -= lij * xj;
            }
            end -= 2;
        }
        for i in (0..end).rev() {
            let lo = i.saturating_sub(b);
            let row = &self.l[i * w + (lo + b - i)..i * w + b + 1];
            let xi = x[i] / row[i - lo];
            x[i] = xi;
            for (xj, lij) in x[lo..i].iter_mut().zip(&row[..i - lo]) {
                *xj -= lij * xi;
            }
        }
    }
}

#[cfg(test)]
mod band_pair_tests {
    use super::*;

    #[test]
    fn adjacent_columns_preserve_order_and_linear_residual() {
        for n in [0_usize, 1, 2, 3, 5, 8, 17, 32] {
            for width in [0_usize, 1, 2, 4, 9, 31] {
                let width = width.min(n.saturating_sub(1));
                let mut a = vec![BTreeMap::new(); n];
                for i in 0..n {
                    for j in i.saturating_sub(width)..i {
                        let value = ((i * 17 + j * 13) % 11) as f64 / 32.0 - 0.125;
                        a[i].insert(j, value);
                        a[j].insert(i, value);
                    }
                }
                for (i, row) in a.iter_mut().enumerate() {
                    row.insert(i, 1.0 + row.values().map(|x| x.abs()).sum::<f64>());
                }
                let factor = Band::factor(&a).unwrap();
                for scale in [1e-9, 1.0, 1e9] {
                    let rhs: Vec<_> = (0..n).map(|i| scale * ((i * 19 % 23) as f64 - 11.0)).collect();
                    let mut expected = rhs.clone();
                    // Retained incumbent order, including both triangular
                    // sweeps, independently checks every output bit.
                    let (b, stride) = (factor.b, factor.b + 1);
                    for i in 0..n {
                        let lo = i.saturating_sub(b);
                        let row = &factor.l[i * stride + (lo + b - i)..i * stride + b + 1];
                        expected[i] = (expected[i] - dot(&row[..i - lo], &expected[lo..i])) / row[i - lo];
                    }
                    for i in (0..n).rev() {
                        let lo = i.saturating_sub(b);
                        let row = &factor.l[i * stride + (lo + b - i)..i * stride + b + 1];
                        let xi = expected[i] / row[i - lo];
                        expected[i] = xi;
                        for (value, lij) in expected[lo..i].iter_mut().zip(&row[..i - lo]) {
                            *value -= lij * xi;
                        }
                    }
                    let mut actual = rhs.clone();
                    factor.solve(&mut actual);
                    assert_eq!(actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                               expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                    for (i, row) in a.iter().enumerate() {
                        let product: f64 = row.iter().map(|(&j, &v)| v * actual[j]).sum();
                        assert!((product - rhs[i]).abs() <= scale * 1e-12,
                                "n={n} width={width} row={i}: residual {}", product - rhs[i]);
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------ bodies
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Displacement zero outside the domain (a drum head on its bearing edge).
    Clamped,
    /// Natural boundary of the discrete energy (a cymbal's rim and centre hole).
    Free,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nonlinear {
    None,
    /// Uniform tension increase from the mean stretch (clamped membranes).
    Berger,
    /// Full von Karman / shallow-shell coupling through the Airy stress function (free plates).
    VonKarman,
}

/// Circular opening with a free rim, independent of the outer edge.
#[derive(Clone, Copy, Debug)]
pub struct CircularCutout {
    /// Position in the reference plane [m], relative to the plate centre.
    pub center: [f64; 2],
    /// Opening radius [m].
    pub radius: f64,
}

impl CircularCutout {
    fn contains(&self, x: f64, y: f64) -> bool {
        (x - self.center[0]).hypot(y - self.center[1]) < self.radius
    }
}

/// A circular plate or membrane. Thickness and rest height are functions of radius.
pub struct PlateSpec<'a> {
    pub radius: f64,
    pub hole: f64,
    pub grid: f64,
    pub edge: Edge,
    pub thickness: &'a dyn Fn(f64) -> f64,
    pub rest_height: &'a dyn Fn(f64) -> f64,
    pub young: f64,
    pub poisson: f64,
    pub density: f64,
    /// In-plane pretension per unit length [N/m].
    pub tension: f64,
    pub bending: bool,
    pub nonlinear: Nonlinear,
    /// Two (frequency Hz, T60 s) points fixing s0 + s1 beta^2.
    pub t60: [(f64, f64); 2],
    /// Felt support to ground over an annulus: (r0, r1, stiffness N/m per m^2, damping N s/m per m^2).
    pub support: Option<(f64, f64, f64, f64)>,
    /// Extra viscous damping to ground over a patch (centre x, y, radius, N s/m per m^2): a pillow or gel.
    pub muffle: Option<(f64, f64, f64, f64)>,
}

#[derive(Clone)]
struct VonKarman {
    eh: f64,
    nb: Vec<[Option<usize>; 9]>, // C, E, W, N, S, NE, NW, SE, SW
    l0: Vec<f64>,              // l(z0) at core
    rest_curv: Vec<(f64, f64, f64)>, // xx, yy, xy of z0 at core
    z0: Vec<f64>,              // rest height per node
    airy: Option<Band>,
    matrix: Csr,
    annulus: Option<annular_membrane::AnnularMembrane>,
    f: Vec<f64>,
    q: Vec<f64>,
    curv: Vec<(f64, f64, f64)>,
}

#[derive(Clone)]
pub struct Body {
    pub name: String,
    pub h: f64,
    pub n: usize,
    pub xy: Vec<[f64; 2]>,
    /// Supplied mid-surface height in the body's outward displacement coordinates [m].
    pub rest_z: Vec<f64>,
    grid_index: BTreeMap<(i64, i64), usize>,
    pub mass: Vec<f64>,
    s0: Vec<f64>,
    s1: f64,
    lap: Csr,
    stiff: Csr,
    viscosity: Option<ViscousBending>,
    modal: Option<ModalLoss>,
    /// Measured damping on named head shapes (`attach_shape_damping`), if attached.
    shape_damping: Option<ShapeDamping>,
    tension: f64,
    berger: f64,
    vk: Option<VonKarman>,
    pub w: Vec<f64>,
    pub wp: Vec<f64>,
    pub wn: Vec<f64>,
    pub f: Vec<f64>,
    /// Constant external force per node (snare-wire preload).
    pub bias: Vec<f64>,
    tmp: Vec<f64>,
    /// L w at the current step, and L w at the previous one (reused: one Laplacian product per step).
    lw: Vec<f64>,
    lwp: Vec<f64>,
    g: Vec<f64>,
    psi: f64,
    psi_next: f64,
    sav: bool,
    /// sqrt(2 V) at the previous step, and the energy the loss terms removed in the last step
    /// (the most the auxiliary variable may be raised by when it is pulled back to sqrt(2 V)).
    r_prev: f64,
    budget: f64,
    /// Step size the cached update coefficients `cf` belong to.
    kc: f64,
    cf: Vec<[f64; 4]>,
    /// Rows of `lap` whose mass-flux correction is a sum of signed zeros (see `flux_correction`),
    /// built with `cf` from the same mass: empty until then.
    flux_zero: Vec<bool>,
    /// Whether the loss of a sheet of uneven mass may be summed in another order, and its weights then.
    uneven: (bool, Option<uneven_flux::UnevenFlux>),
    /// The rows `flux_zero` leaves unmarked, ascending: the only rows predict's s1 term sums.
    flux_rows: Vec<usize>,
    /// 3-D placement for microphones: origin and outward normal (+1 up, -1 down).
    pub origin: [f64; 3],
    pub facing: f64,
    pub radiates: bool,
    pub area: f64,
    /// Air mass loading the volume motion (one side: 8 rho a^3 / 3 for a baffled piston) [kg].
    pub air_mass: f64,
    /// Exterior air mass, radiation resistance and viscous layer of the head shapes
    /// it retains: the table's m >= 1 set, or every resolved shape once the head's
    /// own loss is modelled (the volume shapes then less their compact share).
    head_radiation: Option<Box<radiation::ModalAirLoad>>,
    radiated_j: f64,
    /// The film's generalized-Maxwell law on the bending operator (`film`), if attached.
    film: Option<Box<film::FilmField>>,
    /// A yielding edge's generalized-Maxwell law on the tension operator (`edge_loss`), if attached.
    edge: Option<Box<film::FilmField>>,
    /// What pulls that differ round the rim add to the tension's matrix (`uneven_stretch`), if attached.
    uneven_stretch: Option<Csr>,
    /// Where the sheet stretches as it slopes, in place of `berger`'s mean over all of it (`held_stretch`), if attached.
    held: Option<Box<held_stretch::HeldStretch>>,
    /// A pillow's Maxwell branches on its patch nodes (`attach_pillow`), if attached.
    pillow: Option<Box<pillow::PatchBranches>>,
    /// Whether `stiff` also holds support springs (it is then not the bending operator alone).
    support_springs: bool,
    /// Whether `stiff` also holds what lets short waves run at the sheet's speed (`wave_speed`).
    waves_matched: bool,
    /// The bounds its fastest shapes were given, whose inertia is then in `head_radiation` (`slowed_shapes`).
    slowed: Option<slowed_shapes::Slowed>,
    /// Whether `s0`/`s1` hold the legacy fitted T60 surface loss, which lumps every loss path.
    surface_t60: bool,
    /// The plate whose short waves this body holds, one per node (`short_waves`).
    shapes: Option<Box<short_waves::Shapes>>,
}

/// C = G'G is the assembled curvature-rate damping matrix. Retaining G lets
/// physical dissipation be accumulated as squares, without clipping negative
/// quadratic roundoff. Three G rows belong to each plate node (empty outside
/// the curvature integration points), which external steppers also retain.
#[derive(Clone)]
struct ViscousBending {
    source: PlaneStressViscosity,
    angle: f64,
    c: Csr,
    root: Csr,
    scratch: Vec<f64>,
    rate_bound: f64,
    dissipated_j: f64,
    last_j: f64,
}

/// A per-mode loss on a body whose modes are known in closed form (a coil's sine modes):
/// C = sum_j 2 sigma_j M phi_j phi_j' M, applied explicitly to the backward velocity like
/// `ViscousBending`, so its admission is the same dt^2 lambda_K + 2 dt lambda_C < 4 with
/// lambda_C = 2 max sigma_j exactly.
#[derive(Clone)]
struct ModalLoss {
    c: Csr,
    rate_bound: f64,
    dissipated_j: f64,
}

/// A measured per-mode loss on named clamped-membrane shapes of a head
/// (`Body::attach_shape_damping`): C = sum_j 2 sigma_j (M phi_j)(M phi_j)', each
/// phi_j a `radiation::ModeShape` sampled on the nodes and mass-normalised,
/// applied explicitly to the backward velocity like `ModalLoss`. It is kept
/// low-rank, one vector per shape, not an n x n matrix. The sampled shapes are
/// not exact grid modes, so C also reaches their neighbours through the overlap;
/// it is positive semidefinite either way, so it only removes energy. A free
/// shell's radiation loss (`Body::attach_shell_radiation`) fills the same form
/// with the shell's own rest modes, which are exact grid modes; with every wave of its lattice
/// (`Body::extend_shell_radiation`) there are as many shapes as nodes, and the passes are folded.
#[derive(Clone)]
struct ShapeDamping {
    /// M phi_j for each shape, with phi_j' M phi_j = 1.
    mphi: Vec<Vec<f64>>,
    two_sigma: Vec<f64>,
    /// An upper bound on the largest eigenvalue of M^-1 C: Gershgorin over the
    /// shapes' Gram matrix scaled by sqrt(2 sigma_i 2 sigma_j).
    rate_bound: f64,
    dissipated_j: f64,
    /// The same passes over a quarter of the grid, where the shapes are even or odd across both axes: a quarter of
    /// the work, other last bits. None keeps the plain passes.
    folded: Option<FoldedShapes>,
}

#[derive(Clone)]
struct FoldedShapes {
    fold: mirror_fold::MirrorFold,
    /// One number per shape, of the pass at hand.
    values: Vec<f64>,
    /// A motion of the body over one step, and its product with every shape. The loss at the end of a step and the
    /// force at the start of the next ask for the same motion, which is projected once.
    moved: Vec<f64>,
    shares: Vec<f64>,
}

impl FoldedShapes {
    fn project(&mut self, motion: &[f64]) {
        if self.moved[..] == *motion { return; }
        self.fold.project(motion, &mut self.shares);
        self.moved.copy_from_slice(motion);
    }
}

impl ShapeDamping {
    /// Take the passes over a quarter of a grid that is its own mirror image in x and in y, where every shape is even
    /// or odd across both axes. False without that symmetry: the plain passes stay.
    fn fold_mirrors(&mut self, xy: &[[f64; 2]], h: f64) -> bool {
        let shapes = &self.mphi;
        self.folded = mirror_fold::MirrorFold::new(xy, h, shapes.len(), |s| &shapes[s][..])
            .map(|fold| FoldedShapes { fold, values: vec![0.0; shapes.len()], moved: vec![0.0; xy.len()], shares: vec![0.0; shapes.len()] });
        self.folded.is_some()
    }

    /// v' C v.
    fn quad(&self, v: &[f64]) -> f64 {
        self.mphi.iter().zip(&self.two_sigma).map(|(p, s)| {
            let a = dot(p, v);
            s * a * a
        }).sum()
    }

    /// v' C v for the motion v = `next` - `last` over two steps with `now` between them; `motion` is working space.
    /// The folded passes take it as the sum of two motions: the one that this step's force has projected already, and
    /// the one that the next step's force will ask for.
    fn quad_over(&mut self, next: &[f64], now: &[f64], last: &[f64], motion: &mut [f64]) -> f64 {
        let Some(folded) = &mut self.folded else {
            for ((m, a), b) in motion.iter_mut().zip(next).zip(last) { *m = a - b; }
            return self.quad(motion);
        };
        for ((m, a), b) in motion.iter_mut().zip(now).zip(last) { *m = a - b; }
        folded.project(motion);
        folded.values.copy_from_slice(&folded.shares);
        for ((m, a), b) in motion.iter_mut().zip(next).zip(now) { *m = a - b; }
        folded.project(motion);
        folded.values.iter().zip(&folded.shares).zip(&self.two_sigma).map(|((a, b), s)| s * (a + b) * (a + b)).sum()
    }

    /// out += scale C v.
    fn mul_add(&mut self, v: &[f64], scale: f64, out: &mut [f64]) {
        if let Some(folded) = &mut self.folded {
            folded.project(v);
            for ((a, share), s) in folded.values.iter_mut().zip(&folded.shares).zip(&self.two_sigma) { *a = share * (scale * s); }
            return folded.fold.add(&folded.values, out);
        }
        for (p, s) in self.mphi.iter().zip(&self.two_sigma) {
            let a = scale * s * dot(p, v);
            for (o, x) in out.iter_mut().zip(p) {
                *o += a * x;
            }
        }
    }
}

fn sigmas(t60: [(f64, f64); 2], beta2: &dyn Fn(f64) -> f64) -> (f64, f64) {
    let (fa, ta) = t60[0];
    let (fb, tb) = t60[1];
    let (sa, sb) = (6.907755 / ta, 6.907755 / tb);
    let (ba, bb) = (beta2(fa), beta2(fb));
    let s1 = if (bb - ba).abs() > 0.0 { ((sb - sa) / (bb - ba)).max(0.0) } else { 0.0 };
    ((sa - s1 * ba).max(0.0), s1)
}

impl Body {
    pub fn plate(name: &str, s: &PlateSpec) -> Result<Body, String> {
        Self::plate_impl(name, s, None, true, None, &[])
    }

    /// Plate or membrane with disjoint, strictly internal free openings.
    /// The sampled rims have O(grid) geometry error. This models neither
    /// rim reinforcement nor air flow through the openings. The von Karman
    /// stress solve only supports the original disc and concentric annulus.
    pub fn perforated_plate(
        name: &str,
        s: &PlateSpec,
        cutouts: &[CircularCutout],
    ) -> Result<Body, String> {
        Self::plate_impl(name, s, None, true, None, cutouts)
    }

    /// Same operators with no surface loss at all: `s.t60` is ignored, and
    /// support and muffle dashpots remain. For a surface whose loss the caller
    /// declares a stated unknown entered as zero.
    pub fn plate_without_surface_loss(name: &str, s: &PlateSpec) -> Result<Body, String> {
        Self::plate_impl(name, s, None, false, None, &[])
    }

    /// Same elastic/geometry operators with a sourced reduced plane-stress
    /// Kelvin--Voigt bending law. Replaces the T60 prescription completely;
    /// support and muffle dashpots remain independent. The receiving instrument
    /// must admit the source band and damping CFL at its actual internal clock.
    pub fn plate_with_viscosity(name: &str, s: &PlateSpec,
        source: &PlaneStressViscosity, angle_rad: f64) -> Result<Body, String> {
        if !s.bending { return Err("bending viscosity requires the plate bending operator".into()); }
        Self::plate_impl(name, s, Some((source, angle_rad)), false, None, &[])
    }

    fn plate_impl(
        name: &str,
        s: &PlateSpec,
        viscosity: Option<(&PlaneStressViscosity, f64)>,
        t60_loss: bool,
        reference_density: Option<PlateReferenceDensity<'_>>,
        cutouts: &[CircularCutout],
    ) -> Result<Body, String> {
        reference_inertia::validate_grid(s)?;
        let h = s.grid;
        if !cutouts.is_empty() && s.nonlinear == Nonlinear::VonKarman {
            return Err(format!(
                "{name}: von Karman stress does not support extra free openings"
            ));
        }
        for (i, c) in cutouts.iter().enumerate() {
            let [x, y] = c.center;
            let distance = x.hypot(y);
            if !(c.radius > 0.0
                && distance + c.radius < s.radius
                && (s.hole == 0.0 || distance - c.radius > s.hole))
            {
                return Err(format!(
                    "{name}: cutout {i} must lie strictly inside the plate material"
                ));
            }
            if cutouts[..i].iter().any(|other| {
                (x - other.center[0]).hypot(y - other.center[1]) <= c.radius + other.radius
            }) {
                return Err(format!(
                    "{name}: circular cutouts must not touch or overlap"
                ));
            }
            // The nearest grid point minimizes distance to the centre.
            if !c.contains((x / h).round() * h, (y / h).round() * h) {
                return Err(format!("{name}: grid {h} m does not resolve cutout {i}"));
            }
        }
        let removed = |i: i64, j: i64| {
            cutouts
                .iter()
                .any(|c| c.contains(i as f64 * h, j as f64 * h))
        };
        let m = (s.radius / h).ceil() as i64 + 3;
        let inside = |i: i64, j: i64| {
            if removed(i, j) {
                return false;
            }
            let r = ((i * i + j * j) as f64).sqrt() * h;
            match s.edge {
                Edge::Clamped => r < s.radius - 1e-9 && r >= s.hole,
                Edge::Free => r <= s.radius + 1e-9 && r >= s.hole - 1e-9,
            }
        };
        let mut core = vec![];
        let mut dom = std::collections::BTreeSet::new();
        for j in -m..=m {
            for i in -m..=m {
                match s.edge {
                    Edge::Clamped => {
                        if inside(i, j) {
                            dom.insert((j, i));
                        }
                    }
                    Edge::Free => {
                        let all = (-1..=1).all(|dj| (-1..=1).all(|di| inside(i + di, j + dj)));
                        if all {
                            core.push((i, j));
                            for dj in -1..=1 {
                                for di in -1..=1 {
                                    dom.insert((j + dj, i + di));
                                }
                            }
                        }
                    }
                }
            }
        }
        // row-major numbering (j outer, i inner) keeps the Airy band narrow
        let mut grid_index = BTreeMap::new();
        let mut xy = vec![];
        for &(j, i) in &dom {
            grid_index.insert((i, j), xy.len());
            xy.push([i as f64 * h, j as f64 * h]);
        }
        let n = xy.len();
        if n < 9 {
            return Err(format!("{name}: grid {h} m leaves only {n} nodes"));
        }
        let at = |i: i64, j: i64| grid_index.get(&(i, j)).copied();
        let r_of = |p: [f64; 2]| (p[0] * p[0] + p[1] * p[1]).sqrt();
        let thick: Vec<f64> = xy.iter().map(|&p| (s.thickness)(r_of(p))).collect();
        // Original physical quadrature, admitted before any damping or inverse
        // action divides by mass. No numerical mass floor changes inventory.
        let mass = reference_inertia::nodal_masses(name, s, &xy, &thick, reference_density)?;
        // graph Laplacian (membrane energy T/2 sum (w_i - w_j)^2), Dirichlet outside when clamped
        let mut lrows = vec![BTreeMap::new(); n];
        for (&(i, j), &a) in &grid_index {
            for (di, dj) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                match at(i + di, j + dj) {
                    Some(b) => {
                        if a < b {
                            add(&mut lrows, a, a, 1.0);
                            add(&mut lrows, b, b, 1.0);
                            add(&mut lrows, a, b, -1.0);
                            add(&mut lrows, b, a, -1.0);
                        }
                    }
                    None => {
                        if s.edge == Edge::Clamped && !removed(i + di, j + dj) {
                            add(&mut lrows, a, a, 1.0);
                        }
                    }
                }
            }
        }
        let lap = Csr::from_rows(&lrows);
        // bending energy D/2 h^2 [wxx^2 + wyy^2 + 2 nu wxx wyy + 2 (1 - nu) wxy^2] per curvature point
        let mut krows = vec![BTreeMap::new(); n];
        let nu = s.poisson;
        let curv_pts: Vec<(i64, i64)> = match s.edge {
            // An aperture is missing material, not a zero-displacement
            // support. Omit all quarter-cell energies that would use it.
            Edge::Clamped if !cutouts.is_empty() => grid_index
                .keys()
                .copied()
                .filter(|&(i, j)| (-1..=1).all(|dj| (-1..=1).all(|di| !removed(i + di, j + dj))))
                .collect(),
            Edge::Clamped => grid_index.keys().copied().collect(),
            Edge::Free => core.clone(),
        };
        // Average four positive tensor energies, not the twisting curvature
        // before squaring it. Centered Dxy loses alternating cell twists:
        // its squared Fourier symbol has extra cos²(kx h/2) cos²(ky h/2).
        // Cell D+x D+y instead satisfies the discrete integration-by-parts
        // identity; constant-D interior bending is exactly D*Laplacian_h².
        // Symmetric quarter-cell weights retain second-order consistency and
        // the energy's natural free-edge conditions without boundary clamps.
        let stencil = |i: i64, j: i64, di: i64, dj: i64| -> [Vec<(Option<usize>, f64)>; 3] {
            let h2 = h * h;
            let (ci, cj) = (i + di, j + dj);
            [
                vec![(at(i - 1, j), 1.0 / h2), (at(i, j), -2.0 / h2), (at(i + 1, j), 1.0 / h2)],
                vec![(at(i, j - 1), 1.0 / h2), (at(i, j), -2.0 / h2), (at(i, j + 1), 1.0 / h2)],
                vec![
                    (at(ci + 1, cj + 1), 1.0 / h2),
                    (at(ci, cj + 1), -1.0 / h2),
                    (at(ci + 1, cj), -1.0 / h2),
                    (at(ci, cj), 1.0 / h2),
                ],
            ]
        };
        if s.bending {
            let q = [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 2.0 * (1.0 - nu)]];
            for &(i, j) in &curv_pts {
                let r = ((i * i + j * j) as f64).sqrt() * h;
                let t = (s.thickness)(r);
                let d = s.young * t * t * t / (12.0 * (1.0 - nu * nu));
                for (di, dj) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
                    let b = stencil(i, j, di, dj);
                    for a in 0..3 {
                        for c in 0..3 {
                            if q[a][c] == 0.0 {
                                continue;
                            }
                            for &(pa, va) in &b[a] {
                                for &(pc, vc) in &b[c] {
                                    if let (Some(pa), Some(pc)) = (pa, pc) {
                                        add(&mut krows, pa, pc, 0.25 * d * h * h * q[a][c] * va * vc);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let viscosity = if let Some((source, angle)) = viscosity {
            let mut roots = vec![BTreeMap::new(); BENDING_ROOT_ROWS_PER_NODE * n];
            for &(i, j) in &curv_pts {
                let r = ((i * i + j * j) as f64).sqrt() * h;
                let d = source.bending_matrix_n_m_s((s.thickness)(r), angle)
                    .map_err(|e| e.to_string())?;
                if d.iter().all(|v| *v == 0.0) { continue; }
                let rows: Vec<BTreeMap<usize, f64>> = (0..3).map(|a|
                    (0..3).map(|b| (b, d[3*a+b])).collect()).collect();
                let factor = Band::factor(&rows)?;
                let node = at(i, j).expect("curvature point belongs to the plate");
                // Engineering curvature is [w_xx,w_yy,2w_xy]. Each root
                // includes sqrt(quarter area)=h/2, so G'G has units N s/m.
                for (quadrant, (di, dj)) in [(-1, -1), (0, -1), (-1, 0), (0, 0)].into_iter().enumerate() {
                    let b = stencil(i, j, di, dj);
                    for column in 0..3 {
                        for a in column..3 {
                            if a - column > factor.b { continue; }
                            let l = factor.l[a * (factor.b + 1) + column + factor.b - a];
                            let scale = 0.5 * h * l * if a == 2 { 2.0 } else { 1.0 };
                            for &(p, value) in &b[a] {
                                if let Some(p) = p {
                                    add(&mut roots, BENDING_ROOT_ROWS_PER_NODE * node + 3 * quadrant + column, p, scale * value);
                                }
                            }
                        }
                    }
                }
            }
            let mut rows = vec![BTreeMap::new(); n];
            for root in &roots {
                for (&i, &a) in root {
                    for (&j, &b) in root { add(&mut rows, i, j, a * b); }
                }
            }
            if rows.iter().chain(&roots).flat_map(|r| r.values()).any(|v| !v.is_finite()) {
                return Err("assembled bending viscosity is not representable".into());
            }
            let rate_bound = rows.iter().enumerate().map(|(i, row)| row.iter()
                .map(|(&j, value)| value.abs() / mass[i].sqrt() / mass[j].sqrt()).sum::<f64>())
                .fold(0.0_f64, f64::max);
            if !rate_bound.is_finite() { return Err("bending-viscosity CFL bound is not representable".into()); }
            Some(ViscousBending { source: source.clone(), angle, c: Csr::from_rows(&rows),
                root: Csr::from_rows(&roots), scratch: vec![0.0; BENDING_ROOT_ROWS_PER_NODE*n], rate_bound,
                dissipated_j: 0.0, last_j: 0.0 })
        } else { None };
        // supports and muffling: springs/dashpots to ground per node
        let mut s0_extra = vec![0.0; n];
        for (k, &p) in xy.iter().enumerate() {
            let r = r_of(p);
            if let Some((r0, r1, kk, cc)) = s.support {
                if r >= r0 && r <= r1 {
                    add(&mut krows, k, k, kk * h * h);
                    s0_extra[k] += cc * h * h / (2.0 * mass[k]);
                }
            }
            if let Some((mx, my, mr, cc)) = s.muffle {
                if ((p[0] - mx).powi(2) + (p[1] - my).powi(2)).sqrt() <= mr {
                    s0_extra[k] += cc * h * h / (2.0 * mass[k]);
                }
            }
        }
        let stiff = Csr::from_rows(&krows);
        let (s0, s1) = if t60_loss {
            // Legacy fitted loss uses the dispersion of the thinnest region.
            // Spatial-density entries select no such uniform-density fit.
            let t_min = thick.iter().cloned().fold(f64::INFINITY, f64::min);
            let rho_t = s.density * t_min;
            let dd = if s.bending { s.young * t_min.powi(3) / (12.0 * (1.0 - nu * nu)) } else { 0.0 };
            let (tt, ddc) = (s.tension / rho_t, dd / rho_t);
            let beta2 = move |f: f64| {
                let om2 = (2.0 * PI * f).powi(2);
                if ddc > 0.0 { (-tt + (tt * tt + 4.0 * ddc * om2).sqrt()) / (2.0 * ddc) } else { om2 / tt }
            };
            sigmas(s.t60, &beta2)
        } else { (0.0, 0.0) };
        let s0v: Vec<f64> = (0..n).map(|k| s0 + s0_extra[k]).collect();
        let area = PI * (s.radius * s.radius - s.hole * s.hole)
            - cutouts
                .iter()
                .map(|c| PI * c.radius * c.radius)
                .sum::<f64>();
        let t_mean = thick.iter().sum::<f64>() / n as f64;
        let berger = if s.nonlinear == Nonlinear::Berger { s.young * t_mean / (2.0 * area * (1.0 - nu)) } else { 0.0 };
        let rest_z: Vec<f64> = xy.iter().map(|&p| (s.rest_height)(r_of(p))).collect();
        if rest_z.iter().any(|z| !z.is_finite()) {
            return Err(format!("{name}: nonfinite rest-surface height"));
        }
        let vk = if s.nonlinear == Nonlinear::VonKarman {
            if s.edge != Edge::Free {
                return Err(format!("{name}: von Karman coupling is implemented for free edges (stress-free rim)"));
            }
            let z0 = rest_z.clone();
            let mut cidx = BTreeMap::new();
            let mut sorted = core.clone();
            sorted.sort_by_key(|&(i, j)| (j, i));
            for (idx, &(i, j)) in sorted.iter().enumerate() {
                cidx.insert((i, j), idx);
            }
            let nb: Vec<[Option<usize>; 9]> = sorted
                .iter()
                .map(|&(i, j)| {
                    [at(i, j), at(i + 1, j), at(i - 1, j), at(i, j + 1), at(i, j - 1), at(i + 1, j + 1), at(i - 1, j + 1), at(i + 1, j - 1), at(i - 1, j - 1)]
                })
                .collect();
            let curv = |v: &[f64], s9: &[Option<usize>; 9]| {
                let g = |o: Option<usize>| o.map_or(0.0, |k| v[k]);
                let h2 = h * h;
                let xx = (g(s9[1]) - 2.0 * g(s9[0]) + g(s9[2])) / h2;
                let yy = (g(s9[3]) - 2.0 * g(s9[0]) + g(s9[4])) / h2;
                let xy_ = (g(s9[5]) - g(s9[6]) - g(s9[7]) + g(s9[8])) / (4.0 * h2);
                (xx, yy, xy_)
            };
            let rest_curv: Vec<_> = nb.iter().map(|s9| curv(&z0, s9)).collect();
            let l0: Vec<f64> = rest_curv.iter().map(|&(a, b, c)| a * b - c * c).collect();
            // Complementary membrane energy, with F=0 outside the core:
            // 1/(2 E t) [Fxx^2 + Fyy^2 - 2 nu Fxx Fyy + 2(1+nu) Fxy^2].
            // Keep the existing mean E*t normalization of q and V, but put
            // the LOCAL reciprocal thickness inside the stress operator.
            // Mixed derivatives live at cell centres. For constant thickness,
            // sum Fxx Fyy = sum Fxy^2 (zero extension), so this reduces exactly
            // to the former Laplacian-squared matrix, including its boundary.
            let nc = sorted.len();
            let mut arows = vec![BTreeMap::new(); nc];
            let h2 = h * h;
            let compliance = |x: f64, y: f64| -> Result<f64, String> {
                let t = (s.thickness)(x.hypot(y));
                if !t.is_finite() || t <= 0.0 {
                    return Err(format!("{name}: membrane thickness must be finite and positive"));
                }
                Ok(t_mean / t)
            };
            for &(i, j) in grid_index.keys() {
                let mut rows = [Vec::new(), Vec::new()];
                for (axis, offsets) in [[(-1, 0), (0, 0), (1, 0)], [(0, -1), (0, 0), (0, 1)]]
                    .iter()
                    .enumerate()
                {
                    for (&(di, dj), weight) in offsets.iter().zip([1.0, -2.0, 1.0]) {
                        if let Some(&c) = cidx.get(&(i + di, j + dj)) {
                            rows[axis].push((c, weight / h2));
                        }
                    }
                }
                let weight = compliance(i as f64 * h, j as f64 * h)?;
                for (a, ra) in rows.iter().enumerate() {
                    for (b, rb) in rows.iter().enumerate() {
                        let q = if a == b { 1.0 } else { -nu };
                        for &(ia, va) in ra {
                            for &(ib, vb) in rb {
                                add(&mut arows, ia, ib, weight * q * va * vb);
                            }
                        }
                    }
                }
            }
            let cells: std::collections::BTreeSet<_> = sorted
                .iter()
                .flat_map(|&(i, j)| [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)])
                .collect();
            for (i, j) in cells {
                let row: Vec<_> = [(0, 0, 1.0), (1, 0, -1.0), (0, 1, -1.0), (1, 1, 1.0)]
                    .iter()
                    .filter_map(|&(di, dj, v)| cidx.get(&(i + di, j + dj)).map(|&c| (c, v / h2)))
                    .collect();
                let weight = 2.0 * (1.0 + nu) * compliance((i as f64 + 0.5) * h, (j as f64 + 0.5) * h)?;
                for &(a, va) in &row {
                    for &(b, vb) in &row {
                        add(&mut arows, a, b, weight * va * vb);
                    }
                }
            }
            let airy = if s.hole > 0.0 { None } else { Some(Band::factor(&arows)?) };
            let (annulus, matrix) = if s.hole > 0.0 {
                let (a, matrix) = annular_membrane::AnnularMembrane::new(&grid_index, &sorted, s, compliance)?;
                (Some(a), matrix)
            } else {
                (None, Csr::from_rows(&arows))
            };
            let na = matrix.n;
            Some(VonKarman { eh: s.young * t_mean, nb, l0, rest_curv, z0, airy, matrix, annulus, f: vec![0.0; na], q: vec![0.0; na], curv: vec![(0.0, 0.0, 0.0); nc] })
        } else {
            None
        };
        Ok(Body {
            name: name.into(), h, n, xy, rest_z, grid_index, mass, s0: s0v, s1, lap, stiff, viscosity, modal: None, shape_damping: None, tension: s.tension, berger, vk,
            w: vec![0.0; n], wp: vec![0.0; n], wn: vec![0.0; n], f: vec![0.0; n], bias: vec![0.0; n], tmp: vec![0.0; n], lw: vec![0.0; n], lwp: vec![0.0; n], g: vec![0.0; n], psi: 0.0, psi_next: 0.0, sav: false, r_prev: 0.0, budget: 0.0, kc: 0.0, cf: vec![], flux_zero: vec![], uneven: (false, None), flux_rows: vec![],
            origin: [0.0; 3], facing: 1.0, radiates: true, area, air_mass: 0.0, head_radiation: None, radiated_j: 0.0,
            film: None, edge: None, uneven_stretch: None, held: None, pillow: None, support_springs: s.support.is_some(), waves_matched: false, slowed: None, surface_t60: s0 > 0.0 || s1 > 0.0, shapes: None,
        })
    }

    /// A chain between two ends that stay where they are pulls the harder the further it is bowed (Kirchhoff,
    /// Carrier): it is longer by `1/2 int w'^2 dx`, and `axial_n_per_m` [N/m] is what the whole of it answers
    /// to being pulled longer. A thrown cable, a belt, a strand of wire.
    pub(crate) fn resist_stretch(&mut self, axial_n_per_m: f64) {
        // V = k dl^2 / 2 with dl = (w' L w) / (2 h)
        self.berger = axial_n_per_m / (2.0 * self.h * self.h);
    }

    /// A 1-D string (a snare wire) of `n` nodes spaced `h`, both ends fixed beyond the last node.
    pub fn string(name: &str, n: usize, h: f64, mass_per_m: f64, tension: f64, t60: f64, x0: f64, y: f64) -> Body {
        let mut lrows = vec![BTreeMap::new(); n];
        for a in 0..n {
            add(&mut lrows, a, a, 2.0);
            if a + 1 < n {
                add(&mut lrows, a, a + 1, -1.0);
                add(&mut lrows, a + 1, a, -1.0);
            }
        }
        let xy = (0..n).map(|k| [x0 + k as f64 * h, y]).collect();
        Body {
            name: name.into(), h, n, xy, rest_z: vec![0.0; n], grid_index: BTreeMap::new(), mass: vec![mass_per_m * h; n],
            s0: vec![6.907755 / t60; n], s1: 0.0, lap: Csr::from_rows(&lrows), stiff: Csr::from_rows(&vec![BTreeMap::new(); n]), viscosity: None, modal: None, shape_damping: None,
            tension: tension / h, berger: 0.0, vk: None, // tension/h: the chain energy T/2 sum (dw)^2/h
            w: vec![0.0; n], wp: vec![0.0; n], wn: vec![0.0; n], f: vec![0.0; n], bias: vec![0.0; n], tmp: vec![0.0; n], lw: vec![0.0; n], lwp: vec![0.0; n], g: vec![0.0; n], psi: 0.0, psi_next: 0.0, sav: false, r_prev: 0.0, budget: 0.0, kc: 0.0, cf: vec![], flux_zero: vec![], uneven: (false, None), flux_rows: vec![],
            origin: [0.0; 3], facing: 1.0, radiates: false, area: 0.0, air_mass: 0.0, head_radiation: None, radiated_j: 0.0,
            film: None, edge: None, uneven_stretch: None, held: None, pillow: None, support_springs: false, waves_matched: false, slowed: None, surface_t60: 6.907755 / t60 > 0.0, shapes: None,
        }
    }

    /// A coiled snare wire: the `string` chain plus the coil's own bending stiffness `bending`
    /// [N m^2], with both ends pinned beyond the last node (w = 0 there, curvature free). The
    /// bending operator B/h^3 lap^2 then shares the chain's sine modes phi_j, with
    /// beta_j^2 = 4/h^2 sin^2(pi j / (2 (n + 1))) and omega_j^2 = (T beta_j^2 + B beta_j^4)/mu,
    /// so the loss is exact per mode: `sigma(omega_j, share_j)` [1/s] at each mode's own discrete
    /// frequency, where share_j = B beta_j^2/(T + B beta_j^2) is the bending part of its potential
    /// energy. No s0 or s1 is used.
    #[allow(clippy::too_many_arguments)]
    pub fn coil(name: &str, n: usize, h: f64, mass_per_m: f64, tension: f64, bending: f64,
        sigma: &dyn Fn(f64, f64) -> Result<f64, String>, x0: f64, y: f64) -> Result<Body, String> {
        if n < 2 || !(h > 0.0 && mass_per_m > 0.0 && tension >= 0.0 && bending > 0.0) {
            return Err(format!("{name}: a coil needs n >= 2 and positive spacing, mass and bending (tension >= 0)"));
        }
        let mut b = Body::string(name, n, h, mass_per_m, tension, f64::INFINITY, x0, y);
        b.s0 = vec![0.0; n];
        b.surface_t60 = false;
        // stiff = (B/h^3) lap lap, lap the chain's (2, -1) stencil with zero ghosts
        let lrows: Vec<BTreeMap<usize, f64>> = (0..n).map(|a| {
            let mut r = BTreeMap::new();
            r.insert(a, 2.0);
            if a > 0 { r.insert(a - 1, -1.0); }
            if a + 1 < n { r.insert(a + 1, -1.0); }
            r
        }).collect();
        let mut krows = vec![BTreeMap::new(); n];
        for (a, row) in lrows.iter().enumerate() {
            for (&mid, &x) in row {
                for (&c, &z) in &lrows[mid] {
                    add(&mut krows, a, c, bending / h.powi(3) * x * z);
                }
            }
        }
        b.stiff = Csr::from_rows(&krows);
        let m = mass_per_m * h;
        let np1 = (n + 1) as f64;
        let mut two_sigma = Vec::with_capacity(n);
        for j in 1..=n {
            let beta2 = 4.0 / (h * h) * (PI * j as f64 / (2.0 * np1)).sin().powi(2);
            let omega = ((tension * beta2 + bending * beta2 * beta2) / mass_per_m).sqrt();
            let share = bending * beta2 / (tension + bending * beta2);
            let s = sigma(omega, share)?;
            if !(s >= 0.0 && s.is_finite()) {
                return Err(format!("{name}: mode {j} at {:.1} Hz has loss {s} 1/s", omega / (2.0 * PI)));
            }
            two_sigma.push(2.0 * s);
        }
        let phi = |j: usize, i: usize| (2.0 / np1).sqrt() * (PI * (j * (i + 1)) as f64 / np1).sin();
        let mut crows = vec![BTreeMap::new(); n];
        for (r, row) in crows.iter_mut().enumerate() {
            for c in 0..n {
                let v: f64 = (1..=n).map(|j| two_sigma[j - 1] * phi(j, r) * phi(j, c)).sum();
                row.insert(c, m * v);
            }
        }
        let rate_bound = two_sigma.iter().cloned().fold(0.0_f64, f64::max);
        b.modal = Some(ModalLoss { c: Csr::from_rows(&crows), rate_bound, dissipated_j: 0.0 });
        Ok(b)
    }

    /// Energy the coil's per-mode loss removed at centred velocity [J].
    pub fn modal_loss_dissipated_j(&self) -> f64 {
        self.modal.as_ref().map_or(0.0, |m| m.dissipated_j)
    }

    /// Add a measured damping ratio to named clamped-membrane shapes of this
    /// clamped full circular head of `radius` (its nodes centred on the rim's
    /// centre). One row `(m, n, zeta)` per mode: m nodal diameters and n nodal
    /// circles counting the rim, `radiation::ModeShape::new(m, n)`, in both
    /// parities for m >= 1. Each shape takes the extra decay rate zeta * omega,
    /// omega its in-vacuo frequency on this head's own linear operator (the
    /// Rayleigh quotient the head radiation's receipt uses). The loss adds to
    /// every loss the head already carries and replaces none: it is positive
    /// semidefinite, so it only removes energy. `source` names the rows in the
    /// receipt. A shell, a second attach, no rows, a repeated or n = 0 row, a
    /// ratio outside (0, 1) and a shape this grid does not resolve refuse.
    /// Returns the receipt lines.
    pub fn attach_shape_damping(&mut self, radius: f64, rows: &[(usize, usize, f64)], source: &str) -> Result<Vec<String>, String> {
        if self.vk.is_some() || self.n < 2 || !(self.tension > 0.0) {
            return Err(format!("{}: shape damping applies to clamped tensioned heads, not shells", self.name));
        }
        if self.shape_damping.is_some() {
            return Err(format!("{}: shape damping attaches once", self.name));
        }
        if rows.is_empty() || !(radius > 0.0 && radius.is_finite()) {
            return Err(format!("{}: shape damping needs rows and a positive finite radius", self.name));
        }
        let limit = 2.0 * PI * radius / (radiation::NODES_PER_WAVELENGTH * self.h);
        let (mut mphi, mut unit, mut two_sigma) = (Vec::new(), Vec::new(), Vec::new());
        let (mut names, mut lines) = (Vec::new(), Vec::new());
        for (index, &(m, n, zeta)) in rows.iter().enumerate() {
            if !(zeta > 0.0 && zeta < 1.0) {
                return Err(format!("{}: shape damping ratio {zeta} of ({m},{n}) is not in (0, 1)", self.name));
            }
            if n == 0 || rows[..index].iter().any(|r| r.0 == m && r.1 == n) {
                return Err(format!("{}: shape damping row ({m},{n}) has no nodal circle or is repeated", self.name));
            }
            let shape = radiation::ModeShape::new(m, n);
            if shape.zero > limit || m as f64 > limit {
                return Err(format!("{}: this grid cannot resolve the ({m},{n}) shape (j_mn {:.3} > {limit:.3})", self.name, shape.zero));
            }
            for &sine in if m == 0 { &[false][..] } else { &[false, true][..] } {
                let phi: Vec<f64> = self.xy.iter().map(|p| shape.value(p[0] / radius, p[1] / radius, sine)).collect();
                let mut k_phi = vec![0.0; self.n];
                self.stiff.mul_add(&phi, 1.0, &mut k_phi);
                self.lap.mul_add(&phi, self.tension, &mut k_phi);
                let num = dot(&phi, &k_phi);
                let den: f64 = phi.iter().zip(&self.mass).map(|(a, w)| a * a * w).sum();
                if !(num > 0.0 && den > 0.0 && num.is_finite() && den.is_finite()) {
                    return Err(format!("{}: the ({m},{n}) shape has no positive in-vacuo frequency on this head", self.name));
                }
                let omega = (num / den).sqrt();
                let norm = den.sqrt();
                let u: Vec<f64> = phi.iter().map(|a| a / norm).collect();
                mphi.push(u.iter().zip(&self.mass).map(|(a, w)| a * w).collect::<Vec<f64>>());
                unit.push(u);
                two_sigma.push(2.0 * zeta * omega);
                let name = format!("({m},{n}){}", if m == 0 { "" } else if sine { "s" } else { "c" });
                lines.push(format!("{name} {:.1} Hz {:.2} % -> {:.2} 1/s", omega / (2.0 * PI), 100.0 * zeta, zeta * omega));
                names.push(name);
            }
        }
        // The Gram matrix of the mass-normalised shapes has a unit diagonal;
        // M^-1 C has the eigenvalues of D^1/2 G D^1/2, D = diag(2 sigma).
        let count = unit.len();
        let (mut overlap, mut pair, mut bound) = (0.0_f64, (0, 0), 0.0_f64);
        for i in 0..count {
            let mut row = 0.0;
            for j in 0..count {
                let g = dot(&mphi[i], &unit[j]);
                row += (two_sigma[i] * two_sigma[j]).sqrt() * g.abs();
                if i != j && g.abs() > overlap {
                    overlap = g.abs();
                    pair = (i, j);
                }
            }
            bound = bound.max(row);
        }
        let largest = two_sigma.iter().cloned().fold(0.0_f64, f64::max);
        let receipt = vec![
            format!(
                "shape damping ({source}): measured damping ratios on {count} clamped-membrane shapes of this head, each adding ratio x its in-vacuo frequency on this head to its decay rate, on top of every loss the head already carries: {}",
                lines.join("; ")
            ),
            format!(
                "shape damping overlap: the sampled shapes are not exact grid modes; largest off-diagonal Gram term {overlap:.2e} ({} with {}); rate bound {bound:.2} 1/s (Gershgorin over the {count}x{count} Gram matrix) against 2 max sigma {largest:.2} 1/s",
                names[pair.0], names[pair.1]
            ),
        ];
        self.shape_damping = Some(ShapeDamping { mphi, two_sigma, rate_bound: bound, dissipated_j: 0.0, folded: None });
        Ok(receipt)
    }

    /// Energy the shape damping removed at centred velocity [J].
    pub fn shape_damping_dissipated_j(&self) -> f64 {
        self.shape_damping.as_ref().map_or(0.0, |s| s.dissipated_j)
    }

    /// A lumped rigid mass (stick, beater, hi-hat rod).
    pub fn point(name: &str, mass: f64) -> Body {
        Body {
            name: name.into(), h: 1.0, n: 1, xy: vec![[0.0, 0.0]], rest_z: vec![0.0], grid_index: BTreeMap::new(), mass: vec![mass],
            s0: vec![0.0], s1: 0.0, lap: Csr::from_rows(&[BTreeMap::new()]), stiff: Csr::from_rows(&[BTreeMap::new()]), viscosity: None, modal: None, shape_damping: None,
            tension: 0.0, berger: 0.0, vk: None,
            w: vec![0.0], wp: vec![0.0], wn: vec![0.0], f: vec![0.0], bias: vec![0.0], tmp: vec![0.0], lw: vec![0.0], lwp: vec![0.0], g: vec![0.0], psi: 0.0, psi_next: 0.0, sav: false, r_prev: 0.0, budget: 0.0, kc: 0.0, cf: vec![], flux_zero: vec![], uneven: (false, None), flux_rows: vec![],
            origin: [0.0; 3], facing: 1.0, radiates: false, area: 0.0, air_mass: 0.0, head_radiation: None, radiated_j: 0.0,
            film: None, edge: None, uneven_stretch: None, held: None, pillow: None, support_springs: false, waves_matched: false, slowed: None, surface_t60: false, shapes: None,
        }
    }

    /// Independent oscillators as one body, a "node" each: unit masses, these stiffnesses [1/s^2] and these
    /// losses [1/s], by which each falls as exp(-loss t). The modes of a rod or a plate, for one.
    pub fn oscillators(name: &str, stiffness: &[f64], loss: &[f64]) -> Body {
        assert_eq!(stiffness.len(), loss.len(), "{name}: one loss for each oscillator");
        let n = stiffness.len();
        let springs: Vec<BTreeMap<usize, f64>> = stiffness.iter().enumerate()
            .map(|(i, k)| if *k > 0.0 { BTreeMap::from([(i, *k)]) } else { BTreeMap::new() }).collect();
        let zero = vec![0.0; n];
        Body {
            n,
            xy: vec![[0.0, 0.0]; n],
            rest_z: zero.clone(),
            mass: vec![1.0; n],
            s0: loss.to_vec(),
            lap: Csr::from_rows(&vec![BTreeMap::new(); n]),
            stiff: Csr::from_rows(&springs),
            w: zero.clone(),
            wp: zero.clone(),
            wn: zero.clone(),
            f: zero.clone(),
            bias: zero.clone(),
            tmp: zero.clone(),
            lw: zero.clone(),
            lwp: zero.clone(),
            g: zero,
            ..Body::point(name, 1.0)
        }
    }

    /// The rate [1/s] at which this body's own losses let a shape with phi' M phi = 1 fall, less its radiation.
    pub(crate) fn loss_on(&self, phi: &[f64]) -> f64 {
        let mut loss: f64 = phi.iter().zip(&self.mass).zip(&self.s0).map(|((p, m), s)| m * s * p * p).sum();
        if self.s1 > 0.0 {
            loss += self.s1 * (1.0 / (self.h * self.h)) * self.lap.mass_flux_quadratic(phi, &self.mass);
        }
        if let Some(v) = &self.viscosity {
            loss += 0.5 * v.c.quad(phi);
        }
        if let Some(m) = &self.modal {
            loss += 0.5 * m.c.quad(phi);
        }
        loss
    }

    /// Attach the exterior load of a clamped full circular head of `radius`
    /// (its nodes centred on the rim's centre) from `table` in `gas`. Mass
    /// and stiffness are this body's own; returns the receipt lines. The
    /// optional compact net-volume resistance [Pa s/m^3] is compared with the
    /// baked volume shapes in the receipt; on a head carrying a film law (the
    /// load then retains every resolved shape) the volume shapes (0,n>=2) also
    /// take the baffled load less its share.
    pub fn attach_head_radiation(&mut self, table: &radiation::RadiationTable, radius: f64, gas: &GasState,
        compact_volume_resistance: Option<f64>) -> Result<Vec<String>, String> {
        self.attach_head_radiation_impl(table, radius, gas, compact_volume_resistance, None)
    }

    pub fn attach_head_radiation_with_viscous(
        &mut self,
        table: &radiation::RadiationTable,
        radius: f64,
        gas: &GasState,
        compact_volume_resistance: Option<f64>,
        coincidence_hz: f64,
    ) -> Result<Vec<String>, String> {
        self.attach_head_radiation_impl(
            table,
            radius,
            gas,
            compact_volume_resistance,
            Some(coincidence_hz),
        )
    }

    fn attach_head_radiation_impl(
        &mut self,
        table: &radiation::RadiationTable,
        radius: f64,
        gas: &GasState,
        compact_volume_resistance: Option<f64>,
        coincidence_hz: Option<f64>,
    ) -> Result<Vec<String>, String> {
        // Air loading is the same physics whatever the head's own loss: a
        // sourced bending viscosity or a film law composes with it (its force
        // is explicit, the air mass implicit). Shallow shells are not clamped films.
        if self.vk.is_some() || self.n < 2 {
            return Err(format!("{}: head radiation applies to clamped tensioned heads, not shells", self.name));
        }
        if self.slowed.is_some() {
            return Err(format!("{}: its slowed shapes hold the place of an air load", self.name));
        }
        let (stiff, lap, tension) = (&self.stiff, &self.lap, self.tension);
        let stiffness = |v: &[f64]| {
            let mut out = vec![0.0; v.len()];
            stiff.mul_add(v, 1.0, &mut out);
            lap.mul_add(v, tension, &mut out);
            out
        };
        let viscous = coincidence_hz.map(|fc| (self.mass.iter().sum::<f64>() / self.area, fc));
        // A head whose own loss is modelled (a film law on its bending operator,
        // the viscous layer) has its air mass and viscous layer on every shape
        // the grid resolves, not only the table's: the load then also needs the
        // piston's share of each volume shape.
        let extend = (self.film.is_some() || viscous.is_some()).then(|| {
            if self.air_mass > 0.0 {
                self.air_mass / (self.area * self.area)
            } else {
                0.0
            }
        });
        let mut load = radiation::ModalAirLoad::new_with_losses(
            table,
            radius,
            self.h,
            &self.xy,
            &self.mass,
            &stiffness,
            gas,
            compact_volume_resistance,
            viscous,
            extend,
        )?;
        if let Some(film) = self.film.as_deref() {
            // The load's loaded frequencies use the card's E; the law's E' differs (not iterated).
            // E' rises with frequency, so the retained band's ends bound the difference.
            let (low, high) = load.loaded_hz;
            let (at_low, at_high) = (film.law.storage(low), film.law.storage(high));
            let shift = (at_low.sqrt() - 1.0)
                .abs()
                .max((at_high.sqrt() - 1.0).abs());
            let note = format!(
                "; the film law is this head's own, on its bending operator, not in this load; each shape's load is read at its loaded frequency on the card's E, not the law's E', which is {:+.1} % against it at the lowest retained shape ({low:.0} Hz) and {:+.1} % at the highest ({high:.0} Hz); a shape's frequency differs from the one its load is read at by about half that times its bending share, at most {:.1} % (pure bending)",
                100.0 * (at_low - 1.0),
                100.0 * (at_high - 1.0),
                100.0 * shift
            );
            if let Some(scope) = load
                .receipt
                .iter_mut()
                .find(|line| line.starts_with("head radiation scope:"))
            {
                scope.push_str(&note);
            }
        }
        let receipt = load.receipt.clone();
        self.head_radiation = Some(Box::new(load));
        self.kc = 0.0; // the implicit air mass is prepared with the update coefficients
        Ok(receipt)
    }

    pub fn head_radiation(&self) -> Option<&radiation::ModalAirLoad> {
        self.head_radiation.as_deref()
    }

    /// Energy the head-radiation resistance removed, at centred velocity [J].
    pub fn head_radiated_j(&self) -> f64 {
        self.radiated_j
    }

    /// Make this plate's bending operator the film's generalized-Maxwell law
    /// `law` (moduli relative to the plate's own E, the card's), on every grid
    /// mode. The tension (a pre-stress) and the Berger in-plane stretching
    /// stay elastic. Returns the receipt lines. A shallow shell, a plate
    /// without bending, one whose stiffness operator also holds support
    /// springs, one with another bending loss or the fitted T60 surface loss
    /// (which already lumps the film's), a second law, or a law attached after
    /// the head radiation refuses.
    pub fn attach_film_maxwell(&mut self, law: film::FilmLaw) -> Result<Vec<String>, String> {
        if self.vk.is_some() || self.n < 2 || self.stiff.col.is_empty() {
            return Err(format!(
                "{}: a film law needs a flat plate's bending operator",
                self.name
            ));
        }
        if self.support_springs {
            return Err(format!(
                "{}: this stiffness operator also holds support springs, not the bending operator alone",
                self.name
            ));
        }
        if self.film.is_some() {
            return Err(format!("{}: a film law attaches once", self.name));
        }
        if self.viscosity.is_some() || self.modal.is_some() || self.surface_t60 {
            return Err(format!(
                "{}: a film law and another bending loss, or the fitted T60 surface loss that lumps it, are exclusive",
                self.name
            ));
        }
        if self.head_radiation.is_some() {
            return Err(format!(
                "{}: attach the film law before the head radiation, so that the load retains every shape the grid resolves",
                self.name
            ));
        }
        // The highest grid mode at the card's E (tension and bending), before the law is attached.
        let top_hz = self.max_rate2().sqrt() / (2.0 * PI);
        let (lo, hi) = law.band_hz;
        let place = if top_hz < lo {
            format!(
                "below the curve's {lo} Hz, where the law continues it, law tan delta {:.4} there",
                law.tan_delta(top_hz)
            )
        } else if top_hz <= hi {
            format!(
                "inside the curve's band, law tan delta {:.4} there",
                law.tan_delta(top_hz)
            )
        } else {
            format!(
                "ABOVE the curve's {hi} Hz: the modes above it take the law's own continuation, not the curve"
            )
        };
        let lines = vec![
            law.receipt(),
            format!(
                "film law on the bending operator: every grid mode carries it, the highest at {top_hz:.0} Hz ({place}); below {lo} Hz the law continues the curve; tension (a pre-stress) and the Berger in-plane stretching stay elastic"
            ),
            "film law time stepping: fs-material's exact linear-ramp branch recursion (GeneralizedMaxwell::step) on the field K q; its heat (dt/tau)|q_mid|^2_K per branch closes the discrete energy, and admission uses the glassy modulus".to_string(),
        ];
        self.film = Some(Box::new(film::FilmField::new(law, self.n)));
        Ok(lines)
    }

    /// The attached film law, if any.
    pub fn film_law(&self) -> Option<&film::FilmLaw> {
        self.film.as_deref().map(|f| &f.law)
    }

    /// Heat the film law's branches have dissipated [J] (the midpoint heat that
    /// closes `discrete_energy`; see `film`).
    pub fn film_heat_j(&self) -> f64 {
        self.film.as_deref().map_or(0.0, |f| f.heat_j)
    }

    /// The film law's heat in the last step [J].
    pub fn film_step_j(&self) -> f64 {
        self.film.as_deref().map_or(0.0, |f| f.last_j)
    }

    /// Put a pillow's law (`pillow::fit`) on the nodes its patch covers, by the
    /// muffle dashpot's rule (node within the patch radius of its centre): the
    /// law's dashpot joins `s0` there, as a muffle of that value would, and its
    /// Maxwell branches step with the plate (`pillow`). Attaches once, before
    /// the body steps (the update coefficients and the stability bound read it).
    pub fn attach_pillow(&mut self, law: &pillow::PillowLaw) -> Result<String, String> {
        if self.vk.is_some() || self.n < 2 || self.stiff.col.is_empty() {
            return Err(format!("{}: a pillow lies on a flat plate's patch", self.name));
        }
        if self.surface_t60 {
            return Err(format!("{}: a fitted T60 already lumps this head's loss; a pillow needs a head without it", self.name));
        }
        if self.pillow.is_some() {
            return Err(format!("{}: a pillow attaches once", self.name));
        }
        if !self.cf.is_empty() {
            return Err(format!("{}: attach a pillow before the body steps", self.name));
        }
        let (mx, my, mr) = law.pillow.patch;
        let nodes: Vec<usize> = (0..self.n)
            .filter(|&k| ((self.xy[k][0] - mx).powi(2) + (self.xy[k][1] - my).powi(2)).sqrt() <= mr)
            .collect();
        if nodes.is_empty() {
            return Err(format!("{}: the pillow's patch {:?} covers no node", self.name, law.pillow.patch));
        }
        let branches = law.branches();
        if branches.iter().any(|&(e, tau)| !(e.is_finite() && e > 0.0 && tau.is_finite() && tau > 0.0))
            || !(law.r_inf.is_finite() && law.r_inf >= 0.0)
        {
            return Err(format!("{}: a pillow law needs a finite nonnegative dashpot and positive branches", self.name));
        }
        for &k in &nodes {
            self.s0[k] += law.r_inf * self.h * self.h / (2.0 * self.mass[k]);
        }
        let area = self.h * self.h;
        let line = format!(
            "{}: pillow branches on {} nodes ({:.4} m^2), dashpot {:.1} Pa s/m and {} branches",
            self.name,
            nodes.len(),
            area * nodes.len() as f64,
            law.r_inf,
            branches.len()
        );
        self.pillow = Some(Box::new(pillow::PatchBranches::new(nodes, area, &branches)));
        Ok(line)
    }

    /// Heat a pillow's branches have dissipated [J] (closes `discrete_energy`
    /// with the branches' storage; its dashpot, in `s0`, has no joule account).
    pub fn pillow_heat_j(&self) -> f64 {
        self.pillow.as_deref().map_or(0.0, |p| p.heat_j)
    }

    /// The number of nodes a pillow's patch covers (0 without one).
    pub fn pillow_nodes(&self) -> usize {
        self.pillow.as_deref().map_or(0, |p| p.nodes().len())
    }

    #[cfg(test)]
    pub(crate) fn node_s0(&self) -> &[f64] {
        &self.s0
    }

    pub fn node_at(&self, x: f64, y: f64) -> Option<usize> {
        self.grid_index.get(&((x / self.h).round() as i64, (y / self.h).round() as i64)).copied()
    }

    /// Finite-difference weights of dw/dx and dw/dy at node `i`: central between the two
    /// neighbours, one-sided where the plate ends on one side (empty where it ends on both).
    pub fn slope(&self, i: usize) -> [Vec<(usize, f64)>; 2] {
        let (gi, gj) = ((self.xy[i][0] / self.h).round() as i64, (self.xy[i][1] / self.h).round() as i64);
        let at = |di: i64, dj: i64| self.grid_index.get(&(gi + di, gj + dj)).copied();
        let ih = 1.0 / self.h;
        let d = |p: Option<usize>, m: Option<usize>| match (p, m) {
            (Some(p), Some(m)) => vec![(p, 0.5 * ih), (m, -0.5 * ih)],
            (Some(p), None) => vec![(p, ih), (i, -ih)],
            (None, Some(m)) => vec![(i, ih), (m, -ih)],
            (None, None) => vec![],
        };
        [d(at(1, 0), at(-1, 0)), d(at(0, 1), at(0, -1))]
    }

    // A work-conjugate point trace. Missing corners with positive load
    // leave the point unsupported, even if there is a node close by.
    fn bilinear_footprint(&self, x: f64, y: f64) -> Option<Vec<(usize, f64)>> {
        let (gx, gy) = (x / self.h, y / self.h);
        if !(gx.abs() < i64::MAX as f64 && gy.abs() < i64::MAX as f64) {
            return None;
        }
        let (i, j) = (gx.floor() as i64, gy.floor() as i64);
        let (tx, ty) = (gx - i as f64, gy - j as f64);
        let corners = [
            ((i, j), (1.0 - tx) * (1.0 - ty)),
            ((i + 1, j), tx * (1.0 - ty)),
            ((i, j + 1), (1.0 - tx) * ty),
            ((i + 1, j + 1), tx * ty),
        ];
        let mut point = Vec::with_capacity(4);
        for (cell, weight) in corners {
            if weight != 0.0 {
                point.push((*self.grid_index.get(&cell)?, weight));
            }
        }
        Some(point)
    }

    /// A point load on nine nodes, by the quadratic B-spline of the grid. Like the bilinear weights it keeps force
    /// and moment; unlike them it takes hold of the grid almost equally wherever the point lies between the nodes,
    /// so that a small body meets one sheet and not a pattern of nodes. None where a loaded node is missing.
    #[must_use]
    pub fn spline_footprint(&self, x: f64, y: f64) -> Option<Vec<(usize, f64)>> {
        let along = |p: f64| {
            let near = (p / self.h).round();
            let t = p / self.h - near;
            ((near.abs() < 1e15).then_some(near as i64), [0.5 * (0.5 - t).powi(2), 0.75 - t * t, 0.5 * (0.5 + t).powi(2)])
        };
        let ((i, across), (j, up)) = (along(x), along(y));
        let (i, j) = (i? - 1, j? - 1);
        let mut nodes = Vec::with_capacity(9);
        for (a, wa) in (0i64..).zip(across) {
            for (b, wb) in (0i64..).zip(up) {
                if wa * wb > 0.0 {
                    nodes.push((*self.grid_index.get(&(i + a, j + b))?, wa * wb));
                }
            }
        }
        Some(nodes)
    }

    /// A point contact uses bilinear grid weights, preserving its position and total force.
    /// A finite felt face uses equally weighted nodes within `radius`. At an incomplete
    /// boundary cell, retain the nearest-node fallback rather than extrapolating off the body.
    pub fn footprint(&self, x: f64, y: f64, radius: f64) -> Vec<(usize, f64)> {
        if radius == 0.0 && let Some(point) = self.bilinear_footprint(x, y) {
            return point;
        }
        let mut v: Vec<usize> = (0..self.n)
            .filter(|&k| ((self.xy[k][0] - x).powi(2) + (self.xy[k][1] - y).powi(2)).sqrt() <= radius)
            .collect();
        if v.is_empty() {
            let k = (0..self.n)
                .min_by(|&a, &b| {
                    let da = (self.xy[a][0] - x).powi(2) + (self.xy[a][1] - y).powi(2);
                    let db = (self.xy[b][0] - x).powi(2) + (self.xy[b][1] - y).powi(2);
                    da.partial_cmp(&db).unwrap()
                })
                .unwrap();
            v.push(k);
        }
        let w = 1.0 / v.len() as f64;
        v.into_iter().map(|k| (k, w)).collect()
    }

    pub fn nodes(&self) -> usize {
        self.n
    }

    /// Linear elastic forces and the constant bias into `f` (overwrites).
    fn linear_forces(&mut self) {
        // the one Laplacian product of the step: tension, Berger stretch and loss all reuse it
        for x in self.lw.iter_mut() {
            *x = 0.0;
        }
        // a body without neighbours (`oscillators`, a point) has no slope to take
        if !self.lap.col.is_empty() { self.lap.mul_add(&self.w, 1.0, &mut self.lw); }
        let t = self.tension;
        for ((f, b), l) in self.f.iter_mut().zip(&self.bias).zip(&self.lw) {
            *f = b - t * l;
        }
        if let Some(uneven) = &self.uneven_stretch {
            uneven.mul_add(&self.w, -1.0, &mut self.f);
        }
        if !self.stiff.col.is_empty() {
            if let Some(film) = self.film.as_deref_mut() {
                // K w is kept for the film law's branches (`predict`); f gets the
                // same -K w as below, and the law's difference from it in `predict`.
                film.sw.fill(0.0);
                self.stiff.mul_add(&self.w, 1.0, &mut film.sw);
                for (f, s) in self.f.iter_mut().zip(&film.sw) {
                    *f -= s;
                }
            } else {
                self.stiff.mul_add(&self.w, -1.0, &mut self.f);
            }
        }
    }

    /// Whether the stretch differs from place to place, so that its energy has many ways to change.
    fn stretches_locally(&self) -> bool {
        self.vk.is_some() || self.held.is_some()
    }

    /// Nonlinear potential V(w) >= 0 and its gradient into `g`; returns V.
    fn nonlinear_gradient(&mut self) -> f64 {
        for x in self.g.iter_mut() {
            *x = 0.0;
        }
        let mut v = 0.0;
        if self.berger > 0.0 {
            // V = berger/4 (w' L w)^2, grad = berger (w' L w) L w
            let sq: f64 = self.w.iter().zip(&self.lw).map(|(a, b)| a * b).sum();
            v += 0.25 * self.berger * sq * sq;
            let c = self.berger * sq;
            for (g, l) in self.g.iter_mut().zip(&self.lw) {
                *g += c * l;
            }
        }
        if let Some(held) = self.held.as_deref_mut() {
            v += held.pull(&self.w, &mut self.g);
        }
        if let Some(vk) = self.vk.as_mut() {
            let h2 = self.h * self.h;
            let w = &self.w;
            let VonKarman { eh, nb, rest_curv, airy, f, q, curv, annulus, z0, .. } = vk;
            let eh = *eh;
            if let Some(annulus) = annulus {
                if let Some(energy) = annulus.stretch(w, z0, eh, h2, q, f, &mut self.g) {
                    return (v + energy).max(0.0);
                }
                annulus.prepare_load(w, z0);
                annulus.solve_with(f, |c| {
                    let qc = annulus.prepared_load_row(c, eh);
                    q[c] = qc;
                    qc
                });
                v += h2 / (2.0 * eh) * f.iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f64>();
                annulus.gradient(w, z0, f, h2, &mut self.g);
                return v.max(0.0);
            }
            let u = |o: Option<usize>| o.map_or(0.0, |k| w[k]);
            let airy = airy.as_ref().expect("simply-connected plate retains its Airy factor");
            // q = -E t (l(w + z0) - l(z0)) per core node, built row by row inside the Airy solve's
            // forward sweep (it fills that sweep's latency chain); A F = q
            airy.solve_with(f, |c| {
                let s9 = &nb[c];
                let xx = (u(s9[1]) - 2.0 * u(s9[0]) + u(s9[2])) / h2;
                let yy = (u(s9[3]) - 2.0 * u(s9[0]) + u(s9[4])) / h2;
                let xy = (u(s9[5]) - u(s9[6]) - u(s9[7]) + u(s9[8])) / (4.0 * h2);
                // Expand l(w + z0) - l(z0) before evaluating: adding a tiny
                // displacement to z0 can erase it, as can subtracting the
                // two nearly equal curvature products. Keep the rest tangent.
                let (zx, zy, zxy) = rest_curv[c];
                let qc = -eh * (xx * yy - xy * xy + xx * zy + yy * zx - 2.0 * xy * zxy);
                q[c] = qc;
                curv[c] = (xx + zx, yy + zy, xy + zxy);
                qc
            });
            // V = h^2/(2 E t) F' A F with A F = q; the force h^2 (dq/dw)' F is -grad V
            v += h2 / (2.0 * eh) * f.iter().zip(q.iter()).map(|(a, b)| a * b).sum::<f64>();
            for (c, s9) in nb.iter().enumerate() {
                let (xx, yy, xy) = curv[c];
                let fc = f[c]; // h^2 (area) times the 1/h^2 of each stencil weight
                let mut put = |o: Option<usize>, val: f64| {
                    if let Some(k) = o {
                        self.g[k] -= fc * val;
                    }
                };
                put(s9[1], yy);
                put(s9[2], yy);
                put(s9[0], -2.0 * yy - 2.0 * xx);
                put(s9[3], xx);
                put(s9[4], xx);
                let gx = -0.5 * xy;
                put(s9[5], gx);
                put(s9[6], -gx);
                put(s9[7], -gx);
                put(s9[8], gx);
            }
        }
        v.max(0.0)
    }

    /// Leapfrog step from the forces in `f`. The nonlinear potential enters through a scalar
    /// auxiliary variable psi = sqrt(2 V) (Bilbao, Ducceschi and Zama): the update stays explicit
    /// (one Sherman-Morrison rank-one correction) and conserves a discrete energy
    /// 1/2 |dw/dt|^2_M + 1/2 w'Kw + 1/2 psi^2, so the nonlinearity cannot destabilise it.
    /// Per-node update coefficients for step `k`: [1/a, 2m/k^2, (1 - s0 k) m/k^2, 2 s1 m/k] with
    /// a = m (1 + s0 k)/k^2. Mass and loss are fixed once stepping starts.
    fn coefs(&mut self, k: f64) {
        if self.kc == k && self.cf.len() == self.n {
            return;
        }
        let k2 = k * k;
        self.cf = (0..self.n)
            .map(|i| {
                let (m, s0k) = (self.mass[i], self.s0[i] * k);
                [k2 / (m * (1.0 + s0k)), 2.0 * m / k2, (1.0 - s0k) * m / k2, 2.0 * self.s1 * m / k]
            })
            .collect();
        self.flux_zero = (0..self.n).map(|i| self.lap.flux_zero_row(i, &self.mass)).collect();
        #[cfg(test)]
        for z in &mut self.flux_zero {
            *z = flux_tests::hooked(*z);
        }
        self.flux_rows = (0..self.n).filter(|&i| !self.flux_zero[i]).collect();
        self.even_out();
        self.kc = k;
        if let Err(e) = self.prepare_head_radiation(k) {
            // Instrument::validate_head_radiation refuses this at build time
            // for the instrument's own clock; another clock cannot reach here.
            panic!("{e}");
        }
    }

    /// Where the sheet's mass varies, take its internal loss from weights multiplied out once, if that was asked for.
    fn even_out(&mut self) {
        self.uneven.1 = (self.uneven.0 && self.vk.is_some() && self.s1 > 0.0 && !self.flux_rows.is_empty())
            .then(|| uneven_flux::UnevenFlux::new(&self.lap, &self.mass)).flatten();
    }

    /// Every w and wp is at most f64::MAX/4 in magnitude. That excludes NaN and infinity and keeps
    /// every (w_j - wp_j) - (w_i - wp_i) finite, so a `flux_zero` row's correction is exactly +0.0.
    fn flux_state_bounded(&self) -> bool {
        const BOUND: f64 = f64::MAX / 4.0;
        let within = |ok: bool, x: &f64| ok & (x.abs() <= BOUND);
        self.w.iter().fold(true, within) & self.wp.iter().fold(true, within)
    }

    /// Factor the implicit air mass and centered radiation resistance at
    /// step `k` (with the volume column when the piston air mass is present).
    fn prepare_head_radiation(&mut self, k: f64) -> Result<(), String> {
        let Some(load) = self.head_radiation.as_deref_mut() else { return Ok(()) };
        let mu = if self.air_mass > 0.0 { self.air_mass / (self.area * self.area * k * k) } else { 0.0 };
        let ia: Vec<f64> = (0..self.n).map(|i| k * k / (self.mass[i] * (1.0 + self.s0[i] * k))).collect();
        let volume = (mu > 0.0).then_some((self.h * self.h, mu));
        load.prepare(k, &ia, volume).map_err(|e| format!("{}: {e}", self.name))
    }

    fn predict(&mut self, k: f64) {
        self.internal_forces(k);
        self.free_motion(k);
    }

    /// What the body's own losses and nonlinear stretch push with, on top of what is already in `f`: added there,
    /// except the gradient loss, which is in `tmp` for `free_motion`, and the stretch, `-g psi`, when `sav` is set.
    fn internal_forces(&mut self, k: f64) {
        self.coefs(k);
        let n = self.n;
        if let Some(film) = self.film.as_deref_mut() {
            // The branches advance once per step here (not in `linear_forces`,
            // which the admission's power iteration also calls).
            film.advance(&self.w, &self.wp, &mut self.f, k, &self.stiff);
        }
        self.advance_edge(k);
        if let Some(pillow) = self.pillow.as_deref_mut() {
            pillow.advance(&self.w, &self.wp, &mut self.f, k);
        }
        if let Some(viscous) = &self.viscosity {
            for i in 0..n { self.tmp[i] = self.w[i] - self.wp[i]; }
            // Backward velocity preserves the existing diagonal contact and
            // SAV compliance. Its additional explicit stability bound is
            // dt² lambda_K + 2 dt lambda_C < 4; see discrete_energy below.
            viscous.c.mul_add(&self.tmp, -1.0 / k, &mut self.f);
        }
        if let Some(modal) = &self.modal {
            // the same backward velocity and admission as the viscous law
            for i in 0..n { self.tmp[i] = self.w[i] - self.wp[i]; }
            modal.c.mul_add(&self.tmp, -1.0 / k, &mut self.f);
        }
        if let Some(shape) = &mut self.shape_damping {
            // the same backward velocity and admission as the modal loss
            for i in 0..n { self.tmp[i] = self.w[i] - self.wp[i]; }
            shape.mul_add(&self.tmp[..n], -1.0 / k, &mut self.f[..n]);
        }
        if self.s1 > 0.0 {
            // div(m grad velocity), not m Lap(velocity): the latter is not
            // symmetric when thickness varies and can create mechanical energy.
            let ih2 = 1.0 / (self.h * self.h);
            if let Some(uneven) = &self.uneven.1 {
                // `wn` is written last in this step: free until then.
                for ((x, a), b) in self.wn[..n].iter_mut().zip(&self.w[..n]).zip(&self.wp[..n]) { *x = a - b; }
                for ((t, a), b) in self.tmp[..n].iter_mut().zip(&self.lw[..n]).zip(&self.lwp[..n]) { *t = -(a - b) * ih2; }
                uneven.add_extra(&self.wn[..n], -ih2, &mut self.tmp[..n]);
            } else if self.flux_state_bounded() {
                // A marked row's c / m_i is +0.0 / m_i = +0.0 (see `flux_zero_row`), so this pass is
                // the expression below with that +0.0, in the same order: the add stays (-0.0 + 0.0
                // is +0.0). The unmarked rows are then recomputed with their own sum.
                for ((t, a), b) in self.tmp[..n].iter_mut().zip(&self.lw[..n]).zip(&self.lwp[..n]) {
                    *t = -((a - b) + 0.0) * ih2;
                }
                for &i in &self.flux_rows {
                    let correction = self.lap.mass_flux_correction(i, &self.w, &self.wp, &self.mass);
                    self.tmp[i] = -((self.lw[i] - self.lwp[i]) + correction / self.mass[i]) * ih2;
                }
            } else {
                for i in 0..self.n {
                    let correction = self.lap.mass_flux_correction(i, &self.w, &self.wp, &self.mass);
                    self.tmp[i] = -((self.lw[i] - self.lwp[i]) + correction / self.mass[i]) * ih2;
                }
            }
        }
        let nl = self.berger > 0.0 || self.stretches_locally();
        let mut scale = 0.0;
        if nl {
            let v = self.nonlinear_gradient();
            let root = (2.0 * v).sqrt();
            if self.stretches_locally() {
                // psi is advanced along g only, so it drifts from sqrt(2V): on a live grid it wandered
                // between 0.5 and 1.5 times sqrt(2V) within 2 s, scaling the shell's curvature
                // stiffness (which a shallow shell carries entirely in V) by that factor. Pull it back
                // to sqrt(2V) at the half step without adding energy the losses did not remove:
                // lowering psi only removes energy; raising it spends at most the last step's loss.
                // Zero is a physical previous potential, not an uninitialized
                // sentinel: keep the same half-step average through zero.
                let target = 0.5 * (root + self.r_prev);
                if self.psi > target {
                    self.psi = target;
                } else {
                    self.psi = (self.psi * self.psi + 2.0 * self.budget).sqrt().min(target);
                }
                self.r_prev = root;
            }
            if root > 0.0 {
                let ir = 1.0 / root;
                for x in self.g.iter_mut() {
                    *x *= ir;
                }
                scale = 1.0;
            } else {
                for x in self.g.iter_mut() {
                    *x = 0.0;
                }
            }
        }
        self.sav = scale > 0.0;
    }

    /// Where the forces in `f` and those of `internal_forces` take the body in this step, before any contact.
    fn free_motion(&mut self, k: f64) {
        let n = self.n;
        let scale = if self.sav { 1.0 } else { 0.0 };
        let k2 = k * k;
        let gwp: f64 = if scale > 0.0 { dot(&self.g, &self.wp) } else { 0.0 };
        let sc = self.psi - 0.25 * gwp;
        // air mass on the volume motion: (M_r / A^2) u u' with u = h^2 per node, implicit
        let h2 = self.h * self.h;
        let mu = if self.air_mass > 0.0 { self.air_mass / (self.area * self.area * k2) } else { 0.0 };
        let vol_prev = if mu > 0.0 { self.w.iter().zip(&self.wp).map(|(a, b)| 2.0 * a - b).sum::<f64>() * h2 } else { 0.0 };
        let extra = if mu > 0.0 { mu * h2 * vol_prev } else { 0.0 };
        if let Some(load) = self.head_radiation.as_deref_mut() {
            load.load_rhs(&self.w[..n], &self.wp[..n], k);
        }
        let (cf, w, wp, f, g) = (&self.cf[..n], &self.w[..n], &self.wp[..n], &self.f[..n], &self.g[..n]);
        let (wn, tmp) = (&mut self.wn[..n], &mut self.tmp[..n]);
        let s1 = self.s1 > 0.0;
        let modal: &[f64] = self.head_radiation.as_deref().map_or(&[], |load| &load.rhs);
        for i in 0..n {
            let [_, cw, cwp, cs1] = cf[i];
            let mut rhs = cw * w[i] - cwp * wp[i] + f[i] + extra;
            if !modal.is_empty() {
                rhs += modal[i];
            }
            if s1 {
                rhs += cs1 * tmp[i];
            }
            if scale > 0.0 {
                rhs -= g[i] * sc;
            }
            wn[i] = rhs;
        }
        solve_body_response(cf, g, self.sav, h2, mu, self.head_radiation.as_deref_mut(), wn, k);
    }

    /// After contacts have adjusted `wn`: advance the auxiliary variable consistently.
    fn finish(&mut self, k: f64) {
        let mut bending_loss = 0.0;
        if let Some(viscous) = &mut self.viscosity {
            for i in 0..self.n { self.tmp[i] = self.wn[i] - self.wp[i]; }
            viscous.scratch.fill(0.0);
            viscous.root.mul_add(&self.tmp, 1.0, &mut viscous.scratch);
            // dt * ||G v_center||², with v_center=(wn-wp)/(2dt).
            // The squares are nonnegative without clipping or an empirical
            // decay correction. This is not an additional thermal update.
            bending_loss = dot(&viscous.scratch, &viscous.scratch) / (4.0 * k);
            viscous.last_j = bending_loss;
            viscous.dissipated_j += bending_loss;
        }
        if let Some(modal) = &mut self.modal {
            for i in 0..self.n { self.tmp[i] = self.wn[i] - self.wp[i]; }
            // dt v_center' C v_center, v_center = (wn - wp)/(2 dt); C is positive semidefinite
            let loss = modal.c.quad(&self.tmp) / (4.0 * k);
            modal.dissipated_j += loss;
            bending_loss += loss;
        }
        if let Some(shape) = &mut self.shape_damping {
            let n = self.n;
            // dt v_center' C v_center, v_center = (wn - wp)/(2 dt); C is positive semidefinite
            let loss = shape.quad_over(&self.wn[..n], &self.w[..n], &self.wp[..n], &mut self.tmp[..n]) / (4.0 * k);
            shape.dissipated_j += loss;
            bending_loss += loss;
        }
        if let Some(load) = self.head_radiation.as_deref_mut() {
            let radiated = load.radiated(&self.wn, k);
            self.radiated_j += radiated;
            bending_loss += radiated;
        }
        if self.stretches_locally() {
            // energy the loss terms removed over this step (the budget for raising psi next step):
            // Refresh at zero nonlinear gradient too: otherwise a zero-work
            // step retains credit already allocated by the previous step.
            // Both losses use centered velocity. Backward s1 forces also
            // change the -dt/4 v_half'C v_half numerical storage in
            // discrete_energy; that reversible change is not damping credit.
            let ih2 = 1.0 / (self.h * self.h);
            let mut d0 = 0.0;
            for i in 0..self.n {
                let dv = self.wn[i] - self.wp[i];
                d0 += self.mass[i] * self.s0[i] * dv * dv;
                self.tmp[i] = dv;
            }
            let d1 = match &self.uneven.1 {
                Some(uneven) => uneven.loss(&self.tmp[..self.n]),
                None if self.s1 > 0.0 => self.lap.mass_flux_quadratic(&self.tmp, &self.mass),
                None => 0.0,
            };
            self.budget = (d0 + self.s1 * ih2 * d1) / (2.0 * k) + bending_loss;
        }
        if self.sav {
            let d: f64 = self.g.iter().zip(&self.wn).zip(&self.wp).map(|((g, a), b)| g * (a - b)).sum();
            self.psi_next = self.psi + 0.5 * d;
        } else {
            self.psi_next = self.psi;
        }
    }

    /// The diagonal part of displacement per unit force. It is the complete
    /// response only when no SAV or air-load column couples the nodes.
    #[inline]
    fn compliance(&self, i: usize, k: f64) -> f64 {
        if self.kc == k && i < self.cf.len() { self.cf[i][0] } else { k * k / (self.mass[i] * (1.0 + self.s0[i] * k)) }
    }

    #[inline]
    fn nonlocal_response(&self) -> bool {
        self.sav || self.air_mass > 0.0 || self.head_radiation.is_some()
    }

    /// Replace a force assembled in `tmp` by its displacement response at
    /// this step. Contacts and friction use the same frozen SAV gradient and
    /// cached air-load factor as the free prediction, without allocating.
    fn solve_force_response(&mut self, k: f64) {
        // The operator is linear: no force, no displacement. Most samples
        // carry contacts that are near but not touching.
        if self.tmp.iter().all(|&force| force == 0.0) {
            return;
        }
        let h2 = self.h * self.h;
        let mu = if self.air_mass > 0.0 { self.air_mass / (self.area * self.area * k * k) } else { 0.0 };
        solve_body_response(&self.cf, &self.g, self.sav, h2, mu,
            self.head_radiation.as_deref_mut(), &mut self.tmp, k);
    }

    /// Assemble signed force footprints, including repeated nodes, into the
    /// existing scratch and apply the prepared response once.
    fn footprint_response(&mut self, body: usize, a: &[(usize, usize, f64)], sa: f64,
        b: &[(usize, usize, f64)], sb: f64, k: f64) {
        self.tmp.fill(0.0);
        for &(bi, i, w) in a {
            if bi == body { self.tmp[i] += sa * w; }
        }
        for &(bi, i, w) in b {
            if bi == body { self.tmp[i] += sb * w; }
        }
        self.solve_force_response(k);
    }

    fn rotate(&mut self) {
        std::mem::swap(&mut self.wp, &mut self.w);
        std::mem::swap(&mut self.w, &mut self.wn);
        std::mem::swap(&mut self.lwp, &mut self.lw); // L wp of the next step is this step's L w
        self.psi = self.psi_next;
    }

    /// After setting w or wp directly (initial conditions), refresh the stored L wp.
    /// A film's and an edge's branches relax: the set state has no history.
    pub fn sync(&mut self) {
        for x in self.lwp.iter_mut() {
            *x = 0.0;
        }
        self.lap.mul_add(&self.wp, 1.0, &mut self.lwp);
        if let Some(film) = self.film.as_deref_mut() {
            film.reset();
        }
        if let Some(edge) = self.edge.as_deref_mut() {
            edge.reset();
        }
        if let Some(pillow) = self.pillow.as_deref_mut() {
            pillow.reset();
        }
    }

    /// Largest eigenvalue of M^-1 K for the LINEAR stiffness (power iteration on the symmetric
    /// form). The nonlinear part is handled by the auxiliary variable and needs no CFL headroom.
    pub fn max_rate2(&mut self) -> f64 {
        let n = self.n;
        let mut v: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.5).collect();
        let mut lam = 0.0;
        let saved = self.w.clone();
        for _ in 0..300 {
            for i in 0..n {
                self.w[i] = v[i] / self.mass[i].sqrt();
            }
            let bias = std::mem::replace(&mut self.bias, vec![0.0; n]);
            self.linear_forces();
            self.bias = bias;
            if let Some(film) = self.film.as_deref() {
                // A film law's bending stiffness reaches its glassy modulus within a step.
                let excess = film.law.glassy() - 1.0;
                for (f, s) in self.f.iter_mut().zip(&film.sw) {
                    *f -= excess * s;
                }
            }
            self.subtract_glassy_edge();
            if let Some(pillow) = self.pillow.as_deref() {
                // A pillow's branches reach their glassy springs within a step.
                pillow.subtract_glassy(&self.w, &mut self.f);
            }
            let y: Vec<f64> = (0..n).map(|i| -self.f[i] / self.mass[i].sqrt()).collect();
            let norm = reference_inertia::spectral_norm(&y);
            let vn = reference_inertia::spectral_norm(&v);
            if !norm.is_finite() || !vn.is_finite() || vn == 0.0 {
                // A failed estimate must not become a zero rate on its next
                // iterate. The existing tail restores the original motion.
                lam = f64::INFINITY;
                break;
            }
            lam = norm / vn.max(1e-300);
            if !lam.is_finite() {
                lam = f64::INFINITY;
                break;
            }
            if norm == 0.0 {
                break;
            }
            v = y.iter().map(|a| a / norm).collect();
        }
        self.w = saved;
        lam
    }

    /// Largest eigenvalue of M^-1 (K + B), B the stiffness of the nonlinear potential linearised
    /// about the rest state (a shallow shell's curvature stiffness), by power iteration.
    pub fn max_rate2_with_shell(&mut self) -> f64 {
        let n = self.n;
        let saved = (self.w.clone(), self.g.clone());
        let mut v: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 / 101.0 - 0.5).collect();
        let mut lam = 0.0;
        let eps = 1e-9;
        // Annular strain is quadratic in displacement. Its rest derivative
        // gives the exact tangent with one constant sparse Jacobian, rather
        // than rebuilding the full nonlinear strain at every power iterate.
        // This changes setup only; rendering still evaluates the full energy.
        let mut tangent = self.vk.as_ref().and_then(|vk| vk.annulus.as_ref()
            .map(|a| (a.rest_jacobian(&vk.z0), vec![0.0; vk.f.len()])));
        for _ in 0..400 {
            let vn = reference_inertia::spectral_norm(&v);
            if !vn.is_finite() || vn == 0.0 {
                lam = f64::INFINITY;
                break;
            }
            for i in 0..n {
                self.w[i] = v[i] / vn / self.mass[i].sqrt();
            }
            let bias = std::mem::replace(&mut self.bias, vec![0.0; n]);
            self.linear_forces();
            self.bias = bias;
            let gradient_divisor = if let Some((j, airy)) = tangent.as_mut() {
                let vk = self.vk.as_ref().unwrap();
                vk.annulus.as_ref().unwrap().rest_hessian_apply(j, &self.w,
                    vk.eh, self.h * self.h, airy, &mut self.g);
                1.0
            } else {
                // Simply-connected/other bodies retain their existing path.
                let xs = self.w.clone();
                for i in 0..n {
                    self.w[i] = eps * xs[i];
                }
                self.nonlinear_gradient();
                eps
            };
            let y: Vec<f64> = (0..n).map(|i| (-self.f[i] + self.g[i] / gradient_divisor) / self.mass[i].sqrt()).collect();
            let norm = reference_inertia::spectral_norm(&y);
            if !norm.is_finite() {
                lam = f64::INFINITY;
                break;
            }
            lam = norm;
            if norm == 0.0 {
                break;
            }
            v = y;
        }
        self.w = saved.0;
        self.g = saved.1;
        lam
    }

    /// K x alone (bending, tension, supports; the snare-wire bias excluded), without the
    /// curvature Hessian: the linear part of [`Body::rest_stiffness_apply`]. State is restored.
    pub fn linear_stiffness_apply(&mut self, x: &[f64]) -> Result<Vec<f64>, String> {
        let n = self.n;
        if x.len() != n || x.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: linear stiffness needs {n} finite nodal values", self.name));
        }
        let saved = (self.w.clone(), self.f.clone(), self.lw.clone());
        let bias = std::mem::replace(&mut self.bias, vec![0.0; n]);
        self.w.copy_from_slice(x);
        self.linear_forces();
        let out: Vec<f64> = self.f.iter().map(|f| -f).collect();
        self.bias = bias;
        (self.w, self.f, self.lw) = saved;
        Ok(out)
    }

    /// (K + B) x about the rest state, for offline modal analysis: the linear forces (bending,
    /// tension, supports; the snare-wire bias excluded) plus the Hessian B of the nonlinear
    /// potential at w = 0, by a central difference of its gradient,
    /// B x = (grad V(eps x) - grad V(-eps x)) / (2 eps), eps = 1e-12 m. The difference cancels the
    /// quadratic term, leaving an O(eps^2) truncation; the Airy load expands l(w + z0) - l(z0)
    /// analytically, so a small step costs no cancellation. Measured on the kit cymbals (.372):
    /// K's asymmetry falls as eps^2 down to its roundoff floor near 2e-15 at 1e-12 m. The same two
    /// owners (linear_forces, nonlinear_gradient); the body's state is restored.
    pub fn rest_stiffness_apply(&mut self, x: &[f64]) -> Result<Vec<f64>, String> {
        self.rest_stiffness_apply_step(x, 1e-12)
    }

    /// [`Body::rest_stiffness_apply`] with an explicit central-difference step `eps` [m], for
    /// attributing its error: truncation scales as eps^2, the Airy solve's roundoff does not.
    pub fn rest_stiffness_apply_step(&mut self, x: &[f64], eps: f64) -> Result<Vec<f64>, String> {
        let n = self.n;
        if !(eps.is_finite() && eps > 0.0) {
            return Err(format!("{}: central-difference step must be positive and finite", self.name));
        }
        if x.len() != n || x.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: rest stiffness needs {n} finite nodal values", self.name));
        }
        let saved = (self.w.clone(), self.g.clone(), self.f.clone(), self.lw.clone());
        let bias = std::mem::replace(&mut self.bias, vec![0.0; n]);
        self.w.copy_from_slice(x);
        self.linear_forces();
        let mut out: Vec<f64> = self.f.iter().map(|f| -f).collect();
        for sign in [1.0, -1.0] {
            for i in 0..n {
                self.w[i] = sign * eps * x[i];
            }
            self.linear_forces(); // the Berger term reads this w's Laplacian
            self.nonlinear_gradient();
            for i in 0..n {
                out[i] += sign * self.g[i] / (2.0 * eps);
            }
        }
        self.bias = bias;
        (self.w, self.g, self.f, self.lw) = saved;
        Ok(out)
    }

    /// Diagnostics between steps: (psi, sqrt(2 V(w))) of the auxiliary variable.
    pub fn sav_state(&mut self) -> (f64, f64) {
        let v = self.nonlinear_gradient();
        (self.psi, (2.0 * v).sqrt())
    }

    /// Legacy s0/s1 prescription (including the minimum support s0), not the
    /// selected tensor law. Use `bending_viscosity` for sourced bending loss.
    pub fn loss(&self) -> (f64, f64) {
        (self.s0.iter().cloned().fold(f64::INFINITY, f64::min), self.s1)
    }

    /// Irreversible curvature-rate loss at centered velocity, in joules.
    /// Supports, contact, air and numerical dissipation are separate accounts.
    pub fn bending_loss_dissipated_j(&self) -> f64 {
        self.viscosity.as_ref().map_or(0.0, |v| v.dissipated_j)
    }
    pub fn bending_viscosity(&self) -> Option<(&PlaneStressViscosity, f64)> {
        self.viscosity.as_ref().map(|v| (&v.source, v.angle))
    }

    /// Staggered structural and attached-air energy.
    /// For an isolated body, each loss pairs with its centered-velocity work.
    /// Backward-velocity gradient, curvature and modal losses need the negative
    /// dt/4 v'C v stored-energy correction and their explicit damping CFL;
    /// this correction is never reported as material heat. Centered head
    /// radiation adds positive air inertia and dissipates without that correction.
    /// Coupling/contact/source work belongs to the complete instrument balance.
    /// With a film law it includes the branches' storage, and the law's midpoint heat is one more loss;
    /// a yielding edge's and a pillow's branches likewise (`attach_edge_loss`, `edge_heat_j`;
    /// `attach_pillow`, `pillow_heat_j`).
    pub fn discrete_energy(&self, k: f64) -> f64 {
        let velocity: Vec<f64> = self.w.iter().zip(&self.wp).map(|(w, wp)| (w - wp) / k).collect();
        let mut kw = vec![0.0; self.n];
        // A film law keeps e_inf of the card's bending stiffness; its branches hold the rest.
        let bending = self.film.as_deref().map_or(1.0, |f| f.e_inf());
        self.stiff.mul_add(&self.w, bending, &mut kw);
        self.lap.mul_add(&self.w, self.relaxed_tension(), &mut kw);
        if let Some(uneven) = &self.uneven_stretch {
            uneven.mul_add(&self.w, 1.0, &mut kw);
        }
        let film = self
            .film
            .as_deref()
            .map_or(0.0, |f| f.stored_j(&self.w, &self.wp))
            + self.edge_stored_j()
            + self.pillow.as_deref().map_or(0.0, |p| p.stored_j(&self.w, &self.wp));
        let kinetic = self.mass.iter().zip(&velocity).map(|(m, v)| 0.5*m*v*v).sum::<f64>();
        let volume_air = if self.air_mass > 0.0 {
            let mean_velocity = self.h * self.h * velocity.iter().sum::<f64>() / self.area;
            0.5 * self.air_mass * mean_velocity * mean_velocity
        } else { 0.0 };
        let correction = self.viscosity.as_ref().map_or(0.0, |v| k * v.c.quad(&velocity) / 4.0)
            + self.modal.as_ref().map_or(0.0, |m| k * m.c.quad(&velocity) / 4.0)
            + self.shape_damping.as_ref().map_or(0.0, |s| k * s.quad(&velocity) / 4.0)
            + if self.s1 > 0.0 {
                k * self.s1 / (2.0 * self.h * self.h)
                    * self.lap.mass_flux_quadratic(&velocity, &self.mass)
            } else { 0.0 };
        // Centered radiation resistance removes energy directly; unlike the
        // explicit viscous law, it needs no negative stored-energy correction.
        let air = self.head_radiation.as_deref().map_or(0.0, |load| {
            let p: Vec<f64> = load.cols.iter().map(|c| dot(c, &velocity)).collect();
            let mut a = vec![0.0; p.len()];
            radiation::ModalAirLoad::apply(&load.mass, &p, &mut a);
            0.5 * dot(&p, &a)
        });
        kinetic + volume_air + air + film + 0.5 * dot(&self.wp, &kw) + 0.5 * self.psi * self.psi - correction
    }

    /// Structural kinetic + linear potential + auxiliary energy at the half
    /// step (diagnostics). `discrete_energy` also includes attached air loads.
    pub fn energy(&self, k: f64) -> f64 {
        let mut e = 0.0;
        for i in 0..self.n {
            let v = (self.w[i] - self.wp[i]) / k;
            e += 0.5 * self.mass[i] * v * v;
        }
        let mid: Vec<f64> = (0..self.n).map(|i| 0.5 * (self.w[i] + self.wp[i])).collect();
        let (bending, film) = self
            .film
            .as_deref()
            .map_or((1.0, 0.0), |f| (f.e_inf(), f.elastic_j()));
        e + 0.5 * self.relaxed_tension() * self.lap.quad(&mid)
            + 0.5 * self.uneven_stretch.as_ref().map_or(0.0, |uneven| uneven.quad(&mid))
            + 0.5 * bending * self.stiff.quad(&mid)
            + film
            + self.edge_elastic_j()
            + self.pillow.as_deref().map_or(0.0, |p| p.elastic_j())
            + 0.5 * self.psi * self.psi
    }
}

/// Apply the inverse used by a body's prediction to an unscaled nodal RHS.
/// Its operator is `D + gg'/4 + mu uu' + U (A/k² + B/2k) U'`, omitting
/// inactive terms, with `D^-1 = cf[][0]` and `u_i = h²`. The SAV gradient
/// is frozen during prediction/contact/friction; the modal-plus-volume
/// Woodbury factor is cached at setup. Its SAV projection is evaluated once
/// per prediction and reused for subsequent port queries; `load_rhs` clears
/// it after the next gradient evaluation. No factorization or allocation
/// occurs here. A local force can move remote nodes through the air inertia,
/// centered radiation, or nonlinear storage.
fn solve_body_response(
    cf: &[[f64; 4]], g: &[f64], sav: bool, h2: f64, mu: f64,
    load: Option<&mut radiation::ModalAirLoad>, response: &mut [f64], k: f64,
) {
    let n = response.len();
    if !sav && mu == 0.0 && load.is_none() {
        // Nothing couples the nodes: each answers for itself.
        for (x, c) in response.iter_mut().zip(cf) { *x *= c[0]; }
        return;
    }
    let cached_sav = sav && load.as_ref().is_some_and(|load| {
        load.prepared.as_ref().is_some_and(|p| p.k == k && p.sav_schur.is_some())
    });
    let (mut gy, mut gzg, mut uy, mut uzu, mut gzu) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let ia = cf[i][0];
        response[i] *= ia;
        if sav {
            gy += g[i] * response[i];
            if !cached_sav {
                let z = g[i] * ia;
                gzg += g[i] * z;
                gzu += h2 * z;
            }
        }
        if mu > 0.0 {
            uy += h2 * response[i];
            uzu += h2 * h2 * ia;
        }
    }
    if let Some(load) = load {
        // V = [u?, modal shapes], Q = C_V^-1 + V'D^-1V,
        // b = V'D^-1 g, y = V'D^-1 rhs. The remaining SAV correction is
        // c_g = (g'D^-1 rhs - b'Q^-1y)/(4 + g'D^-1g - b'Q^-1b).
        let prepared = load.prepared.as_mut().filter(|p| p.k == k)
            .expect("prepared for this step with the update coefficients");
        if !sav {
            // A non-SAV query ends this projection's lifetime, including for
            // callers that switch back without an intervening prediction.
            prepared.sav_schur = None;
        }
        let off = usize::from(prepared.with_volume);
        let size = off + load.cols.len();
        if off == 1 {
            load.y[0] = uy;
            if sav && !cached_sav { load.b[0] = gzu; }
        }
        radiation::project(&load.cols, load.par.as_ref(), load.fold.as_mut(), response, &mut load.y[off..size]);
        if sav && !cached_sav {
            // b_r = sum_i u_ri (g_i D^-1_i), each column's `.sum()` in ascending node, eight columns at a time
            load.ga.clear();
            load.ga.extend(g.iter().zip(cf).map(|(g, a)| g * a[0]));
            radiation::project_in_order(&load.cols, load.par.as_ref(), load.fold.as_mut(), &load.ga, &mut load.b[off..size]);
        }
        radiation::cholesky_solve(&prepared.chol, size, &mut load.y[..size]);
        let cg = if sav {
            let denominator = match prepared.sav_schur {
                Some(value) => value,
                None => {
                    load.w2[..size].copy_from_slice(&load.b[..size]);
                    radiation::cholesky_solve(&prepared.chol, size, &mut load.w2[..size]);
                    let value = 4.0 + gzg - dot(&load.b[..size], &load.w2[..size]);
                    prepared.sav_schur = Some(value);
                    value
                }
            };
            let cg = (gy - dot(&load.b[..size], &load.y[..size])) / denominator;
            for (y, w2) in load.y[..size].iter_mut().zip(&load.w2[..size]) {
                *y -= w2 * cg;
            }
            cg
        } else { 0.0 };
        let start = if off == 1 { h2 * load.y[0] } else { 0.0 };
        radiation::spread(&load.cols, load.par.as_ref(), load.fold.as_mut(), start, &load.y[off..size], &mut load.corr);
        for i in 0..n {
            let zg = if sav { g[i] * cf[i][0] } else { 0.0 };
            response[i] -= zg * cg + load.corr[i] * cf[i][0];
        }
        return;
    }
    let (cg, cu) = match (sav, mu > 0.0) {
        (false, false) => (0.0, 0.0),
        (true, false) => (gy / (4.0 + gzg), 0.0),
        (false, true) => (0.0, uy / (1.0 / mu + uzu)),
        (true, true) => {
            let (a11, a12, a22) = (4.0 + gzg, gzu, 1.0 / mu + uzu);
            let det = a11 * a22 - a12 * a12;
            ((a22 * gy - a12 * uy) / det, (a11 * uy - a12 * gy) / det)
        }
    };
    if cg != 0.0 || cu != 0.0 {
        let hc = h2 * cu;
        for i in 0..n {
            let zg = if sav { g[i] * cf[i][0] } else { 0.0 };
            response[i] -= zg * cg + hc * cf[i][0];
        }
    }
}

// --------------------------------------------------------------------- couplings
/// Lumped adiabatic air between heads: p = -(rho c^2 / V) dV, dV = sum of outward volume.
#[derive(Clone)]
pub struct Cavity {
    pub heads: Vec<usize>,
    pub volume: f64,
    pub port: Option<Port>,
}

/// The enclosed air beyond a `Cavity`'s lumped (uniform) term: acoustic modes of the closed space, each one
/// spring `kappa = rho c^2 / (V Lambda)` between the heads' projected outward volume `Y = sum_i g_i w_i`
/// (`g_i = h^2 psi(x_i)`, the mode's shape at the node) and an air coordinate `X` of mass `kappa / omega^2`.
/// The mode's pressure amplitude is `-kappa (Y - X)` and pushes node `i` with `g_i` times it, so heads and air
/// exchange energy without making any: held heads leave `X` ringing at the mode's frequency. The leapfrog air
/// step uses `wt2 = (2 - 2 cos(omega k)) / k^2`, so a held-head mode rings at `omega` exactly. Lossless unless
/// `sigma` and `layers` are given: then each mode carries the viscothermal boundary-layer loss on shell and
/// heads as Pierce's two layers with their half-order law (`AirLayers`). The viscous layer acts on the air's
/// kinetic energy and the thermal layer on its potential energy, each loss growing as `sqrt(omega)`. At the
/// mode's own frequency they give its `sigma`, so a held-head mode rings down as `exp(-sigma_m t)`.
/// Earlier forms, which this law replaces:
/// - 9d3b26242 damped `2 sigma_m dX/dt`, the air coordinate's own velocity, which overcharged the loss below the
///   air modes.
/// - Form B (79988cd3e) put a dashpot `2 sigma_m kappa_m / wt2_m` on the stretch. Below the air modes it charged
///   only about `sigma_m (omega / omega_m)^4` of the kinetic share, a lower bound; above them it overcharged the
///   loss, by about `sigma_m (omega / omega_m)^2` of the air spring's share.
///
/// An empty `sigma` is the lossless step, bit for bit. Modes that differ only
/// in their axial order share one shape on a head and differ there by a sign (`(-1)^p` on the far head), so
/// the weights are stored per shape: `shape[m]` is mode `m`'s shape, and `heads` holds per head body its
/// weights shape-major (`g` of shape `s` at node `i` is `weights[s * n + i]`) and per mode its sign there.
/// The step projects and loads once per shape, the same sums as per mode.
/// A vent contributes its outward volume displacement times the aperture-mean pressure shape to `Y`.
/// The SAME shape maps modal pressure back onto the vent's inertance, preserving pressure/flow work.
#[derive(Clone)]
pub struct AirModes {
    pub kappa: Vec<f64>,
    pub wt2: Vec<f64>,
    pub x: Vec<f64>,
    pub xp: Vec<f64>,
    pub shape: Vec<usize>,
    pub heads: Vec<(usize, Vec<f64>, Vec<f64>)>,
    /// `(cavity index, aperture-mean shape per mode)` for each attached lumped vent.
    /// Shapes are dimensionless and signed; a nodal aperture may have zero coupling.
    pub ports: Vec<(usize, Vec<f64>)>,
    /// Scratch for the projected volumes, then the pressure amplitudes, of one step.
    pub y: Vec<f64>,
    /// Scratch per shape: a head's projection on it, then the pressure it carries there.
    pub q: Vec<f64>,
    /// Per mode, the amplitude decay rate [1/s] of the wall boundary layers at the mode's own frequency (opt-in);
    /// empty = lossless.
    pub sigma: Vec<f64>,
    /// The wall boundary layers that carry `sigma` (opt-in, with it): `None` = lossless. Stepping a non-empty
    /// `sigma` without them is refused.
    pub layers: Option<AirLayers>,
}

/// Points of the half-order fit's least squares, log-spaced over its band; its error is read on a grid ten times
/// finer.
const LAYER_FIT_POINTS: usize = 400;
/// The fit's poles per decade, from a thirtieth of the band's lowest (warped) frequency to thirty times its highest.
const LAYER_POLES_PER_DECADE: f64 = 3.0;
/// Relative least-squares weight of the reactive quadrature. The full-band
/// loss still has to pass its independent 1% gate. This is a numerical fit
/// weight, not a material parameter or a correction to a mode's frequency.
const LAYER_REACTANCE_WEIGHT: f64 = 0.1;
/// The largest relative error the fit may leave in either layer's loss over its band.
pub const LAYER_FIT_TOLERANCE: f64 = 0.01;

/// The wall boundary layers of a set of `AirModes` (opt-in): Pierce's two layers with their half-order law
/// (Acoustics 1981, sec. 10-4), each mode's share taken from `cylinder::cylinder_mode_wall_sigma_parts`.
/// - The viscous layer dissipates in proportion to `sqrt(omega)` times the air's kinetic energy in the mode. It
///   acts on the air coordinate's own velocity `V` as the impedance `A_v sqrt(i omega)`.
/// - The thermal layer dissipates in proportion to `sqrt(omega)` times the air's potential (pressure) energy.
///   It softens the air spring to `kappa - A_t (i omega)^(-1/2)`, to first order in the layer's thickness as
///   Pierce's theory is, and the heads take that force with the spring's. The softening grows toward low
///   frequency and stops, below the fit's band, at `sum_j G_j` (`softening`). That reaches about 20 % on a drum's
///   lossiest high modes, but only below about 1 Hz; on tom-12's modes it is under 1 % from 60 Hz up.
/// - Both half-order operators come from one few-pole fit per clock, `sum_j w_j p / (p + xi_j)` with
///   non-negative weights, each pole stepped by the trapezoid rule:
///   - Viscous: a dashpot `c_j` from `X` to a free mass `c_j / xi_j`.
///   - Thermal: a Maxwell arm (spring `G_j`, dashpot `G_j / xi_j`) on the stretch, with `kappa - sum G_j` left as
///     the spring at rest.
///   The fit is made in the leapfrog's own discrete domain (the trapezoid's warped frequency and the scheme's
///   `sin(omega k) / (omega k)` decay factor), so the stepped loss follows the law. The poles are numerical
///   (`LAYER_POLES_PER_DECADE`), not physics, and the band is 20 Hz to the smaller of 20 kHz and a fifth of the
///   rate. Loss is fitted over that whole band; the reactive quadrature is fitted over the admitted modes'
///   frequency range. Both use the same nonnegative pole weights, retaining the passive realization.
///   The worst relative error left in either layer's loss over the band is in `fit_error`, and above
///   `LAYER_FIT_TOLERANCE` the layers are refused. `reactance_fit_error` reports the separate residual over
///   `resonance_band`; it is not a bound on the response outside that band or on a coupled pole.
/// - Each mode scales the fit so that, at its own frequency, the viscous part decays at its viscous share and the
///   thermal part at its thermal share, so the mode rings down at its `sigma`. The layers' reactance also lowers
///   its frequency. The law's first-order shift is `sigma / (2 pi)` Hz. Fitting both quadratures resolves
///   the missing frequency shift of the former loss-only fit without adding a pitch correction or changing
///   the time step. Finite clock and pole-fit errors remain explicit and must converge under refinement.
/// - Away from its own frequency a mode's loss follows the half-order law on both sides:
///   - Below it, where `X` follows the heads, the viscous layer scrubs the air the heads carry.
///   - Above it, where `X` barely moves, the thermal layer takes the air spring's share.
/// - Energy: the viscous elements are exactly passive. The thermal arms can raise the discrete energy in a step
///   by at most `sum_mj G_mj k xi_j (s+ - 2s + s-)^2 / 64`, their share of the stretch's second difference.
/// - Admission: none is needed. The viscous elements are centred on `X`, and the arms' instantaneous stiffness
///   plus the spring at rest is at most `kappa`.
/// - Not modelled: loss inside the air, the heads' own motion in the layers, and coupling between modes through
///   the layers.
#[derive(Clone)]
pub struct AirLayers {
    /// The clock the poles were fitted on [s]; stepping on another clock is refused.
    pub k: f64,
    /// The poles [1/s], shared by every mode, and each one's trapezoid gain `k xi / (1 + k xi / 2)`.
    pub xi: Vec<f64>,
    pub gain: Vec<f64>,
    /// Per mode, the viscous and thermal shares of its decay rate at its own frequency [1/s].
    pub sigma_viscous: Vec<f64>,
    pub sigma_thermal: Vec<f64>,
    /// Per pole and mode (one pole's modes side by side): the viscous dashpots `c / (1 + k xi / 2)` on `X`'s centred velocity, and
    /// the thermal arms' stiffnesses `G / (1 + k xi / 2)` on the stretch.
    pub visc: Vec<f64>,
    pub arm: Vec<f64>,
    /// Per mode: the air spring at rest, `kappa - sum_j G_j`, and the viscous dashpots' sum.
    pub kappa_rest: Vec<f64>,
    pub visc_sum: Vec<f64>,
    /// State per pole and mode at the last half step, zero at rest: the viscous elements' low-passed air
    /// velocity, and the thermal arms' low-passed stretch.
    pub u: Vec<f64>,
    pub r: Vec<f64>,
    /// The fit's band [Hz], and its worst relative error there in the viscous and the thermal loss.
    pub band: (f64, f64),
    pub fit_error: (f64, f64),
    /// Admitted mode-frequency range [Hz] used for the reactive quadrature,
    /// and its worst relative fit errors (viscous, thermal) on a finer grid.
    /// These precede each mode's exact loss normalization and are not pole-error bounds.
    pub resonance_band: (f64, f64),
    pub reactance_fit_error: (f64, f64),
    /// The largest static softening of an air spring, `sum_j G_j / kappa`, over the modes.
    pub softening: f64,
    /// Scratch of one step, per mode: stretch, pressure, the viscous arms' force and the centred velocity.
    work: [Vec<f64>; 4],
}

/// One pole's response on the leapfrog's clock: the trapezoid-stepped `p / (p + xi)` at `omega`, which is the
/// continuous one at the warped frequency `(2 / k) tan(omega k / 2)`.
/// Returns (Re, Im, 1 - Re), computing the last term without subtraction:
/// the thermal spring correction is `-G xi / (p + xi)`, not `G p / (p + xi)`.
fn layer_pole(k: f64, omega: f64, xi: f64) -> (f64, f64, f64) {
    let w = 2.0 / k * (0.5 * omega * k).tan();
    let d = w * w + xi * xi;
    (w * w / d, w * xi / d, xi * xi / d)
}

/// The half-order law's shapes on the leapfrog's clock, both up to a constant: the viscous loss term
/// `omega^(1/2)` (the real part of the impedance on `X`'s centred velocity) and the thermal loss term
/// `omega^(-1/2) sin(omega k) / (omega k)` (the imaginary part of the stretch's stiffness). The leapfrog's
/// eigenvalue derivative is `M (1 - z^-2) / k^2`, so a loss term's decay is `Im(delta) k / (2 M sin(omega k))`
/// against `Im(delta) / (2 M omega)` in continuous time.
fn layer_targets(k: f64, omega: f64) -> (f64, f64) {
    (omega.sqrt(), (omega * k).sin() / (omega * k) / omega.sqrt())
}

impl AirLayers {
    /// Fits the half-order law on the clock `k`, then scales it to each mode (`kappa`, `wt2` as in `AirModes`)
    /// so that at its own frequency the viscous part decays at `sigma_viscous` and the thermal part at
    /// `sigma_thermal`. Refused: mismatched lengths, a negative or non-finite share, a mode outside the band, a
    /// fit worse than `LAYER_FIT_TOLERANCE`, or an air spring the thermal layer would soften to nothing.
    pub fn new(k: f64, kappa: &[f64], wt2: &[f64], sigma_viscous: &[f64], sigma_thermal: &[f64]) -> Result<AirLayers, String> {
        let nm = kappa.len();
        if wt2.len() != nm || sigma_viscous.len() != nm || sigma_thermal.len() != nm {
            return Err("air layers: kappa, wt2 and both sigma shares must have one entry per mode".into());
        }
        if !(k.is_finite() && k > 0.0) {
            return Err(format!("air layers: clock {k} s must be positive"));
        }
        let band = (20.0, (0.2 / k).min(20000.0));
        let (wa, wb) = (2.0 * PI * band.0, 2.0 * PI * band.1);
        // The existing discrete loss compensation is not itself an exact
        // fractional transfer under the trapezoid's frequency warp. Fit its
        // reactive part where these actual resonances live, retaining the
        // original full-band loss obligation. No instrument-specific cutoff.
        let mut frequencies = Vec::with_capacity(nm);
        for m in 0..nm {
            let (sv, st) = (sigma_viscous[m], sigma_thermal[m]);
            if !(sv.is_finite() && sv >= 0.0 && st.is_finite() && st >= 0.0) {
                return Err(format!("air layers: mode {m}'s shares {sv} and {st} 1/s must be finite and not negative"));
            }
            let mass = kappa[m] / wt2[m];
            let om = 2.0 / k * (0.5 * k * wt2[m].sqrt()).asin();
            if !(mass.is_finite() && mass > 0.0 && om >= wa && om <= wb) {
                return Err(format!("air layers: mode {m} at {:.1} Hz lies outside the fit's {}-{} Hz", om / (2.0 * PI), band.0, band.1));
            }
            frequencies.push(om);
        }
        let ra = frequencies.iter().copied().reduce(f64::min).unwrap_or(wa);
        let rb = frequencies.iter().copied().reduce(f64::max).unwrap_or(wb);
        let resonance_band = (ra / (2.0 * PI), rb / (2.0 * PI));
        let warp = |w: f64| 2.0 / k * (0.5 * w * k).tan();
        let (xi_lo, xi_hi) = (warp(wa) / 30.0, warp(wb) * 30.0);
        let poles = (LAYER_POLES_PER_DECADE * (xi_hi / xi_lo).log10()).ceil() as usize + 1;
        let xi: Vec<f64> = (0..poles).map(|j| xi_lo * (xi_hi / xi_lo).powf(j as f64 / (poles - 1) as f64)).collect();
        let at = |i: usize, n: usize| wa * (wb / wa).powf(i as f64 / (n - 1) as f64);
        let resonance_at = |i: usize, n: usize| ra * (rb / ra).powf(i as f64 / (n - 1) as f64);
        // One nonnegative fit per layer. The two quadratures of sqrt(i omega)
        // have equal magnitude; so do the softening and loss of -1/sqrt(i omega).
        // Their discrete eigenvalue derivative supplies the same clock factor
        // to frequency shift and decay. Columns have unit norm because nnls's
        // threshold is absolute. The reactive rows add no states or hot-loop work.
        let fit = |viscous: bool| -> Vec<f64> {
            let rows = 2 * LAYER_FIT_POINTS;
            let mut a = vec![0.0; rows * poles];
            let mut target = vec![1.0; rows];
            target[LAYER_FIT_POINTS..].fill(LAYER_REACTANCE_WEIGHT);
            for i in 0..LAYER_FIT_POINTS {
                let w = at(i, LAYER_FIT_POINTS);
                let (tv, tt) = layer_targets(k, w);
                let wr = resonance_at(i, LAYER_FIT_POINTS);
                let (rv, rt) = layer_targets(k, wr);
                for (j, &x) in xi.iter().enumerate() {
                    let (re, im, _) = layer_pole(k, w, x);
                    let (_, ri, rc) = layer_pole(k, wr, x);
                    a[i * poles + j] = if viscous { re / tv } else { im / tt };
                    a[(LAYER_FIT_POINTS + i) * poles + j] = LAYER_REACTANCE_WEIGHT
                        * if viscous { ri / rv } else { rc / rt };
                }
            }
            let norms: Vec<f64> = (0..poles).map(|j| (0..rows).map(|i| a[i * poles + j].powi(2)).sum::<f64>().sqrt()).collect();
            for i in 0..rows {
                for j in 0..poles {
                    a[i * poles + j] /= norms[j];
                }
            }
            let x = fs_material::visco::nnls(&a, &target, rows, poles);
            x.iter().zip(&norms).map(|(x, n)| x / n).collect()
        };
        let (wv, wt) = (fit(true), fit(false));
        let fine = 10 * LAYER_FIT_POINTS;
        let mut fit_error = (0.0f64, 0.0f64);
        let mut reactance_fit_error = (0.0f64, 0.0f64);
        for i in 0..fine {
            let w = at(i, fine);
            let (tv, tt) = layer_targets(k, w);
            let (mut sv, mut st) = (0.0, 0.0);
            let wr = resonance_at(i, fine);
            let (rv, rt) = layer_targets(k, wr);
            let (mut rsv, mut rst) = (0.0, 0.0);
            for (j, &x) in xi.iter().enumerate() {
                let (re, im, _) = layer_pole(k, w, x);
                let (_, ri, rc) = layer_pole(k, wr, x);
                sv += wv[j] * re;
                st += wt[j] * im;
                rsv += wv[j] * ri;
                rst += wt[j] * rc;
            }
            fit_error = (fit_error.0.max((sv / tv - 1.0).abs()), fit_error.1.max((st / tt - 1.0).abs()));
            reactance_fit_error = (
                reactance_fit_error.0.max((rsv / rv - 1.0).abs()),
                reactance_fit_error.1.max((rst / rt - 1.0).abs()),
            );
        }
        if !(fit_error.0 <= LAYER_FIT_TOLERANCE && fit_error.1 <= LAYER_FIT_TOLERANCE) {
            return Err(format!(
                "air layers: the half-order fit leaves {:.2e} (viscous) and {:.2e} (thermal) over {}-{} Hz, above {LAYER_FIT_TOLERANCE}",
                fit_error.0, fit_error.1, band.0, band.1
            ));
        }
        let gain: Vec<f64> = xi.iter().map(|x| k * x / (1.0 + 0.5 * k * x)).collect();
        let (mut visc, mut arm) = (vec![0.0; nm * poles], vec![0.0; nm * poles]);
        let (mut kappa_rest, mut visc_sum) = (vec![0.0; nm], vec![0.0; nm]);
        let mut softening: f64 = 0.0;
        for m in 0..nm {
            let (sv, st) = (sigma_viscous[m], sigma_thermal[m]);
            let mass = kappa[m] / wt2[m];
            let om = frequencies[m];
            let (mut re, mut im) = (0.0, 0.0);
            for (j, &x) in xi.iter().enumerate() {
                let (r, i, _) = layer_pole(k, om, x);
                re += wv[j] * r;
                im += wt[j] * i;
            }
            let a_v = 2.0 * mass * sv / re;
            let a_t = 2.0 * mass * st * (om * k).sin() / (k * im);
            let mut g_sum = 0.0;
            for j in 0..poles {
                let den = 1.0 + 0.5 * k * xi[j];
                visc[j * nm + m] = a_v * wv[j] / den;
                arm[j * nm + m] = a_t * wt[j] / den;
                g_sum += a_t * wt[j];
            }
            kappa_rest[m] = kappa[m] - g_sum;
            visc_sum[m] = (0..poles).map(|j| visc[j * nm + m]).sum();
            if !(kappa_rest[m] > 0.0) {
                return Err(format!("air layers: mode {m}'s thermal layer softens its air spring by {:.3} of kappa", g_sum / kappa[m]));
            }
            softening = softening.max(g_sum / kappa[m]);
        }
        Ok(AirLayers {
            k,
            xi,
            gain,
            sigma_viscous: sigma_viscous.to_vec(),
            sigma_thermal: sigma_thermal.to_vec(),
            visc,
            arm,
            kappa_rest,
            visc_sum,
            u: vec![0.0; nm * poles],
            r: vec![0.0; nm * poles],
            band,
            fit_error,
            resonance_band,
            reactance_fit_error,
            softening,
            work: std::array::from_fn(|_| vec![0.0; nm]),
        })
    }

    /// Per mode, the stiffness against a stretch that comes within one step: the spring at rest and every arm.
    fn stiffness_within_a_step(&self) -> Vec<f64> {
        let nm = self.kappa_rest.len();
        (0..nm).map(|m| self.kappa_rest[m] + self.arm.iter().skip(m).step_by(nm.max(1)).sum::<f64>()).collect()
    }

    /// One step of `k` [s] of every mode: from the projected volumes in `y` to each mode's pressure amplitude
    /// there, moving the air coordinates `x`, `xp` and the arms. It goes pole by pole over all modes, which
    /// vector instructions can do; the operations of any one mode keep the order of a pass mode by mode.
    /// A face that lets gas in ([`absorbing_face`]) is solved with the pressure of the same step.
    fn advance(&mut self, k: f64, kappa: &[f64], wt2: &[f64], x: &mut [f64], xp: &mut [f64], y: &mut [f64], face: Option<&mut absorbing_face::AbsorbingFace>) {
        let nm = kappa.len();
        if nm == 0 { return; }
        let [stretch, p, viscous, v] = &mut self.work;
        // the thermal arms on the stretch: P = kappa_rest s + sum G (s - r_bar), r a trapezoid
        // low-pass of s at xi (r at the half steps); the heads take -P with the spring's
        for (((s, p), (y, x)), rest) in stretch.iter_mut().zip(p.iter_mut()).zip(y.iter().zip(&*x)).zip(&self.kappa_rest) {
            *s = y - x;
            *p = rest * *s;
        }
        if let Some(face) = face {
            for (arm, r) in self.arm.chunks_exact(nm).zip(self.r.chunks_exact(nm)) {
                for (((p, s), arm), r) in p.iter_mut().zip(&*stretch).zip(arm).zip(r) { *p += arm * (s - r); }
            }
            face.let_in(k, p, Some(&mut stretch[..]));
            for (r, &gain) in self.r.chunks_exact_mut(nm).zip(&self.gain) {
                for (r, s) in r.iter_mut().zip(&*stretch) { *r += gain * (s - *r); }
            }
        } else {
            for ((arm, r), &gain) in self.arm.chunks_exact(nm).zip(self.r.chunks_exact_mut(nm)).zip(&self.gain) {
                for (((p, s), arm), r) in p.iter_mut().zip(&*stretch).zip(arm).zip(r) {
                    let a = s - *r;
                    *p += arm * a;
                    *r += gain * a;
                }
            }
        }
        // the viscous elements on X's centred velocity V = (X+ - X-) / 2k:
        // M (X+ - 2X + X-) / k^2 = P - sum c (V - u_bar), u a trapezoid low-pass of V at xi
        viscous.fill(ordered_sums::empty_sum());
        for (c, u) in self.visc.chunks_exact(nm).zip(self.u.chunks_exact(nm)) {
            for ((sum, c), u) in viscous.iter_mut().zip(c).zip(u) { *sum += c * u; }
        }
        for m in 0..nm {
            let inv_mass = wt2[m] / kappa[m];
            let sk = 0.5 * k * self.visc_sum[m] * inv_mass;
            let next = (2.0 * x[m] - (1.0 - sk) * xp[m] + k * k * inv_mass * (p[m] + viscous[m])) / (1.0 + sk);
            v[m] = (next - xp[m]) / (2.0 * k);
            xp[m] = x[m];
            x[m] = next;
            y[m] = -p[m]; // this mode's pressure amplitude, the thermal arms' share in it
        }
        for (u, &gain) in self.u.chunks_exact_mut(nm).zip(&self.gain) {
            for (u, v) in u.iter_mut().zip(&*v) { *u += gain * (v - *u); }
        }
    }
}

/// Small-ka monopole radiation resistance on the NET outward volume velocity of a group of
/// surfaces (both heads of one drum, which sit far closer together than a wavelength), at
/// frequency `f_ref`. Two heads moving the same way in space cancel and are barely damped.
#[derive(Clone)]
pub struct RadDamp {
    pub bodies: Vec<usize>,
    pub resistance: f64,
}

impl RadDamp {
    pub fn monopole(bodies: Vec<usize>, f_ref: f64, gas: &GasState) -> RadDamp {
        RadDamp { bodies, resistance: gas.density * (2.0 * PI * f_ref).powi(2) / (4.0 * PI * gas.sound_speed) }
    }
}

/// Compact dipole radiation on two heads' same-way motion, the part `RadDamp` leaves out. With `U_a`, `U_b` their
/// outward volume velocities, the pair is the monopole on `U_a + U_b` plus `Q = (U_a - U_b) / 2` at opposite signs a
/// length `D` apart, and that part radiates `P = R_d Q^2`, with
/// `R_d = (rho w^2 / (4 pi c)) (k D)^2 / 3 = rho w^4 D^2 / (12 pi c^3)`.
/// The force has `RadDamp`'s backward-velocity form, so `E - (k / 4) R_d Q^2`, with `Q` from the half-step velocity,
/// falls in each step by exactly what `radiated_j` adds, `k R_d Qc^2`, with `Qc` from the centred velocity.
/// Opt-in: an instrument without one takes none of these branches.
#[derive(Clone)]
pub struct RadDipole {
    pub heads: (usize, usize),
    pub resistance: f64,
    /// The energy this term has removed so far [J].
    pub radiated_j: f64,
}

impl RadDipole {
    /// What each head's own volume pays of `R_d`: `Q^2` holds `U_a^2 / 4`.
    pub const OWN_HEAD_SHARE: f64 = 0.25;

    /// `R_d` for a dipole of length `length_m` [m] at `f_ref` [Hz].
    pub fn compact_resistance(length_m: f64, f_ref: f64, gas: &GasState) -> f64 {
        let omega = 2.0 * PI * f_ref;
        gas.density * omega.powi(4) * length_m * length_m / (12.0 * PI * gas.sound_speed.powi(3))
    }
}

/// Linear spring/dashpot between two nodes (or one node and ground).
#[derive(Clone)]
pub struct Link {
    pub a: (usize, usize),
    pub b: Option<(usize, usize)>,
    pub k: f64,
    pub c: f64,
}

impl Link {
    /// Assemble a distributed grip with independent axial and angular impedance.
    ///
    /// `nodes` supplies positive quadrature weights (normalized here). Angular
    /// matrices are [xx, xy, yy] for slopes [dw/dx, dw/dy], in N m/rad and
    /// N m s/rad; axial coefficients are [N/m, N s/m]. The weighted affine fit
    /// separates translation, tilt and non-affine deformation. Its energy is
    /// K/2 * (mean(w)-anchor)^2 + K/2 * sum(weight*residual^2)
    /// + theta' * angular_stiffness * theta/2; damping has the same form.
    ///
    /// The returned links are ONE assembled PSD form. Individual pair links can
    /// have negative coefficients and must not be removed or used separately.
    /// This cold assembly uses the ordinary Link force/snapshot path unchanged.
    pub fn affine_mount(
        body_index: usize, body: &Body, nodes: &[(usize, f64)],
        anchor: Option<(usize, usize)>, axial: [f64; 2],
        angular_stiffness: [f64; 3], angular_damping: [f64; 3],
    ) -> Result<Vec<Link>, String> {
        let psd = |q: [f64; 3]| {
            let scale = q.iter().fold(0.0_f64, |s,x| s.max(x.abs()));
            q.iter().all(|x| x.is_finite()) && q[0] >= 0.0 && q[2] >= 0.0
                && (scale == 0.0 || (q[0]/scale)*(q[2]/scale) >= (q[1]/scale).powi(2))
        };
        if nodes.len() < 3 || !axial.iter().all(|x| x.is_finite() && *x >= 0.0)
            || !psd(angular_stiffness) || !psd(angular_damping) {
            return Err("affine mount: need >=3 nodes and finite nonnegative impedances (PSD angular matrices)".into());
        }
        let mut sum = 0.0;
        let mut seen = BTreeMap::new();
        for &(i,w) in nodes {
            if i >= body.n || !w.is_finite() || w <= 0.0
                || !body.xy[i].iter().all(|x| x.is_finite())
                || anchor == Some((body_index,i)) || seen.insert(i,()).is_some() {
                return Err("affine mount: invalid/duplicate attachment node, weight or self anchor".into());
            }
            sum += w;
        }
        if !sum.is_finite() { return Err("affine mount: weight sum overflow".into()); }
        let center: [f64; 2] = std::array::from_fn(|d| nodes.iter().map(|&(i,w)| (w/sum)*body.xy[i][d]).sum());
        let points: Vec<_> = nodes.iter().map(|&(i,w)| {
            (i,w/sum,[body.xy[i][0]-center[0],body.xy[i][1]-center[1]])
        }).collect();
        let mut cov = [0.0;3];
        for &(_,w,[x,y]) in &points {
            cov[0] += w*x*x; cov[1] += w*x*y; cov[2] += w*y*y;
        }
        let det = cov[0]*cov[2]-cov[1]*cov[1];
        if !det.is_finite() || det <= 1e-12*(cov[0]+cov[2]).powi(2) {
            return Err("affine mount: attachment points must span a well-conditioned plane".into());
        }
        let [a,b,d] = [cov[2]/det,-cov[1]/det,cov[0]/det];
        // R = covariance^-1. The pair correction is W X (R A R - K R) X' W.
        let correction = |k: f64, [u,v,w]: [f64;3]| [
            a*a*u+2.0*a*b*v+b*b*w-k*a,
            a*b*u+(a*d+b*b)*v+b*d*w-k*b,
            b*b*u+2.0*b*d*v+d*d*w-k*d,
        ];
        let (hk,hc) = (correction(axial[0],angular_stiffness),correction(axial[1],angular_damping));
        let mut links: Vec<_> = points.iter().map(|&(i,w,_)| Link {
            a:(body_index,i), b:anchor, k:axial[0]*w, c:axial[1]*w,
        }).collect();
        for (j,&(nj,wj,[xj,yj])) in points.iter().enumerate() {
            for &(ni,wi,[xi,yi]) in &points[..j] {
                let coefficient = |h: [f64;3]| -wi*wj*(xi*(h[0]*xj+h[1]*yj)+yi*(h[1]*xj+h[2]*yj));
                links.push(Link { a:(body_index,ni), b:Some((body_index,nj)), k:coefficient(hk), c:coefficient(hc) });
            }
        }
        if links.iter().any(|l| !l.k.is_finite() || !l.c.is_finite()) {
            return Err("affine mount: assembled coefficient overflow".into());
        }
        Ok(links)
    }
}

#[cfg(test)]
mod link_clock_tests {
    use super::*;

    #[test]
    fn g3_substeps_follow_the_mount_not_the_output_clock() {
        let mut ins = Instrument::new(1_000.0);
        ins.add(Body::point("slide", 2.0));
        ins.links.push(Link { a: (0, 0), b: None, k: 12e6, c: 4_000.0 });
        // K/(4 m f²) + C/(2 m f) = 0.875 at 2 kHz and 0.5 at 3 kHz.
        for (output, choices, expected) in [
            (1_000.0, &[1, 2, 3, 5][..], 3),
            (500.0, &[1, 4, 6][..], 6),
        ] {
            assert_eq!(ins.select_substeps(output, choices, 0.6).unwrap(), expected);
        }
        assert_eq!(ins.rate, 1_000.0);
        ins.rate = 4_000.0;
        assert_eq!(ins.select_substeps(1_000.0, &[3, 5], 0.6).unwrap(), 5);
        for choices in [&[][..], &[0, 5], &[5, 4], &[1, 3]] {
            assert!(ins.select_substeps(1_000.0, choices, 0.6).is_err());
        }
        assert!(ins.select_substeps(1_000.0, &[5], 1.0).is_err());
        assert!(ins.select_substeps(f64::MAX, &[5], 0.6).is_err());
        assert_eq!(ins.rate, 4_000.0);
    }

    #[test]
    fn assembled_signed_links_retain_the_analytical_relative_mode() {
        let mut ins = Instrument::new(48_000.0);
        ins.add(Body::point("a", 1.0));
        ins.add(Body::point("b", 1.0));
        // Together these are one positive spring/dashpot, like signed terms
        // in an affine mount. Separately taking magnitudes gives a false bound.
        ins.links.push(Link { a: (0, 0), b: Some((1, 0)), k: 10.0, c: 3.0 });
        ins.links.push(Link { a: (0, 0), b: Some((1, 0)), k: -7.0, c: -2.0 });
        for rate in [48_000.0, 96_000.0] {
            assert_eq!(ins.link_admission_rate2(rate), 6.0 + 4.0 * rate);
        }
        assert_eq!(ins.admission_rate2().0, 192_006.0);
    }

    #[test]
    fn link_clock_matches_real_explicit_dashpot_instability() {
        let run = |rate| {
            let mut ins = Instrument::new(rate);
            ins.add(Body::point("a", 1.0));
            ins.add(Body::point("b", 1.0));
            ins.links.push(Link { a: (0, 0), b: Some((1, 0)), k: 0.0, c: 96_000.0 });
            ins.bodies[0].w[0] = 1e-6;
            ins.bodies[1].w[0] = -1e-6;
            let ratio = ins.stability().0;
            let mut peak = 0.0_f64;
            for _ in 0..32 {
                ins.step(&mut []);
                peak = peak.max(ins.bodies[0].w[0].abs());
            }
            (ratio, peak)
        };
        let (bad_ratio, bad_peak) = run(48_000.0);
        let (good_ratio, good_peak) = run(192_000.0);
        assert!((bad_ratio - 2.0).abs() < 1e-14);
        assert!((good_ratio - 0.5).abs() < 1e-14);
        assert!(bad_peak > 1.0, "the omitted dashpot really destabilizes the step");
        assert!(good_peak <= 1e-6, "the admitted clock must keep the actual trajectory bounded");
    }

    #[test]
    fn invalid_link_coefficients_cannot_disappear_from_the_bound() {
        let mut ins = Instrument::new(48_000.0);
        ins.add(Body::point("a", 1.0));
        ins.links.push(Link { a: (0, 0), b: None, k: f64::NAN, c: 0.0 });
        assert!(ins.admission_rate2().0.is_infinite());
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Law {
    /// f = K d^alpha (1 + mu d_dot): Hertz with Hunt-Crossley loss.
    Power { k: f64, alpha: f64, mu: f64 },
}

/// A contact whose softer body crushes: the stick's wood across its grain under a cymbal's edge
/// (`shaft`). The contact's `Law::Power` (alpha 1.5) is its elastic Hertz law F = K d^(3/2), whose
/// contact area is `area` d. Loading is Hertz until the mean pressure F/A reaches `pressure`, at the
/// onset d_y = (pressure area / K)^2. Deeper, the mean pressure stays there and the area keeps
/// Hertz's proportion to the approach, F = pressure area d (Thornton 1997, J. Appl. Mech. 64, 383,
/// whose limit is the peak pressure; here it is the mean pressure, which a hardness test reports).
/// Below the deepest approach d_m the contact unloads and reloads along Hertz from a permanent set,
/// with the curvature that keeps the loaded area at the peak force (Thornton's construction):
/// F = K (d_m/d_y)^(1/4) (d - s)^(3/2) with s = d_m - sqrt(d_m d_y). At every approach a deeper
/// memory gives no more force, so the contact's potential only falls as the wood crushes and the
/// discrete-gradient solve stays passive. Only the Hunt-Crossley loss of the law is added to it.
/// The solve's secant spans two steps, d^(n-1) to d^(n+1), so it reads the memory through d^(n-1):
/// a loading step then lies wholly on the crushing line, and the crush is exact to second order
/// (a memory through d^n would put the step's lower half on an unloading curve, a first-order
/// error). Each launch crushes fresh wood.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crush {
    /// Contact area per unit approach [m].
    pub area: f64,
    /// Mean contact pressure at which the softer body crushes [Pa].
    pub pressure: f64,
    /// The deepest approach so far [m], through the previous step: the contact's memory.
    pub deepest: f64,
}

impl Crush {
    pub fn new(area: f64, pressure: f64) -> Result<Crush, String> {
        if !(area.is_finite() && area > 0.0 && pressure.is_finite() && pressure > 0.0) {
            return Err(format!("crush needs a positive area per approach and crush pressure, got {area} m and {pressure} Pa"));
        }
        Ok(Crush { area, pressure, deepest: 0.0 })
    }

    /// The approach at which a Hertz contact of stiffness `k` [N/m^1.5] begins to crush [m].
    #[must_use]
    pub fn onset(&self, k: f64) -> f64 {
        let root = self.area * self.pressure / k;
        root * root
    }

    /// At the current memory: the unloading curve's stiffness [N/m^1.5], its permanent set [m] and
    /// the approach where it meets the crushing line [m].
    fn branch(&self, k: f64) -> (f64, f64, f64) {
        let onset = self.onset(k);
        let reach = self.deepest.max(onset);
        (k * (reach / onset).sqrt().sqrt(), reach - (reach * onset).sqrt(), reach)
    }

    /// The permanent set the contact keeps once unloaded [m].
    #[must_use]
    pub fn set(&self, k: f64) -> f64 {
        self.branch(k).1
    }

    /// The force at approach `d` at the current memory, without Hunt-Crossley loss [N].
    #[must_use]
    pub fn force(&self, k: f64, d: f64) -> f64 {
        let (stiff, set, reach) = self.branch(k);
        if d > reach {
            self.pressure * self.area * d
        } else {
            let x = (d - set).max(0.0);
            stiff * x * x.sqrt()
        }
    }
}

/// One-sided contact: d = sum_side sign * weight * w - gap; d > 0 is interpenetration.
#[derive(Clone)]
pub struct Contact {
    pub a: Vec<(usize, usize, f64)>, // (body, node, weight) with sign +1
    pub b: Vec<(usize, usize, f64)>, // sign -1
    pub gap: f64,
    pub law: Law,
    pub d_now: f64,
    pub active: bool,
    pub peak_force: f64,
    /// Force of the last step [N] (diagnostics).
    pub force: f64,
    /// The force solve may stop when a nonzero-residual Newton correction rounds
    /// to the current iterate (see `contact_force`). Exact zero residuals always
    /// stop, independently of this option. On for the snare
    /// wires: held under load and warm-started, about one solve in five lands on its own root. Off
    /// elsewhere: it is as exact there, but it would change every other piece's output (by rounding
    /// for most; the open hi-hat's rim chatter decorrelates), and that has not been graded.
    /// This option applies to independent scalar solves. Interacting contacts
    /// use `Instrument::contact_solver_controls` and a common final-pose check.
    pub fixed_point_exit: bool,
    /// The crushing of the softer body, with its memory; None for an elastic contact.
    pub crush: Option<Crush>,
    /// Viscoelastic Hertz loss (Brilliantov et al. 1996, as printed by Ramirez et al. 1999 Eq. 3 and
    /// Schwager and Poeschel 2008 Eq. 13): F = K (d^1.5 + 1.5 A d^0.5 d'), with A [s] this
    /// retardation time, clipped at zero force. Discretized as K [secant + A (P(d+) - P(d-)) / 2k],
    /// P = max(d, 0)^1.5, which dissipates on every step (P is increasing). Only for alpha 1.5 and
    /// no crush; the law's Hunt-Crossley mu is then unused. None (the default) keeps the Power law.
    pub retardation_s: Option<f64>,
    /// The load of matter that has to get out of the way as the bodies meet, beside the law's own
    /// force (`blunt_entry`). None (the default) is a contact without it.
    pub entry: Option<blunt_entry::BluntEntry>,
    /// A linear spring in series with the law's own approach [m/N]: give of the two bodies that neither
    /// of their models holds, such as a dimple smaller than a grid's cell (`unresolved_dimple`). It keeps
    /// energy; the law's loss acts on the approach that remains. 0 (the default) is a contact without it.
    pub series_compliance: f64,
}

impl Contact {
    pub fn new(a: Vec<(usize, usize, f64)>, b: Vec<(usize, usize, f64)>, gap: f64, law: Law) -> Contact {
        Contact { a, b, gap, law, d_now: 0.0, active: true, peak_force: 0.0, force: 0.0, fixed_point_exit: false, crush: None, retardation_s: None, entry: None, series_compliance: 0.0 }
    }

    /// Whether `contact_response::law` alone has this contact's whole force.
    fn composed(&self) -> bool {
        self.entry.is_some() || self.series_compliance > 0.0
    }

    /// The same contact crushing as `crush` describes; its law must be Hertz (alpha 1.5).
    pub fn crushing(mut self, crush: Crush) -> Result<Contact, String> {
        let Law::Power { k, alpha, .. } = self.law;
        if alpha != 1.5 || !(k.is_finite() && k > 0.0) {
            return Err(format!("a crushing contact needs a Hertz law (alpha 1.5, K > 0), got alpha {alpha}, K {k}"));
        }
        self.crush = Some(crush);
        Ok(self)
    }
}

/// A scheduled strike: at `time` the striker body (a point mass) is placed `clear` metres from
/// the struck surface and launched toward it at `speed`.
#[derive(Clone)]
pub struct Strike {
    pub time: f64,
    pub striker: usize,
    pub contact: usize,
    pub speed: f64,
    pub clear: f64,
    pub done: bool,
}

/// Piecewise-linear external force program on one node.
#[derive(Clone)]
pub struct Drive {
    pub body: usize,
    pub node: usize,
    pub knots: Vec<(f64, f64)>,
}

impl Drive {
    fn at(&self, t: f64) -> f64 {
        let k = &self.knots;
        if k.is_empty() || t <= k[0].0 {
            return k.first().map_or(0.0, |p| p.1);
        }
        for w in k.windows(2) {
            if t <= w[1].0 {
                let u = (t - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + u * (w[1].1 - w[0].1);
            }
        }
        k.last().unwrap().1
    }
}

/// Coefficients for a geometric fractional-sample propagation delay. Centered cubic
/// Lagrange interpolation preserves the first four time moments, reducing the
/// fraction-dependent gain/phase error that otherwise distorts interference.
/// Its leading lobe starts one sample before the integer part of the delay.
/// Subsample paths use linear interpolation so every tap remains causal;
/// integer delays take the exact two-slot fast path. This polynomial FIR is
/// not an antialias filter.
fn microphone_delay_taps(delay: f64) -> (usize, [f64; 4]) {
    let whole = delay.floor() as usize;
    let fraction = delay - whole as f64;
    if whole == 0 || fraction == 0.0 {
        return (whole, [1.0 - fraction, fraction, 0.0, 0.0]);
    }
    let f = fraction;
    (
        whole - 1,
        [
            -f * (1.0 - f) * (2.0 - f) / 6.0,
            (1.0 + f) * (1.0 - f) * (2.0 - f) / 2.0,
            (1.0 + f) * f * (2.0 - f) / 2.0,
            -(1.0 + f) * f * (1.0 - f) / 6.0,
        ],
    )
}

/// Rayleigh pressure microphone, optionally with the unbaffled thin-source approximation.
/// Each prepared path uses cubic fractional-delay interpolation (linear below one sample of flight).
/// Circular vents integrate their finite-aperture impulse response against that
/// same basis, retaining near-field pressure and off-axis aperture interference.
#[derive(Clone)]
pub struct Mic {
    pub pos: [f64; 3],
    taps: Vec<(usize, usize, usize, f64, f64)>, // body, node, delay, weight lo, weight hi
    ptaps: Vec<(usize, usize, f64, f64)>,      // cavity port, delay, weight lo, weight hi
    vtaps: Vec<(usize, usize, usize, f64, f64)>, // centered surface velocity, same paths
    pvtaps: Vec<(usize, usize, f64, f64)>,    // centered port flow, same paths
    sway_taps: Vec<opening_waves::SwayTaps>,
    /// What a push on a body made of modes sounds like while it lasts.
    push_taps: Vec<short_waves::PushTaps>,
    /// `taps` and `vtaps` sorted by delay (`Instrument::fold_mirror_images`).
    sums: Option<delayed_sums::DelayedSums>,
    pressure_fraction: f64,
    front_axis: [f64; 3],
    ring: Vec<f64>,
    /// Unbaffled thin source of radius a: the far field tends to the baffled (Rayleigh) one for
    /// ka >> 1 and to the axial dipole amplitude (4/3pi) ka times it for ka << 1 (rigid disc).
    /// A first-order high-pass with tau = 4a/(3 pi c) joins the two limits. Both faces radiate,
    /// with opposite pressure polarity. This approximation does not resolve edge diffraction
    /// or the low-frequency dipole's angular directivity. None = baffled, facing side only.
    pub unbaffled: Option<f64>,
    /// A rigid floor: head and cavity-port radiation both include the delayed,
    /// positive-pressure image path. Sources facing away from the microphone
    /// can still reach it by reflection (the snare's underside heard overhead).
    pub floor: Option<Floor>,
    hp: (f64, f64),
    /// The drum heard as one closed body below the table's band (`Instrument::attach_closed_body`).
    closed: Option<Box<closed_body::ClosedBodyObserver>>,
    /// Additional, disjoint source bodies observed at this same microphone.
    closed_more: Vec<closed_body::ClosedBodyObserver>,
    closed_alignment: Option<closed_body::CoherentObserverMix>,
}

/// A rigid plane: the point `point` on it and its unit `normal`, pointing into the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    point: [f64; 3],
    normal: [f64; 3],
}

/// The plane z = `height`, normal +z: the floor of a drum standing on its axis (z up).
pub fn floor_z(height: f64) -> Floor {
    Floor { point: [0.0, 0.0, height], normal: [0.0, 0.0, 1.0] }
}

/// The plane through `point` that faces `towards_air`: the floor under a structure described in its
/// own tilted frame, or a wall beside it.
///
/// # Errors
/// Refuses a point or a direction that is not finite, and a direction of no length.
pub fn plane(point: [f64; 3], towards_air: [f64; 3]) -> Result<Floor, String> {
    let length = towards_air[0].hypot(towards_air[1]).hypot(towards_air[2]);
    if !point.iter().chain(&[length]).all(|x| x.is_finite()) || length < 1e-9 {
        return Err("a rigid plane needs a finite point and a direction".into());
    }
    Ok(Floor { point, normal: towards_air.map(|x| x / length) })
}

/// The plane y = `height`, normal +y: the floor of a drum lying on its side (the kick, y up).
pub fn floor_y(height: f64) -> Floor {
    Floor { point: [0.0, height, 0.0], normal: [0.0, 1.0, 0.0] }
}

impl Floor {
    /// The mirror image of `p`, p - 2 (p.n) n + 2 (q.n) n, evaluated in that order so that an
    /// axis normal reflects exactly as the floor's former height did: 2 h - p along the axis, p
    /// across it.
    fn image(&self, p: [f64; 3]) -> [f64; 3] {
        let n = self.normal;
        let pn = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
        let qn = self.point[0] * n[0] + self.point[1] * n[1] + self.point[2] * n[2];
        std::array::from_fn(|i| p[i] - 2.0 * pn * n[i] + 2.0 * qn * n[i])
    }

    /// The gradient at the real receiver is the reflected image gradient.
    /// Equivalently reflect its front axis before projecting the image field.
    fn image_axis(&self, axis: [f64; 3]) -> [f64; 3] {
        let dot: f64 = (0..3).map(|i| axis[i] * self.normal[i]).sum();
        std::array::from_fn(|i| axis[i] - 2.0 * dot * self.normal[i])
    }
}

impl Mic {
    pub fn new(pos: [f64; 3]) -> Mic {
        Mic { pos, taps: vec![], ptaps: vec![], vtaps: vec![], pvtaps: vec![], sway_taps: vec![], push_taps: vec![], sums: None, pressure_fraction: 1.0, front_axis: [0.0, 0.0, 1.0], ring: vec![], unbaffled: None, floor: None, hp: (0.0, 0.0), closed: None, closed_more: vec![], closed_alignment: None }
    }

    /// Ideal coincident pressure/particle-velocity observation, in Pa equivalent:
    /// `alpha*p - (1-alpha)*rho*c*(front_axis . velocity)`.
    /// The explicit unit axis points FROM microphone TO its front source.
    /// `alpha=1` is omni, `0.5` cardioid, and `0` figure eight, with unit front
    /// plane-wave sensitivity. These are the same controls and convention as
    /// `fs_bem::near_field::FirstOrder`; its accessors can supply them directly.
    ///
    /// Reactive near-field velocity follows the retarded Rayleigh kernel;
    /// no bass boost or source distance is fitted. This selects an ideal pattern,
    /// not a measured capsule: no diaphragm, electronics, noise, or saturation.
    /// Closed-body pressure-only tables and external steppers cannot represent it.
    pub fn first_order(pos: [f64; 3], pressure_fraction: f64, front_axis: [f64; 3]) -> Result<Mic, String> {
        let norm = front_axis[0].hypot(front_axis[1]).hypot(front_axis[2]);
        if !pressure_fraction.is_finite() || !(0.0..=1.0).contains(&pressure_fraction)
            || !pos.iter().chain(&front_axis).all(|x| x.is_finite())
            || (norm - 1.0).abs() > 1e-12 {
            return Err("first-order microphone needs a finite position, alpha in [0,1] and an explicit unit front axis".into());
        }
        let mut mic = Self::new(pos);
        mic.pressure_fraction = pressure_fraction;
        mic.front_axis = front_axis;
        Ok(mic)
    }

    /// The declared ideal pressure fraction and front axis; `new` is omni.
    pub fn first_order_pattern(&self) -> (f64, [f64; 3]) {
        (self.pressure_fraction, self.front_axis)
    }
    /// The primary closed-body observer, if one is attached. Use `closed_bodies`
    /// to enumerate every source when this microphone hears several bodies.
    pub fn closed_body(&self) -> Option<&closed_body::ClosedBodyObserver> {
        self.closed.as_deref()
    }
    /// All closed-body source transfers, in attachment order.
    pub fn closed_bodies(&self) -> impl Iterator<Item = &closed_body::ClosedBodyObserver> {
        self.closed.iter().map(|observer| observer.as_ref()).chain(self.closed_more.iter())
    }
    /// Samples by which this microphone's output lags the instrument's clock:
    /// the largest closed-body latency, else 0. `kit::render` trims it. Physical
    /// propagation delays remain in the signal; numerical latencies never add.
    pub fn output_latency(&self) -> usize {
        self.closed_bodies().map(|observer| observer.latency()).max().unwrap_or(0)
    }
}

// --------------------------------------------------------------------- contact solves
/// Secant of U(d)=d_+^(alpha+1)/(alpha+1), and its derivative in the first argument.
/// The Hertz factorization avoids subtracting nearly equal fractional powers.
#[inline(always)]
fn power_secant(d: f64, previous: f64, alpha: f64) -> (f64, f64) {
    if d <= 0.0 && previous <= 0.0 { return (0.0, 0.0); }
    if previous <= 0.0 {
        let den = d - previous;
        if alpha == 1.5 {
            let (root, ratio) = (d.sqrt(), d/den);
            return (0.4*d*root*ratio, 0.4*root*ratio*(2.5-ratio));
        }
        let p = d.powf(alpha);
        return (d*p/((alpha+1.0)*den), p*(alpha*d-(alpha+1.0)*previous)/((alpha+1.0)*den*den));
    }
    if d <= 0.0 {
        let den = previous - d;
        if alpha == 1.5 {
            let (root, ratio) = (previous.sqrt(), previous/den);
            return (0.4*previous*root*ratio, 0.4*root*ratio*ratio);
        }
        let potential = previous.powf(alpha+1.0)/(alpha+1.0);
        return (potential/den, potential/(den*den));
    }
    if alpha == 1.5 {
        let (a, b) = (d.sqrt(), previous.sqrt());
        let m = a.max(b);
        let (a, b) = (a/m, b/m);
        let (a2, b2, sum) = (a*a, b*b, a+b);
        let value = 0.4*m*m*m*(a2*a2+a2*a*b+a2*b2+a*b2*b+b2*b2)/sum;
        let derivative = 0.2*m*(3.0*a2*a+6.0*a2*b+4.0*a*b2+2.0*b2*b)/(sum*sum);
        return (value, derivative);
    }
    let z = (d-previous)/previous;
    let base = previous.powf(alpha);
    if z.abs()*alpha.abs().max(1.0) < 1e-3 {
        let a2 = alpha*(alpha-1.0);
        let a3 = a2*(alpha-2.0);
        let a4 = a3*(alpha-3.0);
        let a5 = a4*(alpha-4.0);
        let value = base*(1.0+z*(0.5*alpha+z*(a2/6.0+z*(a3/24.0+z*(a4/120.0+z*a5/720.0)))));
        let derivative = base/previous*(0.5*alpha+z*(a2/3.0+z*(a3/8.0+z*(a4/30.0+z*a5/144.0))));
        (value, derivative)
    } else {
        let delta = ((alpha+1.0)*z.ln_1p()).exp_m1();
        (base*delta/((alpha+1.0)*z),
         base/previous*((alpha+1.0)*z*(1.0+z).powf(alpha)-delta)/((alpha+1.0)*z*z))
    }
}

#[inline(always)]
fn contact_phi(d: f64, previous: f64, kk: f64, alpha: f64, mu: f64, k: f64) -> (f64, f64) {
    let (elastic, derivative) = power_secant(d, previous, alpha);
    let damping_rate = mu/(2.0*k);
    let damp = 1.0+damping_rate*(d-previous);
    let value = kk*elastic*damp;
    if value <= 0.0 { (0.0, 0.0) }
    else { (value, kk*(derivative*damp+elastic*damping_rate)) }
}

/// `contact_phi`, or `viscoelastic_phi` with a retardation, for the law in series with a linear spring of
/// compliance `give` [m/N]: d = e + give F(e), F = K e^alpha. With e and e0 the law's own approaches at the
/// two ends of the secant and r the secant slope of F between them, d - previous = (e - e0) (1 + give r)
/// exactly, so the potential's secant needs no small differences:
/// (own secant + give r (F + F0) / 2) / (1 + give r). The loss acts on e.
fn series_phi(d: f64, previous: f64, law: Law, retardation: Option<f64>, give: f64, k: f64) -> (f64, f64) {
    let Law::Power { k: kk, alpha, mu } = law;
    if d <= 0.0 && previous <= 0.0 { return (0.0, 0.0); }
    let own = |d: f64| {
        if d <= 0.0 { return d; }
        // increasing and convex in e: Newton from above comes down to the root
        let mut e = d.min((d / (give * kk)).powf(1.0 / alpha));
        for _ in 0..40 {
            let force = kk * e.powf(alpha);
            let next = (e - (e + give * force - d) / (1.0 + give * alpha * force / e)).max(0.0);
            if next >= e || next == 0.0 { break; }
            e = next;
        }
        e
    };
    let (e, e0) = (own(d), own(previous));
    let (value, slope) = match retardation {
        Some(retardation) => viscoelastic_phi(e, e0, kk, retardation, k),
        None => contact_phi(e, e0, kk, alpha, mu, k),
    };
    let force = |e: f64| if e > 0.0 { kk * e.powf(alpha) } else { 0.0 };
    let (r, r_slope) = power_secant(e, e0, alpha - 1.0);
    let (r, r_slope) = (alpha * kk * r, alpha * kk * r_slope);
    let (mean, mean_slope) = (0.5 * (force(e) + force(e0)), if e > 0.0 { 0.5 * alpha * force(e) / e } else { 0.0 });
    let (top, bottom) = (value + give * r * mean, 1.0 + give * r);
    let phi = top / bottom;
    let in_e = (slope + give * (r_slope * mean + r * mean_slope) - phi * give * r_slope) / bottom;
    (phi, in_e / (1.0 + 2.0 * give * mean_slope))
}

/// The secant of a crushing contact's potential between `previous` and `d` at its current memory,
/// and its derivative in `d` (`power_secant` for `Crush`). The potential is convex, so the secant
/// increases with `d`.
fn crush_secant(d: f64, previous: f64, kk: f64, crush: &Crush) -> (f64, f64) {
    let (stiff, set, reach) = crush.branch(kk);
    let slope = crush.pressure * crush.area;
    if d <= reach && previous <= reach {
        let (value, derivative) = power_secant(d - set, previous - set, 1.5);
        return (stiff * value, stiff * derivative);
    }
    if d >= reach && previous >= reach {
        return (0.5 * slope * (d + previous), 0.5 * slope);
    }
    // one end on each branch: the unloading curve up to `reach`, the crushing line beyond it
    let (lo, hi) = if d < previous { (d, previous) } else { (previous, d) };
    let below = stiff * power_secant(reach - set, lo - set, 1.5).0 * (reach - lo);
    let above = 0.5 * slope * (hi + reach) * (hi - reach);
    let value = (below + above) / (hi - lo);
    (value, (crush.force(kk, d) - value) / (d - previous))
}

/// `contact_phi` for a crushing contact.
#[inline(always)]
fn crush_phi(d: f64, previous: f64, kk: f64, crush: &Crush, mu: f64, k: f64) -> (f64, f64) {
    let (elastic, derivative) = crush_secant(d, previous, kk, crush);
    let damping_rate = mu/(2.0*k);
    let damp = 1.0+damping_rate*(d-previous);
    let value = elastic*damp;
    if value <= 0.0 { (0.0, 0.0) }
    else { (value, derivative*damp+elastic*damping_rate) }
}

/// Centered discrete-gradient contact, phi = delta U / delta d times the
/// Hunt--Crossley factor at (d_next-d_previous)/(2k), clipped at zero force.
/// Thus zero-loss free masses conserve staggered kinetic plus contact energy.
/// The discrete-potential construction follows Bilbao et al.,
/// https://arxiv.org/abs/1405.2589, section 2.3, equation (11).
/// phi is increasing, so f=phi(d_pred-comp*f) lies in [0,phi(d_pred)]; unloading
/// can still exert force with negative predicted or final penetration.
/// Safeguarded Newton (a
/// bisection step whenever Newton leaves the bracket), from the last force when it lies in the bracket.
/// An exactly zero residual always stops the solve. With `fixed_exit`, a Newton
/// step that rounds to the iterate also stops the solve there: the
/// correction is below half an ulp, so the iterate is the root to rounding. Without it the bracket
/// update has just put that iterate on the bracket's edge, so the safeguard bisects away from the
/// root and halves back down to it (30-47 iterations instead of about 3).
fn contact_force(d_pred: f64, comp: f64, force: f64, previous: f64, law: Law, fixed_exit: bool, k: f64) -> f64 {
    let Law::Power { k: kk, alpha, mu } = law;
    solve_force(d_pred, comp, force, previous, fixed_exit, |d| contact_phi(d, previous, kk, alpha, mu, k))
}

/// `contact_phi` for the viscoelastic Hertz law (`Contact::retardation_s`): K [secant of d^2.5 / 2.5 +
/// A (P(d) - P(previous)) / 2k], P = max(., 0)^1.5, clipped at zero; increasing in d.
#[inline(always)]
pub(crate) fn viscoelastic_phi(d: f64, previous: f64, kk: f64, retardation: f64, k: f64) -> (f64, f64) {
    let (elastic, derivative) = power_secant(d, previous, 1.5);
    let rate = retardation / (2.0 * k);
    let (pd, pp) = (d.max(0.0), previous.max(0.0));
    let value = kk * (elastic + rate * (pd * pd.sqrt() - pp * pp.sqrt()));
    if value <= 0.0 { (0.0, 0.0) }
    else { (value, kk * (derivative + rate * 1.5 * pd.sqrt())) }
}

/// `contact_force` for the viscoelastic Hertz law.
#[allow(clippy::too_many_arguments)]
pub(crate) fn viscoelastic_force(d_pred: f64, comp: f64, force: f64, previous: f64, kk: f64, retardation: f64, fixed_exit: bool, k: f64) -> f64 {
    solve_force(d_pred, comp, force, previous, fixed_exit, |d| viscoelastic_phi(d, previous, kk, retardation, k))
}

/// `contact_force` for a crushing contact, at its current memory.
#[allow(clippy::too_many_arguments)]
fn crush_force(d_pred: f64, comp: f64, force: f64, previous: f64, law: Law, crush: &Crush, fixed_exit: bool, k: f64) -> f64 {
    let Law::Power { k: kk, mu, .. } = law;
    solve_force(d_pred, comp, force, previous, fixed_exit, |d| crush_phi(d, previous, kk, crush, mu, k))
}

/// The root of f = phi(d_pred - comp f) for `contact_force` and `crush_force`.
#[inline(always)]
fn solve_force(d_pred: f64, comp: f64, force: f64, previous: f64, fixed_exit: bool, phi: impl Fn(f64) -> (f64, f64)) -> f64 {
    // no penetration, or a NaN one (a state already blown up): no force, and no 60 Newton steps on NaN
    if d_pred.is_nan() || previous.is_nan() || (d_pred <= 0.0 && previous <= 0.0) {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0, phi(d_pred).0);
    if hi <= 0.0 { return 0.0; }
    // a contact held under load barely changes between steps: start from the last force
    let mut x = if force > 0.0 && force < hi { force } else { 0.5 * hi };
    for _ in 0..60 {
        let (v, dv) = phi(d_pred - comp * x);
        let g = x - v;
        // An exact root must be accepted before it becomes a bracket endpoint.
        // Otherwise the strict interior safeguard bisects away from the solution.
        if g == 0.0 { return x; }
        if g > 0.0 { hi = x; } else { lo = x; }
        let mut next = x - g / (1.0 + comp * dv);
        if !((next > lo && next < hi) || (fixed_exit && next == x)) {
            next = 0.5 * (lo + hi);
        }
        let done = (next - x).abs() <= 1e-13 * next.abs().max(1e-30) || hi - lo <= 1e-13 * hi.max(1e-30);
        x = next;
        if done {
            break;
        }
    }
    x
}

/// One iteration of `contact_force`'s loop for a = 1.5: the same operations in the
/// same order, so the same iterate, bracket and stop. Returns (next iterate, stop).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn newton_step_sqrt(x: f64, lo: &mut f64, hi: &mut f64, dp: f64, cm: f64, dn: f64, kk: f64, mu: f64, fixed_exit: bool, k: f64) -> (f64, bool) {
    let d = dp - cm * x;
    let (v, dv) = contact_phi(d, dn, kk, 1.5, mu, k);
    let g = x - v;
    if g == 0.0 { return (x, true); }
    let up = g > 0.0;
    *hi = if up { x } else { *hi };
    *lo = if up { *lo } else { x };
    let newton = x - g / (1.0 + cm * dv);
    let next = if (newton > *lo && newton < *hi) | (fixed_exit & (newton == x)) { newton } else { 0.5 * (*lo + *hi) };
    let done = ((next - x).abs() <= 1e-13 * next.abs().max(1e-30)) | (*hi - *lo <= 1e-13 * hi.max(1e-30));
    (next, done)
}

/// Contacts whose solves run interleaved. No two of a batch share a node, so each one's predicted
/// penetration, force and update are what solving them one at a time in list order gives.
#[derive(Clone, Default)]
struct ContactQueue {
    /// Per queued contact: its index, d_pred, comp, first iterate, upper bracket, d_previous, K, mu, fixed-point
    /// exit; the force.
    j: Vec<usize>,
    dp: Vec<f64>,
    cm: Vec<f64>,
    x0: Vec<f64>,
    hi: Vec<f64>,
    dn: Vec<f64>,
    kk: Vec<f64>,
    mu: Vec<f64>,
    fx: Vec<bool>,
    f: Vec<f64>,
    /// Per body and node, the batch that last claimed the node.
    mark: Vec<Vec<u32>>,
    batch: u32,
}

/// Solves in flight at once: independent Newton iterations overlap instead of waiting on each
/// other's square roots and divisions.
const LANES: usize = 4;

impl ContactQueue {
    fn new_batch(&mut self) {
        self.batch = self.batch.wrapping_add(1);
        if self.batch == 0 {
            for m in self.mark.iter_mut() {
                m.fill(0);
            }
            self.batch = 1;
        }
    }

    /// `contact_force` for every queued contact (all a = 1.5), LANES at a time; a lane that stops
    /// takes the next contact.
    fn solve(&mut self, k: f64) {
        // a batch with no fixed-point exit (every hi-hat batch) runs the loop without the per-lane flag
        if self.fx.contains(&true) { self.solve_lanes::<true>(k) } else { self.solve_lanes::<false>(k) }
    }

    fn solve_lanes<const FX: bool>(&mut self, k: f64) {
        let n = self.j.len();
        self.f.clear();
        self.f.resize(n, 0.0);
        let mut at = [n; LANES];
        let (mut x, mut lo, mut hi) = ([0.5; LANES], [0.0; LANES], [1.0; LANES]);
        let (mut dp, mut cm, mut dn, mut kk, mut mu) = ([1.0; LANES], [1.0; LANES], [0.0; LANES], [0.0; LANES], [0.0; LANES]);
        let mut fx = [false; LANES];
        let mut it = [0u32; LANES];
        let mut next = 0;
        let mut busy = 0;
        macro_rules! load {
            ($l:expr) => {{
                let (l, t) = ($l, next);
                at[l] = t;
                x[l] = self.x0[t];
                lo[l] = 0.0;
                hi[l] = self.hi[t];
                dp[l] = self.dp[t];
                cm[l] = self.cm[t];
                dn[l] = self.dn[t];
                kk[l] = self.kk[t];
                mu[l] = self.mu[t];
                if FX {
                    fx[l] = self.fx[t];
                }
                it[l] = 0;
                next += 1;
            }};
        }
        for l in 0..LANES {
            if next < n {
                load!(l);
                busy += 1;
            }
        }
        while busy > 0 {
            // an idle lane iterates on harmless values (a halving from 0.5) and is ignored
            let mut done = [false; LANES];
            for l in 0..LANES {
                let (nx, stop) = newton_step_sqrt(x[l], &mut lo[l], &mut hi[l], dp[l], cm[l], dn[l], kk[l], mu[l], FX & fx[l], k);
                x[l] = nx;
                done[l] = stop;
                it[l] += 1;
            }
            for l in 0..LANES {
                if at[l] < n && (done[l] || it[l] == 60) {
                    self.f[at[l]] = x[l];
                    if next < n {
                        load!(l);
                    } else {
                        at[l] = n;
                        (x[l], lo[l], hi[l]) = (0.5, 0.0, 1.0);
                        busy -= 1;
                    }
                }
            }
        }
    }

    /// Solve the batch, apply its forces in list order and start a new batch.
    fn flush(&mut self, bodies: &mut [Body], contacts: &mut [Contact], k: f64) {
        if !self.j.is_empty() {
            self.solve(k);
            for t in 0..self.j.len() {
                let c = &mut contacts[self.j[t]];
                let f = self.f[t];
                apply_force(bodies, c, f, self.dp[t], self.cm[t], k);
            }
            for v in [&mut self.dp, &mut self.cm, &mut self.x0, &mut self.hi, &mut self.dn, &mut self.kk, &mut self.mu, &mut self.f] {
                v.clear();
            }
            self.fx.clear();
            self.j.clear();
        }
        self.new_batch();
    }
}

/// Prepare the nonlocal part of `N' A^-1 N` for the signed contact gradient
/// N. Each affected body's `tmp` retains A^-1 N until `apply_force`; these
/// contacts are solved immediately because even disjoint nodes can interact.
fn nonlocal_contact_compliance(bodies: &mut [Body], c: &Contact, k: f64) -> f64 {
    let mut comp = 0.0;
    for (bi, body) in bodies.iter_mut().enumerate() {
        if !body.nonlocal_response() || !c.a.iter().chain(&c.b).any(|&(b, _, _)| b == bi) {
            continue;
        }
        body.footprint_response(bi, &c.a, 1.0, &c.b, -1.0, k);
        for &(b, i, w) in &c.a {
            if b == bi { comp += w * body.tmp[i]; }
        }
        for &(b, i, w) in &c.b {
            if b == bi { comp -= w * body.tmp[i]; }
        }
    }
    comp
}

/// Apply the contact force through the prediction's displacement response.
#[inline]
fn apply_force(bodies: &mut [Body], c: &mut Contact, f: f64, d_pred: f64, comp: f64, k: f64) {
    if f > 0.0 {
        for &(b, i, w) in &c.a {
            if !bodies[b].nonlocal_response() {
                let cm = bodies[b].compliance(i, k);
                bodies[b].wn[i] -= w * cm * f;
            }
        }
        for &(b, i, w) in &c.b {
            if !bodies[b].nonlocal_response() {
                let cm = bodies[b].compliance(i, k);
                bodies[b].wn[i] += w * cm * f;
            }
        }
        for (bi, body) in bodies.iter_mut().enumerate() {
            if body.nonlocal_response() && c.a.iter().chain(&c.b).any(|&(b, _, _)| b == bi) {
                for (next, response) in body.wn.iter_mut().zip(&body.tmp) {
                    *next -= f * response;
                }
            }
        }
    }
    c.peak_force = c.peak_force.max(f);
    c.force = f;
    c.d_now = d_pred - comp * f;
}

/// Every active contact in list order, each solved implicitly with the others' updates applied.
/// Runs of contacts on disjoint nodes with diagonal body response, the sqrt
/// law and no crush are queued and solved interleaved. Nonlocal response,
/// another law, or a shared node first flushes the queue. Batch eligibility
/// therefore reflects the actual response, not just footprint overlap.
/// This remains a sequential sweep, not a simultaneous nonlinear island solve.
fn solve_contacts(bodies: &mut [Body], contacts: &mut [Contact], q: &mut ContactQueue, k: f64) {
    if q.mark.len() != bodies.len() {
        q.mark.resize_with(bodies.len(), Vec::new);
    }
    for (m, b) in q.mark.iter_mut().zip(bodies.iter()) {
        if m.len() != b.n {
            m.clear();
            m.resize(b.n, 0);
        }
    }
    q.new_batch();
    for jc in 0..contacts.len() {
        if !contacts[jc].active {
            continue;
        }
        let Law::Power { k: kk, alpha, mu } = contacts[jc].law;
        let c = &contacts[jc];
        let nonlocal = c.a.iter().chain(&c.b).any(|&(b, _, _)| bodies[b].nonlocal_response());
        let queued = alpha == 1.5 && c.crush.is_none() && c.retardation_s.is_none() && !c.composed() && !nonlocal;
        if !queued || c.a.iter().chain(&c.b).any(|&(b, i, _)| q.mark[b][i] == q.batch) {
            q.flush(bodies, contacts, k);
        }
        let c = &mut contacts[jc];
        let mut d_pred = -c.gap;
        let mut previous = -c.gap;
        let mut comp = 0.0;
        for &(b, i, w) in &c.a {
            d_pred += w * bodies[b].wn[i];
            previous += w * bodies[b].wp[i];
            if !bodies[b].nonlocal_response() { comp += w * w * bodies[b].compliance(i, k); }
        }
        for &(b, i, w) in &c.b {
            d_pred -= w * bodies[b].wn[i];
            previous -= w * bodies[b].wp[i];
            if !bodies[b].nonlocal_response() { comp += w * w * bodies[b].compliance(i, k); }
        }
        if nonlocal && !(d_pred <= 0.0 && previous <= 0.0) {
            comp += nonlocal_contact_compliance(bodies, c, k);
        }
        // Read the actual previous pose, not a cache another contact or
        // friction solve may have invalidated. The secant spans two steps.
        if !queued || d_pred.is_nan() || previous.is_nan() || (d_pred <= 0.0 && previous <= 0.0) {
            // solved now: the queue is empty, or this contact moves nothing
            if let Some(crush) = &mut c.crush {
                // the memory through the secant's lower end, d^(n-1) (see `Crush`)
                crush.deepest = crush.deepest.max(previous);
            }
            let f = match &c.crush {
                _ if c.composed() => contact_response::composed_force(c, c.crush.as_ref(), d_pred, comp, previous, k),
                Some(crush) => {
                    crush_force(d_pred, comp, c.force, previous, c.law, crush, c.fixed_point_exit, k)
                }
                None => match c.retardation_s {
                    Some(retardation) => viscoelastic_force(d_pred, comp, c.force, previous, kk, retardation, c.fixed_point_exit, k),
                    None => contact_force(d_pred, comp, c.force, previous, c.law, c.fixed_point_exit, k),
                },
            };
            apply_force(bodies, c, f, d_pred, comp, k);
            continue;
        }
        for &(b, i, _) in c.a.iter().chain(&c.b) {
            q.mark[b][i] = q.batch;
        }
        let hi = contact_phi(d_pred, previous, kk, alpha, mu, k).0;
        q.j.push(jc);
        q.dp.push(d_pred);
        q.cm.push(comp);
        q.x0.push(if c.force > 0.0 && c.force < hi { c.force } else { 0.5 * hi });
        q.hi.push(hi);
        q.dn.push(previous);
        q.kk.push(kk);
        q.mu.push(mu);
        q.fx.push(c.fixed_point_exit);
    }
    q.flush(bodies, contacts, k);
}

/// Dry (Coulomb) friction between two plate surfaces that a contact presses together (a closed
/// hi-hat's rims). Bending moves a plate's faces sideways by half its thickness times its slope
/// (Kirchhoff: u = -z grad w), so the two faces of a contact slip against each other by
/// s = (t_a / 2) grad w_a + (t_b / 2) grad w_b, the face below a plate moving opposite to the face
/// above it. `sx` and `sy` hold the two slip components as weighted sums of node displacements. The
/// friction force acts against the final centered slip with at most `mu` times
/// the final normal force. The instrument solves both laws simultaneously,
/// including cross-response between normal and tangential footprints and other
/// contacts. Centered slip spans the same two-step interval as body and normal
/// work; backward slip can inject energy into a resonating body at a turning
/// point. This is ideal dry friction, without tangential elastic storage,
/// temperature evolution or a uniqueness claim for the coupled Coulomb problem.
#[derive(Clone)]
pub struct Friction {
    pub contact: usize,
    pub sx: Vec<(usize, usize, f64)>,
    pub sy: Vec<(usize, usize, f64)>,
    pub mu: f64,
    /// Friction force of the last step [N] (diagnostics), and whether the faces stuck.
    pub force: f64,
    pub stuck: bool,
}

impl Friction {
    /// The slip of the faces between node `ia` of body `a` (its upper face) and node `ib` of body `b`
    /// (its lower face), with plate thicknesses `ta` and `tb` there.
    pub fn between(bodies: &[Body], contact: usize, a: usize, ia: usize, ta: f64, b: usize, ib: usize, tb: f64, mu: f64) -> Friction {
        Self::from_patches(bodies, contact, &[(a, ia, 1.0)], ta, &[(b, ib, 1.0)], tb, mu)
    }

    fn from_patches(bodies: &[Body], contact: usize, a: &[(usize, usize, f64)], ta: f64,
        b: &[(usize, usize, f64)], tb: f64, mu: f64) -> Friction {
        // a face at height z above its plate's midplane moves by -z grad w: the upper face of the lower
        // plate a (z = ta/2) by -(ta/2) grad w_a, the lower face of the upper plate b (z = -tb/2) by
        // +(tb/2) grad w_b, so the slip of b's face over a's is (tb/2) grad w_b + (ta/2) grad w_a
        let (mut sx, mut sy) = (Vec::new(), Vec::new());
        for (patch, t) in [(a, ta), (b, tb)] {
            for &(body, node, weight) in patch {
                let [dx, dy] = bodies[body].slope(node);
                let term = |(i, w)| (body, i, 0.5 * t * w * weight);
                sx.extend(dx.into_iter().map(term));
                sy.extend(dy.into_iter().map(term));
            }
        }
        Friction { contact, sx, sy, mu, force: 0.0, stuck: false }
    }
}

/// Minimize d'f + f'Cf/2 over the Coulomb disk |f| <= cap, for SPD C.
/// Sliding satisfies (C + lambda I) f = -d, so f opposes the final slip
/// d + C f = -lambda f. Radially clipping C^-1 d fails for anisotropic C.
fn friction_force(dx: f64, dy: f64, cxx: f64, cyy: f64, cxy: f64, cap: f64) -> (f64, f64, bool) {
    if cap == 0.0 { return (0.0, 0.0, false); }
    let det = cxx * cyy - cxy * cxy;
    let (mut fx, mut fy) = (-(cyy * dx - cxy * dy) / det, -(cxx * dy - cxy * dx) / det);
    let mag = (fx * fx + fy * fy).sqrt();
    let stuck = mag <= cap;
    if !stuck {
        let (mut lo, mut hi) = (0.0, (dx * dx + dy * dy).sqrt() / cap);
        // Exact for isotropic C, and near zero at the stick/slide boundary.
        // An overflowed unconstrained norm must not seed lambda with NaN.
        let mut lambda = if mag.is_finite() { hi * ((mag - cap) / mag) } else { 0.5 * hi };
        for _ in 0..64 {
            let (a, b) = (cxx + lambda, cyy + lambda);
            let det = a * b - cxy * cxy;
            fx = -(b * dx - cxy * dy) / det;
            fy = -(a * dy - cxy * dx) / det;
            let mag = (fx * fx + fy * fy).sqrt();
            let residual = mag - cap;
            if residual.abs() <= 1e-12 * cap { break; }
            if residual > 0.0 { lo = lambda; } else { hi = lambda; }
            let derivative = -(b * fx * fx - 2.0 * cxy * fx * fy + a * fy * fy) / (det * mag);
            let next = lambda - residual / derivative;
            lambda = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
        }
    }
    (fx, fy, stuck)
}

// Isolated fixed-normal reference for the contact regressions. Instrument
// stepping uses the joint adapter, since traction can change normal penetration.
#[cfg(test)]
fn solve_frictions(bodies: &mut [Body], contacts: &[Contact], frictions: &mut [Friction], k: f64) {
    for fr in frictions.iter_mut() {
        let c = &contacts[fr.contact];
        let n = if c.active { c.force } else { 0.0 };
        if !(n > 0.0) || fr.mu <= 0.0 {
            fr.force = 0.0;
            fr.stuck = false;
            continue;
        }
        // The body's work is f * (w_next - w_previous) / 2. Solve against
        // that centered slip, including the normal-contact correction.
        let inc = |t: &[(usize, usize, f64)]| t.iter().map(|&(b, i, w)| w * (bodies[b].wn[i] - bodies[b].wp[i])).sum::<f64>();
        let (dx, dy) = (inc(&fr.sx), inc(&fr.sy));
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        for &(b, i, w) in &fr.sx {
            if bodies[b].nonlocal_response() { continue; }
            let cm = bodies[b].compliance(i, k);
            cxx += w * w * cm;
            for &(b2, i2, w2) in &fr.sy {
                if b2 == b && i2 == i {
                    cxy += w * w2 * cm;
                }
            }
        }
        for &(b, i, w) in &fr.sy {
            if !bodies[b].nonlocal_response() { cyy += w * w * bodies[b].compliance(i, k); }
        }
        // The full 2x2 slip compliance is N' A^-1 N. A local shear force
        // also moves distant nodes when the same body carries SAV or air
        // loading, so a diagonal nodal mass is not its response.
        let nonlocal = fr.sx.iter().chain(&fr.sy).any(|&(b, _, _)| bodies[b].nonlocal_response());
        if nonlocal {
            for (bi, body) in bodies.iter_mut().enumerate() {
                if !body.nonlocal_response() || !fr.sx.iter().chain(&fr.sy).any(|&(b, _, _)| b == bi) {
                    continue;
                }
                body.footprint_response(bi, &fr.sx, 1.0, &[], 0.0, k);
                for &(b, i, w) in &fr.sx {
                    if b == bi { cxx += w * body.tmp[i]; }
                }
                for &(b, i, w) in &fr.sy {
                    if b == bi { cxy += w * body.tmp[i]; }
                }
                body.footprint_response(bi, &fr.sy, 1.0, &[], 0.0, k);
                for &(b, i, w) in &fr.sy {
                    if b == bi { cyy += w * body.tmp[i]; }
                }
            }
        }
        let det = cxx * cyy - cxy * cxy;
        if !(det > 0.0) {
            fr.force = 0.0;
            fr.stuck = false;
            continue;
        }
        let (fx, fy, stuck) = friction_force(dx, dy, cxx, cyy, cxy, fr.mu * n);
        fr.stuck = stuck;
        for &(b, i, w) in &fr.sx {
            if !bodies[b].nonlocal_response() {
                let cm = bodies[b].compliance(i, k);
                bodies[b].wn[i] += cm * w * fx;
            }
        }
        for &(b, i, w) in &fr.sy {
            if !bodies[b].nonlocal_response() {
                let cm = bodies[b].compliance(i, k);
                bodies[b].wn[i] += cm * w * fy;
            }
        }
        if nonlocal && (fx != 0.0 || fy != 0.0) {
            for (bi, body) in bodies.iter_mut().enumerate() {
                if body.nonlocal_response() && fr.sx.iter().chain(&fr.sy).any(|&(b, _, _)| b == bi) {
                    body.footprint_response(bi, &fr.sx, fx, &fr.sy, fy, k);
                    for (next, response) in body.wn.iter_mut().zip(&body.tmp) {
                        *next += response;
                    }
                }
            }
        }
        fr.force = (fx * fx + fy * fy).sqrt();
    }
}

/// The enclosed air's shapes on one surface: every node of it, or a quarter where the grid mirrors itself.
#[derive(Clone)]
enum AirPass {
    Whole(ordered_sums::CrossRows),
    Quarter(mirror_fold::MirrorFold),
}

impl AirPass {
    /// `q[s] = sum_i shape_s(i) w(i)`.
    fn project(&mut self, w: &[f64], q: &mut [f64]) {
        match self {
            Self::Whole(rows) => rows.products(w, q),
            Self::Quarter(fold) => fold.project(w, q),
        }
    }
    /// `f(i) += sum_s q[s] shape_s(i)`, `weights` holding the shapes one after another.
    fn add(&mut self, weights: &[f64], q: &[f64], f: &mut [f64]) {
        match self {
            Self::Whole(_) => ordered_sums::add_scaled_rows(weights, q, f),
            Self::Quarter(fold) => fold.add(q, f),
        }
    }
}

// --------------------------------------------------------------------- instrument
#[derive(Clone)]
pub struct Instrument {
    pub bodies: Vec<Body>,
    pub cavities: Vec<Cavity>,
    /// Enclosed-air modes beyond each cavity's lumped term (opt-in; none by default).
    pub air_modes: Vec<AirModes>,
    /// The head weights of each set of air modes stored crosswise for the projection; `prepare` makes them.
    air_rows: Vec<Vec<AirPass>>,
    /// Shape passes of the enclosed air on a quarter of the grid where it has the symmetry (`fold_mirrors`).
    fold_mirrors: bool,
    /// Each body's acceleration times k^2 and velocity times 2k by node, for the microphones that hear them in sorted sums.
    moves: Vec<[Vec<f64>; 2]>,
    /// Per body made of modes: its number, whether a contact pushes on it in this step, and the acceleration that gives each mode.
    pushes: Vec<(usize, bool, Vec<f64>)>,
    pub rads: Vec<RadDamp>,
    /// Two heads' compact dipole radiation (opt-in; none by default).
    pub rad_dipole: Option<RadDipole>,
    mutual_radiation: Vec<mutual_radiation::BoundResistance>,
    paired_radiation: Vec<paired_radiation::PairedRadiation>,
    opening_waves: Vec<opening_waves::OpeningWaves>,
    absorbing_faces: Vec<absorbing_face::AbsorbingFace>,
    passing_waves: Vec<passing_wave::PassingWave>,
    launches: Vec<(usize, swung_rod::Launch)>,
    frames: Vec<carried_frame::CarriedFrame>,
    pub links: Vec<Link>,
    /// Which of the links are lossy mounts, and what their branches hold.
    lossy_mounts: Vec<(std::ops::Range<usize>, lossy_mount::LossyMount)>,
    pub contacts: Vec<Contact>,
    /// Dry friction on contact faces, solved jointly with all active normal
    /// contacts through the same body response and centered displacement.
    pub frictions: Vec<Friction>,
    mindlin_contacts: Vec<MindlinContact>,
    pub strikes: Vec<Strike>,
    pub drives: Vec<Drive>,
    pub mics: Vec<Mic>,
    pub rate: f64,
    pub step_index: u64,
    // One admitted stationary medium for cavities, ports, exterior loading and
    // microphones. Changing it during a trajectory requires physical state and
    // parameter-work transfer, so callers build a new instrument instead.
    gas: GasState,
    materials: Option<std::sync::Arc<materials::KitMaterials>>,
    prepared: bool,
    cq: ContactQueue,
    contact_work: contact_response::Workspace,
    friction_work: friction_response::Workspace,
    sweep_work: contact_sweeps::Workspace,
    /// Solve touching contacts one after another in place of the joint solve, to the accuracy named here, wherever the
    /// touched bodies allow it. None keeps the joint solve.
    pub contact_sweeps: Option<ContactSweeps>,
    /// Accuracy and work limits for samples without active nonzero friction
    /// or retained Mindlin contacts.
    /// All active normal contacts participate, including separated ones.
    pub contact_solver_controls: ContactSolveControls,
    /// Accuracy and work limits for the joint normal/Coulomb/Mindlin solve.
    /// These govern every force law when any retained contact is attached or
    /// any active contact carries nonzero dry friction.
    pub friction_solver_controls: FrictionSolveControls,
    contact_report: ContactSolveReport,
    friction_report: FrictionSolveReport,
    // Air and material prediction can advance before contact refuses. A failed
    // instrument must not silently continue from that partial interval.
    contact_failure: Option<ContactSolveError>,
    /// Set by `load_from_rest`. It lives with the state, so a clone finishes the ramp.
    load_on: Option<LoadOn>,
}

/// A static load coming on from zero: the steps it takes, and each loaded body's full bias.
#[derive(Clone)]
struct LoadOn {
    steps: u64,
    full: Vec<(usize, Vec<f64>)>,
}

impl Instrument {
    pub fn new(rate: f64) -> Instrument {
        Self::with_gas(rate, standard_gas()).expect("instrument sample rate must be positive and finite")
    }
    /// Assemble in a coherent material-resolved, spatially uniform atmosphere.
    /// Temperature, pressure and composition are evaluated by fs-material;
    /// independent density/sound-speed edits are refused before assembly.
    pub fn with_gas(rate: f64, gas: GasState) -> Result<Instrument, String> {
        gas.validate_coherence().map_err(|e| e.to_string())?;
        if !rate.is_finite() || rate <= 0.0 {
            return Err("instrument sample rate must be positive and finite".into());
        }
        Ok(Instrument { bodies: vec![], cavities: vec![], air_modes: vec![], air_rows: vec![], fold_mirrors: false, moves: vec![], pushes: vec![], rads: vec![], rad_dipole: None, mutual_radiation: vec![], paired_radiation: vec![], opening_waves: vec![], absorbing_faces: vec![], launches: vec![], frames: vec![], passing_waves: vec![], links: vec![], lossy_mounts: vec![], contacts: vec![], frictions: vec![], mindlin_contacts: vec![], strikes: vec![], drives: vec![], mics: vec![], rate, step_index: 0, gas, materials: None, prepared: false, cq: ContactQueue::default(), contact_work: contact_response::Workspace::default(), friction_work: friction_response::Workspace::default(), sweep_work: contact_sweeps::Workspace::default(), contact_sweeps: None, contact_solver_controls: ContactSolveControls::default(), friction_solver_controls: FrictionSolveControls::default(), contact_report: ContactSolveReport::default(), friction_report: FrictionSolveReport::default(), contact_failure: None, load_on: None })
    }

    /// Attach an original fixed-preload, single-tangent Hertz--Mindlin source.
    /// Its supplied shear checkpoint is referenced to the current midpoint
    /// body configuration. Normal preload is maintained externally; this port
    /// adds only tangential effort and does not infer normal constraints.
    /// Assembly is restricted to before the first step, so loaded history is
    /// never silently inserted into an already evolving resonance.
    pub fn attach_mindlin_contact(&mut self, contact: MindlinContact) -> Result<(), String> {
        if self.step_index != 0 || self.contact_failure.is_some() {
            return Err("Mindlin contact must be attached to an intact instrument before its first step".into());
        }
        for &(body, node, weight) in contact.footprint() {
            if !weight.is_finite() || self.bodies.get(body).is_none_or(|b| node >= b.n) {
                return Err("Mindlin footprint contains an invalid body, node or weight".into());
            }
        }
        contact.trial(0.0, self.k()).map_err(|e| e.to_string())?;
        self.mindlin_contacts.push(contact);
        Ok(())
    }

    /// Original sources, accepted histories, and their storage/heat accounts.
    pub fn mindlin_contacts(&self) -> &[MindlinContact] { &self.mindlin_contacts }
    /// Attach one complete narrowband mutual resistance in its producer's
    /// generalized basis. Each footprint is the dimensionless projection
    /// qdot=P v, also used reciprocally to scatter force -P^T Re(Z) qdot.
    /// For surface shapes Phi with area weights W use (Phi^T W Phi)^-1 Phi^T W,
    /// not bare mode shapes. See mutual_radiation for units and model limits.
    ///
    /// A source owns the self and cross resistance of every body in its
    /// footprints: existing compact, dipole or modal radiation on those
    /// bodies must be removed at assembly, not counted a second time.
    /// The medium must match and the reference must lie below Nyquist.
    /// Admission includes this explicit load's full mass-normalized trace
    /// bound; refusal changes no force or trajectory state.
    pub fn attach_mutual_radiation(
        &mut self,
        source: mutual_radiation::ResistanceSample,
        footprints: Vec<mutual_radiation::RadiationFootprint>,
    ) -> Result<(), String> {
        if self.step_index != 0 {
            return Err("mutual radiation must be attached before the first step".into());
        }
        if !self.frames.is_empty() { return Err("mutual radiation does not know the motion of a frame that was set free".into()); }
        let load = source.bind(&footprints, |body, node| {
            self.bodies.get(body).and_then(|b| b.mass.get(node)).copied()
        })?;
        self.mutual_radiation.push(load);
        if let Err(error) = self.validate_mutual_radiation() {
            self.mutual_radiation.pop();
            return Err(error);
        }
        self.prepared = false;
        Ok(())
    }

    /// Whether an external stepper must implement the complete mutual load.
    pub fn has_mutual_radiation(&self) -> bool { !self.mutual_radiation.is_empty() }

    /// Nonnegative centered-velocity dissipation [J] of the declared
    /// resistance samples. It includes signed inter-body interference.
    pub fn mutual_radiated_j(&self) -> f64 {
        self.mutual_radiation.iter().fold(fs_math::dd::Dd::ZERO, |sum, load| {
            sum + fs_math::dd::Dd::from_f64(load.dissipated_j())
        }).to_f64()
    }

    /// The finite-step correction -dt/4 v_half^T C v_half [J] for this
    /// backward-velocity force. Add it to the mechanical discrete energy
    /// when balancing mutual_radiated_j; it is not physical air storage.
    pub fn mutual_radiation_energy_correction(&self) -> f64 {
        let dt = self.k();
        self.mutual_radiation.iter().fold(fs_math::dd::Dd::ZERO, |sum, load| {
            sum + fs_math::dd::Dd::from_f64(load.energy_correction(dt, |body, node| {
                (self.bodies[body].w[node] - self.bodies[body].wp[node]) / dt
            }))
        }).to_f64()
    }

    /// Recheck after assembly edits to bodies, compact radiation or the clock.
    /// The existing structural/gas/material timestep estimate is shared
    /// with stability(); no independent solver or contact compliance is used.
    pub fn validate_mutual_radiation(&mut self) -> Result<(), String> {
        if self.mutual_radiation.is_empty() { return Ok(()); }
        let mut owned = std::collections::BTreeSet::new();
        for load in &self.mutual_radiation {
            let source = &load.source;
            if !self.rate.is_finite() || self.rate <= 0.0
                || source.reference_hz() >= 0.5 * self.rate
                || source.density() != self.gas.density
                || source.sound_speed() != self.gas.sound_speed
            {
                return Err("mutual radiation: source medium or reference frequency does not match the instrument clock/gas".into());
            }
            let bodies: std::collections::BTreeSet<_> = load.bodies().collect();
            for body in bodies {
                let b = self.bodies.get(body).ok_or("mutual radiation: source body was removed")?;
                if !owned.insert(body) || b.head_radiation.is_some()
                    || self.rads.iter().any(|r| r.bodies.contains(&body))
                    || self.rad_dipole.as_ref().is_some_and(|r| r.heads.0 == body || r.heads.1 == body)
                {
                    return Err("mutual radiation: overlapping self/cross radiation ownership".into());
                }
            }
            let bound = load.rate_bound(|body, node| {
                self.bodies.get(body).and_then(|b| b.mass.get(node)).copied().unwrap_or(f64::NAN)
            });
            if !bound.is_finite() {
                return Err("mutual radiation: invalid current nodal mass or source footprint".into());
            }
        }
        let (fraction, who) = self.stability();
        if !fraction.is_finite() || fraction >= 1.0 {
            return Err(format!("mutual radiation: explicit coupled stability fraction {fraction} must be below one ({who}); increase the integration rate"));
        }
        Ok(())
    }

    /// Bring every body's bias on from zero as a raised cosine over `seconds`, not all at once, so
    /// the piece ends that time at rest under its load. A step rings every mode it reaches. This
    /// leaves a mode of frequency f at most 1 / ((2 f T)^2 - 1) of that, and the load rate has no jump.
    pub(crate) fn load_from_rest(&mut self, seconds: f64) {
        let full: Vec<(usize, Vec<f64>)> = self.bodies.iter().enumerate()
            .filter(|(_, b)| b.bias.iter().any(|&x| x != 0.0))
            .map(|(i, b)| (i, b.bias.clone()))
            .collect();
        self.load_on = Some(LoadOn { steps: (seconds * self.rate).round() as u64, full });
    }
    /// Whether the static load is still coming on. `InstrumentImage` carries the bias as a constant,
    /// so a stepper outside this crate must refuse a piece that says so.
    pub fn load_is_coming_on(&self) -> bool {
        self.load_on.as_ref().is_some_and(|load| self.step_index < load.steps)
    }
    /// A new trajectory retaining the same elastic sources its kit builder uses.
    pub(crate) fn with_materials(rate: f64, gas: GasState, materials: materials::KitMaterials) -> Result<Instrument, String> {
        let mut instrument = Self::with_gas(rate, gas)?;
        instrument.materials = Some(std::sync::Arc::new(materials));
        Ok(instrument)
    }
    pub fn materials(&self) -> Option<&materials::KitMaterials> { self.materials.as_deref() }
    /// The same material snapshot used by every gas-dependent operator.
    pub const fn gas(&self) -> &GasState {
        &self.gas
    }
    /// Select an ideal pattern on an existing microphone before the trajectory
    /// starts, retaining its position, floor and unbaffled-source setting.
    /// See `Mic::first_order` for calibration and scope. Failed admission leaves
    /// the microphone and its prepared paths unchanged.
    pub fn set_microphone_pattern(&mut self, mic: usize, pressure_fraction: f64, front_axis: [f64; 3]) -> Result<(), String> {
        if self.step_index != 0 {
            return Err("microphone pattern must be declared before the instrument steps".into());
        }
        let m = self.mics.get_mut(mic).ok_or_else(|| format!("no microphone {mic}"))?;
        let pattern = Mic::first_order(m.pos, pressure_fraction, front_axis)?;
        if pressure_fraction != 1.0 && m.closed.is_some() {
            return Err("closed-body tables contain pressure only; a first-order microphone also needs particle velocity".into());
        }
        m.pressure_fraction = pattern.pressure_fraction;
        m.front_axis = pattern.front_axis;
        self.prepared = false;
        Ok(())
    }
    /// Hear microphone `mic` as fs-bem's closed body (pexfp.378): the drum whose batter and
    /// resonant heads are bodies `batter` and `resonant`, its shell rigid, on the table's floor.
    /// The table geometry may be translated rigidly by the batter's origin; its
    /// relative head placement, microphone and floor must match exactly. Clock
    /// and gas must match too. Refused after the first step and on an unbaffled
    /// microphone. This replaces all closed-body transfers on the microphone;
    /// use `add_closed_body` for additional sources. Head motion is unchanged.
    pub fn attach_closed_body(
        &mut self,
        mic: usize,
        table: &closed_body::ClosedBodyTable,
        batter: usize,
        resonant: usize,
    ) -> Result<String, String> {
        let observer = self.closed_body_observer(mic, table, batter, resonant)?;
        let m = &mut self.mics[mic];
        m.closed = Some(Box::new(observer));
        m.closed_more.clear();
        m.closed_alignment = None;
        self.prepared = false;
        Ok(table.receipt())
    }

    /// Add another disjoint source pair to one microphone's coherent pressure.
    /// Each supplied transfer retains its physical phase and delay. Numerical
    /// FIR latencies align to their maximum before the corrections add to one
    /// Rayleigh baseline; they are never cascaded. Reusing either head already
    /// owned by a transfer on this microphone refuses without changing it.
    /// This does not compute acoustic scattering or fluid loading between bodies.
    pub fn add_closed_body(
        &mut self,
        mic: usize,
        table: &closed_body::ClosedBodyTable,
        batter: usize,
        resonant: usize,
    ) -> Result<String, String> {
        if self.mics.get(mic).is_some_and(|m| m.closed_bodies().any(|observer| {
            observer.owns_body(batter) || observer.owns_body(resonant)
        })) {
            return Err(format!("closed-body observer ({}): a head already belongs to this microphone's source transfers", table.piece));
        }
        let observer = self.closed_body_observer(mic, table, batter, resonant)?;
        let m = &mut self.mics[mic];
        if m.closed.is_none() {
            m.closed = Some(Box::new(observer));
        } else {
            m.closed_more.push(observer);
        }
        m.closed_alignment = None;
        self.prepared = false;
        Ok(table.receipt())
    }

    fn closed_body_observer(
        &self,
        mic: usize,
        table: &closed_body::ClosedBodyTable,
        batter: usize,
        resonant: usize,
    ) -> Result<closed_body::ClosedBodyObserver, String> {
        let refuse = |what: String| Err(format!("closed-body observer ({}): {what}", table.piece));
        if self.step_index != 0 {
            return refuse("the instrument has already stepped".into());
        }
        if !self.frames.is_empty() { return refuse("the table is of a body at rest, and a frame here was set free".into()); }
        let Some(m) = self.mics.get(mic) else {
            return refuse(format!("no microphone {mic}"));
        };
        if m.pressure_fraction != 1.0 {
            return refuse("the table contains pressure only; a first-order microphone also needs particle velocity".into());
        }
        if table.rate.to_bits() != self.rate.to_bits() {
            return refuse(format!("baked at {} Hz, the instrument steps at {} Hz", table.rate, self.rate));
        }
        if table.gas != (self.gas.density, self.gas.sound_speed) {
            return refuse(format!(
                "baked for gas ({}, {}), the instrument's is ({}, {})",
                table.gas.0, table.gas.1, self.gas.density, self.gas.sound_speed
            ));
        }
        if m.unbaffled.is_some() {
            return refuse("the microphone hears an unbaffled source".into());
        }
        let n = self.bodies.len();
        if batter == resonant || batter >= n || resonant >= n {
            return refuse("the head bodies are not two distinct bodies of this instrument".into());
        }
        let (b, r) = (&self.bodies[batter], &self.bodies[resonant]);
        let origin = b.origin;
        let expected_resonant = [origin[0], origin[1], origin[2] - table.depth];
        if origin.iter().chain(&expected_resonant).any(|v| !v.is_finite())
            || b.facing != 1.0
            || r.origin != expected_resonant
            || r.facing != -1.0
            || !b.radiates
            || !r.radiates
        {
            return refuse(format!(
                "the heads are not a rigid translation of the table's: batter facing +z, resonant head {} m below it facing -z, both radiating",
                table.depth
            ));
        }
        let expected_mic: [f64; 3] = std::array::from_fn(|i| table.mic[i] + origin[i]);
        if expected_mic.iter().any(|v| !v.is_finite()) || expected_mic != m.pos {
            return refuse(format!("baked for a translated microphone at {expected_mic:?}, this one is at {:?}", m.pos));
        }
        if !m.floor.is_some_and(|floor| {
            closed_body::same_translated_plane(table.floor, (floor.point, floor.normal), origin)
        }) {
            return refuse("baked for another translated floor".into());
        }
        closed_body::ClosedBodyObserver::new(table, [(batter, b), (resonant, r)])
    }
    pub fn add(&mut self, b: Body) -> usize {
        self.bodies.push(b);
        self.bodies.len() - 1
    }
    pub fn k(&self) -> f64 {
        1.0 / self.rate
    }
    pub fn time(&self) -> f64 {
        self.step_index as f64 / self.rate
    }

    /// Largest lambda_max(M^-1 K) over the bodies, and which body: leapfrog needs k^2 lambda < 4.
    pub fn max_rate2(&mut self) -> (f64, String) {
        let mut worst = (0.0, String::new());
        for b in self.bodies.iter_mut() {
            if b.n < 2 {
                continue;
            }
            let lam = b.max_rate2();
            if lam > worst.0 {
                worst = (lam, b.name.clone());
            }
        }
        worst
    }
    /// Rest-state timestep estimate, including shell curvature, without altering live state.
    /// Power iteration is an estimate; large-deflection/contact convergence is separate.
    pub fn admission_rate2(&self) -> (f64, String) {
        self.admission_at(self.structural_rate2(), self.rate)
    }

    /// Choose the first admissible number of leapfrog steps per output sample
    /// from a strictly increasing, positive list. The current rate is a floor.
    /// Re-evaluate explicit drag and material bandwidth at each proposed rate.
    /// This cold query leaves the assembly and its clock untouched. Apply the
    /// selected rate before preparing the assembly, never mid-trajectory.
    /// The rest-state stability ratio excludes contact and large deflections.
    pub fn select_substeps(&self, output_hz: f64, choices: &[usize], max_ratio: f64)
        -> Result<usize, String>
    {
        if !output_hz.is_finite() || output_hz <= 0.0 || !self.rate.is_finite() || self.rate <= 0.0
            || !(0.0 < max_ratio && max_ratio < 1.0)
            || choices.first().is_none_or(|&n| n == 0) || choices.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("need finite positive rates, increasing positive subdivisions and a stability margin in (0, 1)".into());
        }
        let structural = self.structural_rate2();
        let mut last = None;
        for &n in choices {
            let rate = output_hz * n as f64;
            if rate < self.rate { continue; }
            if !rate.is_finite() { return Err("integration clock overflow".into()); }
            let (lambda, who) = self.admission_at(structural.clone(), rate);
            let dt = 1.0 / rate;
            if lambda.is_finite() && dt * dt * lambda / 4.0 <= max_ratio {
                // The source must cover DC through Nyquist. No higher
                // rate can recover a refusal at this first stable clock.
                self.validate_bending_loss_at(rate)?;
                return Ok(n);
            }
            last = Some((who, n));
        }
        Err(match last {
            Some((who, n)) => format!("{who}: leapfrog unstable even at {n}x oversampling"),
            None => "all proposed clocks are below the current rate".into(),
        })
    }

    fn structural_rate2(&self) -> (f64, String) {
        let mut worst = (0.0, String::new());
        for b in &self.bodies {
            if b.n < 2 {
                // A single degree of freedom is its own fastest shape; one without a spring has none.
                let lam = b.mass.first().map_or(0.0, |m| b.stiff.val.iter().sum::<f64>() / m);
                if lam > worst.0 { worst = (lam, b.name.clone()); }
                continue;
            }
            // The existing diagnostic mutates force caches; use a cold image.
            let mut image = b.clone();
            let linear = image.max_rate2();
            let mut lam = if image.vk.is_some() { linear.max(image.max_rate2_with_shell()) } else { linear };
            // Both estimates leave out the inertia that slowed shapes were given.
            if let Some(slowed) = &b.slowed { lam = lam.min(slowed.limit2); }
            if lam > worst.0 { worst = (lam, b.name.clone()); }
        }
        worst
    }

    fn admission_at(&self, mut worst: (f64, String), rate: f64) -> (f64, String) {
        let gas_rate2 = self.gas_admission_rate2(rate);
        if gas_rate2 > 0.0 || !gas_rate2.is_finite() {
            worst.0 += gas_rate2;
            worst.1.push_str(" + gas coupling");
        }
        let viscous_rate2 = self.viscosity_admission_rate2(rate);
        if viscous_rate2 > 0.0 || !viscous_rate2.is_finite() {
            worst.0 += viscous_rate2;
            let material_loss = self.bodies.iter()
                .any(|b| b.viscosity.as_ref().is_some_and(|v| v.rate_bound > 0.0));
            worst.1.push_str(if material_loss {
                " + material bending viscosity"
            } else if self.bodies.iter().any(|b| b.modal.is_some()) {
                " + coil modal loss"
            } else if self.bodies.iter().any(|b| b.shape_damping.is_some()) {
                " + shape damping"
            } else {
                " + gradient loss"
            });
        }
        // Head radiation's positive resistance is centered in the prepared
        // implicit inertia. It introduces no explicit-drag CFL restriction.
        let link_rate2 = self.link_admission_rate2(rate);
        if link_rate2 > 0.0 || !link_rate2.is_finite() {
            worst.0 += link_rate2;
            worst.1.push_str(" + spring/dashpot links");
        }
        // On a frame that gives way the carried bodies answer all of these faster.
        for frame in &self.frames {
            worst.0 = worst.0 * frame.quickening(&self.bodies) + frame.support_rate2(rate);
        }
        worst
    }

    /// Bound the explicit links' K + 2 rate C in mass-symmetric coordinates.
    /// The backward-velocity dashpots in `step` enter the leapfrog stability
    /// condition at the candidate clock, not the clock at construction.
    fn link_admission_rate2(&self, rate: f64) -> f64 {
        type Node = (usize, usize);
        let mut rows = BTreeMap::<Node, BTreeMap<Node, f64>>::new();
        // A lossy mount's branches answer a fast motion with all of their stiffness.
        let fast = self.lossy_mounts.iter().flat_map(|(_, mount)| mount.fast_links());
        for link in self.links.iter().cloned().chain(fast) {
            let q = link.k + 2.0 * rate * link.c;
            if !q.is_finite() { return f64::INFINITY; }
            *rows.entry(link.a).or_default().entry(link.a).or_default() += q;
            if let Some(b) = link.b {
                *rows.entry(b).or_default().entry(b).or_default() += q;
                *rows.entry(link.a).or_default().entry(b).or_default() -= q;
                *rows.entry(b).or_default().entry(link.a).or_default() -= q;
            }
        }
        // Affine mounts are PSD only after assembling their signed pair
        // terms. Taking absolute values before assembly destroys cancellation
        // between those terms and invents extra stiffness/damping.
        let mut bound = 0.0_f64;
        for (&(a, i), row) in &rows {
            let ma = self.bodies[a].mass[i];
            if !ma.is_finite() || ma <= 0.0 { return f64::INFINITY; }
            let mut sum = 0.0;
            for (&(b, j), &q) in row {
                let mb = self.bodies[b].mass[j];
                if !q.is_finite() || !mb.is_finite() || mb <= 0.0 { return f64::INFINITY; }
                sum += if (a, i) == (b, j) { q.abs() / ma }
                    else { q.abs() / ma.sqrt() / mb.sqrt() };
            }
            bound = bound.max(sum);
        }
        bound
    }

    /// Factor every head-radiation air-mass system at this instrument's own
    /// step, refusing at build time what stepping could not use.
    pub fn validate_head_radiation(&mut self) -> Result<(), String> {
        let k = self.k();
        for body in &mut self.bodies {
            body.prepare_head_radiation(k)?;
        }
        Ok(())
    }

    fn viscosity_admission_rate2(&self, rate: f64) -> f64 {
        // Both explicit viscous forces need dt^2 lambda_K + 2 dt lambda_C < 4.
        // For the variable-mass gradient loss, bound M^-1 L_M by its absolute
        // row sums. The constant-mass shortcut 8/h^2 is not valid on a taper.
        let bound = self.bodies.iter().map(|b| {
            let mut gradient = 0.0_f64;
            if b.s1 > 0.0 {
                for i in 0..b.n {
                    let (mut diagonal, mut off) = (0.0, 0.0);
                    for p in b.lap.ptr[i]..b.lap.ptr[i + 1] {
                        let j = b.lap.col[p];
                        let a = b.lap.val[p];
                        if i == j { diagonal += b.mass[i] * a; } else {
                            diagonal += 0.5 * a * (b.mass[i] - b.mass[j]);
                            off += (0.5 * a * (b.mass[i] + b.mass[j])).abs();
                        }
                    }
                    gradient = gradient.max((diagonal.abs() + off) / b.mass[i]);
                }
                gradient *= 2.0 * b.s1 / (b.h * b.h);
            }
            gradient + b.viscosity.as_ref().map_or(0.0, |v| v.rate_bound)
                + b.modal.as_ref().map_or(0.0, |m| m.rate_bound)
                + b.shape_damping.as_ref().map_or(0.0, |s| s.rate_bound)
        }).fold(0.0_f64, f64::max);
        2.0 * rate * bound
    }

    /// Source-domain admission at the actual internal integration clock.
    /// A prescribed broadband time-domain law must cover DC through Nyquist;
    /// a source query inside a narrow band is not sufficient.
    pub fn validate_bending_loss_clock(&self) -> Result<(), String> {
        self.validate_bending_loss_at(self.rate)
    }

    fn validate_bending_loss_at(&self, rate: f64) -> Result<(), String> {
        let omega = PI * rate;
        for body in &self.bodies {
            if let Some(viscous) = &body.viscosity {
                let (lo, hi) = viscous.source.omega_band_rad_s();
                if !omega.is_finite() || rate <= 0.0 || lo > 0.0 || hi < omega {
                    return Err(format!("{}: bending-viscosity source must cover 0 through internal Nyquist {} Hz; source band [{lo}, {hi}] rad/s", body.name, rate / 2.0));
                }
            }
        }
        if let Some(materials) = self.materials() { materials.validate_bending_loss_clock(rate)?; }
        Ok(())
    }

    // Separate the rate-dependent gas bound from the expensive structural
    // eigensolve so clock selection can evaluate every candidate correctly.
    fn gas_admission_rate2(&self, rate: f64) -> f64 {
        // Each cavity is a positive rank-one stiffness in volume displacement.
        // Its sole mass-normalized eigenvalue is K_V * sum(u_i^2 / m_i),
        // including the port coordinate's inverse inertance. Adding these
        // bounds to the structural estimate prevents a light/hot or compressed
        // gas from silently bypassing the timestep admission. Ignoring added
        // gas mass is conservative. Explicit radiation adds 2 D / dt to the
        // leapfrog stability inequality dt^2 K + 2 dt D < 4 M.
        let inverse_volume_mass = |heads: &[usize]| -> f64 {
            heads.iter().map(|&index| {
                let body = &self.bodies[index];
                body.h.powi(4) * body.mass.iter().map(|m| 1.0 / m).sum::<f64>()
            }).sum()
        };
        let mut gas_rate2 = 0.0;
        for cavity in &self.cavities {
            let inverse_port_mass = cavity.port.as_ref()
                .map_or(0.0, |port| port.area / (self.gas.density * port.length));
            gas_rate2 += self.gas.density * self.gas.sound_speed.powi(2) / cavity.volume
                * (inverse_volume_mass(&cavity.heads) + inverse_port_mass);
            // The port's linear and quadratic losses use centered flow and
            // dissipate energy implicitly; they impose no explicit drag CFL.
        }
        for pair in &self.paired_radiation {
            let port = self.cavities[pair.vent].port.as_ref().expect("a paired vent exists");
            gas_rate2 += pair.rate2(
                inverse_volume_mass(&[pair.surface]),
                port.area / (self.gas.density * port.length),
            );
        }
        for radiation in &self.rads {
            gas_rate2 += 2.0 * rate * radiation.resistance
                * inverse_volume_mass(&radiation.bodies);
        }
        for load in &self.mutual_radiation {
            gas_rate2 += 2.0 * rate * load.rate_bound(|body, node| self.bodies[body].mass[node]);
        }
        // The dipole is rank one on the two heads, with weights +-1/2 on their volumes.
        if let Some(dipole) = &self.rad_dipole {
            gas_rate2 += 2.0 * rate * RadDipole::OWN_HEAD_SHARE * dipole.resistance
                * inverse_volume_mass(&[dipole.heads.0, dipole.heads.1]);
        }
        // Air modes: the whole set is a sum of rank-one terms v_k v_k^T with v_k = (sqrt(kappa_k) M^-1/2 g_k,
        // -omega~_k e_k), so its largest mass-normalized eigenvalue is that of their Gram matrix
        // G_kl = v_k . v_l = sqrt(kappa_k kappa_l) g_k^T M^-1 g_l + delta_kl omega~_k^2. Two upper bounds, the
        // smaller taken: the trace bound sum_k kappa_k g_k^T M^-1 g_k + max_k omega~_k^2, and the largest absolute
        // row sum of G (Gershgorin), the tight one when the shapes are near orthogonal on the heads' mass.
        for (set, air) in self.air_modes.iter().enumerate() {
            let (nm, ns) = (air.kappa.len(), air.q.len());
            let grams: Vec<(Vec<f64>, &Vec<f64>)> = air
                .heads
                .iter()
                .map(|(body, weights, sign)| {
                    let b = &self.bodies[*body];
                    let n = b.n;
                    let mut gram = vec![0.0; ns * ns];
                    for s in 0..ns {
                        for t in s..ns {
                            let v: f64 = (0..n).map(|i| weights[s * n + i] * weights[t * n + i] / b.mass[i]).sum();
                            gram[s * ns + t] = v;
                            gram[t * ns + s] = v;
                        }
                    }
                    (gram, sign)
                })
                .collect();
            let gkl = |k: usize, l: usize| -> f64 {
                let heads: f64 = grams.iter().map(|(gram, sign)| sign[k] * sign[l] * gram[air.shape[k] * ns + air.shape[l]]).sum();
                let ports: f64 = air.ports.iter().map(|(cavity, shape)| {
                    let port = self.cavities[*cavity].port.as_ref().expect("air-mode vent must exist");
                    shape[k] * shape[l] * port.area / (self.gas.density * port.length)
                }).sum();
                // Their outside load is solved with their own motion and only takes energy: it adds no rate.
                let openings: f64 = self.opening_waves.iter().filter(|o| o.air() == set).map(|o| o.quickening(k, l)).sum();
                heads + ports + openings
            };
            let trace: f64 = (0..nm).map(|k| air.kappa[k] * gkl(k, k)).sum();
            let trace_bound = trace + air.wt2.iter().fold(0.0f64, |x, &y| x.max(y));
            let mut row_bound: f64 = 0.0;
            for k in 0..nm {
                let mut row = air.wt2[k];
                for l in 0..nm {
                    row += (air.kappa[k] * air.kappa[l]).sqrt() * gkl(k, l).abs();
                }
                row_bound = row_bound.max(row);
            }
            gas_rate2 += trace_bound.min(row_bound);
            // The wall boundary layers (`AirLayers`) need no term of their own. The viscous elements are centred
            // on the air coordinate's velocity, and the thermal arms' instantaneous stiffness plus the spring at
            // rest is at most kappa, counted above.
        }
        gas_rate2
    }

    /// Run every head radiation load's shape passes on `workers` threads, the stepping thread among them, from one
    /// pool for the instrument. Each value is still computed by one thread with the kernel the serial pass uses, so
    /// a render has the same bits for every worker count. The workers spin between passes, so they hold their cores
    /// while the instrument lives. Returns the number of loads that share the pool: none when `workers` is below
    /// two, when no body has a head load, or when the workers cannot be started.
    pub fn share_head_load_workers(&mut self, workers: usize) -> usize {
        if workers < 2 || !self.bodies.iter().any(|b| b.head_radiation.is_some()) {
            return 0;
        }
        let Some(pool) = pool::Pool::new(workers) else { return 0 };
        debug_assert_eq!(pool.threads(), workers);
        let mut shared = 0;
        for body in &mut self.bodies {
            if let Some(load) = body.head_radiation.as_deref_mut() {
                shared += usize::from(load.share_workers(&pool));
            }
        }
        shared
    }

    /// Take the shape passes of every head radiation load, of every loss on a body's own shapes and of the enclosed air
    /// over a quarter of a grid that is its own mirror image in x and in y, where the shapes are even or odd across
    /// both axes ([`mirror_fold`]).
    /// The sums are the same with their additions in another order, so a render keeps its physics and not its last
    /// bits: opt-in, and refused on a grid or shapes without that symmetry, which keep their plain passes. Loads on
    /// shared workers stay there. Returns the number of head loads, losses and sets of air modes that are folded.
    pub fn fold_mirror_images(&mut self) -> usize {
        self.fold_mirrors = true;
        let mut folded = 0;
        for body in &mut self.bodies {
            body.uneven.0 = true;
            if body.cf.len() == body.n { body.even_out(); }
            let Body { head_radiation, shape_damping, xy, h, vk, .. } = body;
            if let Some(VonKarman { annulus: Some(annulus), matrix, .. }) = vk { folded += usize::from(annulus.reorder(matrix)); }
            if let Some(load) = head_radiation.as_deref_mut().filter(|load| load.par.is_none()) {
                folded += usize::from(load.fold_mirrors(xy, *h));
            }
            if let Some(damping) = shape_damping { folded += usize::from(damping.fold_mirrors(xy, *h)); }
        }
        let passes = self.air_passes();
        folded += passes.iter().filter(|heads| heads.iter().any(|pass| matches!(pass, AirPass::Quarter(_)))).count();
        if self.prepared {
            self.air_rows = passes;
            for m in &mut self.mics { m.sums = Some(delayed_sums::DelayedSums::new(&m.taps, &m.vtaps)); }
        }
        folded
    }

    /// (k^2 lambda_K + 2 k lambda_C) / 4 including rest curvature and explicit
    /// gas/material damping and spring/dashpot links; excludes contact and
    /// large-deflection changes.
    pub fn stability(&mut self) -> (f64, String) {
        let k = self.k();
        let (lam, who) = self.admission_rate2();
        // A refused operator estimate stays refused even if k² underflows:
        // multiplying zero by infinity must not turn the clock gate into NaN.
        (if lam.is_finite() { k * k * lam / 4.0 } else { f64::INFINITY }, who)
    }

    fn prepare(&mut self) {
        self.validate_mutual_radiation().expect("invalid mutual radiation assembly");
        let k = self.k();
        for frame in &self.frames { frame.free_the_rims(&mut self.bodies); }
        for m in self.mics.iter_mut() {
            m.taps.clear();
            m.vtaps.clear();
            m.push_taps.clear();
            let alpha = m.pressure_fraction;
            let beta = 1.0 - alpha;
            let mut dmax = 0;
            // One geometric image for every radiator, including cavity ports.
            // Rigid pressure reflection has gain +1; distance and delay still
            // belong to each source. Preparing these paths allocates no ray list.
            let targets = [Some((m.pos, m.front_axis)), m.floor.map(|floor|
                (floor.image(m.pos), floor.image_axis(m.front_axis)))];
            for (bi, b) in self.bodies.iter().enumerate() {
                if !b.radiates {
                    continue;
                }
                // A body made of a plate's modes sounds from that plate's places.
                let s = b.shapes.as_deref().map_or(b, |shapes| shapes.plate());
                let mut paths = Vec::new();
                let h2 = s.h * s.h;
                for (tp, axis) in targets.into_iter().flatten() {
                    for i in 0..s.n {
                        let p = [b.origin[0] + s.xy[i][0], b.origin[1] + s.xy[i][1], b.origin[2] + b.facing * s.rest_z[i]];
                        let d = [tp[0] - p[0], tp[1] - p[1], tp[2] - p[2]];
                        let side = d[2] * b.facing;
                        if side == 0.0 || (side < 0.0 && m.unbaffled.is_none()) {
                            continue;
                        }
                        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        let delay = r / self.gas.sound_speed * self.rate;
                        let (di, weights) = microphone_delay_taps(delay);
                        // w is outward on the facing side. An unbaffled sheet's back face
                        // has the opposite outward velocity: it radiates rarefaction when
                        // the front compresses. Use the path's side, including floor images;
                        // a rigid reflection itself still has positive pressure gain.
                        let polarity = if side < 0.0 { -1.0 } else { 1.0 };
                        let gain = polarity * self.gas.density * h2 / (2.0 * PI * r);
                        let projection = (0..3).map(|j| axis[j] * d[j] / r).sum::<f64>();
                        if b.shapes.is_some() {
                            // Several wavelengths away the velocity's own near field is nothing.
                            paths.push((i, gain * (alpha - beta * projection), r / self.gas.sound_speed));
                            continue;
                        }
                        let wgt = gain / (k * k) * (alpha - beta * projection);
                        m.taps.push((bi, i, di, wgt * weights[0], wgt * weights[1]));
                        dmax = dmax.max(di + 2);
                        if weights[2] != 0.0 || weights[3] != 0.0 {
                            m.taps.push((bi, i, di + 2, wgt * weights[2], wgt * weights[3]));
                            dmax = dmax.max(di + 4);
                        }
                        if beta != 0.0 && projection != 0.0 {
                            // Euler's equation gives n*[a/(c*r)+v/r^2].
                            // Use the body's actual centered velocity, not an
                            // integral of sampled pressure with drifting DC.
                            let vwgt = -gain * beta * self.gas.sound_speed * projection / r / (2.0 * k);
                            m.vtaps.push((bi, i, di, vwgt * weights[0], vwgt * weights[1]));
                            if weights[2] != 0.0 || weights[3] != 0.0 {
                                m.vtaps.push((bi, i, di + 2, vwgt * weights[2], vwgt * weights[3]));
                            }
                        }
                    }
                }
                if let Some(shapes) = b.shapes.as_deref() {
                    let (steps, gains) = shapes.heard(&paths, k);
                    if let Some(pushed) = shapes.pushed(bi, &paths, (steps, &gains), self.rate) {
                        dmax = dmax.max(pushed.end());
                        m.push_taps.push(pushed);
                    }
                    for (mode, heard) in gains.iter().enumerate() {
                        m.taps.push((bi, mode, steps, heard.acceleration / (k * k), 0.0));
                        m.vtaps.push((bi, mode, steps, heard.velocity / (2.0 * k), 0.0));
                    }
                    dmax = dmax.max(steps + 2);
                }
            }
            m.ptaps.clear();
            m.pvtaps.clear();
            for (ci, c) in self.cavities.iter().enumerate() {
                if let Some(q) = &c.port {
                    for (tp, axis) in targets.into_iter().flatten() {
                        let d = [tp[0] - q.pos[0], tp[1] - q.pos[1], tp[2] - q.pos[2]];
                        if d[2] * q.facing <= 0.0 {
                            continue;
                        }
                        let (first, weights, velocity_weights) = if alpha == 1.0 {
                            port_receiver::circular_taps(q.area, d, self.gas.density, self.gas.sound_speed, self.rate)
                                .map(|(first, weights)| (first, weights, Vec::new()))
                        } else {
                            port_receiver::directional_taps(
                                q.area, d, self.gas.density, self.gas.sound_speed, self.rate, alpha, axis,
                            )
                        }.expect("admitted circular vent microphone geometry and clock");
                        for (pair, values) in weights.chunks(2).enumerate() {
                            let di = first + 2 * pair;
                            m.ptaps.push((ci, di, values[0], values.get(1).copied().unwrap_or(0.0)));
                            dmax = dmax.max(di + 2);
                        }
                        for (pair, values) in velocity_weights.chunks(2).enumerate() {
                            let di = first + 2 * pair;
                            let (lo, hi) = (values[0], values.get(1).copied().unwrap_or(0.0));
                            if lo != 0.0 || hi != 0.0 {
                                m.pvtaps.push((ci, di, lo, hi));
                            }
                        }
                    }
                }
            }
            m.sway_taps.clear();
            for (set, opening) in self.opening_waves.iter().enumerate() {
                for (tp, axis) in targets.into_iter().flatten() {
                    m.sway_taps.extend(opening.heard(set, (tp, axis, alpha), &self.gas, self.rate));
                }
            }
            dmax = m.sway_taps.iter().fold(dmax, |d, taps| d.max(taps.first + taps.push.len()));
            m.ring = vec![0.0; (dmax + 2).next_power_of_two()];
            m.sums = self.fold_mirrors.then(|| delayed_sums::DelayedSums::new(&m.taps, &m.vtaps));
            if let Some(observer) = m.closed.as_mut() {
                observer.prepare(&m.taps, m.ring.len());
            }
            for observer in &mut m.closed_more {
                observer.prepare(&m.taps, m.ring.len());
            }
            m.closed_alignment = if m.closed_more.is_empty() {
                None
            } else {
                let latencies: Vec<_> = m.closed_bodies().map(|observer| observer.latency()).collect();
                Some(closed_body::CoherentObserverMix::new(&latencies))
            };
        }
        self.air_rows = self.air_passes();
        self.pushes = self.bodies.iter().enumerate().filter(|(_, b)| b.shapes.is_some()).map(|(body, b)| (body, false, vec![0.0; b.n])).collect();
        self.prepared = true;
    }

    fn air_passes(&self) -> Vec<Vec<AirPass>> {
        self.air_modes.iter().map(|air| {
            air.heads.iter().map(|(body, weights, _)| {
                let (b, shapes) = (&self.bodies[*body], air.q.len());
                let fold = self.fold_mirrors.then(|| mirror_fold::MirrorFold::new(&b.xy, b.h, shapes, |s| &weights[s * b.n..(s + 1) * b.n])).flatten();
                fold.map_or_else(|| AirPass::Whole(ordered_sums::CrossRows::new(shapes, b.n, weights)), AirPass::Quarter)
            }).collect()
        }).collect()
    }

    /// One time step; returns each microphone's pressure sample [Pa].
    /// Panics if contact cannot meet its declared tolerances; callers
    /// that need to handle this refusal should use `try_step`.
    pub fn step(&mut self, out: &mut [f64]) {
        self.try_step(out).expect("instrument contact step failed");
    }

    /// The last accepted normal-contact solve at the common final pose.
    /// Residuals use `friction_solver_controls` on joint friction samples and
    /// `contact_solver_controls` otherwise. Joint Krylov work is reported by
    /// `friction_solve_report`; its CG iteration count here is zero.
    pub fn contact_solve_report(&self) -> ContactSolveReport { self.contact_report }

    /// The last accepted joint solve: signed tangential mechanical work,
    /// recoverable interface storage change, and physical dissipation [J].
    /// Retained shear may return stored energy to the bodies. No thermal
    /// temperature state is inferred from this exported heat account.
    pub fn friction_solve_report(&self) -> FrictionSolveReport { self.friction_report }

    /// Last accepted signed tangential reactions [N], indexed like `frictions`.
    /// Each pair multiplies that friction's `sx` and `sy` footprints. Empty
    /// before the first accepted contact stage; inactive entries are zero.
    pub fn tangential_contact_forces(&self) -> &[[f64; 2]] { self.friction_work.tangential_forces() }

    /// Advance one interval, refusing an unconverged contact solution.
    /// A contact refusal leaves microphone output and the accepted step index
    /// unchanged and publishes no contact forces, retained shear history or
    /// contact displacement update.
    /// Earlier air/material prediction may already have advanced: the instrument
    /// then remains failed, and callers must restore a pre-step clone or rebuild
    /// it. This avoids a full-instrument clone on every successful audio sample.
    pub fn try_step(&mut self, out: &mut [f64]) -> Result<(), ContactSolveError> {
        if let Some(error) = &self.contact_failure {
            return Err(error.clone());
        }
        if out.len() < self.mics.len() {
            return Err(ContactSolveError::InvalidInput("microphone output slice is too short"));
        }
        if !self.prepared {
            self.prepare();
        }
        if let Some(load) = self.load_on.as_ref().filter(|load| self.step_index <= load.steps) {
            let g = 0.5 * (1.0 - (PI * self.step_index as f64 / load.steps as f64).cos());
            for (body, full) in &load.full {
                for (x, f) in self.bodies[*body].bias.iter_mut().zip(full) {
                    *x = f * g;
                }
            }
        }
        let k = self.k();
        let t = self.time();
        for b in self.bodies.iter_mut() {
            b.linear_forces();
        }
        for frame in &mut self.frames { frame.after_linear(&self.bodies); }
        for l in &self.links {
            let (ba, na) = l.a;
            let (wa, va) = (self.bodies[ba].w[na], (self.bodies[ba].w[na] - self.bodies[ba].wp[na]) / k);
            let (wb, vb) = match l.b {
                Some((bb, nb)) => (self.bodies[bb].w[nb], (self.bodies[bb].w[nb] - self.bodies[bb].wp[nb]) / k),
                None => (0.0, 0.0),
            };
            let f = -l.k * (wa - wb) - l.c * (va - vb);
            self.bodies[ba].f[na] += f;
            if let Some((bb, nb)) = l.b {
                self.bodies[bb].f[nb] -= f;
            }
        }
        for (_, mount) in &mut self.lossy_mounts { mount.step(&mut self.bodies, k); }
        for frame in &mut self.frames { frame.inside_begins(&self.bodies); }
        for c in self.cavities.iter_mut() {
            let mut dv = 0.0;
            for &hb in &c.heads {
                let b = &self.bodies[hb];
                dv += b.w.iter().sum::<f64>() * b.h * b.h;
            }
            let p = -self.gas.density * self.gas.sound_speed.powi(2) / c.volume * (dv + c.port.as_ref().map_or(0.0, |q| q.x));
            for &hb in &c.heads {
                let b = &mut self.bodies[hb];
                let fa = p * b.h * b.h;
                for f in b.f.iter_mut() {
                    *f += fa;
                }
            }
            if let Some(q) = c.port.as_mut() {
                // Accumulate every pressure on the same old volume state before
                // advancing the port. `du` becomes acceleration again below.
                q.du = p;
            }
        }
        // the enclosed air's modes beyond the lumped term (`AirModes`): forces from this step's head
        // displacement and air coordinate, then the air coordinate's leapfrog step on the same state
        assert_eq!(self.air_rows.len(), self.air_modes.len(), "air modes joined after the first step");
        for (set, (air, rows)) in self.air_modes.iter_mut().zip(&mut self.air_rows).enumerate() {
            let nm = air.kappa.len();
            assert!(air.sigma.is_empty() || air.layers.is_some(), "air modes carry a wall-loss sigma without their boundary layers");
            if let Some(l) = &air.layers {
                assert!((l.k - k).abs() <= 1e-12 * k, "the air modes' boundary layers were fitted on a {} s clock, stepped on {k} s", l.k);
            }
            air.y.iter_mut().for_each(|y| *y = 0.0);
            for ((body, _, sign), rows) in air.heads.iter().zip(rows.iter_mut()) {
                rows.project(&self.bodies[*body].w, &mut air.q);
                for m in 0..nm {
                    air.y[m] += sign[m] * air.q[air.shape[m]];
                }
            }
            for (cavity, shape) in &air.ports {
                let port = self.cavities[*cavity].port.as_ref().expect("air-mode vent must exist");
                for m in 0..nm {
                    air.y[m] += shape[m] * port.x;
                }
            }
            for opening in self.opening_waves.iter().filter(|o| o.air() == set) { opening.drive(&mut air.y); }
            let mut face = self.absorbing_faces.iter_mut().find(|f| f.air() == set);
            if let Some(face) = &face { face.drive(&mut air.y); }
            match &mut air.layers {
                None if face.is_some() => {
                    for m in 0..nm { air.y[m] = air.kappa[m] * (air.y[m] - air.x[m]); }
                    if let Some(face) = &mut face { face.let_in(k, &mut air.y, None); }
                    for m in 0..nm {
                        let next = 2.0 * air.x[m] - air.xp[m] + k * k * air.wt2[m] / air.kappa[m] * air.y[m];
                        air.xp[m] = air.x[m];
                        air.x[m] = next;
                        air.y[m] = -air.y[m];
                    }
                }
                None => {
                    for m in 0..nm {
                        let stretch = air.y[m] - air.x[m];
                        let next = 2.0 * air.x[m] - air.xp[m] + k * k * air.wt2[m] * stretch;
                        air.xp[m] = air.x[m];
                        air.x[m] = next;
                        air.y[m] = -air.kappa[m] * stretch; // this mode's pressure amplitude
                    }
                }
                Some(l) => l.advance(k, &air.kappa, &air.wt2, &mut air.x, &mut air.xp, &mut air.y, face),
            }
            for ((body, weights, sign), rows) in air.heads.iter().zip(rows) {
                air.q.iter_mut().for_each(|q| *q = 0.0);
                for m in 0..nm {
                    air.q[air.shape[m]] += sign[m] * air.y[m];
                }
                rows.add(weights, &air.q, &mut self.bodies[*body].f);
            }
            for (cavity, shape) in &air.ports {
                let port = self.cavities[*cavity].port.as_mut().expect("air-mode vent must exist");
                port.du += shape.iter().zip(&air.y).map(|(g, p)| g * p).sum::<f64>();
            }
            for opening in self.opening_waves.iter_mut().filter(|o| o.air() == set) { opening.advance(&air.y, k); }
        }
        for frame in &mut self.frames { frame.inside_ends(&self.bodies); }
        for pair in &mut self.paired_radiation {
            // The surface and the port's volume are on the same integer step here.
            let body = &mut self.bodies[pair.surface];
            let area = body.h * body.h;
            let port = self.cavities[pair.vent].port.as_mut().expect("a paired vent exists");
            let (surface, vent) = pair.advance(body.w.iter().sum::<f64>() * area, port.x, k);
            for f in &mut body.f {
                *f -= surface * area;
            }
            port.du -= vent;
        }
        for c in &mut self.cavities {
            if let Some(q) = &mut c.port {
                // u lives at the half steps, x at the same integer times as
                // heads and air modes. All reciprocal forces use that time.
                q.advance_pressure(k, q.du, self.gas.density);
            }
        }
        for r in &self.rads {
            let mut q = 0.0;
            for &bi in &r.bodies {
                let b = &self.bodies[bi];
                q += b.w.iter().zip(&b.wp).map(|(a, c)| a - c).sum::<f64>() / k * b.h * b.h;
                for frame in &self.frames { q += frame.sweeps(bi, k, false); }
            }
            for &bi in &r.bodies {
                let b = &mut self.bodies[bi];
                let fa = -r.resistance * q * b.h * b.h;
                for f in b.f.iter_mut() {
                    *f += fa;
                }
            }
        }
        if let Some(dipole) = &self.rad_dipole {
            let volume = |b: &Body| b.w.iter().zip(&b.wp).map(|(a, c)| a - c).sum::<f64>() / k * b.h * b.h;
            let mut q = 0.5 * (volume(&self.bodies[dipole.heads.0]) - volume(&self.bodies[dipole.heads.1]));
            for frame in &self.frames { q += 0.5 * (frame.sweeps(dipole.heads.0, k, false) - frame.sweeps(dipole.heads.1, k, false)); }
            for (bi, share) in [(dipole.heads.0, 0.5), (dipole.heads.1, -0.5)] {
                let b = &mut self.bodies[bi];
                let fa = -dipole.resistance * q * share * b.h * b.h;
                for f in b.f.iter_mut() {
                    *f += fa;
                }
            }
        }
        // Full reciprocal resistance uses the same explicit force path as compact
        // radiation; contacts retain their original body-local implicit responses.
        for load in &mut self.mutual_radiation {
            load.sample_backward_velocity(|body, node| {
                (self.bodies[body].w[node] - self.bodies[body].wp[node]) / k
            });
            load.scatter_forces(|body, node, force| self.bodies[body].f[node] += force);
        }
        for d in &self.drives {
            let v = d.at(t);
            self.bodies[d.body].f[d.node] += v;
        }
        for wave in &self.passing_waves {
            wave.act(t, |body, node, pressure| {
                let b = &mut self.bodies[body];
                b.f[node] -= pressure * b.h * b.h;
            });
        }
        if self.frames.is_empty() {
            for b in self.bodies.iter_mut() {
                b.predict(k);
            }
        } else {
            for frame in &mut self.frames { frame.inside_begins(&self.bodies); }
            for b in self.bodies.iter_mut() {
                b.internal_forces(k);
            }
            for frame in &mut self.frames { frame.carry(&mut self.bodies, &self.contacts, k); }
            for b in self.bodies.iter_mut() {
                b.free_motion(k);
            }
        }
        // launches
        for s in self.strikes.iter_mut() {
            if s.done || t < s.time {
                continue;
            }
            s.done = true;
            // one stick, one contact: a new launch retires the striker's earlier contacts (a hi-hat or
            // cymbal adds one contact per hit, and a stale one would push on the shell again)
            for (j, c) in self.contacts.iter_mut().enumerate() {
                if j != s.contact && c.a.iter().chain(&c.b).any(|&(b, _, _)| b == s.striker) {
                    c.active = false;
                }
            }
            let c = &mut self.contacts[s.contact];
            let surf: f64 = c.a.iter().map(|&(b, i, w)| w * self.bodies[b].w[i]).sum();
            // striker on side b: d = surf - z - gap, so z starts at surf - gap - clear and moves "down" toward -d
            let z0 = surf - c.gap + s.clear;
            let st = &mut self.bodies[s.striker];
            st.w[0] = z0;
            st.wp[0] = z0 + s.speed * k;
            st.wn[0] = z0 - s.speed * k;
            c.active = true;
            c.d_now = surf - z0 - c.gap;
            if let Some(crush) = &mut c.crush {
                crush.deepest = 0.0;
            }
        }
        self.let_go(k);
        // Normal, Coulomb and retained shear laws see one common final pose through the same
        // SAV and acoustic response used by body prediction. Tangential work
        // uses the centered interval; it cannot invalidate a finished normal solve.
        let swept = self.contact_sweeps.filter(|_| self.mindlin_contacts.is_empty()).and_then(|sweeps| contact_sweeps::solve(
            &mut self.bodies, &mut self.contacts, &mut self.frictions, &mut self.cq, &mut self.contact_work,
            &mut self.sweep_work, &mut self.friction_work.applied, k, sweeps));
        let (normal_report, friction_report) = match swept.unwrap_or_else(|| friction_response::solve_contacts_with_friction_checked(
            &mut self.bodies, &mut self.contacts, &mut self.frictions,
            &mut self.mindlin_contacts,
            &mut self.cq, &mut self.contact_work, &mut self.friction_work,
            k, self.contact_solver_controls, self.friction_solver_controls,
        )) {
            Ok(reports) => reports,
            Err(error) => {
                self.contact_failure = Some(error.clone());
                return Err(error);
            }
        };
        self.contact_report = normal_report;
        self.friction_report = friction_report;
        for b in self.bodies.iter_mut() {
            b.finish(k);
        }
        if let Some(dipole) = &mut self.rad_dipole {
            let volume = |b: &Body| b.wn.iter().zip(&b.wp).map(|(a, c)| a - c).sum::<f64>() / (2.0 * k) * b.h * b.h;
            let mut q = 0.5 * (volume(&self.bodies[dipole.heads.0]) - volume(&self.bodies[dipole.heads.1]));
            for frame in &self.frames { q += 0.5 * (frame.sweeps(dipole.heads.0, k, true) - frame.sweeps(dipole.heads.1, k, true)); }
            dipole.radiated_j += k * dipole.resistance * q * q;
        }
        for load in &mut self.mutual_radiation {
            load.record_centered_loss(k, |body, node| {
                (self.bodies[body].wn[node] - self.bodies[body].wp[node]) / (2.0 * k)
            });
        }
        // microphones: centred acceleration at this step
        self.moves.resize_with(self.bodies.len(), Default::default);
        for list in self.moves.iter_mut().flatten() { list.clear(); }
        for (body, pushed, pushes) in &mut self.pushes {
            if std::mem::take(pushed) { pushes.fill(0.0); }
            for c in self.contacts.iter().filter(|c| c.active && c.force > 0.0) {
                for (side, sign) in [(&c.a, -1.0), (&c.b, 1.0)] {
                    for &(b, mode, w) in side.iter().filter(|part| part.0 == *body) {
                        pushes[mode] += sign * w * c.force * self.bodies[b].compliance(mode, k) / (k * k);
                        *pushed = true;
                    }
                }
            }
        }
        for (mi, m) in self.mics.iter_mut().enumerate() {
            let mask = m.ring.len() - 1;
            let base = self.step_index as usize;
            if let Some(sums) = &m.sums {
                for body in sums.bodies() {
                    let (b, [accelerations, velocities]) = (&self.bodies[body], &mut self.moves[body]);
                    let n = b.n;
                    if accelerations.is_empty() {
                        accelerations.extend(b.wn[..n].iter().zip(&b.w[..n]).zip(&b.wp[..n]).map(|((next, now), last)| next - 2.0 * now + last));
                        for (shares, acceleration, _) in self.frames.iter().filter_map(|f| f.motion(body)) {
                            for (i, a) in accelerations.iter_mut().enumerate() { *a += carried_frame::share(shares, &acceleration, i); }
                        }
                    }
                    // 1/(2*k) is in the prepared weights
                    if sums.hears_velocity() && velocities.is_empty() {
                        velocities.extend(b.wn[..n].iter().zip(&b.wp[..n]).map(|(next, last)| next - last));
                        for (shares, _, velocity) in self.frames.iter().filter_map(|f| f.motion(body)) {
                            for (i, v) in velocities.iter_mut().enumerate() { *v += carried_frame::share(shares, &velocity, i); }
                        }
                    }
                }
                let moves = &self.moves;
                sums.send(|body| [&moves[body][0], &moves[body][1]], &mut m.ring, base);
            }
            let one_by_one = m.sums.is_none();
            for &(bi, i, di, lo, hi) in m.taps.iter().filter(|_| one_by_one) {
                let b = &self.bodies[bi];
                let mut a = b.wn[i] - 2.0 * b.w[i] + b.wp[i];
                for (shares, acceleration, _) in self.frames.iter().filter_map(|f| f.motion(bi)) { a += carried_frame::share(shares, &acceleration, i); }
                m.ring[(base + di) & mask] += lo * a;
                m.ring[(base + di + 1) & mask] += hi * a;
            }
            for &(ci, di, lo, hi) in &m.ptaps {
                let a = self.cavities[ci].port.as_ref().map_or(0.0, |q| q.du);
                m.ring[(base + di) & mask] += lo * a;
                m.ring[(base + di + 1) & mask] += hi * a;
            }
            for &(bi, i, di, lo, hi) in m.vtaps.iter().filter(|_| one_by_one) {
                let b = &self.bodies[bi];
                let mut v = b.wn[i] - b.wp[i]; // 1/(2*k) is in the prepared weights
                for (shares, _, velocity) in self.frames.iter().filter_map(|f| f.motion(bi)) { v += carried_frame::share(shares, &velocity, i); }
                m.ring[(base + di) & mask] += lo * v;
                m.ring[(base + di + 1) & mask] += hi * v;
            }
            for &(ci, di, lo, hi) in &m.pvtaps {
                let flow = self.cavities[ci].port.as_ref().map_or(0.0, |q| q.u - 0.5 * k * q.du);
                m.ring[(base + di) & mask] += lo * flow;
                m.ring[(base + di + 1) & mask] += hi * flow;
            }
            for taps in &m.push_taps {
                if let Some((_, _, pushes)) = self.pushes.iter().find(|p| p.0 == taps.body && p.1) { taps.send(pushes, &mut m.ring, base); }
            }
            for taps in &m.sway_taps {
                let (acceleration, velocity) = self.opening_waves[taps.set].motion(taps.sway);
                for (d, weight) in taps.push.iter().enumerate() { m.ring[(base + taps.first + d) & mask] += weight * acceleration; }
                for (d, weight) in taps.flow.iter().enumerate() { m.ring[(base + taps.first + d) & mask] += weight * velocity; }
            }
            let slot = base & mask;
            let mut y = m.ring[slot];
            if let Some(a) = m.unbaffled {
                // bilinear first-order high-pass, H(s) = s tau / (1 + s tau)
                let tau = 4.0 * a / (3.0 * PI * self.gas.sound_speed);
                let g = 2.0 * tau * self.rate;
                let (x1, y1) = m.hp;
                let yn = (g * (y - x1) - (1.0 - g) * y1) / (1.0 + g);
                m.hp = (y, yn);
                y = yn;
            }
            if let Some(observer) = m.closed.as_mut() {
                if m.closed_more.is_empty() {
                    y = observer.step(y, &self.bodies, k, base);
                } else {
                    let full = y;
                    let more = &mut m.closed_more;
                    let alignment = m.closed_alignment.as_mut().expect("prepared closed-body alignment");
                    y = alignment.step(full, |index| {
                        if index == 0 {
                            observer.step_correction(full, &self.bodies, k, base)
                        } else {
                            more[index - 1].step_correction(full, &self.bodies, k, base)
                        }
                    });
                }
            }
            out[mi] = y;
            m.ring[slot] = 0.0;
        }
        for b in self.bodies.iter_mut() {
            b.rotate();
        }
        for frame in &mut self.frames { frame.rotate(); }
        self.step_index += 1;
        Ok(())
    }

    /// Plain-data operator image for consumers such as fs-surface-accelerator.
    /// A film law, its radiation load and a load still coming on are not in it.
    /// An external stepper must refuse them. Exporting changes nothing the steps compute, and
    /// `step` stays the reference that stepper is checked against. It prepares the microphones' taps as the
    /// first step would, so place microphones and bodies before exporting (a later move would no longer
    /// re-prepare them). A microphone's closed-body observer (pexfp.378) is not in it either, so
    /// the accelerator refuses a microphone that has one. A `RadDipole` and
    /// the acoustic modes beyond the uniform pressure also require refusal. Mutual radiation
    /// also requires refusal: its presence marker survives export, not its operator.
    /// Interacting normal contacts, nonzero friction and retained Mindlin
    /// contacts are also refused: the
    /// exported stepper does not implement their simultaneous solve. These
    /// checks include contacts a scheduled strike may activate later. A head's
    /// measured shape damping (`Body::attach_shape_damping`) and a shell's radiation loss
    /// (`Body::attach_shell_radiation`), which shares its form, are refused too, and so are a
    /// pillow's branches (`Body::attach_pillow`) and a yielding edge's (`Body::attach_edge_loss`).
    pub fn image(&mut self) -> InstrumentImage {
        self.try_image().expect("cannot export stepper image")
    }

    /// Export a prepared, physically admitted assembly, returning unsupported
    /// operators as a refusal before any observer preparation. As for
    /// [`Self::image`], validate the receiving stepper's additional limitations.
    pub fn try_image(&mut self) -> Result<InstrumentImage, &'static str> {
        if self.contact_failure.is_some() {
            return Err("cannot export an instrument after a refused contact step");
        }
        if self.mics.iter().any(|m| m.pressure_fraction != 1.0) {
            return Err("the exported stepper does not implement particle-velocity microphone paths; use Instrument::step");
        }
        if contact_response::requires_coupled_contacts(&self.bodies, &self.contacts) {
            return Err("the exported stepper does not implement simultaneous interacting normal contacts; use Instrument::try_step");
        }
        if self.frictions.iter().any(|f| f.mu != 0.0) {
            return Err("the exported stepper does not implement simultaneous compliant normal contact and centered Coulomb friction; use Instrument::try_step");
        }
        if !self.mindlin_contacts.is_empty() {
            return Err("the exported stepper does not implement retained Mindlin contact memory; use Instrument::try_step");
        }
        if self.bodies.iter().any(|b| b.shape_damping.is_some()) {
            return Err("the exported stepper does not implement measured shape damping or shell radiation; use Instrument::step");
        }
        if self.bodies.iter().any(|b| b.pillow.is_some()) {
            return Err("the exported stepper does not implement a pillow's branches; use Instrument::step");
        }
        if self.bodies.iter().any(|b| b.edge.is_some()) {
            return Err("the exported stepper does not implement a yielding edge's branches; use Instrument::step");
        }
        if self.bodies.iter().any(|b| b.shapes.is_some()) {
            return Err("the exported stepper does not hear a body made of a plate's modes; use Instrument::step");
        }
        if self.cavities.iter().filter_map(|c| c.port.as_ref()).any(|q|
            q.has_baffled_radiation() || q.flow_loss_coefficient() != 0.0)
        {
            return Err("the exported stepper does not implement nonlinear or memory vent pressure laws; use Instrument::step");
        }
        if self.bodies.iter().any(|b| b.uneven_stretch.is_some()) {
            return Err("the exported stepper does not implement an unevenly stretched sheet; use Instrument::step");
        }
        if self.bodies.iter().any(|b| b.held.is_some()) {
            return Err("the exported stepper does not implement a sheet that stretches where it slopes; use Instrument::step");
        }
        if !self.paired_radiation.is_empty() {
            return Err("the exported stepper does not implement paired radiation; use Instrument::step");
        }
        if !self.opening_waves.is_empty() {
            return Err("the exported stepper does not implement gas swaying through an opening; use Instrument::step");
        }
        if !self.absorbing_faces.is_empty() {
            return Err("the exported stepper does not implement a face that absorbs sound; use Instrument::step");
        }
        if !self.passing_waves.is_empty() {
            return Err("the exported stepper does not implement a passing wave; use Instrument::step");
        }
        if !self.lossy_mounts.is_empty() {
            return Err("the exported stepper does not implement a mount's loss angle; use Instrument::step");
        }
        if !self.frames.is_empty() {
            return Err("the exported stepper does not implement a frame that moves; use Instrument::step");
        }
        if !self.launches.is_empty() {
            return Err("the exported stepper does not implement a pending launch; use Instrument::step");
        }
        if !self.prepared {
            self.prepare();
        }
        let k = self.k();
        let bodies = self.bodies.iter_mut().map(|b| b.image(k)).collect();
        let mics = self
            .mics
            .iter()
            .map(|m| MicImage { taps: m.taps.clone(), ptaps: m.ptaps.clone(), ring_len: m.ring.len(), unbaffled: m.unbaffled, hp: m.hp })
            .collect();
        Ok(InstrumentImage {
            rate: self.rate,
            gas: self.gas,
            materials: self.materials.clone(),
            step_index: self.step_index,
            bodies,
            cavities: self.cavities.clone(),
            rads: self.rads.clone(),
            has_mutual_radiation: self.has_mutual_radiation(),
            links: self.links.clone(),
            contacts: self.contacts.clone(),
            frictions: self.frictions.clone(),
            strikes: self.strikes.clone(),
            drives: self.drives.clone(),
            mics,
        })
    }
}

// --------------------------------------------------------------------- export
/// A sparse matrix as compressed rows: row `i` holds `val[ptr[i]..ptr[i + 1]]` at columns
/// `col[ptr[i]..ptr[i + 1]]`, summed in that order.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrImage {
    pub ptr: Vec<usize>,
    pub col: Vec<usize>,
    pub val: Vec<f64>,
}

/// The von Karman data of a plate: per core node its 9-point stencil in the body's node numbering
/// (centre, E, W, N, S, NE, NW, SE, SW; None off the core), l(z0) there, the rest height per node,
/// E t, and the stress function of the last step (the core numbering of `Body::airy_solve`).
#[derive(Clone, Debug)]
pub struct VonKarmanImage {
    pub eh: f64,
    pub nb: Vec<[Option<usize>; 9]>,
    pub l0: Vec<f64>,
    /// Cached rest curvatures (xx, yy, xy), one triple per core stencil.
    pub rest_curv: Vec<(f64, f64, f64)>,
    /// Weak annular geometric-strain rows; includes the hole's three affine modes.
    pub membrane_terms: Option<Vec<Vec<MembraneTerm>>>,
    pub z0: Vec<f64>,
    pub f: Vec<f64>,
}

/// One body's operators, per-node update coefficients and state. `cf[i]` is
/// [k^2 / a, 2 m / k^2, (1 - s0 k) m / k^2, 2 s1 m / k] with a = m (1 + s0 k) / k^2, at the
/// instrument's step k; the first is also node i's compliance (displacement per unit force in a step).
#[derive(Clone, Debug)]
pub struct BodyImage {
    pub name: String,
    pub n: usize,
    pub h: f64,
    pub mass: Vec<f64>,
    pub s0: Vec<f64>,
    pub s1: f64,
    pub cf: Vec<[f64; 4]>,
    pub lap: CsrImage,
    pub stiff: CsrImage,
    /// Source-retaining curvature-rate law and its C=G'G operator. Each node
    /// has `BENDING_ROOT_ROWS_PER_NODE` tensor-root rows. The separate joule
    /// counter is physical centered-velocity loss.
    pub viscosity: Option<PlaneStressViscosity>,
    pub viscosity_angle_rad: f64,
    pub viscous: CsrImage,
    pub viscous_root: CsrImage,
    pub viscous_dissipated_j: f64,
    pub tension: f64,
    pub berger: f64,
    pub bias: Vec<f64>,
    pub vk: Option<VonKarmanImage>,
    pub area: f64,
    pub air_mass: f64,
    pub w: Vec<f64>,
    pub wp: Vec<f64>,
    /// L w of the previous step (`lap` times `wp`).
    pub lwp: Vec<f64>,
    pub psi: f64,
    pub r_prev: f64,
    pub budget: f64,
}

/// A microphone's prepared taps: (body, node, whole-sample delay, weight on that sample, weight on
/// the next) on surface acceleration, and (cavity, delay, weights) on port flow acceleration.
/// A cubic path occupies two consecutive pairs; consumers must sum every pair,
/// including its signed interpolation coefficients.
#[derive(Clone, Debug)]
pub struct MicImage {
    pub taps: Vec<(usize, usize, usize, f64, f64)>,
    pub ptaps: Vec<(usize, usize, f64, f64)>,
    pub ring_len: usize,
    pub unbaffled: Option<f64>,
    pub hp: (f64, f64),
}

#[derive(Clone)]
pub struct InstrumentImage {
    /// The operator is not exported; external steppers must refuse when true.
    pub has_mutual_radiation: bool,
    pub rate: f64,
    /// Retained coherent medium for external steppers and observation filters.
    pub gas: GasState,
    /// Exact elastic sources used to build the shared operators, when supplied.
    pub materials: Option<std::sync::Arc<materials::KitMaterials>>,
    pub step_index: u64,
    pub bodies: Vec<BodyImage>,
    pub cavities: Vec<Cavity>,
    pub rads: Vec<RadDamp>,
    pub links: Vec<Link>,
    pub contacts: Vec<Contact>,
    pub frictions: Vec<Friction>,
    pub strikes: Vec<Strike>,
    pub drives: Vec<Drive>,
    pub mics: Vec<MicImage>,
}

impl Csr {
    fn image(&self) -> CsrImage {
        // a matrix with no rows has no ptr[0]
        let ptr = if self.ptr.is_empty() { vec![0; self.n + 1] } else { self.ptr.clone() };
        CsrImage { ptr, col: self.col.clone(), val: self.val.clone() }
    }
}

impl Body {
    fn image(&mut self, k: f64) -> BodyImage {
        self.coefs(k);
        BodyImage {
            name: self.name.clone(),
            n: self.n,
            h: self.h,
            mass: self.mass.clone(),
            s0: self.s0.clone(),
            s1: self.s1,
            cf: self.cf.clone(),
            lap: self.lap.image(),
            stiff: self.stiff.image(),
            viscosity: self.viscosity.as_ref().map(|v| v.source.clone()),
            viscosity_angle_rad: self.viscosity.as_ref().map_or(0.0, |v| v.angle),
            viscous: self.viscosity.as_ref().map_or_else(|| Csr::default().image(), |v| v.c.image()),
            viscous_root: self.viscosity.as_ref().map_or_else(|| Csr::default().image(), |v| v.root.image()),
            viscous_dissipated_j: self.bending_loss_dissipated_j(),
            tension: self.tension,
            berger: self.berger,
            bias: self.bias.clone(),
            vk: self.vk.as_ref().map(|v| VonKarmanImage { eh: v.eh, nb: v.nb.clone(), l0: v.l0.clone(), rest_curv: v.rest_curv.clone(), membrane_terms: v.annulus.as_ref().map(|a| a.terms.clone()), z0: v.z0.clone(), f: v.f.clone() }),
            area: self.area,
            air_mass: self.air_mass,
            w: self.w.clone(),
            wp: self.wp.clone(),
            lwp: self.lwp.clone(),
            psi: self.psi,
            r_prev: self.r_prev,
            budget: self.budget,
        }
    }

    /// Solve A F = x with the factor every step uses. Rows are core nodes followed
    /// by three affine hole-trace coordinates for an annulus. This is the same order
    /// as the exported stress and weak-load rows. False for an incompatible length.
    /// False (and `x` untouched) for a body without von Karman coupling. Column j of A^-1 is
    /// the solve of the j-th unit vector.
    pub fn airy_solve(&self, x: &mut [f64]) -> bool {
        match &self.vk {
            Some(v) if x.len() == v.f.len() => {
                if let Some(a) = &v.annulus { a.solve(x); } else if let Some(a) = &v.airy { a.solve(x); }
                true
            }
            _ => false,
        }
    }

    /// Original Airy operator, last solved right-hand side and stress function
    /// in the same core-node order as `airy_solve`. The last evaluation may
    /// precede the current nodal state after an instrument step rotates it.
    /// This borrows the actual source system; it does not reconstruct A from
    /// an inverse or rerun/alter the physical trajectory.
    pub fn airy_system(&self) -> Option<(&Csr, &[f64], &[f64])> {
        self.vk.as_ref().map(|v| (&v.matrix, v.q.as_slice(), v.f.as_slice()))
    }
}

// --------------------------------------------------------------------- decimation
/// Output frames of physical history and lookahead required by the centered decimator.
pub const DECIMATION_RADIUS_FRAMES: usize = 32;

fn decimation_kernel(factor: usize) -> Vec<f64> { lowpass_kernel(factor, DECIMATION_RADIUS_FRAMES) }

/// A windowed sinc on the faster of two clocks `factor` apart, its cutoff at half the slower one, reaching
/// `radius` samples of the slower one to each side. Its sum is one.
fn lowpass_kernel(factor: usize, radius: usize) -> Vec<f64> {
    let taps = 2 * radius * factor + 1;
    let half = taps / 2;
    let fc = 0.5 / factor as f64;
    let mut kernel = vec![0.0; taps];
    // Exact symmetry permits one multiply per tap pair. The doubled support
    // retains 0..0.45 of the output rate without the previous 4 dB rolloff at
    // the upper edge, and suppresses foldover from 0.55 and above.
    for offset in 0..=half {
        let phase = PI * offset as f64 / half as f64;
        let window = 0.42 + 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
        let sinc = if offset == 0 { 2.0 * fc }
            else if offset % factor == 0 { 0.0 }
            else { (2.0 * PI * fc * offset as f64).sin() / (PI * offset as f64) };
        let value = sinc * window;
        kernel[half - offset] = value;
        kernel[half + offset] = value;
    }
    let normalization = 2.0 * kernel[..half].iter().sum::<f64>() + kernel[half];
    for value in &mut kernel { *value /= normalization; }
    kernel
}

/// The offline filter in causal streaming form: 32 output frames of delay.
/// Phase and history survive arbitrary render blocks and cloned instruments.
#[derive(Clone)]
pub(crate) struct StreamingDecimator {
    kernel: Vec<f64>,
    history: Vec<f64>,
    next: usize,
}
impl StreamingDecimator {
    fn new(factor: usize) -> Self {
        let kernel = if factor == 1 { vec![1.0] } else { decimation_kernel(factor) };
        Self { history: vec![0.0; kernel.len()], kernel, next: 0 }
    }
    fn push(&mut self, value: f64) {
        self.history[self.next] = value;
        self.next = (self.next + 1) % self.history.len();
    }
    fn value(&self) -> f64 {
        let (a,b) = self.history.split_at(self.next);
        let mut samples = b.iter().chain(a);
        let half = self.kernel.len() / 2;
        let mut value = 0.0;
        for h in &self.kernel[..half] {
            let left = *samples.next().expect("one history sample per kernel tap");
            let right = *samples.next_back().expect("symmetric history pair");
            value += h * (left + right);
        }
        value += self.kernel[half] * samples.next().expect("odd kernel's central sample");
        value
    }
    fn clear(&mut self) { self.history.fill(0.0); self.next = 0; }
}

/// Steps of a solver slower than its output that the interpolator looks to each side.
pub const INTERPOLATION_RADIUS_STEPS: usize = 16;

/// The other way: a solver that takes one step per `factor` output frames, read at every frame. A windowed sinc
/// passes 0 to 0.33 of the solver's rate and stops its images from 0.67 on; it delays by its radius.
#[derive(Clone)]
pub(crate) struct StreamingInterpolator {
    /// One row of weights per output frame within a step, for the newest sample first.
    phases: Vec<Vec<f64>>,
    /// The newest sample first, twice over, so that every window of it is one slice.
    history: Vec<f64>,
    newest: usize,
}
impl StreamingInterpolator {
    fn new(factor: usize) -> Self {
        let kernel = lowpass_kernel(factor, INTERPOLATION_RADIUS_STEPS);
        let taps = 2 * INTERPOLATION_RADIUS_STEPS + 1;
        let weight = |i: usize| kernel.get(i).copied().unwrap_or(0.0) * factor as f64;
        let phases = (0..factor).map(|phase| (0..taps).map(|step| weight(step * factor + phase)).collect()).collect();
        Self { phases, history: vec![0.0; 2 * taps], newest: 0 }
    }
    fn push(&mut self, value: f64) {
        let taps = self.history.len() / 2;
        self.newest = (self.newest + taps - 1) % taps;
        self.history[self.newest] = value;
        self.history[self.newest + taps] = value;
    }
    fn value(&self, phase: usize) -> f64 {
        self.phases[phase].iter().zip(&self.history[self.newest..]).map(|(w, x)| w * x).sum()
    }
    fn clear(&mut self) { self.history.fill(0.0); self.newest = 0; }
}

/// One receiver's pressure on its way from the solver's clock to the output's.
#[derive(Clone)]
pub(crate) enum OutputFilter {
    /// The clocks are the same: the last pressure.
    Same(f64),
    /// Several steps per frame, and the value of the last frame.
    Down(StreamingDecimator, f64),
    /// Several frames per step.
    Up(StreamingInterpolator),
}
impl OutputFilter {
    fn new(steps_per_frame: usize, frames_per_step: usize) -> Self {
        if frames_per_step > 1 { Self::Up(StreamingInterpolator::new(frames_per_step)) }
        else if steps_per_frame > 1 { Self::Down(StreamingDecimator::new(steps_per_frame), 0.0) }
        else { Self::Same(0.0) }
    }
    /// The pressure after one step; `first` marks the first step of an output frame.
    fn push(&mut self, value: f64, first: bool) {
        match self {
            Self::Same(last) => *last = value,
            // Offline decimation samples n*factor; the causal image keeps the output delay of DECIMATION_RADIUS_FRAMES.
            Self::Down(filter, last) => {
                filter.push(value);
                if first { *last = filter.value(); }
            }
            Self::Up(filter) => filter.push(value),
        }
    }
    /// The output frame `phase` frames after the newest step.
    fn frame(&self, phase: usize) -> f64 {
        match self {
            Self::Same(last) | Self::Down(_, last) => *last,
            Self::Up(filter) => filter.value(phase),
        }
    }
    fn delay_frames(&self) -> usize {
        match self {
            Self::Same(_) => 0,
            Self::Down(..) => DECIMATION_RADIUS_FRAMES,
            Self::Up(filter) => INTERPOLATION_RADIUS_STEPS * filter.phases.len(),
        }
    }
    fn clear(&mut self) {
        match self {
            Self::Same(last) => *last = 0.0,
            Self::Down(filter, last) => {
                filter.clear();
                *last = 0.0;
            }
            Self::Up(filter) => filter.clear(),
        }
    }
}

/// Windowed-sinc low-pass then keep every `factor`-th sample.
/// The retained band is 0..0.45 of the output rate (21.6 kHz at 48 kHz).
/// The transition extends through Nyquist to 0.55 of that rate; frequencies
/// beyond it are rejected before they can fold into the retained band.
/// This observation filter cannot repair aliasing at the mechanical clock.
pub fn decimate(x: &[f64], factor: usize) -> Vec<f64> {
    decimate_from(x, factor, 0)
}

/// Filter the complete trajectory, emitting samples starting at `start`.
/// Earlier samples remain available to the FIR instead of being replaced by
/// silence when removing settling time. Output phase is relative to `start`;
/// the frame count is `(x.len() - start) / factor`, as for decimating the crop.
/// A start at or beyond the end returns no frames. `factor` must be positive.
pub fn decimate_from(x: &[f64], factor: usize, start: usize) -> Vec<f64> {
    assert!(factor > 0, "decimation factor must be positive");
    if start >= x.len() { return Vec::new(); }
    if factor == 1 { return x[start..].to_vec(); }
    let h = decimation_kernel(factor);
    let taps = h.len();
    let half = taps / 2;
    (0..(x.len() - start) / factor)
        .map(|o| {
            let c = start + o * factor;
            let mut acc = 0.0;
            for (j, hj) in h[..half].iter().enumerate() {
                let offset = half - j;
                let left = c.checked_sub(offset).map_or(0.0, |i| x[i]);
                let right = c.checked_add(offset).and_then(|i| x.get(i)).copied().unwrap_or(0.0);
                acc += hj * (left + right);
            }
            acc += h[half] * x[c];
            acc
        })
        .collect()
}

#[cfg(test)]
mod settling_decimation_tests {
    use super::*;

    #[test]
    fn a_slower_solver_is_read_at_every_frame_with_its_band_kept_and_its_images_gone() {
        for factor in [2, 3, 4] {
            let mut filter = OutputFilter::new(1, factor);
            let delay = filter.delay_frames();
            assert_eq!(delay, INTERPOLATION_RADIUS_STEPS * factor);
            // Two tones inside the kept band; what is read is the same tones, late by the delay, on the finer clock.
            let tone = |step: f64| (2.0 * PI * 0.05 * step + 0.3).sin() + 0.5 * (2.0 * PI * 0.31 * step).cos();
            let mut worst = 0.0_f64;
            for frame in 0..400 * factor {
                if frame % factor == 0 { filter.push(tone((frame / factor) as f64), true); }
                let read = filter.frame(frame % factor);
                if frame >= 2 * delay {
                    worst = worst.max((read - tone((frame - delay) as f64 / factor as f64)).abs());
                }
            }
            assert!(worst < 2e-3, "{factor} frames per step: {worst:e}");
            // A constant holds no image of the step clock.
            filter.clear();
            let mut ripple = 0.0_f64;
            for frame in 0..200 * factor {
                if frame % factor == 0 { filter.push(1.0, true); }
                let read = filter.frame(frame % factor);
                if frame >= 2 * delay { ripple = ripple.max((read - 1.0).abs()); }
            }
            assert!(ripple < 1e-4, "{factor} frames per step: a constant ripples by {ripple:e}");
        }
    }

    #[test]
    fn upper_partials_survive_while_out_of_band_partials_do_not_fold_back() {
        for factor in [2, 3, 4, 6, 8, 12, 16, 24, 32] {
            let kernel = decimation_kernel(factor);
            let midpoint = (kernel.len() / 2) as f64;
            // Evaluate the full FIR's Fourier response independently of the
            // paired streaming/offline evaluation. Frequencies are cycles per
            // output frame: .45 is 21.6 kHz at the kit's 48 kHz output rate.
            let gain = |frequency: f64| -> f64 {
                kernel.iter().enumerate().map(|(i, h)| {
                    h * (2.0 * PI * frequency * (i as f64 - midpoint) / factor as f64).cos()
                }).sum()
            };
            for i in 0..=450 {
                let frequency = i as f64 / 1000.0;
                assert!((gain(frequency) - 1.0).abs() < 2.5e-4,
                    "factor {factor}: attenuated retained partial at {frequency}");
            }
            // Cover the entire internal Nyquist band, including higher
            // folding images when the plate runs at 12x..32x the audio clock.
            let stop_width = factor as f64 / 2.0 - 0.55;
            let steps = (stop_width * 200.0).ceil() as usize;
            for i in 0..=steps {
                let frequency = 0.55 + stop_width * i as f64 / steps as f64;
                assert!(gain(frequency).abs() < 2.0e-4,
                    "factor {factor}: aliased partial at {frequency}");
            }
        }
    }

    #[test]
    fn rendered_upper_partial_has_the_right_amplitude_and_phase() {
        for factor in [2, 3, 8, 32] {
            let input: Vec<_> = (0..256 * factor).map(|i| {
                let t = i as f64 / factor as f64;
                (2.0 * PI * 0.45 * t).cos() + (2.0 * PI * 0.55 * t).cos()
            }).collect();
            let output = decimate_from(&input, factor, 64 * factor);
            // The .55 partial would alias directly onto the wanted .45
            // partial. Away from zero-padding edges, retain only the latter.
            for (i, sample) in output.iter().enumerate().take(128) {
                let expected = (2.0 * PI * 0.45 * (64 + i) as f64).cos();
                assert!((sample - expected).abs() < 3.0e-4,
                    "factor {factor}, frame {i}: {sample} vs {expected}");
            }
        }
    }

    #[test]
    fn settled_constant_does_not_acquire_a_startup_transient() {
        for factor in [2, 3, 4, 6, 8] {
            let input = vec![1.0; 100 * factor];
            let output = decimate_from(&input, factor, 32 * factor);
            assert!((output[0] - 1.0).abs() < 2e-14);
            assert!((decimate(&input[32 * factor..], factor)[0] - 1.0).abs() > 0.2);
        }
    }

    #[test]
    fn crop_preserves_continuous_filter_history_phase_and_frame_count() {
        for factor in [2, 3, 4, 6, 8] {
            let input: Vec<_> = (0..200 * factor + 1)
                .map(|i| (0.17 * i as f64).sin() + 0.3 * (0.79 * i as f64).cos())
                .collect();
            for start in [0, 1, 5, 32 * factor, 32 * factor + 1] {
                let output = decimate_from(&input, factor, start);
                assert_eq!(output.len(), (input.len() - start) / factor);
                let mut filter = StreamingDecimator::new(factor);
                let delay = DECIMATION_RADIUS_FRAMES * factor;
                let mut expected = Vec::new();
                for i in 0..input.len() + delay {
                    filter.push(input.get(i).copied().unwrap_or(0.0));
                    if i >= start + delay && (i - start - delay) % factor == 0
                        && expected.len() < output.len() {
                        expected.push(filter.value());
                    }
                }
                assert_eq!(output, expected, "factor {factor}, start {start}");
            }
        }
    }

    #[test]
    fn identity_and_empty_crops_keep_their_boundaries() {
        let input = [-0.0, 0.25, -0.5];
        assert_eq!(decimate_from(&input, 1, 1), input[1..]);
        assert_eq!(decimate(&input, 1)[0].to_bits(), (-0.0_f64).to_bits());
        for factor in [1, 2, 6] {
            assert!(decimate_from(&input, factor, input.len()).is_empty());
            assert!(decimate_from(&input, factor, usize::MAX).is_empty());
            assert!(decimate_from(&[], factor, 0).is_empty());
        }
    }
}

/// The 44 bytes that open a WAV file of `frames` interleaved float32 frames.
#[must_use]
pub fn wav_f32_header(nch: usize, frames: usize, rate: u32) -> Vec<u8> {
    let data_len = (frames * nch * 4) as u32;
    let mut v = Vec::with_capacity(44);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_len).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&3u16.to_le_bytes());
    v.extend_from_slice(&(nch as u16).to_le_bytes());
    v.extend_from_slice(&rate.to_le_bytes());
    v.extend_from_slice(&(rate * 4 * nch as u32).to_le_bytes());
    v.extend_from_slice(&((4 * nch) as u16).to_le_bytes());
    v.extend_from_slice(&32u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_len.to_le_bytes());
    v
}

/// Float32 WAV bytes, interleaved channels.
pub fn wav_f32(channels: &[Vec<f64>], rate: u32) -> Vec<u8> {
    let nch = channels.len();
    let frames = channels.iter().map(|c| c.len()).min().unwrap_or(0);
    let mut v = wav_f32_header(nch, frames, rate);
    v.reserve_exact(frames * nch * 4);
    for f in 0..frames {
        for c in channels {
            v.extend_from_slice(&(c[f] as f32).to_le_bytes());
        }
    }
    v
}

pub mod kit;
/// The kit's pieces on their sourced cards, ready to be played: one assembly, offline and live.
pub mod kit_cards;
pub mod live;
#[cfg(test)]
mod membrane_compliance_tests;

#[cfg(test)]
#[test]
fn exact_contact_root_is_not_bisected_away() {
    // Hertz contact at d = 1/4: 8 * d^(3/2) = 1 exactly. The predictor
    // d_pred = 5/4 and unit compliance leave that penetration under force 1.
    // This covers both scalar and interleaved solvers without a tolerance
    // relaxation or reliance on the optional rounded-fixed-point policy.
    for fixed_exit in [false, true] {
        let (mut lo, mut hi) = (0.0, 16.0);
        let (force, done) = newton_step_sqrt(
            1.0, &mut lo, &mut hi, 1.25, 1.0, 0.25, 8.0, 0.0,
            fixed_exit, 0.1,
        );
        assert_eq!((force, done), (1.0, true));
        assert_eq!((lo, hi), (0.0, 16.0));
        assert_eq!(contact_force(
            1.25, 1.0, 1.0, 0.25,
            Law::Power { k: 8.0, alpha: 1.5, mu: 0.0 }, fixed_exit, 0.1,
        ), 1.0);
    }
}

#[cfg(test)]
#[test]
fn g0_crush_is_hertz_to_its_pressure_then_holds_it_and_unloads_from_a_set() {
    // The scale of the shaft on a crash edge: K, the Hertz area per approach, hickory's 84 MPa.
    let (kk, area, pressure) = (9.0e7, 4.4e-3, 84.0e6);
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} vs {b}");
    let mut c = Crush::new(area, pressure).unwrap();
    let onset = c.onset(kk);
    // Hertz until its mean pressure is the crush pressure, then that mean pressure on the Hertz area
    close(kk * onset.powf(1.5) / (area * onset), pressure);
    for x in [0.25, 0.5, 1.0] {
        close(c.force(kk, x * onset), kk * (x * onset).powf(1.5));
    }
    for x in [1.5, 4.0, 9.0] {
        close(c.force(kk, x * onset) / (area * x * onset), pressure);
    }
    assert_eq!(c.set(kk), 0.0);
    // crushed to 4 d_y: set 4 - sqrt(4) = 2 d_y, unloading stiffness K 4^(1/4), continuous at the turn
    c.deepest = 4.0 * onset;
    close(c.set(kk), 2.0 * onset);
    close(c.force(kk, 4.0 * onset), pressure * area * 4.0 * onset);
    close(c.force(kk, 3.0 * onset), kk * 2f64.sqrt() * onset.powf(1.5));
    assert_eq!(c.force(kk, 2.0 * onset), 0.0);
    assert_eq!(c.force(kk, -onset), 0.0);
    // at every approach a deeper memory gives no more force: the potential only falls as it crushes
    let curve = |m: f64| -> Vec<f64> {
        let at = Crush { deepest: m * onset, ..c };
        (1..=48).map(|i| at.force(kk, 0.25 * i as f64 * onset)).collect()
    };
    let mut last = curve(0.0);
    for m in [1.0, 1.05, 1.5, 2.0, 4.0, 11.0] {
        let now = curve(m);
        for (i, (a, b)) in now.iter().zip(&last).enumerate() {
            assert!(*a <= *b * (1.0 + 1e-12), "memory {m} d_y gives more force at {} d_y", 0.25 * (i + 1) as f64);
        }
        last = now;
    }
    assert!(Crush::new(0.0, pressure).is_err() && Crush::new(area, f64::NAN).is_err());
    let felt = Contact::new(vec![], vec![], 0.0, Law::Power { k: kk, alpha: 2.5, mu: 0.0 });
    assert!(felt.crushing(c).is_err());
}

#[cfg(test)]
#[test]
fn g1_a_mass_dropped_on_a_crushing_contact_rebounds_as_thornton_and_never_gains_energy() {
    // A mass on a rigid crushing contact, stepped as solve_contacts steps it: the memory through
    // the secant's lower end, then the discrete-gradient solve. Without Hunt-Crossley loss the
    // staggered energy (at the memory of the step) never rises; an elastic drop returns its speed,
    // and a crushing one crushes and rebounds as the continuous law does: loading takes
    // 2/5 K d_y^(5/2) + p A' (d_m^2 - d_y^2) / 2, unloading returns 2/5 p A' d_m sqrt(d_m d_y).
    // What is left is the turn, between samples: about a k^2 / d_m, 3e-4 at the crash's own 288 kHz.
    // A memory through d^n instead was 1.1e-4 too deep at 1 m/s and 20 MHz (scaled by the step,
    // about 7e-3 at 288 kHz).
    let (kk, area, pressure, mass) = (9.0e7, 4.4e-3, 84.0e6, 0.013);
    let law = Law::Power { k: kk, alpha: 1.5, mu: 0.0 };
    let slope = area * pressure;
    let potential = |c: &Crush, d: f64| {
        let (stiff, set, reach) = c.branch(kk);
        let x = (d.min(reach) - set).max(0.0);
        let line = if d > reach { 0.5 * slope * (d * d - reach * reach) } else { 0.0 };
        0.4 * stiff * x * x * x.sqrt() + line
    };
    let cases = [(2.0e7, 1e-6), (2.88e5, 2e-3)].into_iter().flat_map(|rt| [0.05, 1.0, 4.0].map(move |v| (rt, v)));
    for ((rate, tol), speed) in cases {
        let k = 1.0 / rate;
        let mut c = Crush::new(area, pressure).unwrap();
        let onset = c.onset(kk);
        let energy = |c: &Crush, a: f64, b: f64| 0.5 * mass * ((b - a) * rate).powi(2) + 0.5 * (potential(c, a) + potential(c, b));
        let (mut d0, mut d1, mut f) = (-1e-6 - speed * k, -1e-6, 0.0);
        let start = energy(&c, d0, d1);
        let (mut h, mut rise) = (start, 0.0_f64);
        while !(d1 < -1e-6 && d1 < d0) {
            let d_pred = 2.0 * d1 - d0;
            c.deepest = c.deepest.max(d0);
            let before = energy(&c, d0, d1);
            f = crush_force(d_pred, k * k / mass, f, d0, law, &c, false, k);
            let d2 = d_pred - k * k / mass * f;
            let next = energy(&c, d1, d2);
            rise = rise.max(before - h).max(next - before);
            (h, d0, d1) = (next, d1, d2);
        }
        assert!(rise <= 1e-12 * start, "{speed} m/s: energy rose by {rise:e} J");
        let restitution = (d0 - d1) * rate / speed;
        if speed < 0.08 {
            assert!(c.deepest < onset && c.set(kk) == 0.0);
            assert!((restitution - 1.0).abs() < 1e-9, "{speed} m/s: elastic restitution {restitution}");
            continue;
        }
        let deepest = (onset * onset + (mass * speed * speed - 0.8 * kk * onset.powf(2.5)) / slope).sqrt();
        let expected = (0.4 * slope * deepest * (deepest * onset).sqrt() / (0.5 * mass * speed * speed)).sqrt();
        assert!(c.deepest > 10.0 * onset);
        assert!((c.deepest / deepest - 1.0).abs() < tol, "{rate} Hz, {speed} m/s: crushed to {} vs {deepest}", c.deepest);
        assert!((c.set(kk) / (deepest - (deepest * onset).sqrt()) - 1.0).abs() < tol);
        assert!((restitution / expected - 1.0).abs() < tol, "{rate} Hz, {speed} m/s: restitution {restitution} vs {expected}");
    }
}

#[cfg(test)]
#[test]
fn internal_damping_preserves_momentum_and_dissipates_on_unequal_masses() {
    // Two free nodes joined by one viscous edge. The continuum flux gives
    // equal/opposite forces -c(v0-v1), +c(v0-v1), c=2*s1*mean(m)/h^2.
    // The old M L ordering instead gives [-1,4] here: +2 W and +3 N.
    for masses in [[1.0, 4.0], [2.0, 2.0]] {
        for velocity in [[2.0, 1.0], [1.0, 2.0], [3.0, 3.0]] {
            let mut b = Body::string("viscous edge", 2, 1.0, 1.0, 0.0, f64::INFINITY, 0.0, 0.0);
            b.mass.copy_from_slice(&masses);
            b.s0.fill(0.0);
            b.s1 = 0.5;
            b.lap = Csr::from_rows(&[
                BTreeMap::from([(0, 1.0), (1, -1.0)]),
                BTreeMap::from([(0, -1.0), (1, 1.0)]),
            ]);
            let k = 1.0 / 128.0;
            for i in 0..2 { b.wp[i] = -k * velocity[i]; }
            b.sync();
            b.linear_forces();
            b.predict(k);
            let force: Vec<_> = (0..2).map(|i| masses[i] * (b.wn[i] + b.wp[i]) / (k*k)).collect();
            let c = 0.5 * (masses[0] + masses[1]);
            let expected = -c * (velocity[0] - velocity[1]);
            assert!((force[0] - expected).abs() < 1e-12);
            assert!((force[0] + force[1]).abs() < 1e-12, "internal force changed momentum");
            let power = force[0] * velocity[0] + force[1] * velocity[1];
            assert!((power + c * (velocity[0] - velocity[1]).powi(2)).abs() < 1e-12);
            let mut ins = Instrument::new(1.0 / k);
            ins.add(b);
            // The nonzero eigenvalue of this two-node viscous operator is
            // c*(1/m0+1/m1). Admission must enclose it at every trial clock.
            let exact_rate = c * (1.0 / masses[0] + 1.0 / masses[1]);
            let momentum = masses[0] * velocity[0] + masses[1] * velocity[1];
            let exact_relative = (velocity[0] - velocity[1]) * (-exact_rate * 0.25).exp();
            let mut previous_error = f64::INFINITY;
            for rate in [128.0, 256.0, 512.0] {
                assert!(ins.viscosity_admission_rate2(rate) >= 2.0 * rate * exact_rate);
                // Check the actual time evolution against the analytic viscous
                // dimer, not another implementation of the sparse stencil.
                let mut trial = ins.clone();
                trial.rate = rate;
                for i in 0..2 { trial.bodies[0].wp[i] = -velocity[i] / rate; }
                trial.bodies[0].sync();
                let mut last_energy = 0.5 * (masses[0] * velocity[0].powi(2) + masses[1] * velocity[1].powi(2));
                let mut relative = 0.0;
                for _ in 0..(rate / 4.0) as usize {
                    trial.step(&mut []);
                    let b = &trial.bodies[0];
                    let v = [(b.w[0] - b.wp[0]) * rate, (b.w[1] - b.wp[1]) * rate];
                    assert!((masses[0] * v[0] + masses[1] * v[1] - momentum).abs() < 1e-9);
                    let energy = 0.5 * (masses[0] * v[0].powi(2) + masses[1] * v[1].powi(2));
                    assert!(energy <= last_energy + 1e-10, "viscous trajectory gained kinetic energy");
                    last_energy = energy;
                    relative = v[0] - v[1];
                }
                if velocity[0] != velocity[1] {
                    let error = (relative - exact_relative).abs();
                    assert!(error < 0.55 * previous_error, "backward-velocity loss must converge at first order");
                    previous_error = error;
                } else {
                    assert!(relative.abs() < 1e-10, "rigid translation must remain undamped");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[test]
fn coil_mode_rings_at_its_discrete_frequency_and_decays_at_its_own_loss() {
    // G1 manufactured: a free pinned coil started in one sine mode stays in it, rings at the
    // leapfrog image of omega_j^2 = (T beta^2 + B beta^4)/mu, decays at the sigma it was given
    // for that mode, and its staggered energy falls by exactly the counted modal loss.
    let (n, h, mu, t, bend) = (31usize, 3.5e-3, 2.0e-3, 0.8, 4.8e-4);
    let law = |omega: f64, share: f64| Ok::<f64, String>(2.0 + 3.0e-4 * omega * share);
    let rate = 400_000.0;
    let k = 1.0 / rate;
    for j in [1usize, 6, 23] {
        let mut b = Body::coil("coil", n, h, mu, t, bend, &law, 0.0, 0.0).unwrap();
        let np1 = (n + 1) as f64;
        let phi: Vec<f64> = (0..n).map(|i| (2.0 / np1).sqrt() * (PI * (j * (i + 1)) as f64 / np1).sin()).collect();
        let beta2 = 4.0 / (h * h) * (PI * j as f64 / (2.0 * np1)).sin().powi(2);
        let omega = ((t * beta2 + bend * beta2 * beta2) / mu).sqrt();
        let sigma = law(omega, bend * beta2 / (t + bend * beta2)).unwrap();
        let amp = 1e-4;
        for i in 0..n { b.w[i] = amp * phi[i]; b.wp[i] = amp * phi[i]; }
        b.sync();
        let mut ins = Instrument::new(rate);
        ins.add(b);
        assert!(ins.stability().0 < 0.5);
        let e0 = ins.bodies[0].discrete_energy(k);
        let steps = (0.05 * rate) as usize;
        let (mut q, mut leak) = (Vec::with_capacity(steps), 0.0_f64);
        for _ in 0..steps {
            ins.step(&mut []);
            let w = &ins.bodies[0].w;
            let qj: f64 = w.iter().zip(&phi).map(|(a, p)| a * p).sum();
            let rest: f64 = w.iter().zip(&phi).map(|(a, p)| (a - qj * p).powi(2)).sum::<f64>().sqrt();
            leak = leak.max(rest);
            q.push(qj);
        }
        assert!(leak < 1e-9 * amp, "mode {j} leaked {leak:e} into other modes");
        // frequency from upward zero crossings, against the leapfrog image of omega
        let ups: Vec<f64> = (1..steps).filter(|&s| q[s - 1] < 0.0 && q[s] >= 0.0)
            .map(|s| (s - 1) as f64 + q[s - 1] / (q[s - 1] - q[s])).collect();
        let f = (ups.len() - 1) as f64 / ((ups[ups.len() - 1] - ups[0]) * k);
        let leapfrog = 2.0 / k * (omega * k / 2.0).asin() / (2.0 * PI);
        assert!((f / leapfrog - 1.0).abs() < 2e-3, "mode {j}: {f} Hz vs {leapfrog} Hz");
        // decay from the per-cycle peaks of |q|
        let mut peaks = vec![];
        for s in 1..steps - 1 {
            if q[s].abs() >= q[s - 1].abs() && q[s].abs() > q[s + 1].abs() && q[s].abs() > 0.0 {
                peaks.push((s as f64 * k, q[s].abs().ln()));
            }
        }
        let m = peaks.len() as f64;
        let (st, sy) = peaks.iter().fold((0.0, 0.0), |(a, b), p| (a + p.0, b + p.1));
        let (mt, my) = (st / m, sy / m);
        let slope = peaks.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum::<f64>()
            / peaks.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
        assert!((-slope / sigma - 1.0).abs() < 0.02, "mode {j}: decay {} vs sigma {sigma}", -slope);
        let e1 = ins.bodies[0].discrete_energy(k);
        let lost = ins.bodies[0].modal_loss_dissipated_j();
        assert!(((e0 - e1) - lost).abs() < 1e-9 * e0, "mode {j}: energy fell {} J, counted {lost} J", e0 - e1);
    }
}

/// A stay cable (25 m, 1.2 kg/m, 4 kN) thrown out of its line: in one half sine it is a mass on a spring that
/// hardens, whose period is an elliptic integral.
#[cfg(test)]
#[test]
fn g1_a_cable_that_stretches_as_it_bows_keeps_the_period_of_its_elliptic_integral() {
    let (n, length, line, pull) = (31usize, 25.0, 1.2, 4000.0);
    let h = length / (n + 1) as f64;
    let rate = 800.0;
    let k = 1.0 / rate;
    let phi: Vec<f64> = (0..n).map(|i| (2.0 / (n + 1) as f64).sqrt() * (PI * (i + 1) as f64 / (n + 1) as f64).sin()).collect();
    let bend2 = 4.0 * (PI / (2.0 * (n + 1) as f64)).sin().powi(2);
    let slack_rate = (pull * bend2 / (line * h * h)).sqrt();
    let mut hardened = vec![];
    for (axial, launch) in [(0.0, 3.0), (8.0e5, 0.2), (8.0e5, 3.0)] {
        let mut b = Body::string("cable", n, h, line, pull, f64::INFINITY, 0.0, 0.0);
        b.resist_stretch(axial);
        let speed = launch / phi[n / 2]; // of the middle [m/s]
        for i in 0..n { b.wp[i] = -speed * k * phi[i]; }
        b.sync();
        let mut ins = Instrument::new(rate);
        ins.add(b);
        ins.step(&mut []);
        let e0 = ins.bodies[0].discrete_energy(k);
        let q: Vec<f64> = (0..(20.0 * rate) as usize).map(|_| {
            ins.step(&mut []);
            ins.bodies[0].w.iter().zip(&phi).map(|(a, p)| a * p).sum()
        }).collect();
        let (psi, root) = ins.bodies[0].sav_state();
        let e1 = ins.bodies[0].discrete_energy(k);
        assert!((e1 / e0 - 1.0).abs() < 1e-9, "energy {e0} to {e1}");
        assert!((psi - root).abs() < 0.02 * (2.0 * e0).sqrt(), "auxiliary {psi} beside {root}");
        let ups: Vec<f64> = (1..q.len()).filter(|&s| q[s - 1] < 0.0 && q[s] >= 0.0)
            .map(|s| (s - 1) as f64 + q[s - 1] / (q[s - 1] - q[s])).collect();
        let measured = (ups.len() - 1) as f64 / ((ups[ups.len() - 1] - ups[0]) * k);
        let top = q.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let hard = axial * bend2 * top * top / (2.0 * h * pull); // the pull it gains at the top, over its own
        // K(m) = pi / (2 agm(1, sqrt(1 - m)))
        let (mut a, mut g) = (1.0f64, (1.0 - hard / (2.0 * (1.0 + hard))).sqrt());
        for _ in 0..8 { (a, g) = (0.5 * (a + g), (a * g).sqrt()); }
        let exact = slack_rate * (1.0 + hard).sqrt() * a / (2.0 * PI);
        assert!((measured / exact - 1.0).abs() < 3e-3, "{axial} N/m, {hard:.3} harder: {measured} Hz beside {exact} Hz");
        hardened.push(hard);
    }
    assert!(hardened[0] == 0.0 && hardened[1] < 0.1 && hardened[2] > 1.0, "{hardened:?}");
}

/// .372 phase 2 known-answer tests for the viscoelastic Hertz contact, thresholds frozen in the
/// phase-1 design mail (14510 section 4; MB 14513). The ODE is the continuous law; the discrete
/// restitution runs the kit's own `viscoelastic_force` / `contact_force` on the relative coordinate
/// of two masses (`solve_contacts` does exactly this for one contact: comp = k^2 / m_reduced).
#[cfg(test)]
mod viscoelastic_contact_tests {
    use super::*;

    // Ramirez, Poeschel, Brilliantov and Schwager 1999, PRE 60 4465, Eq. 6 and 34
    const C: [f64; 4] = [1.15344, 0.79826, -0.483582, 0.285279];
    // Schwager and Poeschel 2008, PRE 78 051304, Table II: eps = sum h_k X^(k/2)
    const H: [f64; 21] = [1.0, 0.0, -1.153448856, 0.0, 0.7982665581, 0.2666666667, -0.5228825657, -0.4613795424,
        0.3487426737, 0.4523510496, -0.1464314644, -0.3677282992, -0.0432489833, 0.2818042325, 0.1478525872,
        -0.1794420590, -0.1784660326, 0.06593358882, 0.1713586178, 0.0252498223, -0.1379234986];
    // the refresh-2 snare receipt: coil 1.9474e-3 kg/m, pitch 3.4 mm, K 1.9094e8 per turn, 3.5 mm nodes,
    // film 1390 kg/m^3 x 76.2 um
    const M_TURN: f64 = 1.9474e-3 * 3.4e-3;
    const K_TURN: f64 = 1.9094e8;
    const A_CARD: f64 = 2.44e-7;
    const K_STEP: f64 = 1.0 / 144000.0;

    fn node() -> (f64, f64) {
        let m_node = 1.9474e-3 * 3.5e-3;
        let head = 1390.0 * 76.2e-6 * 3.5e-3 * 3.5e-3;
        (m_node * head / (m_node + head), K_TURN * 3.5 / 3.4)
    }
    fn eps_ramirez(x: f64) -> f64 { 1.0 - C[0] * x + C[1] * x * x + C[2] * x.powi(3) + C[3] * x.powi(4) }
    fn eps_sp(x: f64) -> f64 { H.iter().enumerate().map(|(k, h)| h * x.powf(k as f64 / 2.0)).sum() }
    fn t_contact(m: f64, kk: f64, v: f64) -> f64 { 2.9432 * (5.0 * m * v * v / (4.0 * kk)).powf(0.4) / v }
    fn a_for_x(x: f64, m: f64, kk: f64, v: f64) -> f64 { x / (1.5 * (kk / m).powf(0.4) * v.powf(0.2)) }

    /// RK4 restitution of m xi'' = -K (xi^1.5 + 1.5 A xi^0.5 xi'); `clip`: F >= 0 and the collision ends at
    /// F = 0 while unloading (Schwager and Poeschel), else at xi = 0 (Ramirez).
    fn ode(m: f64, kk: f64, v: f64, a: f64, clip: bool, n: usize) -> f64 {
        let h = t_contact(m, kk, v) / n as f64;
        let acc = |x: f64, u: f64| -> f64 {
            if x <= 0.0 { return 0.0; }
            let mut f = kk * x.powf(1.5) + 1.5 * kk * a * x.sqrt() * u;
            if clip && f < 0.0 { f = 0.0; }
            -f / m
        };
        let (mut x, mut u) = (0.0, v);
        for _ in 0..50 * n {
            let (k1x, k1u) = (u, acc(x, u));
            let (k2x, k2u) = (u + 0.5 * h * k1u, acc(x + 0.5 * h * k1x, u + 0.5 * h * k1u));
            let (k3x, k3u) = (u + 0.5 * h * k2u, acc(x + 0.5 * h * k2x, u + 0.5 * h * k2u));
            let (k4x, k4u) = (u + h * k3u, acc(x + h * k3x, u + h * k3u));
            x += h / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
            u += h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
            if u < 0.0 && (x <= 0.0 || (clip && acc(x, u) == 0.0)) {
                return -u / v;
            }
        }
        panic!("no separation");
    }

    /// The kit's discrete contact at 144 kHz: restitution and whether the discrete energy
    /// 0.5 m ((d+ - d)/k)^2 + 0.5 (U(d+) + U(d)) never rose (relative 1e-12).
    fn discrete(m: f64, kk: f64, v: f64, a: f64, phase: f64) -> (f64, bool) {
        let k = K_STEP;
        let comp = k * k / m;
        let u = |d: f64| 0.4 * kk * d.max(0.0).powf(2.5);
        let (mut dp, mut dn) = (-(3.0 + phase) * v * k, -(2.0 + phase) * v * k);
        let e0 = 0.5 * m * v * v;
        let mut energy = e0 + 0.5 * (u(dn) + u(dp));
        let (mut force, mut touched, mut passive) = (0.0, false, true);
        for _ in 0..100_000 {
            let pred = 2.0 * dn - dp;
            let f = if a > 0.0 {
                viscoelastic_force(pred, comp, force, dp, kk, a, false, k)
            } else {
                contact_force(pred, comp, force, dp, Law::Power { k: kk, alpha: 1.5, mu: 0.0 }, false, k)
            };
            let next = pred - comp * f;
            let e = 0.5 * m * ((next - dn) / k).powi(2) + 0.5 * (u(next) + u(dn));
            passive &= e <= energy * (1.0 + 1e-12) + 1e-30;
            energy = e;
            force = f;
            touched |= f > 0.0;
            dp = dn;
            dn = next;
            if touched && f == 0.0 && dn < 0.0 && dn < dp {
                return ((dp - dn) / (k * v), passive);
            }
        }
        panic!("no separation");
    }

    #[test]
    fn kat1_unclipped_ode_matches_ramirez_to_1e_4_at_x_up_to_0_1() {
        for x in [0.02, 0.05, 0.1] {
            let a = a_for_x(x, M_TURN, K_TURN, 0.1);
            let e = ode(M_TURN, K_TURN, 0.1, a, false, 40_000);
            let d = (e - eps_ramirez(x)).abs();
            eprintln!("KAT1 X {x}: ode {e:.8} ramirez {:.8} |d| {d:.2e}", eps_ramirez(x));
            assert!(d <= 1e-4, "X {x}: {d}");
        }
    }

    #[test]
    fn kat2_clipped_ode_matches_schwager_poeschel_to_1e_5_at_x_up_to_0_3() {
        for x in [0.02, 0.1, 0.2, 0.3] {
            let a = a_for_x(x, M_TURN, K_TURN, 0.1);
            let e = ode(M_TURN, K_TURN, 0.1, a, true, 40_000);
            let d = (e - eps_sp(x)).abs();
            eprintln!("KAT2 X {x}: ode {e:.8} S&P {:.8} |d| {d:.2e}", eps_sp(x));
            assert!(d <= 1e-5, "X {x}: {d}");
        }
    }

    #[test]
    fn kat3_planted_negative_a_zero_gives_e_one_in_the_ode_and_the_kit_solver() {
        let e = ode(M_TURN, K_TURN, 0.1, 0.0, true, 40_000);
        eprintln!("KAT3 ode A = 0: e - 1 = {:.2e}", e - 1.0);
        assert!((e - 1.0).abs() <= 1e-9);
        let (mn, kn) = node();
        let mut worst: f64 = 0.0;
        for (m, kk) in [(M_TURN, K_TURN), (mn, kn)] {
            for v in [0.01, 0.1, 1.0] {
                for j in 0..16 {
                    let (e, passive) = discrete(m, kk, v, 0.0, j as f64 / 16.0);
                    assert!(passive);
                    worst = worst.max((e - 1.0).abs());
                }
            }
        }
        eprintln!("KAT3 kit solver A = 0, 6 cases x 16 phases: max |e - 1| = {worst:.2e}");
        assert!(worst <= 1e-9, "{worst}");
    }

    #[test]
    fn kat4_kit_solver_at_144_khz_within_25_percent_of_the_ode_and_passive() {
        let (mn, kn) = node();
        let mut worst_mean: f64 = 0.0;
        let mut worst_phase: f64 = 0.0;
        for (label, m, kk) in [("turn on rigid film", M_TURN, K_TURN), ("turn vs free head node", mn, kn)] {
            for v in [0.01, 0.1, 1.0] {
                let loss_ode = 1.0 - ode(m, kk, v, A_CARD, true, 20_000);
                let mut sum = 0.0;
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for j in 0..16 {
                    let (e, passive) = discrete(m, kk, v, A_CARD, j as f64 / 16.0);
                    assert!(passive && e < 1.0, "{label} v {v} phase {j}: e {e}, passive {passive}");
                    let r = (1.0 - e) / loss_ode - 1.0;
                    sum += r;
                    lo = lo.min(r);
                    hi = hi.max(r);
                }
                let mean = sum / 16.0;
                eprintln!("KAT4 {label} v {v}: 1-e ode {loss_ode:.4}; kit/ode - 1: mean {mean:+.3}, phases [{lo:+.3}, {hi:+.3}]");
                worst_mean = worst_mean.max(mean.abs());
                worst_phase = worst_phase.max(lo.abs()).max(hi.abs());
            }
        }
        eprintln!("KAT4 worst phase-mean {worst_mean:.3}, worst single phase {worst_phase:.3} (threshold 0.25 on the phase mean, as the design's 8-21 % were)");
        assert!(worst_mean <= 0.25, "{worst_mean}");
    }

    #[test]
    fn retardation_some_zero_is_the_power_law_bit_for_bit() {
        let (m, kk) = (M_TURN, K_TURN);
        let comp = K_STEP * K_STEP / m;
        for (pred, prev) in [(3e-8, 1e-8), (1e-8, 3e-8), (5e-7, 2e-7), (-1e-9, 2e-8)] {
            let a = viscoelastic_force(pred, comp, 0.0, prev, kk, 0.0, false, K_STEP);
            let b = contact_force(pred, comp, 0.0, prev, Law::Power { k: kk, alpha: 1.5, mu: 0.0 }, false, K_STEP);
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
