//! Single-grid in-place AA-pattern D3Q19 duct (Bailey et al., 2009).
//!
//! Cuts population memory in half compared to the two-grid pull [`super::Duct`]
//! by storing a single tile-major SoA population array `f: [Vec<Tile>; Q3]`
//! instead of `(f, post)`.
//!
//! # Bijection proof of bit-exact equivalence
//! - **Even step (`odd_phase == false`)**: at every cell `x`, reads `f[i][x]`,
//!   applies the exact BGK + Guo axial-`z` collision kernel, and writes
//!   post-collision `f_i^*` into `f[OPP3[i]][x]` completely in place (zero
//!   neighbor reads!).
//! - **Odd step (`odd_phase == true`)**: at every cell `x`, gathers the 19
//!   pre-collision populations from `src_slot(x, i)` (for interior/periodic-z
//!   links: `f[OPP3[i]][x - e_i]`; for x/y halfway bounce-back walls:
//!   `f[i][x]`; for rest `i = 0`: `f[0][x]`), collides, and scatters each
//!   post-collision `f_i^*` to `src_slot(x, OPP3[i])` — the **exact same 19
//!   disjoint slots** just read by cell `x`. Every cell's read/write set is
//!   strictly disjoint across the entire 3-D grid, so even-step and odd-step
//!   states match two-grid [`super::Duct`] bit-for-bit at half the population
//!   RAM!

use super::{CollisionModel3, E3, OPP3, Q3, TILE, Tile, W3, equilibrium3};

/// Single-grid in-place AA-pattern D3Q19 duct (50% population RAM vs [`super::Duct`]).
pub struct AaDuct {
    nx: usize,
    ny: usize,
    nz: usize,
    tau: f64,
    gz: f64,
    /// Single tile-major SoA population buffer (no duplicate `post` grid!).
    f: [Vec<Tile>; Q3],
    /// False at even step counts (standard layout); true after odd step counts
    /// (post-collision populations stored in opposite slots of their origin cell).
    odd_phase: bool,
    steps: u64,
}

impl AaDuct {
    /// Construct a single-grid AA-pattern duct at physical rest with relaxation
    /// time `tau` and axial body force `gz`. Dimensions must be positive
    /// multiples of [`TILE`].
    ///
    /// # Panics
    /// Same admission panics as [`super::Duct::new`].
    #[must_use]
    pub fn new(nx: usize, ny: usize, nz: usize, tau: f64, gz: f64) -> Self {
        assert!(
            nx > 0
                && ny > 0
                && nz > 0
                && nx.is_multiple_of(TILE)
                && ny.is_multiple_of(TILE)
                && nz.is_multiple_of(TILE),
            "AA-duct dimensions must be positive multiples of {TILE} (got {nx}x{ny}x{nz})"
        );
        CollisionModel3::Bgk { tau }
            .validate()
            .expect("AA-duct relaxation time must be finite and greater than 0.5");
        assert!(gz.is_finite(), "AA-duct body force must be finite");
        let tiles = (nx / TILE) * (ny / TILE) * (nz / TILE);
        let mut f0 = equilibrium3(1.0, [0.0; 3]);
        if gz != 0.0 {
            crate::thermal::forcing::reframe3(&mut f0, [0.0; 3], [0.0; 3], [0.0, 0.0, gz]);
        }
        let f = core::array::from_fn(|i| vec![Tile::filled(f0[i]); tiles]);
        Self {
            nx,
            ny,
            nz,
            tau,
            gz,
            f,
            odd_phase: false,
            steps: 0,
        }
    }

    /// Population heap bytes retained by this single-grid AA duct
    /// (`Q3 * nx * ny * nz * 8`, exactly half of two-grid [`super::Duct`]).
    #[must_use]
    pub fn population_bytes(&self) -> usize {
        self.f[0].len() * core::mem::size_of::<Tile>() * Q3
    }

    /// Total time steps executed so far.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Kinematic viscosity `nu = (tau - 0.5) / 3`.
    #[must_use]
    pub fn viscosity(&self) -> f64 {
        (self.tau - 0.5) / 3.0
    }

    #[inline]
    fn addr(&self, x: usize, y: usize, z: usize) -> (usize, usize) {
        let (ntx, nty) = (self.nx / TILE, self.ny / TILE);
        let tile = (z / TILE * nty + y / TILE) * ntx + x / TILE;
        let lane = (z % TILE * TILE + y % TILE) * TILE + x % TILE;
        (tile, lane)
    }

    /// Resolve the storage slot `(dir_slot, tile, lane)` holding logical
    /// pre-collision population `i` of cell `(x, y, z)` during `odd_phase`.
    #[inline]
    fn odd_source_slot(&self, x: usize, y: usize, z: usize, i: usize) -> (usize, usize, usize) {
        if i == 0 {
            let (tile, lane) = self.addr(x, y, z);
            return (0, tile, lane);
        }
        let (ex, ey, ez) = E3[i];
        let sx = x as isize - ex as isize;
        let sy = y as isize - ey as isize;
        if sx < 0 || sx >= self.nx as isize || sy < 0 || sy >= self.ny as isize {
            // Halfway bounce-back wall: f_i(x, t+1) = f_{opp(i)}^*(x, t), stored
            // during the even step at slot `opp(opp(i)) == i` of cell `x`.
            let (tile, lane) = self.addr(x, y, z);
            (i, tile, lane)
        } else {
            let sz = (z as isize - ez as isize).rem_euclid(self.nz as isize) as usize;
            let (tile, lane) = self.addr(sx as usize, sy as usize, sz);
            (OPP3[i], tile, lane)
        }
    }

    /// Read the logical pre-collision 19-vector at `(x, y, z)` in either parity phase.
    #[inline]
    fn logical_cell(&self, x: usize, y: usize, z: usize) -> [f64; Q3] {
        let mut cell = [0.0_f64; Q3];
        if !self.odd_phase {
            let (tile, lane) = self.addr(x, y, z);
            for i in 0..Q3 {
                cell[i] = self.f[i][tile].0[lane];
            }
        } else {
            for i in 0..Q3 {
                let (slot_dir, tile, lane) = self.odd_source_slot(x, y, z, i);
                cell[i] = self.f[slot_dir][tile].0[lane];
            }
        }
        cell
    }

    /// Macroscopic density at `(x, y, z)` (valid at both even and odd steps).
    #[must_use]
    pub fn density(&self, x: usize, y: usize, z: usize) -> f64 {
        let cell = self.logical_cell(x, y, z);
        let mut rho = 0.0_f64;
        for v in cell {
            rho += v;
        }
        rho
    }

    /// Macroscopic velocity at `(x, y, z)` with Guo half-force correction
    /// (valid at both even and odd steps).
    #[must_use]
    pub fn velocity(&self, x: usize, y: usize, z: usize) -> [f64; 3] {
        let cell = self.logical_cell(x, y, z);
        let mut rho = 0.0_f64;
        let mut m = [0.0_f64; 3];
        for (i, e) in E3.iter().enumerate() {
            let fi = cell[i];
            rho += fi;
            m[0] += f64::from(e.0) * fi;
            m[1] += f64::from(e.1) * fi;
            m[2] += f64::from(e.2) * fi;
        }
        [m[0] / rho, m[1] / rho, (m[2] + 0.5 * self.gz) / rho]
    }

    /// Total conserved lattice mass across the single buffer (Neumaier
    /// compensated sum to eliminate uniform-weight scalar-fold drift).
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for field in &self.f {
            for tile in field {
                for &v in &tile.0 {
                    let t = sum + v;
                    if sum.abs() >= v.abs() {
                        comp += (sum - t) + v;
                    } else {
                        comp += (v - t) + sum;
                    }
                    sum = t;
                }
            }
        }
        sum + comp
    }

    /// Deterministic density perturbation identical to [`super::Duct::perturb`]
    /// (must be called on an even phase, e.g. right after construction).
    ///
    /// # Panics
    /// If `amplitude` is nonfinite or `|amplitude| >= 1`, or if called on an
    /// odd phase.
    pub fn perturb(&mut self, seed: u64, amplitude: f64) {
        assert!(
            !self.odd_phase,
            "AaDuct::perturb requires even-phase canonical layout"
        );
        assert!(
            amplitude.is_finite() && amplitude.abs() < 1.0,
            "density perturbation amplitude must be finite with magnitude below one"
        );
        for z in 0..self.nz {
            for y in 0..self.ny {
                for x in 0..self.nx {
                    let mut h = seed
                        ^ (x as u64)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                            .wrapping_add((y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                            .wrapping_add((z as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
                    h ^= h >> 30;
                    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    h ^= h >> 27;
                    let unit = (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                    let rho = 1.0 + amplitude * unit;
                    let mut feq = equilibrium3(rho, [0.0; 3]);
                    if self.gz != 0.0 {
                        crate::thermal::forcing::reframe3(
                            &mut feq,
                            [0.0; 3],
                            [0.0; 3],
                            [0.0, 0.0, self.gz],
                        );
                    }
                    let (tile, lane) = self.addr(x, y, z);
                    for (field, feq_i) in self.f.iter_mut().zip(feq) {
                        field[tile].0[lane] = feq_i;
                    }
                }
            }
        }
    }

    #[inline]
    fn collide_bgk_axial_z(&self, f_in: &[f64; Q3]) -> [f64; Q3] {
        let mut rho = 0.0_f64;
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut mz = 0.0_f64;
        for (i, e) in E3.iter().enumerate() {
            let fi = f_in[i];
            rho += fi;
            mx += f64::from(e.0) * fi;
            my += f64::from(e.1) * fi;
            mz += f64::from(e.2) * fi;
        }
        let u = [mx / rho, my / rho, (mz + 0.5 * self.gz) / rho];
        let feq = equilibrium3(rho, u);
        let coeff = 1.0 - 0.5 / self.tau;
        let mut f_out = [0.0_f64; Q3];
        for i in 0..Q3 {
            let ex = f64::from(E3[i].0);
            let ey = f64::from(E3[i].1);
            let ez = f64::from(E3[i].2);
            let eu = ex * u[0] + ey * u[1] + ez * u[2];
            let forcing = coeff * W3[i] * (3.0 * (ez - u[2]) + 9.0 * eu * ez) * self.gz;
            f_out[i] = f_in[i] + (feq[i] - f_in[i]) / self.tau + forcing;
        }
        f_out
    }

    /// Advance one time step completely in place (alternating even cell-local
    /// collide+swap and odd fused gather-collide-scatter).
    pub fn step(&mut self) {
        if !self.odd_phase {
            // Even step: purely cell-local collide + swap opposite directions in place!
            let tiles = self.f[0].len();
            for tile in 0..tiles {
                for lane in 0..super::TILE_CELLS {
                    let mut f_in = [0.0_f64; Q3];
                    for i in 0..Q3 {
                        f_in[i] = self.f[i][tile].0[lane];
                    }
                    let f_post = self.collide_bgk_axial_z(&f_in);
                    for i in 0..Q3 {
                        self.f[OPP3[i]][tile].0[lane] = f_post[i];
                    }
                }
            }
            self.odd_phase = true;
        } else {
            // Odd step: for each cell, the 19 gathered slots and 19 scattered
            // slots are identical and strictly disjoint across all cells!
            for z in 0..self.nz {
                for y in 0..self.ny {
                    for x in 0..self.nx {
                        let mut slots = [(0usize, 0usize, 0usize); Q3];
                        let mut f_in = [0.0_f64; Q3];
                        for i in 0..Q3 {
                            let s = self.odd_source_slot(x, y, z, i);
                            slots[i] = s;
                            f_in[i] = self.f[s.0][s.1].0[s.2];
                        }
                        let f_post = self.collide_bgk_axial_z(&f_in);
                        // Scatter f_post[i] into the exact slot read by direction OPP3[i]!
                        for i in 0..Q3 {
                            let dst = slots[OPP3[i]];
                            self.f[dst.0][dst.1].0[dst.2] = f_post[i];
                        }
                    }
                }
            }
            self.odd_phase = false;
        }
        self.steps += 1;
    }

    /// Run `steps` in-place AA-pattern steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// The `z`-velocity cross-section at `z = 0`, row-major in `(y, x)`.
    #[must_use]
    pub fn z_velocity_section(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.nx * self.ny);
        for y in 0..self.ny {
            for x in 0..self.nx {
                out.push(self.velocity(x, y, 0)[2]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3q19::{Duct, duct_analytic};

    #[test]
    fn aa_duct_matches_two_grid_duct_on_both_odd_and_even_steps_at_half_ram() {
        let (nx, ny, nz) = (8, 8, 8);
        let tau = 0.8;
        let gz = 2.0e-6;

        let mut two_grid = Duct::new(nx, ny, nz, tau, gz);
        let mut aa = AaDuct::new(nx, ny, nz, tau, gz);
        two_grid.perturb(0xAA3D, 1.0e-3);
        aa.perturb(0xAA3D, 1.0e-3);

        // Exact 50% population RAM footprint vs two-grid Duct (`f` + `post`).
        let expected_single_bytes = Q3 * nx * ny * nz * core::mem::size_of::<f64>();
        assert_eq!(aa.population_bytes(), expected_single_bytes);

        // Verify step-by-step parity across BOTH odd (1, 3, 15) and even (2, 4, 40) steps!
        for step in 1..=40 {
            two_grid.step();
            aa.step();
            if matches!(step, 1 | 2 | 3 | 4 | 15 | 40) {
                let mut max_rho_diff = 0.0_f64;
                let mut max_u_diff = 0.0_f64;
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            max_rho_diff = max_rho_diff
                                .max((aa.density(x, y, z) - two_grid.density(x, y, z)).abs());
                            let ua = aa.velocity(x, y, z);
                            let ut = two_grid.velocity(x, y, z);
                            for c in 0..3 {
                                max_u_diff = max_u_diff.max((ua[c] - ut[c]).abs());
                            }
                        }
                    }
                }
                assert!(
                    max_rho_diff < 1.0e-14,
                    "density diverged at step {step}: {max_rho_diff:.3e}"
                );
                assert!(
                    max_u_diff < 1.0e-14,
                    "velocity diverged at step {step}: {max_u_diff:.3e}"
                );
                assert!(
                    (aa.total_mass() - two_grid.total_mass()).abs() < 1.0e-11,
                    "mass conservation drifted at step {step}"
                );
            }
        }
    }

    #[test]
    fn aa_duct_converges_to_analytic_poiseuille_profile() {
        let (nx, ny, nz) = (8, 8, 4);
        let tau = 0.8;
        let gz = 1.0e-5;
        let mut aa = AaDuct::new(nx, ny, nz, tau, gz);
        let mut two_grid = Duct::new(nx, ny, nz, tau, gz);
        let initial_mass = aa.total_mass();
        aa.run(600);
        two_grid.run(600);

        let final_mass = aa.total_mass();
        let rel_drift = (final_mass - initial_mass).abs() / initial_mass;
        assert!(
            rel_drift < 1.0e-12,
            "relative mass drift {rel_drift:.3e} (init={initial_mass:.16}, final={final_mass:.16})"
        );
        let two_grid_mass = two_grid.total_mass();
        assert!(
            (final_mass - two_grid_mass).abs() < 1.0e-11,
            "AA mass diverged from two-grid Duct after 600 steps: aa={final_mass:.16} duct={two_grid_mass:.16}"
        );
        let center_num = aa.velocity(3, 3, 0)[2];
        let center_exact = duct_analytic(gz, aa.viscosity(), nx, ny, 3, 3);
        let rel = (center_num - center_exact).abs() / center_exact;
        assert!(
            rel < 0.03,
            "AA-pattern Poiseuille center velocity {center_num:.6e} vs analytic {center_exact:.6e} (rel {rel:.3e})"
        );
    }
}
