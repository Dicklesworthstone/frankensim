//! fs-lbm — lattice Boltzmann cores (D2Q9, D3Q19 and D3Q27). Layer: L3.
//!
//! Lattice Boltzmann is the many-core queen. The crate provides a D2Q9 BGK
//! stream-and-collide kernel and a tile-major D3Q19 BGK/Guo kernel with
//! deterministic link-wise wall and regularized open boundaries. These paths
//! reproduce analytic Poiseuille fixtures from first principles and share the
//! LATTICE-SCALING ASSISTANT.
//! [`d3q27`] adds checked full central/cumulant collisions; [`lattice3`]
//! supplies their explicit acoustic scaling and shared reference tile grid.
//! [`film`] supplies a dimensional Nusselt base flow and an explicitly bounded
//! free-surface long-wave screen for physical laminar-film studies.
//! [`nsf3`] adds a compressible Navier-Stokes-Fourier grid: isothermal D3Q27 mass and momentum, the thermal
//! pressure as a body force and a conservative total-energy field.
//!
//! The scaling assistant ([`ScalingPlan`]) automates the `dx`/`dt`/`τ`/`Mach`
//! bookkeeping that is a chronic source of human LBM error: given a Reynolds
//! number, a resolution, and a lattice velocity, it derives the relaxation time
//! `τ = 3ν + ½` and checks the stability constraints (`τ > ½`, low Mach) with
//! explicit margins — an Evidence-typed plan agents consume instead of touching
//! the raw knobs. Deterministic (fixed cell order).

pub use fs_evidence::Color;

mod angular_momentum;
pub mod conjugate;
pub mod core2;
pub mod d3q19;
pub mod d3q27;
pub mod film;
pub mod freesurface;
/// Frontier `[F]` 3D Boussinesq buoyant exhaust-hood plume capture benchmark (KM4.4).
#[cfg(feature = "hood-lbm")]
pub mod hood_plume;
/// Instantaneous momentum changes on the original low-Mach fluid populations.
pub mod impulse;
/// Cylindrical capillary-jet dispersion and continuous-band growth screening.
pub mod jet;
pub mod kinematics;
pub mod lattice3;
pub mod material;
pub mod nsf3;
pub mod perf;
pub mod refine;
/// 3-D multi-block 1:2 grid refinement on D3Q27 (M3.2-W2a).
pub mod refine3;
pub mod rheology;
pub mod sgs3;
pub mod sponge;
/// 3-D acoustically transparent absorbing/fringe layers and receipts (M3.2-W2b).
pub mod sponge3;
pub mod terrain_wind;
pub mod thermal;

pub use core2::{Cell, Grid};
pub use d3q19::{
    BoundaryGrid3, BoundaryLink3, BoundarySpec3, BoundaryStepError3, Duct, Face3, FaceBoundary3,
    FiniteMassWall3, FiniteMassWallReceipt3, LinkMaskTile3, Q3, WallMomentumExchange3, duct_analytic,
    equilibrium3,
};
pub use freesurface::{ContactModel, FreeSurface};
pub use refine::RefinedChannel;
pub use refine3::{BaseSpec, RefineBlock, RefineError3, RefinedGrid3, RefinementSpec, YBoundary};
pub use rheology::Rheology;
pub use sponge3::{
    AbsorbingBox3, BoundaryTransparencyReceipt3, Sponge3, SpongeError3, SpongeFace3, SpongeRamp3,
    TransparencyRung3, TransparentBoundaryKind3, TransparentOpenGrid3, build_transparency_receipt,
    verify_transparency_receipt,
};
pub use thermal::ThermalLbm;

/// The D2Q9 population count.
pub const Q: usize = 9;

/// The D2Q9 lattice velocities.
pub(crate) const E: [(i32, i32); Q] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
];

/// The D2Q9 lattice weights.
pub(crate) const W: [f64; Q] = [
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Opposite-direction indices (for bounce-back).
pub(crate) const OPP: [usize; Q] = [0, 3, 4, 1, 2, 7, 8, 5, 6];

/// The lattice sound speed squared `c_s² = 1/3`.
pub const CS2: f64 = 1.0 / 3.0;

/// Conservative explicit capillary-wave coefficient bound at unit reference
/// density, unit cell width and one lattice timestep: `sigma <= 1/(4*pi)`.
///
/// At the shortest resolved wavelength `2*dx`, the inviscid capillary phase
/// speed is `sqrt(pi*sigma/(rho*dx))`. Requiring that two counterpropagating
/// waves travel at most one cell per step gives
/// `dt <= sqrt(rho*dx^3/(4*pi*sigma))`. The free-surface owners model liquid
/// inertia and an imposed gas pressure, so no unmodeled gas density is added.
/// This conservative wave-resolution policy is separate from the Mach,
/// collision, curvature and pressure-admissibility conditions; it is not a
/// theorem of stability for the complete LBM/VOF discretization.
/// See Denner et al., JCP (2022),
/// <https://www.sciencedirect.com/science/article/pii/S0021999122001905>.
pub const EXPLICIT_CAPILLARY_LATTICE_LIMIT: f64 = 1.0 / (4.0 * core::f64::consts::PI);

/// Permit only roundoff from the SI-to-lattice conversions at the boundary.
pub(crate) fn admit_explicit_capillary_coefficient(sigma: f64) -> bool {
    sigma.is_finite()
        && sigma >= 0.0
        && sigma <= EXPLICIT_CAPILLARY_LATTICE_LIMIT * (1.0 + 16.0 * f64::EPSILON)
}

/// Apply the same wave-resolution bound to actual liquid inertia. Lattice
/// density is relative to the material reference, so the wave speed depends on
/// `sigma / density`; fill fraction is not a substitute for liquid density.
/// Dividing avoids overflow in a density-times-limit comparison and rejects
/// an unrepresentably fast wave without squaring its speed.
pub(crate) fn admit_explicit_capillary_density(sigma: f64, density: f64) -> bool {
    sigma.is_finite()
        && sigma >= 0.0
        && density.is_finite()
        && density > 0.0
        && admit_explicit_capillary_coefficient(sigma / density)
}

/// The D2Q9 equilibrium distribution at density `rho` and velocity `(ux, uy)`.
#[must_use]
pub fn equilibrium(rho: f64, ux: f64, uy: f64) -> [f64; Q] {
    let usq = ux * ux + uy * uy;
    let mut f = [0.0; Q];
    for i in 0..Q {
        let (ex, ey) = (f64::from(E[i].0), f64::from(E[i].1));
        let eu = ex * ux + ey * uy;
        f[i] = W[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq);
    }
    f
}

/// A D2Q9 lattice Boltzmann channel: periodic in x, walls (bounce-back) in y,
/// driven by a body force in x.
#[derive(Debug, Clone)]
pub struct Lbm {
    nx: usize,
    ny: usize,
    tau: f64,
    gx: f64,
    f: Vec<[f64; Q]>,
}

impl Lbm {
    /// A channel at rest (unit density) with relaxation time `tau` and body
    /// force `gx`.
    #[must_use]
    pub fn channel(nx: usize, ny: usize, tau: f64, gx: f64) -> Lbm {
        let mut f0 = equilibrium(1.0, 0.0, 0.0);
        if gx != 0.0 {
            thermal::forcing::reframe2(&mut f0, [0.0; 2], [0.0; 2], [gx, 0.0]);
        }
        Lbm {
            nx,
            ny,
            tau,
            gx,
            f: vec![f0; nx * ny],
        }
    }

    fn idx(&self, x: usize, y: usize) -> usize {
        y * self.nx + x
    }

    /// The kinematic viscosity `ν = (τ − ½)/3`.
    #[must_use]
    pub fn viscosity(&self) -> f64 {
        (self.tau - 0.5) / 3.0
    }

    /// The macroscopic density at `(x, y)`.
    #[must_use]
    pub fn density(&self, x: usize, y: usize) -> f64 {
        self.f[self.idx(x, y)].iter().sum()
    }

    /// The macroscopic velocity at `(x, y)` (with the body-force correction).
    #[must_use]
    pub fn velocity(&self, x: usize, y: usize) -> (f64, f64) {
        let f = &self.f[self.idx(x, y)];
        let rho: f64 = f.iter().sum();
        let mut ux = 0.0;
        let mut uy = 0.0;
        for i in 0..Q {
            ux += f64::from(E[i].0) * f[i];
            uy += f64::from(E[i].1) * f[i];
        }
        // Guo: half the force is added to the momentum.
        ((ux + 0.5 * self.gx) / rho, uy / rho)
    }

    /// Total mass (conserved).
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.f.iter().map(|c| c.iter().sum::<f64>()).sum()
    }

    /// One collide-force-stream step.
    pub fn step(&mut self) {
        let mut post = vec![[0.0; Q]; self.nx * self.ny];
        // collide + Guo forcing.
        for y in 0..self.ny {
            for x in 0..self.nx {
                let idx = self.idx(x, y);
                let f = &self.f[idx];
                let rho: f64 = f.iter().sum();
                let mut mx = 0.0;
                let mut my = 0.0;
                for i in 0..Q {
                    mx += f64::from(E[i].0) * f[i];
                    my += f64::from(E[i].1) * f[i];
                }
                let ux = (mx + 0.5 * self.gx) / rho;
                let uy = my / rho;
                let feq = equilibrium(rho, ux, uy);
                let coef = 1.0 - 0.5 / self.tau;
                for i in 0..Q {
                    let (ex, ey) = (f64::from(E[i].0), f64::from(E[i].1));
                    let eu = ex * ux + ey * uy;
                    // Guo forcing term (force = (gx, 0)).
                    let force = coef * W[i] * (3.0 * (ex - ux) + 9.0 * eu * ex) * self.gx;
                    post[idx][i] = f[i] + (feq[i] - f[i]) / self.tau + force;
                }
            }
        }
        // pull-streaming (source = x − eᵢ) with halfway bounce-back at the
        // y-walls and periodic x. Offsets are ±1, so plain usize arithmetic.
        for y in 0..self.ny {
            for x in 0..self.nx {
                let idx = self.idx(x, y);
                for i in 0..Q {
                    // periodic source in x.
                    let sx = match E[i].0 {
                        1 => (x + self.nx - 1) % self.nx,
                        -1 => (x + 1) % self.nx,
                        _ => x,
                    };
                    // source in y, flagging a wall crossing.
                    let (in_domain, sy) = match E[i].1 {
                        1 if y == 0 => (false, 0),
                        1 => (true, y - 1),
                        -1 if y + 1 == self.ny => (false, 0),
                        -1 => (true, y + 1),
                        _ => (true, y),
                    };
                    self.f[idx][i] = if in_domain {
                        post[self.idx(sx, sy)][i]
                    } else {
                        post[idx][OPP[i]] // wall: bounce back
                    };
                }
            }
        }
    }

    /// Run `steps` steps.
    pub fn run(&mut self, steps: usize) {
        for _ in 0..steps {
            self.step();
        }
    }

    /// The mid-channel `x`-velocity profile along `y` (column `x = 0`).
    #[must_use]
    pub fn x_velocity_profile(&self) -> Vec<f64> {
        (0..self.ny).map(|y| self.velocity(0, y).0).collect()
    }
}

// -- The lattice-scaling assistant ------------------------------------------

/// A lattice-scaling plan: the derived lattice parameters + stability checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingPlan {
    /// The relaxation time `τ = 3ν + ½`.
    pub tau: f64,
    /// The lattice kinematic viscosity `ν = u·L / Re`.
    pub viscosity: f64,
    /// The lattice velocity (Mach-limited).
    pub u_lattice: f64,
    /// The Mach number `u / c_s`.
    pub mach: f64,
    /// The stability margin on `τ` (`τ − ½`, must be `> 0`).
    pub tau_margin: f64,
    /// Is the plan stable (positive viscosity AND low Mach)?
    pub stable: bool,
}

/// The maximum Mach number for the low-Mach (incompressible) regime.
pub const MACH_LIMIT: f64 = 0.3;

impl ScalingPlan {
    /// The Evidence color of the plan: verified when comfortably stable,
    /// estimated when near a stability boundary.
    #[must_use]
    pub fn color(&self) -> Color {
        if self.stable && self.tau_margin > 0.05 && self.mach < 0.5 * MACH_LIMIT {
            // declared-color-ok: stability-report candidate from local tau/Mach margins; admitted only at a consumer's authority boundary (6pf9)
            Color::Verified {
                lo: 0.0,
                hi: self.tau_margin,
            }
        } else {
            Color::Estimated {
                estimator: "lbm-scaling".to_string(),
                dispersion: (MACH_LIMIT - self.mach).abs(),
            }
        }
    }
}

/// Plan the lattice scaling for a target Reynolds number, a characteristic
/// length in lattice units, and a chosen lattice velocity. Derives `ν`, `τ`,
/// and the Mach number, and flags stability (`τ > ½`, `Mach < MACH_LIMIT`) —
/// the bookkeeping agents should never do by hand.
///
/// # Panics
/// If `reynolds <= 0` or `char_length_lu <= 0` (a nonsensical request).
#[must_use]
pub fn plan_scaling(reynolds: f64, char_length_lu: f64, u_lattice: f64) -> ScalingPlan {
    assert!(
        reynolds > 0.0 && char_length_lu > 0.0,
        "Reynolds number and characteristic length must be positive"
    );
    let viscosity = u_lattice * char_length_lu / reynolds;
    let tau = 3.0 * viscosity + 0.5;
    let mach = u_lattice / CS2.sqrt();
    let tau_margin = tau - 0.5;
    let stable = tau_margin > 0.0 && mach < MACH_LIMIT;
    ScalingPlan {
        tau,
        viscosity,
        u_lattice,
        mach,
        tau_margin,
        stable,
    }
}

/// The analytic steady Poiseuille `x`-velocity at lattice row `y` for a channel
/// of `ny` rows under body force `gx`, with halfway bounce-back walls at
/// `y = −½` and `y = ny − ½`: `u(y) = (gx / 2ν)·(y + ½)·(ny − ½ − y)`.
#[must_use]
pub fn poiseuille_analytic(gx: f64, viscosity: f64, ny: usize, y: usize) -> f64 {
    let yf = y as f64;
    let h = ny as f64;
    // walls at y = -1/2 and y = ny - 1/2.
    (gx / (2.0 * viscosity)) * (yf + 0.5) * ((h - 0.5) - yf)
}
