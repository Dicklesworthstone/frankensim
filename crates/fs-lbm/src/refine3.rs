//! 3-D multi-block grid refinement on D3Q27 (IRP M3.2-W2a, bead pexfp.131):
//! a two-level 1:2 coupled 3-D lattice Boltzmann grid — a coarse bulk with one
//! or more disjoint fine *slabs* refined 2× in space and 2× in time around a
//! shear layer — combining Dupuis–Chopard level-transition rescaling with exact
//! 3-D directional collinear reflux.
//!
//! # Level-transition physics
//! - Convective/acoustic scaling preserves lattice velocity across levels while
//!   halving both `dx` and `dt` on the fine level.
//! - Matching physical kinematic viscosity fixes `τ_f = 2τ_c − ½`. For TRT the
//!   magic parameter `Λ = (τ − ½)(τ_odd − ½)` is held invariant across levels.
//! - Equilibria transfer unchanged; physical non-equilibria rescale by the
//!   `τ·dt` ratio (`τ_f / (2τ_c)` fine←coarse and its inverse coarse←fine; TRT
//!   rescales even and odd parities by their respective `τ·dt` ratios).
//! - Ghost rings carry pre-collision rescaled populations and collide natively
//!   on the receiving level. The half-step fine ghost at `t + ½` blends the
//!   coarse-owned midpoint state with the freshly restricted fine state at
//!   `t + ½`, eliminating temporal lag at the interface.
//! - Directional 3-D collinear reflux replaces the coarse step's predicted
//!   interface exchange with the exact volume-weighted (`1/8`) populations
//!   streamed across both fine substeps, conserving total represented mass and
//!   all three momentum components to floating-point round-off (`≪ 1e-12`) and
//!   preserving the transfer lever arm in `(x, z)` so no spurious interface
//!   torque is injected.
//! - Body forcing transforms into the physical population frame (`f + S/2`)
//!   before interpolation/rescaling and back afterward (`−S/2`), preserving the
//!   exact unforced bit path when `force_c == [0.0; 3]`.
//!
//! # Scope and honest refusals
//! - Fine blocks are tile-aligned interior y-slabs `[y0, y1)` spanning periodic
//!   `(x, z)`. Open coarse faces (which require transparent acoustic interface
//!   treatment, M3.2-W2b), refinement ratios other than 2, overlapping/adjacent
//!   or domain-edge slabs, and central-moment/cumulant models (which require
//!   per-moment-order rescaling) are refused with structured [`RefineError3`]
//!   values rather than silently approximated.
//! - Every `step_coarse` call is failure-atomic and cancellation-atomic: if any
//!   cell violates positivity/Mach or a cancellation gate triggers, no published
//!   population or step counter is mutated.
//! - Execution is deterministic and worker-count invariant (`KernelRunner` is
//!   accepted for API stability and never alters traversal or reduction order).

use crate::d3q27::{
    CS2_27, CollisionConfig27, CollisionError27, CollisionModel27, D3q27, E27, Equilibrium27,
    OPP27, Q27, W27, collide_cell27, equilibrium27, factorized_source27, macroscopic27,
};
use crate::lattice3::Lattice3;
use fs_exec::{CancelGate, KernelRunner};

/// Tile edge in cells. Domain and slab extents must be multiples of this.
pub const TILE3: usize = 4;

/// Only a 1:2 refinement ratio is admitted by Dupuis–Chopard rescaling.
pub const REFINE_RATIO: u8 = 2;

/// Structured refusal; populations are never clamped or silently repaired.
#[derive(Clone, Debug, PartialEq)]
pub enum RefineError3 {
    /// A coarse domain dimension is zero or not a multiple of [`TILE3`].
    Dims { nx: usize, ny: usize, nz: usize },
    /// A refinement ratio other than [`REFINE_RATIO`] was requested.
    Ratio { requested: u8 },
    /// A slab's `[y0, y1)` is empty, touches a domain boundary, is out of
    /// range, or is not aligned to [`TILE3`].
    Slab { y0: usize, y1: usize, ny: usize },
    /// Two fine slabs touch or overlap.
    SlabOverlap { a: usize, b: usize },
    /// A coarse domain face is open without transparent boundary treatment
    /// (M3.2-W2b).
    OpenFaceUntreated { face: Face },
    /// The collision model is not BGK or TRT. Central-moment and cumulant
    /// refinement requires per-moment-order rescaling and is refused explicitly.
    UnsupportedModelForRefinement,
    /// The underlying D3Q27 cell admission or collision refused.
    Cell { source: CollisionError27 },
    /// A non-finite population, density, velocity, or force was encountered.
    NonFinite,
    /// A caller-provided cancellation gate triggered before publication.
    Cancelled,
}

impl core::fmt::Display for RefineError3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FS-LBM-REFINE3: {self:?}")
    }
}

impl std::error::Error for RefineError3 {}

/// Domain y-face identifier for boundary refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    YLow,
    YHigh,
}

/// Boundary condition on the coarse domain's low/high y-faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YBoundary {
    /// Stationary halfway bounce-back wall.
    Wall,
    /// Periodic in y (closed torus with periodic x and z).
    Periodic,
    /// Open face — refused here until transparent interface treatment (W2b).
    Open,
}

/// One interior fine y-slab in coarse cell coordinates `[y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefineBlock {
    /// Lower slab interface (inclusive), tile-aligned coarse y-index.
    pub y0: usize,
    /// Upper slab interface (exclusive), tile-aligned coarse y-index.
    pub y1: usize,
}

/// Coarse base geometry and y-face boundary conditions (x and z are periodic).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseSpec {
    /// Coarse cell dimensions `[nx, ny, nz]`, each a positive multiple of [`TILE3`].
    pub dims: [usize; 3],
    /// Boundary condition at `y = 0`.
    pub y_low: YBoundary,
    /// Boundary condition at `y = ny - 1`.
    pub y_high: YBoundary,
}

/// Complete multi-block refinement specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefinementSpec {
    /// Coarse base grid specification.
    pub base: BaseSpec,
    /// Disjoint, non-adjacent interior fine slabs.
    pub blocks: Vec<RefineBlock>,
    /// Refinement ratio; only [`REFINE_RATIO`] (`2`) is admitted.
    pub ratio: u8,
}

/// Per-coarse-step conservation accounting across all represented cells.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InterfaceLedger {
    /// Represented mass before the coarse step (`8×` coarse + `1×` fine).
    pub mass_before: f64,
    /// Represented mass after the coarse step.
    pub mass_after: f64,
    /// Represented `(px, py, pz)` momentum before the coarse step.
    pub momentum_before: [f64; 3],
    /// Represented `(px, py, pz)` momentum after the coarse step.
    pub momentum_after: [f64; 3],
}

impl InterfaceLedger {
    /// Relative mass defect over the coarse step.
    #[must_use]
    pub fn mass_defect(&self) -> f64 {
        rel(self.mass_after, self.mass_before)
    }

    /// Largest relative momentum component defect normalized by pre-step
    /// momentum magnitude (or `f64::MIN_POSITIVE` if at rest).
    #[must_use]
    pub fn momentum_defect(&self) -> f64 {
        let scale = self
            .momentum_before
            .iter()
            .map(|m| m.abs())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        (0..3)
            .map(|a| (self.momentum_after[a] - self.momentum_before[a]).abs() / scale)
            .fold(0.0_f64, f64::max)
    }
}

#[inline]
fn rel(a: f64, b: f64) -> f64 {
    let scale = b.abs().max(f64::MIN_POSITIVE);
    (a - b).abs() / scale
}

/// Admitted collision family for 1:2 level-transition rescaling.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RefinedModel {
    Bgk {
        tau_c: f64,
        tau_f: f64,
        form: Equilibrium27,
    },
    Trt {
        tau_c: f64,
        tau_f: f64,
        tau_odd_c: f64,
        tau_odd_f: f64,
        magic: f64,
        form: Equilibrium27,
    },
}

impl RefinedModel {
    #[inline]
    fn form(self) -> Equilibrium27 {
        match self {
            Self::Bgk { form, .. } | Self::Trt { form, .. } => form,
        }
    }

    #[inline]
    fn tau_c(self) -> f64 {
        match self {
            Self::Bgk { tau_c, .. } | Self::Trt { tau_c, .. } => tau_c,
        }
    }

    #[inline]
    fn tau_f(self) -> f64 {
        match self {
            Self::Bgk { tau_f, .. } | Self::Trt { tau_f, .. } => tau_f,
        }
    }

    /// `(even_factor, odd_factor)` for fine ← coarse prolongation.
    #[inline]
    fn prolong_factors(self) -> (f64, f64) {
        match self {
            Self::Bgk { tau_c, tau_f, .. } => {
                let f = tau_f / (2.0 * tau_c);
                (f, f)
            }
            Self::Trt {
                tau_c,
                tau_f,
                tau_odd_c,
                tau_odd_f,
                ..
            } => (tau_f / (2.0 * tau_c), tau_odd_f / (2.0 * tau_odd_c)),
        }
    }

    /// `(even_factor, odd_factor)` for coarse ← fine restriction.
    #[inline]
    fn restrict_factors(self) -> (f64, f64) {
        match self {
            Self::Bgk { tau_c, tau_f, .. } => {
                let f = 2.0 * tau_c / tau_f;
                (f, f)
            }
            Self::Trt {
                tau_c,
                tau_f,
                tau_odd_c,
                tau_odd_f,
                ..
            } => (2.0 * tau_c / tau_f, 2.0 * tau_odd_c / tau_odd_f),
        }
    }

    #[inline]
    fn coarse_config(self, maximum_mach: f64) -> CollisionConfig27 {
        let model = match self {
            Self::Bgk { tau_c, form, .. } => CollisionModel27::Bgk {
                tau: tau_c,
                equilibrium: form,
            },
            Self::Trt {
                tau_c, magic, form, ..
            } => CollisionModel27::Trt {
                tau: tau_c,
                magic,
                equilibrium: form,
            },
        };
        CollisionConfig27 {
            model,
            maximum_mach,
        }
    }

    #[inline]
    fn fine_config(self, maximum_mach: f64) -> CollisionConfig27 {
        let model = match self {
            Self::Bgk { tau_f, form, .. } => CollisionModel27::Bgk {
                tau: tau_f,
                equilibrium: form,
            },
            Self::Trt {
                tau_f, magic, form, ..
            } => CollisionModel27::Trt {
                tau: tau_f,
                magic,
                equilibrium: form,
            },
        };
        CollisionConfig27 {
            model,
            maximum_mach,
        }
    }
}

/// Dense axis-aligned D3Q27 slab with one ghost layer on each `±y` interface.
#[derive(Clone, Debug, PartialEq)]
struct Block {
    /// Interior dimensions `[bx, byrows, bz]` in fine lattice units.
    dims: [usize; 3],
    /// Populations over `bx * (byrows + 2) * bz` (`y = 0` and `y = byrows + 1`
    /// are interface ghost rings; `1..=byrows` are owned fine cells).
    f: Vec<[f64; Q27]>,
}

impl Block {
    fn new(dims: [usize; 3], fill: [f64; Q27]) -> Self {
        let cells = dims[0] * (dims[1] + 2) * dims[2];
        Self {
            dims,
            f: vec![fill; cells],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * (self.dims[1] + 2) + y) * self.dims[0] + x
    }

    #[inline]
    fn interior(&self, x: usize, yi: usize, z: usize) -> usize {
        self.idx(x, yi + 1, z)
    }
}

/// Per-slab state plus reusable scratch buffers (zero per-step allocations).
#[derive(Clone, Debug, PartialEq)]
struct SlabState {
    y0: usize,
    y1: usize,
    block: Block,
    fine_post: Vec<[f64; Q27]>,
    fine_mid: Vec<[f64; Q27]>,
    fine_next: Vec<[f64; Q27]>,
    g_lo_t: Vec<[f64; Q27]>,
    g_hi_t: Vec<[f64; Q27]>,
    g_lo_half: Vec<[f64; Q27]>,
    g_hi_half: Vec<[f64; Q27]>,
    ghost_mid_lo: Vec<[f64; Q27]>,
    ghost_mid_hi: Vec<[f64; Q27]>,
    yblend_buf: Vec<[f64; Q27]>,
    reflux_lo: Vec<[f64; Q27]>,
    reflux_hi: Vec<[f64; Q27]>,
}

/// Two-level 1:2 refined D3Q27 grid: coarse base plus disjoint interior slabs.
#[derive(Clone, Debug, PartialEq)]
pub struct RefinedGrid3 {
    base: BaseSpec,
    coarse: Vec<[f64; Q27]>,
    coarse_post: Vec<[f64; Q27]>,
    coarse_next: Vec<[f64; Q27]>,
    slabs: Vec<SlabState>,
    model: RefinedModel,
    maximum_mach: f64,
    force_c: [f64; 3],
    completed_coarse_steps: u64,
}

/// Source term matching the chosen D3Q27 equilibrium polynomial.
fn source27(u: [f64; 3], force: [f64; 3], form: Equilibrium27) -> [f64; Q27] {
    match form {
        Equilibrium27::Factorized => factorized_source27(u, force),
        Equilibrium27::Quadratic => core::array::from_fn(|q| {
            let e = E27[q].map(f64::from);
            let eu = e[0] * u[0] + e[1] * u[1] + e[2] * u[2];
            let s = (0..3)
                .map(|a| ((e[a] - u[a]) / CS2_27 + eu * e[a] / (CS2_27 * CS2_27)) * force[a])
                .sum::<f64>();
            W27[q] * s
        }),
    }
}

/// Convert stored population `f_stored = f_phys - 0.5 * S(u, F)` to physical
/// population `f_phys`. Zero-force returns `f` bitwise unchanged.
fn to_physical(
    f: [f64; Q27],
    force: [f64; 3],
    form: Equilibrium27,
) -> Result<[f64; Q27], RefineError3> {
    if force == [0.0; 3] {
        return Ok(f);
    }
    let (rho, u) = raw_or_forced_moments(&f, force)?;
    let s = source27(u, force, form);
    let mut out = core::array::from_fn(|q| 0.5_f64.mul_add(s[q], f[q]));
    out[0] += rho - out.iter().sum::<f64>();
    Ok(out)
}

/// Convert physical population `f_phys` to stored population
/// `f_stored = f_phys - 0.5 * S(u, F)`. Zero-force returns `f` bitwise unchanged.
fn to_stored(
    f_phys: [f64; Q27],
    force: [f64; 3],
    form: Equilibrium27,
) -> Result<[f64; Q27], RefineError3> {
    if force == [0.0; 3] {
        return Ok(f_phys);
    }
    let (rho, u) = raw_or_forced_moments(&f_phys, [0.0; 3])?;
    let s = source27(u, force, form);
    let mut out = core::array::from_fn(|q| (-0.5_f64).mul_add(s[q], f_phys[q]));
    out[0] += rho - out.iter().sum::<f64>();
    Ok(out)
}

fn raw_or_forced_moments(
    f: &[f64; Q27],
    force: [f64; 3],
) -> Result<(f64, [f64; 3]), RefineError3> {
    let mut rho = 0.0_f64;
    let mut j = [0.0_f64; 3];
    for (q, &v) in f.iter().enumerate() {
        if !v.is_finite() {
            return Err(RefineError3::NonFinite);
        }
        rho += v;
        for a in 0..3 {
            j[a] += f64::from(E27[q][a]) * v;
        }
    }
    if !(rho.is_finite() && rho > 0.0) {
        return Err(RefineError3::NonFinite);
    }
    let u = core::array::from_fn(|a| (j[a] + 0.5 * force[a]) / rho);
    if u.iter().any(|v| !v.is_finite()) {
        return Err(RefineError3::NonFinite);
    }
    Ok((rho, u))
}

/// Rescale a population in the physical frame (`src_force` → `dst_force`).
///
/// For BGK (`factor_even == factor_odd`), writes `f + (factor - 1)*(f - eq)`
/// so `factor == 1` with matching forces is bitwise the identity. For TRT,
/// rescales symmetric (even) and antisymmetric (odd) non-equilibrium parts by
/// their respective `τ·dt` ratios.
fn rescale(
    f: &[f64; Q27],
    factor_even: f64,
    factor_odd: f64,
    src_force: [f64; 3],
    dst_force: [f64; 3],
    form: Equilibrium27,
) -> Result<[f64; Q27], RefineError3> {
    let f_phys = to_physical(*f, src_force, form)?;
    let (rho, u) = raw_or_forced_moments(&f_phys, [0.0; 3])?;
    let eq = equilibrium27(rho, u, form);
    let scaled = if (factor_even - factor_odd).abs() == 0.0 {
        let fm1 = factor_even - 1.0;
        core::array::from_fn(|q| fm1.mul_add(f_phys[q] - eq[q], f_phys[q]))
    } else {
        let fe_m1 = factor_even - 1.0;
        let fo_m1 = factor_odd - 1.0;
        let mut out = [0.0_f64; Q27];
        out[0] = fe_m1.mul_add(f_phys[0] - eq[0], f_phys[0]);
        for q in (1..Q27).step_by(2) {
            let opp = OPP27[q];
            let neq_q = f_phys[q] - eq[q];
            let neq_o = f_phys[opp] - eq[opp];
            let even = 0.5 * (neq_q + neq_o);
            let odd = 0.5 * (neq_q - neq_o);
            let delta_even = fe_m1 * even;
            let delta_odd = fo_m1 * odd;
            out[q] = f_phys[q] + delta_even + delta_odd;
            out[opp] = f_phys[opp] + delta_even - delta_odd;
        }
        out
    };
    to_stored(scaled, dst_force, form)
}

impl RefinedGrid3 {
    /// Construct a 2-level 1:2 refined D3Q27 grid at coarse relaxation time
    /// `tau_c`, collision `model` (`Bgk` or `Trt`), coarse lattice force
    /// density `force_c`, and Mach envelope `maximum_mach`.
    ///
    /// Both levels start at rest unit-density equilibrium (in their respective
    /// half-force frames). Call [`Self::seed`] to prescribe an initial field.
    pub fn new(
        spec: &RefinementSpec,
        tau_c: f64,
        model: CollisionModel27,
        force_c: [f64; 3],
        maximum_mach: f64,
    ) -> Result<Self, RefineError3> {
        Self::new_impl(spec, tau_c, model, force_c, maximum_mach, false)
    }

    /// Crate-private constructor admitting `YBoundary::Open` faces ONLY when
    /// wrapped by [`crate::sponge3::TransparentOpenGrid3`] with validated
    /// 3-D absorbing layers covering every open face.
    pub(crate) fn new_with_treated_open(
        spec: &RefinementSpec,
        tau_c: f64,
        model: CollisionModel27,
        force_c: [f64; 3],
        maximum_mach: f64,
    ) -> Result<Self, RefineError3> {
        Self::new_impl(spec, tau_c, model, force_c, maximum_mach, true)
    }

    fn new_impl(
        spec: &RefinementSpec,
        tau_c: f64,
        model: CollisionModel27,
        force_c: [f64; 3],
        maximum_mach: f64,
        allow_open: bool,
    ) -> Result<Self, RefineError3> {
        if spec.ratio != REFINE_RATIO {
            return Err(RefineError3::Ratio {
                requested: spec.ratio,
            });
        }
        let [nx, ny, nz] = spec.base.dims;
        if nx == 0 || ny == 0 || nz == 0 || nx % TILE3 != 0 || ny % TILE3 != 0 || nz % TILE3 != 0 {
            return Err(RefineError3::Dims { nx, ny, nz });
        }
        if force_c.iter().any(|v| !v.is_finite()) {
            return Err(RefineError3::NonFinite);
        }

        CollisionConfig27 {
            model,
            maximum_mach,
        }
        .validate()
        .map_err(|source| RefineError3::Cell { source })?;

        let refined_model = match model {
            CollisionModel27::Bgk { tau, equilibrium } => {
                if (tau - tau_c).abs() > 0.0 {
                    return Err(RefineError3::Cell {
                        source: CollisionError27::Tau { tau },
                    });
                }
                let tau_f = 2.0_f64.mul_add(tau_c, -0.5);
                RefinedModel::Bgk {
                    tau_c,
                    tau_f,
                    form: equilibrium,
                }
            }
            CollisionModel27::Trt {
                tau,
                magic,
                equilibrium,
            } => {
                if (tau - tau_c).abs() > 0.0 {
                    return Err(RefineError3::Cell {
                        source: CollisionError27::Tau { tau },
                    });
                }
                let tau_f = 2.0_f64.mul_add(tau_c, -0.5);
                let tau_odd_c = 0.5 + magic / (tau_c - 0.5);
                let tau_odd_f = 0.5 + magic / (tau_f - 0.5);
                let fine_cfg = CollisionConfig27 {
                    model: CollisionModel27::Trt {
                        tau: tau_f,
                        magic,
                        equilibrium,
                    },
                    maximum_mach,
                };
                fine_cfg
                    .validate()
                    .map_err(|source| RefineError3::Cell { source })?;
                RefinedModel::Trt {
                    tau_c,
                    tau_f,
                    tau_odd_c,
                    tau_odd_f,
                    magic,
                    form: equilibrium,
                }
            }
            CollisionModel27::CentralMoment { .. } | CollisionModel27::Cumulant { .. } => {
                return Err(RefineError3::UnsupportedModelForRefinement);
            }
        };

        if !allow_open {
            if spec.base.y_low == YBoundary::Open {
                return Err(RefineError3::OpenFaceUntreated { face: Face::YLow });
            }
            if spec.base.y_high == YBoundary::Open {
                return Err(RefineError3::OpenFaceUntreated { face: Face::YHigh });
            }
        }

        let mut sorted: Vec<(usize, RefineBlock)> =
            spec.blocks.iter().copied().enumerate().collect();
        sorted.sort_by_key(|(_, b)| b.y0);
        for &(_, b) in &sorted {
            if b.y0 == 0 || b.y1 >= ny || b.y0 >= b.y1 || b.y0 % TILE3 != 0 || b.y1 % TILE3 != 0 {
                return Err(RefineError3::Slab {
                    y0: b.y0,
                    y1: b.y1,
                    ny,
                });
            }
        }
        for w in sorted.windows(2) {
            if w[1].1.y0 <= w[0].1.y1 {
                return Err(RefineError3::SlabOverlap {
                    a: w[0].0,
                    b: w[1].0,
                });
            }
        }

        let form = refined_model.form();
        let force_f = force_c.map(|f| 0.5 * f);
        let rest_c = to_stored(equilibrium27(1.0, [0.0; 3], form), force_c, form)?;
        let rest_f = to_stored(equilibrium27(1.0, [0.0; 3], form), force_f, form)?;
        macroscopic27(&rest_c, force_c, maximum_mach)
            .map_err(|source| RefineError3::Cell { source })?;
        macroscopic27(&rest_f, force_f, maximum_mach)
            .map_err(|source| RefineError3::Cell { source })?;

        let coarse_len = nx * ny * nz;
        let coarse = vec![rest_c; coarse_len];
        let coarse_post = vec![[0.0_f64; Q27]; coarse_len];
        let coarse_next = vec![[0.0_f64; Q27]; coarse_len];

        let mut slabs = Vec::with_capacity(sorted.len());
        for &(_, b) in &sorted {
            let bx = nx * 2;
            let byrows = (b.y1 - b.y0) * 2;
            let bz = nz * 2;
            let block = Block::new([bx, byrows, bz], rest_f);
            let f_len = block.f.len();
            let ring_len = bx * bz;
            let coarse_face_len = nx * nz;
            slabs.push(SlabState {
                y0: b.y0,
                y1: b.y1,
                block,
                fine_post: vec![[0.0_f64; Q27]; f_len],
                fine_mid: vec![rest_f; f_len],
                fine_next: vec![rest_f; f_len],
                g_lo_t: vec![rest_f; ring_len],
                g_hi_t: vec![rest_f; ring_len],
                g_lo_half: vec![rest_f; ring_len],
                g_hi_half: vec![rest_f; ring_len],
                ghost_mid_lo: vec![rest_c; coarse_face_len],
                ghost_mid_hi: vec![rest_c; coarse_face_len],
                yblend_buf: vec![rest_c; coarse_face_len],
                reflux_lo: vec![[0.0_f64; Q27]; coarse_face_len],
                reflux_hi: vec![[0.0_f64; Q27]; coarse_face_len],
            });
        }

        Ok(Self {
            base: spec.base,
            coarse,
            coarse_post,
            coarse_next,
            slabs,
            model: refined_model,
            maximum_mach,
            force_c,
            completed_coarse_steps: 0,
        })
    }

    /// Coarse domain dimensions `[nx, ny, nz]`.
    #[must_use]
    pub fn coarse_dims(&self) -> [usize; 3] {
        self.base.dims
    }

    /// Number of completed coarse steps.
    #[must_use]
    pub fn completed_coarse_steps(&self) -> u64 {
        self.completed_coarse_steps
    }

    /// Coarse shear relaxation time `τ_c`.
    #[must_use]
    pub fn tau_coarse(&self) -> f64 {
        self.model.tau_c()
    }

    /// Fine shear relaxation time `τ_f = 2τ_c − ½`.
    #[must_use]
    pub fn tau_fine(&self) -> f64 {
        self.model.tau_f()
    }

    /// Coarse lattice kinematic viscosity `ν_c = (τ_c − ½) / 3`.
    #[must_use]
    pub fn viscosity_coarse(&self) -> f64 {
        CS2_27 * (self.model.tau_c() - 0.5)
    }

    /// Fine lattice kinematic viscosity `ν_f = (τ_f − ½) / 3 = 2ν_c`.
    #[must_use]
    pub fn viscosity_fine(&self) -> f64 {
        CS2_27 * (self.model.tau_f() - 0.5)
    }

    /// Number of fine slabs.
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Coarse y-range `[y0, y1)` covered by slab `s`.
    #[must_use]
    pub fn slab_y_range(&self, s: usize) -> [usize; 2] {
        [self.slabs[s].y0, self.slabs[s].y1]
    }

    /// Interior fine cell dimensions `[bx, byrows, bz]` of slab `s`.
    #[must_use]
    pub fn slab_dims(&self, s: usize) -> [usize; 3] {
        self.slabs[s].block.dims
    }

    /// Read-only view of coarse populations in x-fastest order.
    #[must_use]
    pub fn coarse_populations(&self) -> &[[f64; Q27]] {
        &self.coarse
    }

    #[must_use]
    pub(crate) fn base_spec(&self) -> BaseSpec {
        self.base
    }

    #[must_use]
    pub(crate) fn force_coarse(&self) -> [f64; 3] {
        self.force_c
    }

    #[must_use]
    pub(crate) fn equilibrium_form(&self) -> Equilibrium27 {
        self.model.form()
    }

    #[must_use]
    pub(crate) fn maximum_mach(&self) -> f64 {
        self.maximum_mach
    }

    /// Replace coarse populations atomically after external validated sponge
    /// filtering (crate-private; callers must verify positivity/Mach and
    /// non-overlap with fine slabs before swapping).
    pub(crate) fn replace_coarse_populations(&mut self, next: Vec<[f64; Q27]>) {
        debug_assert_eq!(next.len(), self.coarse.len());
        self.coarse = next;
    }

    #[inline]
    fn cidx(&self, x: usize, y: usize, z: usize) -> usize {
        let [nx, ny, _] = self.base.dims;
        (z * ny + y) * nx + x
    }

    #[inline]
    fn covered(&self, y: usize) -> bool {
        self.slabs.iter().any(|s| y >= s.y0 && y < s.y1)
    }

    #[inline]
    fn fine_force(&self) -> [f64; 3] {
        self.force_c.map(|f| 0.5 * f)
    }

    /// Seed both coarse and fine grids from one physical field
    /// `field(pos) -> (u, rho)` where `pos` is in coarse lattice units.
    ///
    /// Failure-atomic: if any cell violates positivity or the Mach envelope,
    /// the previously stored state is untouched.
    pub fn seed(
        &mut self,
        field: impl Fn([f64; 3]) -> ([f64; 3], f64),
    ) -> Result<(), RefineError3> {
        let [nx, ny, nz] = self.base.dims;
        let form = self.model.form();
        let force_c = self.force_c;
        let force_f = self.fine_force();
        let max_mach = self.maximum_mach;

        let mut next_coarse = vec![[0.0_f64; Q27]; self.coarse.len()];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let (u, rho) = field([x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5]);
                    admit(rho, u, max_mach)?;
                    let pop = to_stored(equilibrium27(rho, u, form), force_c, form)?;
                    macroscopic27(&pop, force_c, max_mach)
                        .map_err(|source| RefineError3::Cell { source })?;
                    next_coarse[self.cidx(x, y, z)] = pop;
                }
            }
        }

        let mut next_slabs: Vec<Vec<[f64; Q27]>> = Vec::with_capacity(self.slabs.len());
        for s in &self.slabs {
            let [bx, byrows, bz] = s.block.dims;
            let mut buf = s.block.f.clone();
            for z in 0..bz {
                for yi in 0..byrows {
                    for x in 0..bx {
                        let pos = [
                            (x as f64 + 0.5) / 2.0,
                            s.y0 as f64 + (yi as f64 + 0.5) / 2.0,
                            (z as f64 + 0.5) / 2.0,
                        ];
                        let (u, rho) = field(pos);
                        admit(rho, u, max_mach)?;
                        let pop = to_stored(equilibrium27(rho, u, form), force_f, form)?;
                        macroscopic27(&pop, force_f, max_mach)
                            .map_err(|source| RefineError3::Cell { source })?;
                        buf[s.block.interior(x, yi, z)] = pop;
                    }
                }
            }
            next_slabs.push(buf);
        }

        self.coarse = next_coarse;
        for (s, buf) in self.slabs.iter_mut().zip(next_slabs) {
            s.block.f = buf;
        }
        Ok(())
    }

    /// Macroscopic `(ρ, u)` of a coarse cell (including coarse half-force).
    pub fn coarse_macroscopic(
        &self,
        x: usize,
        y: usize,
        z: usize,
    ) -> Result<(f64, [f64; 3]), RefineError3> {
        macroscopic27(
            &self.coarse[self.cidx(x, y, z)],
            self.force_c,
            self.maximum_mach,
        )
        .map_err(|source| RefineError3::Cell { source })
    }

    /// Macroscopic `(ρ, u)` of an interior fine cell of slab `s`.
    pub fn fine_macroscopic(
        &self,
        s: usize,
        x: usize,
        yi: usize,
        z: usize,
    ) -> Result<(f64, [f64; 3]), RefineError3> {
        let blk = &self.slabs[s].block;
        macroscopic27(
            &blk.f[blk.interior(x, yi, z)],
            self.fine_force(),
            self.maximum_mach,
        )
        .map_err(|source| RefineError3::Cell { source })
    }

    /// Represented-volume integral of mass and momentum (`8×` non-covered
    /// coarse cells + `1×` fine interior cells), including native half-forces.
    #[must_use]
    pub fn integral_mass_momentum(&self) -> (f64, [f64; 3]) {
        let [nx, ny, nz] = self.base.dims;
        let force_c = self.force_c;
        let force_f = self.fine_force();
        let mut mass = 0.0_f64;
        let mut mom = [0.0_f64; 3];
        for z in 0..nz {
            for y in 0..ny {
                if self.covered(y) {
                    continue;
                }
                for x in 0..nx {
                    accumulate(
                        &self.coarse[self.cidx(x, y, z)],
                        force_c,
                        8.0,
                        &mut mass,
                        &mut mom,
                    );
                }
            }
        }
        for s in &self.slabs {
            let [bx, byrows, bz] = s.block.dims;
            for z in 0..bz {
                for yi in 0..byrows {
                    for x in 0..bx {
                        accumulate(
                            &s.block.f[s.block.interior(x, yi, z)],
                            force_f,
                            1.0,
                            &mut mass,
                            &mut mom,
                        );
                    }
                }
            }
        }
        (mass, mom)
    }

    /// Exact represented state bits in a canonical x-fastest order (coarse
    /// grid followed by each slab's interior cells).
    #[must_use]
    pub fn state_bits(&self) -> Vec<u64> {
        let [nx, ny, nz] = self.base.dims;
        let mut out = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    for v in self.coarse[self.cidx(x, y, z)] {
                        out.push(v.to_bits());
                    }
                }
            }
        }
        for s in &self.slabs {
            let [bx, byrows, bz] = s.block.dims;
            for z in 0..bz {
                for yi in 0..byrows {
                    for x in 0..bx {
                        for v in s.block.f[s.block.interior(x, yi, z)] {
                            out.push(v.to_bits());
                        }
                    }
                }
            }
        }
        out
    }

    /// Advance one coarse step (two fine substeps + full Dupuis–Chopard
    /// rescaling + exact 3-D directional collinear reflux + restriction).
    ///
    /// `runner` is accepted for API stability; traversal and arithmetic order
    /// are fixed and deterministic regardless of worker count.
    pub fn step_coarse<R: KernelRunner>(
        &mut self,
        runner: &R,
    ) -> Result<InterfaceLedger, RefineError3> {
        let gate = CancelGate::new();
        self.step_coarse_cancellable(runner, &gate)
    }

    /// Cancellation-aware counterpart to [`Self::step_coarse`].
    ///
    /// If `gate.is_requested()` fires at any checkpoint, returns
    /// `Err(RefineError3::Cancelled)` with published state and step count
    /// completely unchanged.
    pub fn step_coarse_cancellable<R: KernelRunner>(
        &mut self,
        runner: &R,
        gate: &CancelGate,
    ) -> Result<InterfaceLedger, RefineError3> {
        self.step_coarse_cancellable_with_post_pass(runner, gate, |_, _, _| Ok(()))
    }

    /// Crate-private transactional step invoking `post_pass` on the staged
    /// post-stream `coarse_next` buffer BEFORE atomic publication so outer
    /// absorbing or exact-characteristic boundaries never expose partial state
    /// on refusal or cancellation.
    pub(crate) fn step_coarse_cancellable_with_post_pass<R: KernelRunner, E>(
        &mut self,
        _runner: &R,
        gate: &CancelGate,
        post_pass: impl FnOnce(&mut [[f64; Q27]], [usize; 3], [f64; 3]) -> Result<(), E>,
    ) -> Result<InterfaceLedger, E>
    where
        E: From<RefineError3>,
    {
        if gate.is_requested() {
            return Err(RefineError3::Cancelled.into());
        }
        let (mass_before, momentum_before) = self.integral_mass_momentum();

        let [nx, ny, nz] = self.base.dims;
        let form = self.model.form();
        let force_c = self.force_c;
        let force_f = self.fine_force();
        let (pf_even, pf_odd) = self.model.prolong_factors();
        let (rf_even, rf_odd) = self.model.restrict_factors();
        let coarse_cfg = self.model.coarse_config(self.maximum_mach);
        let fine_cfg = self.model.fine_config(self.maximum_mach);

        // 1. Prolong fine ghosts at time t from current coarse state.
        for s in 0..self.slabs.len() {
            if gate.is_requested() {
                return Err(RefineError3::Cancelled.into());
            }
            let (y0, y1) = (self.slabs[s].y0, self.slabs[s].y1);
            let slab = &mut self.slabs[s];
            prolong_ring_from_slices(
                &self.coarse,
                &self.coarse,
                [nx, ny, nz],
                y0 - 1,
                y0,
                pf_even,
                pf_odd,
                force_c,
                force_f,
                form,
                &mut slab.yblend_buf,
                &mut slab.g_lo_t,
            )?;
            prolong_ring_from_slices(
                &self.coarse,
                &self.coarse,
                [nx, ny, nz],
                y1,
                y1 - 1,
                pf_even,
                pf_odd,
                force_c,
                force_f,
                form,
                &mut slab.yblend_buf,
                &mut slab.g_hi_t,
            )?;
        }

        // 2. Coarse collision into `coarse_post` (read-only on `self.coarse`).
        for (i, &cell) in self.coarse.iter().enumerate() {
            if i % 64 == 0 && gate.is_requested() {
                return Err(RefineError3::Cancelled.into());
            }
            self.coarse_post[i] = collide_cell27(cell, coarse_cfg, force_c)
                .map_err(|source| RefineError3::Cell { source })?;
        }

        // 3. Record coarse interface exchange into each slab's reflux buffers.
        for slab in &mut self.slabs {
            record_coarse_exchange(
                &self.coarse_post,
                [nx, ny, nz],
                slab.y0,
                slab.y1,
                &mut slab.reflux_lo,
                &mut slab.reflux_hi,
            );
        }

        // 4. Coarse pull-stream into `coarse_next` (still leaves `self.coarse` intact).
        stream_coarse(
            &self.coarse_post,
            &mut self.coarse_next,
            self.base,
            gate,
        )?;

        // Restore coarse ghost rows (`y0`, `y1 - 1`) in `coarse_next` from `self.coarse`
        // so phantom streaming inside covered rows does not leak before restriction.
        for slab in &self.slabs {
            for &row in &[slab.y0, slab.y1 - 1] {
                for zc in 0..nz {
                    for xc in 0..nx {
                        let ci = (zc * ny + row) * nx + xc;
                        self.coarse_next[ci] = self.coarse[ci];
                    }
                }
            }
        }

        // 5. Advance each fine slab across two half-steps with exact reflux.
        for s in 0..self.slabs.len() {
            if gate.is_requested() {
                return Err(RefineError3::Cancelled.into());
            }
            let slab = &mut self.slabs[s];
            let [bx, byrows, bz] = slab.block.dims;
            let (y0, y1) = (slab.y0, slab.y1);

            // Fine substep 1 (t → t + ½) using `g_lo_t` / `g_hi_t`.
            collide_fine_with_ghosts(
                &slab.block.f,
                &slab.g_lo_t,
                &slab.g_hi_t,
                [bx, byrows, bz],
                fine_cfg,
                force_f,
                &mut slab.fine_post,
                gate,
            )?;
            record_fine_exchange(
                &slab.fine_post,
                [bx, byrows, bz],
                [nx, nz],
                &mut slab.reflux_lo,
                &mut slab.reflux_hi,
            );
            stream_fine_interior(
                &slab.fine_post,
                &mut slab.fine_mid,
                [bx, byrows, bz],
                gate,
            )?;

            // Build lag-free t + ½ fine ghosts:
            // - coarse owned rows = midpoint(coarse(t), coarse_next(t + 1)) in physical frame;
            // - coarse ghost row = restriction of `fine_mid` at t + ½.
            restrict_face_from_buf(
                &slab.fine_mid,
                [bx, byrows, bz],
                [nx, nz],
                [0, 1],
                rf_even,
                rf_odd,
                force_f,
                force_c,
                form,
                &mut slab.ghost_mid_lo,
            )?;
            restrict_face_from_buf(
                &slab.fine_mid,
                [bx, byrows, bz],
                [nx, nz],
                [byrows - 2, byrows - 1],
                rf_even,
                rf_odd,
                force_f,
                force_c,
                form,
                &mut slab.ghost_mid_hi,
            )?;
            prolong_midpoint_ring(
                &self.coarse,
                &self.coarse_next,
                &slab.ghost_mid_lo,
                [nx, ny, nz],
                y0 - 1,
                y0,
                pf_even,
                pf_odd,
                force_c,
                force_f,
                form,
                &mut slab.yblend_buf,
                &mut slab.g_lo_half,
            )?;
            prolong_midpoint_ring(
                &self.coarse,
                &self.coarse_next,
                &slab.ghost_mid_hi,
                [nx, ny, nz],
                y1,
                y1 - 1,
                pf_even,
                pf_odd,
                force_c,
                force_f,
                form,
                &mut slab.yblend_buf,
                &mut slab.g_hi_half,
            )?;

            // Fine substep 2 (t + ½ → t + 1) using `g_lo_half` / `g_hi_half`.
            collide_fine_with_ghosts(
                &slab.fine_mid,
                &slab.g_lo_half,
                &slab.g_hi_half,
                [bx, byrows, bz],
                fine_cfg,
                force_f,
                &mut slab.fine_post,
                gate,
            )?;
            record_fine_exchange(
                &slab.fine_post,
                [bx, byrows, bz],
                [nx, nz],
                &mut slab.reflux_lo,
                &mut slab.reflux_hi,
            );
            stream_fine_interior(
                &slab.fine_post,
                &mut slab.fine_next,
                [bx, byrows, bz],
                gate,
            )?;

            // 6. Apply exact directional reflux to coarse owned interface rows
            //    in `coarse_next`, and validate resulting coarse interface cells.
            for zc in 0..nz {
                for xc in 0..nx {
                    let face_idx = zc * nx + xc;
                    let lo_ci = (zc * ny + (y0 - 1)) * nx + xc;
                    for q in 0..Q27 {
                        self.coarse_next[lo_ci][q] += slab.reflux_lo[face_idx][q];
                    }
                    macroscopic27(&self.coarse_next[lo_ci], force_c, self.maximum_mach)
                        .map_err(|source| RefineError3::Cell { source })?;

                    let hi_ci = (zc * ny + y1) * nx + xc;
                    for q in 0..Q27 {
                        self.coarse_next[hi_ci][q] += slab.reflux_hi[face_idx][q];
                    }
                    macroscopic27(&self.coarse_next[hi_ci], force_c, self.maximum_mach)
                        .map_err(|source| RefineError3::Cell { source })?;
                }
            }

            // 7. Restrict t + 1 fine interior boundary rows into coarse ghost
            //    rows `y0` and `y1 - 1` of `coarse_next`.
            restrict_into_coarse_row(
                &slab.fine_next,
                [bx, byrows, bz],
                [nx, ny, nz],
                [0, 1],
                y0,
                rf_even,
                rf_odd,
                force_f,
                force_c,
                form,
                &mut self.coarse_next,
            )?;
            restrict_into_coarse_row(
                &slab.fine_next,
                [bx, byrows, bz],
                [nx, ny, nz],
                [byrows - 2, byrows - 1],
                y1 - 1,
                rf_even,
                rf_odd,
                force_f,
                force_c,
                form,
                &mut self.coarse_next,
            )?;
        }

        // 7b. Optional transactional outer boundary pass on staged `coarse_next`.
        post_pass(&mut self.coarse_next, self.base.dims, force_c)?;

        if gate.is_requested() {
            return Err(RefineError3::Cancelled.into());
        }

        // 8. Atomic publication: commit coarse and all slabs together.
        core::mem::swap(&mut self.coarse, &mut self.coarse_next);
        for slab in &mut self.slabs {
            core::mem::swap(&mut slab.block.f, &mut slab.fine_next);
        }
        self.completed_coarse_steps = self
            .completed_coarse_steps
            .checked_add(1)
            .ok_or(RefineError3::NonFinite)?;

        let (mass_after, momentum_after) = self.integral_mass_momentum();
        Ok(InterfaceLedger {
            mass_before,
            mass_after,
            momentum_before,
            momentum_after,
        })
    }
}

/// 4-point periodic cubic Lagrange evaluation at `+0.25` from `p0` toward `p1`
/// over stencil `{-1, 0, +1, +2}`, written in delta form so any uniform state
/// is preserved bitwise identically (`0` ULPs).
#[inline]
fn cubic_quarter_delta(pm1: f64, p0: f64, p1: f64, p2: f64) -> f64 {
    p0 + (35.0 * (p1 - p0) - 7.0 * (pm1 - p0) - 5.0 * (p2 - p0)) * (1.0 / 128.0)
}

/// Evaluate 2-D periodic cubic Lagrange interpolation on the pre-blended
/// coarse face plane `yblend_buf[nx * nz]` and rescale into the fine ghost ring.
#[allow(clippy::too_many_arguments)]
fn prolong_cubic_xz_from_yblend(
    yblend_buf: &[[f64; Q27]],
    nx: usize,
    nz: usize,
    factor_even: f64,
    factor_odd: f64,
    force_f: [f64; 3],
    form: Equilibrium27,
    out: &mut [[f64; Q27]],
) -> Result<(), RefineError3> {
    let bx = nx * 2;
    let bz = nz * 2;
    for zf in 0..bz {
        let zc = zf / 2;
        let zs: isize = if zf % 2 == 0 { -1 } else { 1 };
        let z_idx = [
            wrap_shift(zc, (-zs) as i32, nz),
            zc,
            wrap_shift(zc, zs as i32, nz),
            wrap_shift(zc, (2 * zs) as i32, nz),
        ];
        for xf in 0..bx {
            let xc = xf / 2;
            let xs: isize = if xf % 2 == 0 { -1 } else { 1 };
            let x_idx = [
                wrap_shift(xc, (-xs) as i32, nx),
                xc,
                wrap_shift(xc, xs as i32, nx),
                wrap_shift(xc, (2 * xs) as i32, nx),
            ];
            let mut z_vals = [[0.0_f64; Q27]; 4];
            for (zi, &cz) in z_idx.iter().enumerate() {
                let row = cz * nx;
                let p_m1 = &yblend_buf[row + x_idx[0]];
                let p_0 = &yblend_buf[row + x_idx[1]];
                let p_1 = &yblend_buf[row + x_idx[2]];
                let p_2 = &yblend_buf[row + x_idx[3]];
                for q in 0..Q27 {
                    z_vals[zi][q] = cubic_quarter_delta(p_m1[q], p_0[q], p_1[q], p_2[q]);
                }
            }
            let raw = core::array::from_fn(|q| {
                cubic_quarter_delta(z_vals[0][q], z_vals[1][q], z_vals[2][q], z_vals[3][q])
            });
            out[zf * bx + xf] = rescale(&raw, factor_even, factor_odd, [0.0; 3], force_f, form)?;
        }
    }
    Ok(())
}

/// Prolong coarse fluid+ghost rows into a fine interface ghost ring `[bx * bz]`
/// using 3-point quadratic Lagrange in `y` (`row_out2`, `row_fluid`, `row_ghost`,
/// preserving uniform states bitwise and parabolic Poiseuille profiles exactly)
/// and 4-point periodic cubic Lagrange in `(x, z)`.
#[allow(clippy::too_many_arguments)]
fn prolong_ring_from_slices(
    coarse_fluid: &[[f64; Q27]],
    coarse_ghost: &[[f64; Q27]],
    dims: [usize; 3],
    row_fluid: usize,
    row_ghost: usize,
    factor_even: f64,
    factor_odd: f64,
    force_c: [f64; 3],
    force_f: [f64; 3],
    form: Equilibrium27,
    yblend_buf: &mut [[f64; Q27]],
    out: &mut [[f64; Q27]],
) -> Result<(), RefineError3> {
    let [nx, ny, nz] = dims;
    let row_out2 = if row_ghost > row_fluid {
        row_fluid - 1
    } else {
        row_fluid + 1
    };
    for cz in 0..nz {
        for cx in 0..nx {
            let a_out = to_physical(coarse_fluid[(cz * ny + row_out2) * nx + cx], force_c, form)?;
            let a = to_physical(coarse_fluid[(cz * ny + row_fluid) * nx + cx], force_c, form)?;
            let b = to_physical(coarse_ghost[(cz * ny + row_ghost) * nx + cx], force_c, form)?;
            yblend_buf[cz * nx + cx] = core::array::from_fn(|q| {
                a[q] + (5.0 * (b[q] - a[q]) - 3.0 * (a_out[q] - a[q])) * (1.0 / 32.0)
            });
        }
    }
    prolong_cubic_xz_from_yblend(
        yblend_buf,
        nx,
        nz,
        factor_even,
        factor_odd,
        force_f,
        form,
        out,
    )
}

/// Prolong lag-free `t + ½` fine ghost ring using midpoint coarse fluid cells
/// (`0.5*(coarse_t + coarse_t1)`) on `row_out2` and `row_fluid` together with
/// the freshly restricted `t + ½` ghost face.
#[allow(clippy::too_many_arguments)]
fn prolong_midpoint_ring(
    coarse_t: &[[f64; Q27]],
    coarse_t1: &[[f64; Q27]],
    ghost_mid: &[[f64; Q27]],
    dims: [usize; 3],
    row_fluid: usize,
    row_ghost: usize,
    factor_even: f64,
    factor_odd: f64,
    force_c: [f64; 3],
    force_f: [f64; 3],
    form: Equilibrium27,
    yblend_buf: &mut [[f64; Q27]],
    out: &mut [[f64; Q27]],
) -> Result<(), RefineError3> {
    let [nx, ny, nz] = dims;
    let row_out2 = if row_ghost > row_fluid {
        row_fluid - 1
    } else {
        row_fluid + 1
    };
    for cz in 0..nz {
        for cx in 0..nx {
            let ci_out = (cz * ny + row_out2) * nx + cx;
            let o0 = to_physical(coarse_t[ci_out], force_c, form)?;
            let o1 = to_physical(coarse_t1[ci_out], force_c, form)?;
            let ci = (cz * ny + row_fluid) * nx + cx;
            let a0 = to_physical(coarse_t[ci], force_c, form)?;
            let a1 = to_physical(coarse_t1[ci], force_c, form)?;
            let b = to_physical(ghost_mid[cz * nx + cx], force_c, form)?;
            yblend_buf[cz * nx + cx] = core::array::from_fn(|q| {
                let a_out = f64::midpoint(o0[q], o1[q]);
                let a = f64::midpoint(a0[q], a1[q]);
                a + (5.0 * (b[q] - a) - 3.0 * (a_out - a)) * (1.0 / 32.0)
            });
        }
    }
    prolong_cubic_xz_from_yblend(
        yblend_buf,
        nx,
        nz,
        factor_even,
        factor_odd,
        force_f,
        form,
        out,
    )
}

/// Restrict two adjacent fine interior rows (`fine_rows = [yi0, yi1]`) into a
/// flat `[nx * nz]` coarse ghost face buffer.
#[allow(clippy::too_many_arguments)]
fn restrict_face_from_buf(
    fine_buf: &[[f64; Q27]],
    fine_dims: [usize; 3],
    coarse_xz: [usize; 2],
    fine_rows: [usize; 2],
    factor_even: f64,
    factor_odd: f64,
    force_f: [f64; 3],
    force_c: [f64; 3],
    form: Equilibrium27,
    out: &mut [[f64; Q27]],
) -> Result<(), RefineError3> {
    let [bx, byrows, _bz] = fine_dims;
    let [nx, nz] = coarse_xz;
    let stride_y = byrows + 2;
    for zc in 0..nz {
        for xc in 0..nx {
            let mut cells = [[0.0_f64; Q27]; 8];
            let mut k = 0;
            for &fy in &fine_rows {
                let by = fy + 1;
                for dz in 0..2 {
                    let zf = 2 * zc + dz;
                    for dx in 0..2 {
                        let xf = 2 * xc + dx;
                        let fi = (zf * stride_y + by) * bx + xf;
                        cells[k] = rescale(
                            &fine_buf[fi],
                            factor_even,
                            factor_odd,
                            force_f,
                            [0.0; 3],
                            form,
                        )?;
                        k += 1;
                    }
                }
            }
            let avg_phys = core::array::from_fn(|q| {
                let m0 = f64::midpoint(cells[0][q], cells[1][q]);
                let m1 = f64::midpoint(cells[2][q], cells[3][q]);
                let m2 = f64::midpoint(cells[4][q], cells[5][q]);
                let m3 = f64::midpoint(cells[6][q], cells[7][q]);
                f64::midpoint(f64::midpoint(m0, m1), f64::midpoint(m2, m3))
            });
            out[zc * nx + xc] = to_stored(avg_phys, force_c, form)?;
        }
    }
    Ok(())
}

/// Restrict two adjacent fine interior rows directly into a coarse grid row.
#[allow(clippy::too_many_arguments)]
fn restrict_into_coarse_row(
    fine_buf: &[[f64; Q27]],
    fine_dims: [usize; 3],
    coarse_dims: [usize; 3],
    fine_rows: [usize; 2],
    coarse_row: usize,
    factor_even: f64,
    factor_odd: f64,
    force_f: [f64; 3],
    force_c: [f64; 3],
    form: Equilibrium27,
    coarse_out: &mut [[f64; Q27]],
) -> Result<(), RefineError3> {
    let [bx, byrows, _bz] = fine_dims;
    let [nx, ny, nz] = coarse_dims;
    let stride_y = byrows + 2;
    for zc in 0..nz {
        for xc in 0..nx {
            let mut cells = [[0.0_f64; Q27]; 8];
            let mut k = 0;
            for &fy in &fine_rows {
                let by = fy + 1;
                for dz in 0..2 {
                    let zf = 2 * zc + dz;
                    for dx in 0..2 {
                        let xf = 2 * xc + dx;
                        let fi = (zf * stride_y + by) * bx + xf;
                        cells[k] = rescale(
                            &fine_buf[fi],
                            factor_even,
                            factor_odd,
                            force_f,
                            [0.0; 3],
                            form,
                        )?;
                        k += 1;
                    }
                }
            }
            let avg_phys = core::array::from_fn(|q| {
                let m0 = f64::midpoint(cells[0][q], cells[1][q]);
                let m1 = f64::midpoint(cells[2][q], cells[3][q]);
                let m2 = f64::midpoint(cells[4][q], cells[5][q]);
                let m3 = f64::midpoint(cells[6][q], cells[7][q]);
                f64::midpoint(f64::midpoint(m0, m1), f64::midpoint(m2, m3))
            });
            coarse_out[(zc * ny + coarse_row) * nx + xc] = to_stored(avg_phys, force_c, form)?;
        }
    }
    Ok(())
}

/// Record the coarse step's predicted interface exchanges at `y0 - 1 ↔ y0`
/// (low) and `y1 - 1 ↔ y1` (high) so they can be replaced identically by the
/// two fine substeps' actual exchanges.
fn record_coarse_exchange(
    coarse_post: &[[f64; Q27]],
    dims: [usize; 3],
    y0: usize,
    y1: usize,
    reflux_lo: &mut [[f64; Q27]],
    reflux_hi: &mut [[f64; Q27]],
) {
    let [nx, ny, nz] = dims;
    let cidx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    for zc in 0..nz {
        for xc in 0..nx {
            let fi = zc * nx + xc;
            let mut lo = [0.0_f64; Q27];
            let mut hi = [0.0_f64; Q27];
            let own_lo = cidx(xc, y0 - 1, zc);
            let own_hi = cidx(xc, y1, zc);
            for q in 0..Q27 {
                let [ex, ey, ez] = E27[q];
                if ey > 0 {
                    // Low interface: leaves coarse owned (y0 - 1) toward covered y0.
                    lo[q] = coarse_post[own_lo][q];
                    // High interface: enters coarse owned (y1) from coarse ghost (y1 - 1).
                    let sx = wrap(xc, ex, nx);
                    let sz = wrap(zc, ez, nz);
                    hi[q] = -coarse_post[cidx(sx, y1 - 1, sz)][q];
                } else if ey < 0 {
                    // Low interface: enters coarse owned (y0 - 1) from coarse ghost (y0).
                    let sx = wrap(xc, ex, nx);
                    let sz = wrap(zc, ez, nz);
                    lo[q] = -coarse_post[cidx(sx, y0, sz)][q];
                    // High interface: leaves coarse owned (y1) toward covered (y1 - 1).
                    hi[q] = coarse_post[own_hi][q];
                }
            }
            reflux_lo[fi] = lo;
            reflux_hi[fi] = hi;
        }
    }
}

/// Accumulate one fine substep's actual interface exchanges (volume ratio `1/8`)
/// onto the adjacent coarse owned rows using collinear bilinear `(x, z)`
/// weights that preserve mass, linear momentum, and angular momentum lever arm.
fn record_fine_exchange(
    fine_post: &[[f64; Q27]],
    fine_dims: [usize; 3],
    coarse_xz: [usize; 2],
    reflux_lo: &mut [[f64; Q27]],
    reflux_hi: &mut [[f64; Q27]],
) {
    let [bx, byrows, bz] = fine_dims;
    let [nx, nz] = coarse_xz;
    let stride_y = byrows + 2;
    let fidx = |x: usize, by: usize, z: usize| (z * stride_y + by) * bx + x;

    for zf in 0..bz {
        let zc_base = zf / 2;
        let z_par = 2 * (zf % 2) as i32 - 1;
        for xf in 0..bx {
            let xc_base = xf / 2;
            let x_par = 2 * (xf % 2) as i32 - 1;
            for q in 0..Q27 {
                let [ex, ey, ez] = E27[q];
                if ey == 0 {
                    continue;
                }
                // Low interface: fine owned row `by = 1`, fine ghost `by = 0`.
                let v_lo = if ey > 0 {
                    let sxf = wrap(xf, ex, bx);
                    let szf = wrap(zf, ez, bz);
                    fine_post[fidx(sxf, 0, szf)][q]
                } else {
                    fine_post[fidx(xf, 1, zf)][q]
                };
                let delta_lo = -0.125 * f64::from(ey) * v_lo;
                let off_x_lo = x_par - 3 * ex * ey;
                let off_z_lo = z_par - 3 * ez * ey;
                scatter_collinear(
                    reflux_lo,
                    nx,
                    nz,
                    xc_base,
                    zc_base,
                    off_x_lo,
                    off_z_lo,
                    q,
                    delta_lo,
                );

                // High interface: fine owned row `by = byrows`, fine ghost `by = byrows + 1`.
                let v_hi = if ey < 0 {
                    let sxf = wrap(xf, ex, bx);
                    let szf = wrap(zf, ez, bz);
                    fine_post[fidx(sxf, byrows + 1, szf)][q]
                } else {
                    fine_post[fidx(xf, byrows, zf)][q]
                };
                let delta_hi = 0.125 * f64::from(ey) * v_hi;
                let off_x_hi = x_par + 3 * ex * ey;
                let off_z_hi = z_par + 3 * ez * ey;
                scatter_collinear(
                    reflux_hi,
                    nx,
                    nz,
                    xc_base,
                    zc_base,
                    off_x_hi,
                    off_z_hi,
                    q,
                    delta_hi,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scatter_collinear(
    reflux: &mut [[f64; Q27]],
    nx: usize,
    nz: usize,
    xc_base: usize,
    zc_base: usize,
    off_x: i32,
    off_z: i32,
    q: usize,
    delta: f64,
) {
    let x0 = wrap_shift(xc_base, off_x.div_euclid(4), nx);
    let x1 = (x0 + 1) % nx;
    let wx1 = 0.25 * f64::from(off_x.rem_euclid(4));
    let wx0 = 1.0 - wx1;

    let z0 = wrap_shift(zc_base, off_z.div_euclid(4), nz);
    let z1 = (z0 + 1) % nz;
    let wz1 = 0.25 * f64::from(off_z.rem_euclid(4));
    let wz0 = 1.0 - wz1;

    if wx0 != 0.0 && wz0 != 0.0 {
        reflux[z0 * nx + x0][q] += (wx0 * wz0) * delta;
    }
    if wx1 != 0.0 && wz0 != 0.0 {
        reflux[z0 * nx + x1][q] += (wx1 * wz0) * delta;
    }
    if wx0 != 0.0 && wz1 != 0.0 {
        reflux[z1 * nx + x0][q] += (wx0 * wz1) * delta;
    }
    if wx1 != 0.0 && wz1 != 0.0 {
        reflux[z1 * nx + x1][q] += (wx1 * wz1) * delta;
    }
}

/// Pull-stream coarse post-collision buffer into `coarse_next`.
fn stream_coarse(
    post: &[[f64; Q27]],
    next: &mut [[f64; Q27]],
    base: BaseSpec,
    gate: &CancelGate,
) -> Result<(), RefineError3> {
    let [nx, ny, nz] = base.dims;
    let cidx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut cell = 0usize;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if cell % 64 == 0 && gate.is_requested() {
                    return Err(RefineError3::Cancelled);
                }
                cell += 1;
                let ci = cidx(x, y, z);
                let mut out = [0.0_f64; Q27];
                for q in 0..Q27 {
                    let [ex, ey, ez] = E27[q];
                    let sx = wrap(x, ex, nx);
                    let sz = wrap(z, ez, nz);
                    let sy = y as isize - ey as isize;
                    out[q] = if sy >= 0 && (sy as usize) < ny {
                        post[cidx(sx, sy as usize, sz)][q]
                    } else {
                        let bc = if sy < 0 { base.y_low } else { base.y_high };
                        match bc {
                            YBoundary::Periodic => {
                                let wy = ((sy % ny as isize + ny as isize) % ny as isize) as usize;
                                post[cidx(sx, wy, sz)][q]
                            }
                            YBoundary::Wall => post[ci][OPP27[q]],
                            // Only reachable when constructed via `new_with_treated_open`
                            // under a validated `sponge3::TransparentOpenGrid3`:
                            // zero-gradient outflow lets attenuated acoustic energy
                            // exit smoothly without rigid bounce-back or wrap-around.
                            YBoundary::Open => {
                                let wy = if sy < 0 { 0 } else { ny - 1 };
                                post[cidx(sx, wy, sz)][q]
                            }
                        }
                    };
                }
                next[ci] = out;
            }
        }
    }
    Ok(())
}

/// Collide a fine block (reading interior cells from `fine_src` and interface
/// ghost rings directly from `g_lo` / `g_hi`) into `fine_post`.
#[allow(clippy::too_many_arguments)]
fn collide_fine_with_ghosts(
    fine_src: &[[f64; Q27]],
    g_lo: &[[f64; Q27]],
    g_hi: &[[f64; Q27]],
    fine_dims: [usize; 3],
    cfg: CollisionConfig27,
    force_f: [f64; 3],
    fine_post: &mut [[f64; Q27]],
    gate: &CancelGate,
) -> Result<(), RefineError3> {
    let [bx, byrows, bz] = fine_dims;
    let stride_y = byrows + 2;
    let mut cell = 0usize;
    for z in 0..bz {
        for by in 0..stride_y {
            for x in 0..bx {
                if cell % 64 == 0 && gate.is_requested() {
                    return Err(RefineError3::Cancelled);
                }
                cell += 1;
                let fi = (z * stride_y + by) * bx + x;
                let pop = if by == 0 {
                    g_lo[z * bx + x]
                } else if by == byrows + 1 {
                    g_hi[z * bx + x]
                } else {
                    fine_src[fi]
                };
                fine_post[fi] = collide_cell27(pop, cfg, force_f)
                    .map_err(|source| RefineError3::Cell { source })?;
            }
        }
    }
    Ok(())
}

/// Pull-stream fine interior cells (`by = 1..=byrows`) from `fine_post` into
/// `fine_dst`.
fn stream_fine_interior(
    fine_post: &[[f64; Q27]],
    fine_dst: &mut [[f64; Q27]],
    fine_dims: [usize; 3],
    gate: &CancelGate,
) -> Result<(), RefineError3> {
    let [bx, byrows, bz] = fine_dims;
    let stride_y = byrows + 2;
    let fidx = |x: usize, by: usize, z: usize| (z * stride_y + by) * bx + x;
    let mut cell = 0usize;
    for z in 0..bz {
        for yi in 0..byrows {
            let by = yi + 1;
            for x in 0..bx {
                if cell % 64 == 0 && gate.is_requested() {
                    return Err(RefineError3::Cancelled);
                }
                cell += 1;
                let dst = fidx(x, by, z);
                let mut out = [0.0_f64; Q27];
                for q in 0..Q27 {
                    let [ex, ey, ez] = E27[q];
                    let sx = wrap(x, ex, bx);
                    let sz = wrap(z, ez, bz);
                    let sy = (by as isize - ey as isize) as usize;
                    out[q] = fine_post[fidx(sx, sy, sz)][q];
                }
                fine_dst[dst] = out;
            }
        }
    }
    Ok(())
}

fn admit(rho: f64, u: [f64; 3], maximum_mach: f64) -> Result<(), RefineError3> {
    if !(rho.is_finite() && rho > 0.0) || u.iter().any(|v| !v.is_finite()) {
        return Err(RefineError3::NonFinite);
    }
    let mach = (u.iter().map(|v| v * v).sum::<f64>() / CS2_27).sqrt();
    if !(mach.is_finite() && mach <= maximum_mach) {
        return Err(RefineError3::Cell {
            source: CollisionError27::Mach {
                observed: mach,
                limit: maximum_mach,
            },
        });
    }
    Ok(())
}

fn accumulate(f: &[f64; Q27], force: [f64; 3], weight: f64, mass: &mut f64, mom: &mut [f64; 3]) {
    let rho: f64 = f.iter().sum();
    *mass += weight * rho;
    for a in 0..3 {
        let mut j_a = 0.0_f64;
        for (q, &fi) in f.iter().enumerate() {
            j_a += f64::from(E27[q][a]) * fi;
        }
        mom[a] += weight * (j_a + 0.5 * force[a]);
    }
}

#[inline]
fn wrap(i: usize, e: i32, n: usize) -> usize {
    let s = i as isize - e as isize;
    ((s % n as isize + n as isize) % n as isize) as usize
}

#[inline]
fn wrap_shift(i: usize, shift: i32, n: usize) -> usize {
    let s = i as isize + shift as isize;
    ((s % n as isize + n as isize) % n as isize) as usize
}

/// Type alias naming the D3Q27 specialization explicitly.
pub type Refined27 = RefinedGrid3;

#[allow(dead_code)]
fn _assert_d3q27_lattice() {
    fn is_lattice<L: Lattice3<27>>() {}
    is_lattice::<D3q27>();
}

#[cfg(test)]
mod unit {
    use super::*;

    /// G0: non-equilibrium rescaling is the exact identity at factor = 1 and
    /// actively rescales anisotropic non-equilibrium at non-unit factors.
    #[test]
    fn interface_rescaling_is_identity_at_equal_tau() {
        let mut f = equilibrium27(1.0, [0.02, -0.01, 0.015], Equilibrium27::Factorized);
        f[5] += 1e-3;
        f[6] -= 7e-4;
        let id = rescale(&f, 1.0, 1.0, [0.0; 3], [0.0; 3], Equilibrium27::Factorized).unwrap();
        let worst = (0..Q27)
            .map(|q| (id[q] - f[q]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst == 0.0,
            "factor 1 must be bitwise identity: {worst:e}"
        );
        let scaled = rescale(&f, 0.3, 0.3, [0.0; 3], [0.0; 3], Equilibrium27::Factorized).unwrap();
        assert!(
            (0..Q27).any(|q| (scaled[q] - f[q]).abs() > 1e-9),
            "non-unit factor must rescale non-equilibrium"
        );
    }
}
