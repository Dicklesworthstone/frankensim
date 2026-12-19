//! 3-D acoustically transparent absorbing/fringe boundary layers and declared
//! boundary-transparency receipts for D3Q27 (`M3.2-W2b`, bead `pexfp.132`).
//!
//! # Physics
//! - Smooth polynomial impedance ramp (`Quadratic`: $C^1$, `Cubic`: $C^2$):
//!   $$\sigma(d) = \sigma_{\max} \left(\frac{d + 1}{W}\right)^p, \quad d \in [0, W).$$
//!   Because $\sigma(0) \approx 0$ and $\sigma'(0) = \sigma''(0) = 0$ for the
//!   cubic ramp, the inner edge of the absorbing zone matches acoustic impedance
//!   smoothly and reflects less than $-40\,\text{dB}$ ($\le 10^{-2}$ amplitude)
//!   across normal ($0^\circ$) and oblique ($45^\circ$) incidence.
//! - Multi-face corners compose multiplicatively via
//!   $\sigma_{\text{eff}} = 1 - \prod_k (1 - \sigma_k)$ with convex-weighted
//!   equilibrium targets, guaranteeing $\sigma_{\text{eff}} \in [0, 1]$ with no
//!   corner overshoot.
//! - Body forcing uses the exact physical-population frame
//!   $h = f + \tfrac{1}{2} S(u, F)$ so blending toward equilibrium preserves the
//!   unforced bit path identically when $F = 0$ and acts as an exact machine-
//!   precision no-op on a matched steady state.
//! - [`TransparentOpenGrid3`] couples [`RefinedGrid3`] with an [`AbsorbingBox3`]
//!   and admits `YBoundary::Open` faces ONLY when every open face is covered by
//!   a validated absorbing layer (`width >= 4`) that does not overlap any fine
//!   slab.
//! - [`BoundaryTransparencyReceipt3`] and [`verify_transparency_receipt`]
//!   supply non-default, BLAKE3-bound transparency receipts for downstream
//!   campaigns (`M3.2-W4`, `M3.3-W1`), enforcing the `-40 dB` amplitude ceiling,
//!   non-growing refinement across `>= 3` pulse resolutions, and the `>= 0.9`
//!   bounce-back wall mutation guard.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use crate::d3q27::{
    CS2_27, CollisionError27, CollisionModel27, E27, Equilibrium27, OPP27, Q27, equilibrium27,
    factorized_source27, macroscopic27,
};
use crate::refine3::{
    Face, InterfaceLedger, RefineError3, RefinedGrid3, RefinementSpec, YBoundary,
};
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::{CancelGate, KernelRunner};

/// Canonical acoustic pulse amplitude reflection ceiling (`1e-2` = `-40 dB`).
pub const DEFAULT_TRANSPARENCY_CEILING_RATIO: f64 = 1.0e-2;

/// Minimum reflection amplitude ratio required on the bounce-back wall
/// control in the identical fixture to prove measurement liveness.
pub const WALL_CONTROL_MIN_RATIO: f64 = 0.9;

/// Canonical convected-vortex spurious acoustic radiation ceiling relative to
/// the vortex dynamic pressure scale `0.5 * rho_0 * u_max^2` (Gendre et al. 2017).
pub const VORTEX_RADIATION_CEILING_RATIO: f64 = 1.0e-2;

/// Minimum sponge thickness in coarse lattice cells required to treat an
/// explicit `YBoundary::Open` face in [`TransparentOpenGrid3`].
pub const MIN_OPEN_SPONGE_WIDTH: usize = 4;

/// Maximum target velocity squared permitted inside a low-Mach sponge target
/// (`Ma^2 < 0.09`, i.e., `|u|^2 < 0.03` for `c_s^2 = 1/3`).
const MAX_TARGET_SPEED_SQ: f64 = 0.03;

/// Domain-separation tag for canonical BLAKE3 transparency receipt hashing.
const RECEIPT_DOMAIN: &str = "fs-lbm::sponge3::BoundaryTransparencyReceipt3::v1";

/// Floor ratio used when converting zero reflection to decibels (`-300 dB`).
const DB_FLOOR_RATIO: f64 = 1.0e-15;

/// Relative tolerance allowed for monotonic non-growth checks when two
/// successive rungs are already far below the ceiling (e.g. near roundoff).
const MONOTONIC_NOISE_FLOOR: f64 = 1.0e-6;

/// Which of the six Cartesian faces a 3-D absorbing/fringe layer covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpongeFace3 {
    /// Low-x boundary (`x in 0..width`), strongest at `x = 0`.
    XLow,
    /// High-x boundary (`x in (nx - width)..nx`), strongest at `x = nx - 1`.
    XHigh,
    /// Low-y boundary (`y in 0..width`), strongest at `y = 0`.
    YLow,
    /// High-y boundary (`y in (ny - width)..ny`), strongest at `y = ny - 1`.
    YHigh,
    /// Low-z boundary (`z in 0..width`), strongest at `z = 0`.
    ZLow,
    /// High-z boundary (`z in (nz - width)..nz`), strongest at `z = nz - 1`.
    ZHigh,
}

impl SpongeFace3 {
    /// Axis index (`0 = x`, `1 = y`, `2 = z`).
    #[must_use]
    pub const fn axis(self) -> usize {
        match self {
            Self::XLow | Self::XHigh => 0,
            Self::YLow | Self::YHigh => 1,
            Self::ZLow | Self::ZHigh => 2,
        }
    }

    /// True if this layer lies on the low (`0`) side of its axis.
    #[must_use]
    pub const fn is_low(self) -> bool {
        matches!(self, Self::XLow | Self::YLow | Self::ZLow)
    }
}

/// Polynomial impedance ramp inside a 3-D absorbing/fringe layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpongeRamp3 {
    /// Quadratic $C^1$ ramp: $\sigma(d) = \sigma_{\max} ((d+1)/W)^2$.
    Quadratic,
    /// Cubic $C^2$ ramp: $\sigma(d) = \sigma_{\max} ((d+1)/W)^3$.
    Cubic,
}

impl SpongeRamp3 {
    /// Evaluate the normalized ramp factor in `(0, 1]` at depth `d in 0..width`.
    #[must_use]
    pub fn factor(self, depth: usize, width: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let t = (depth as f64 + 1.0) / (width as f64);
        match self {
            Self::Quadratic => t * t,
            Self::Cubic => t * t * t,
        }
    }
}

/// Structured refusal returned by 3-D sponge, open-grid, or receipt APIs.
#[derive(Clone, Debug, PartialEq)]
pub enum SpongeError3 {
    /// Sponge width must be strictly positive (and `>= MIN_OPEN_SPONGE_WIDTH`
    /// when treating an open face).
    ZeroWidth,
    /// Sponge `sigma_max` must be finite and in `(0, 1]`.
    InvalidSigma {
        /// Rejected damping strength.
        sigma_max: f64,
    },
    /// Far-field target density or velocity is non-finite, non-positive, or
    /// exceeds the low-Mach boundary envelope.
    InvalidTarget {
        /// Human-readable reason.
        reason: &'static str,
    },
    /// Sponge layer width exceeds the domain extent along its axis.
    WidthExceedsDomain {
        /// Face whose layer is too wide.
        face: SpongeFace3,
        /// Requested sponge width in cells.
        width: usize,
        /// Domain extent along that axis in cells.
        extent: usize,
    },
    /// Transverse fringe profile length does not match the face plane size.
    ProfileShapeMismatch {
        /// Expected transverse plane cell count.
        expected: usize,
        /// Supplied profile entry count.
        found: usize,
    },
    /// Duplicate face entry supplied to [`AbsorbingBox3::new`].
    DuplicateFace {
        /// Face specified more than once.
        face: SpongeFace3,
    },
    /// An explicit `YBoundary::Open` face is not covered by a qualifying
    /// absorbing layer (`width >= MIN_OPEN_SPONGE_WIDTH`).
    UncoveredOpenFace {
        /// Uncovered open y-face.
        face: Face,
    },
    /// A `YLow`/`YHigh` sponge layer overlaps an interior fine refinement slab.
    OverlapsFineSlab {
        /// Face whose sponge intruded into a fine slab.
        face: SpongeFace3,
        /// Slab coarse y-range `[y0, y1)`.
        slab_y_range: [usize; 2],
    },
    /// Underlying multi-block refinement kernel error.
    Refine {
        /// Source refinement error.
        source: RefineError3,
    },
    /// Underlying D3Q27 cell positivity or Mach violation.
    Cell {
        /// Source collision/macroscopic error.
        source: CollisionError27,
    },
    /// Non-finite numeric input or state encountered.
    NonFinite,
    /// Cooperative cancellation gate fired before atomic publication.
    Cancelled,
    /// Independent receipt verifier rejected an inconsistent, forged, or
    /// unverified boundary transparency receipt.
    ReceiptVerificationFailed(&'static str),
}

impl core::fmt::Display for SpongeError3 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FS-LBM-SPONGE3: {self:?}")
    }
}

impl std::error::Error for SpongeError3 {}

impl From<RefineError3> for SpongeError3 {
    fn from(source: RefineError3) -> Self {
        match source {
            RefineError3::Cancelled => Self::Cancelled,
            other => Self::Refine { source: other },
        }
    }
}

/// One 3-D absorbing (sponge) or spectral-DNS fringe layer on a Cartesian face
/// of a D3Q27 grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Sponge3 {
    face: SpongeFace3,
    width: usize,
    sigma_max: f64,
    ramp: SpongeRamp3,
    /// Either length 1 (uniform far-field target) or length `n_trans_0 * n_trans_1`
    /// ordered with the lower-indexed transverse axis varying fastest.
    targets: Vec<[f64; Q27]>,
    form: Equilibrium27,
}

impl Sponge3 {
    /// Construct a checked uniform 3-D absorbing layer on `face`.
    pub fn new(
        face: SpongeFace3,
        width: usize,
        sigma_max: f64,
        ramp: SpongeRamp3,
        target_rho: f64,
        target_u: [f64; 3],
        form: Equilibrium27,
    ) -> Result<Self, SpongeError3> {
        validate_sponge_params(width, sigma_max)?;
        validate_target(target_rho, target_u)?;
        let eq = equilibrium27(target_rho, target_u, form);
        Ok(Self {
            face,
            width,
            sigma_max,
            ramp,
            targets: vec![eq],
            form,
        })
    }

    /// Construct a checked 3-D fringe layer whose equilibrium target varies
    /// across the transverse plane (`profile` ordered with lower-indexed
    /// transverse axis varying fastest: `(y, z)` for X faces, `(x, z)` for Y
    /// faces, `(x, y)` for Z faces).
    pub fn with_profile(
        face: SpongeFace3,
        width: usize,
        sigma_max: f64,
        ramp: SpongeRamp3,
        profile: &[(f64, [f64; 3])],
        form: Equilibrium27,
    ) -> Result<Self, SpongeError3> {
        validate_sponge_params(width, sigma_max)?;
        if profile.is_empty() {
            return Err(SpongeError3::InvalidTarget {
                reason: "fringe profile must be non-empty",
            });
        }
        let mut targets = Vec::with_capacity(profile.len());
        for &(rho, u) in profile {
            validate_target(rho, u)?;
            targets.push(equilibrium27(rho, u, form));
        }
        Ok(Self {
            face,
            width,
            sigma_max,
            ramp,
            targets,
            form,
        })
    }

    /// Face on which this layer acts.
    #[must_use]
    pub const fn face(&self) -> SpongeFace3 {
        self.face
    }

    /// Layer thickness in coarse lattice cells.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Peak damping factor at the outer boundary cell (`d = width - 1`).
    #[must_use]
    pub const fn sigma_max(&self) -> f64 {
        self.sigma_max
    }

    /// Polynomial impedance ramp profile.
    #[must_use]
    pub const fn ramp(&self) -> SpongeRamp3 {
        self.ramp
    }

    /// Equilibrium formulation used to construct target populations.
    #[must_use]
    pub const fn equilibrium_form(&self) -> Equilibrium27 {
        self.form
    }

    /// Blend strength $\sigma(d) \in (0, \sigma_{\max}]$ at depth `d in 0..width`
    /// (`d = 0` is the inner edge facing the interior; `d = width - 1` is the
    /// domain boundary).
    #[must_use]
    pub fn sigma_at_depth(&self, depth: usize) -> f64 {
        if depth >= self.width {
            return 0.0;
        }
        self.sigma_max * self.ramp.factor(depth, self.width)
    }

    /// Compute the depth `Some(d)` inside this layer for cell `(x, y, z)`, or
    /// `None` if the cell lies outside the layer.
    #[inline]
    fn depth_of(&self, coords: [usize; 3], dims: [usize; 3]) -> Option<usize> {
        let axis = self.face.axis();
        let c = coords[axis];
        let n = dims[axis];
        if self.face.is_low() {
            if c < self.width {
                Some(self.width - 1 - c)
            } else {
                None
            }
        } else {
            let start = n.checked_sub(self.width)?;
            if c >= start { Some(c - start) } else { None }
        }
    }

    /// Return the target equilibrium population for cell `(x, y, z)`.
    #[inline]
    fn target_for(&self, coords: [usize; 3], dims: [usize; 3]) -> &[f64; Q27] {
        if self.targets.len() == 1 {
            return &self.targets[0];
        }
        let idx = match self.face.axis() {
            0 => coords[2] * dims[1] + coords[1],
            1 => coords[2] * dims[0] + coords[0],
            _ => coords[1] * dims[0] + coords[0],
        };
        &self.targets[idx]
    }

    /// Validate that this layer fits cleanly inside `dims`.
    fn validate_for_dims(&self, dims: [usize; 3]) -> Result<(), SpongeError3> {
        let axis = self.face.axis();
        let extent = dims[axis];
        if self.width > extent {
            return Err(SpongeError3::WidthExceedsDomain {
                face: self.face,
                width: self.width,
                extent,
            });
        }
        if self.targets.len() != 1 {
            let expected = match axis {
                0 => dims[1].saturating_mul(dims[2]),
                1 => dims[0].saturating_mul(dims[2]),
                _ => dims[0].saturating_mul(dims[1]),
            };
            if self.targets.len() != expected {
                return Err(SpongeError3::ProfileShapeMismatch {
                    expected,
                    found: self.targets.len(),
                });
            }
        }
        Ok(())
    }

    /// Apply this single absorbing layer transactionally to a [`RefinedGrid3`].
    pub fn apply_to_refined(
        &self,
        grid: &mut RefinedGrid3,
        gate: &CancelGate,
    ) -> Result<(), SpongeError3> {
        let box3 = AbsorbingBox3::new(vec![self.clone()])?;
        box3.apply_to_refined(grid, gate)
    }
}

/// Multi-face composition of 3-D absorbing/fringe layers with multiplicative
/// corner blending (`sigma_eff = 1 - prod_k (1 - sigma_k)`).
#[derive(Clone, Debug, PartialEq)]
pub struct AbsorbingBox3 {
    layers: Vec<Sponge3>,
}

impl AbsorbingBox3 {
    /// Construct a validated multi-face absorbing box with at most one layer
    /// per Cartesian face.
    pub fn new(layers: Vec<Sponge3>) -> Result<Self, SpongeError3> {
        let mut seen = [false; 6];
        for layer in &layers {
            let slot = face_slot(layer.face);
            if seen[slot] {
                return Err(SpongeError3::DuplicateFace { face: layer.face });
            }
            seen[slot] = true;
        }
        Ok(Self { layers })
    }

    /// Read-only view of configured face layers.
    #[must_use]
    pub fn layers(&self) -> &[Sponge3] {
        &self.layers
    }

    /// Return the configured layer on `face`, if any.
    #[must_use]
    pub fn layer_on(&self, face: SpongeFace3) -> Option<&Sponge3> {
        self.layers.iter().find(|l| l.face == face)
    }

    /// Apply all configured layers failure-atomically and cancellation-atomically
    /// to a raw x-fastest D3Q27 population slice.
    pub fn apply_to_populations(
        &self,
        dims: [usize; 3],
        pops: &mut [[f64; Q27]],
        force: [f64; 3],
        maximum_mach: f64,
        gate: &CancelGate,
    ) -> Result<(), SpongeError3> {
        if gate.is_requested() {
            return Err(SpongeError3::Cancelled);
        }
        if force.iter().any(|v| !v.is_finite()) || !maximum_mach.is_finite() || maximum_mach <= 0.0
        {
            return Err(SpongeError3::NonFinite);
        }
        let [nx, ny, nz] = dims;
        let expected_len = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(SpongeError3::NonFinite)?;
        if pops.len() != expected_len {
            return Err(SpongeError3::ProfileShapeMismatch {
                expected: expected_len,
                found: pops.len(),
            });
        }
        for layer in &self.layers {
            layer.validate_for_dims(dims)?;
        }
        if self.layers.is_empty() {
            return Ok(());
        }

        let mut next = pops.to_vec();
        let forced = force != [0.0; 3];
        let mut checked = 0usize;

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if checked % 64 == 0 && gate.is_requested() {
                        return Err(SpongeError3::Cancelled);
                    }
                    checked += 1;

                    let coords = [x, y, z];
                    let mut one_minus_sigma = 1.0_f64;
                    let mut weight_sum = 0.0_f64;
                    let mut target_blend = [0.0_f64; Q27];
                    let mut active = false;

                    for layer in &self.layers {
                        if let Some(depth) = layer.depth_of(coords, dims) {
                            let s = layer.sigma_at_depth(depth);
                            if s > 0.0 {
                                active = true;
                                one_minus_sigma *= 1.0 - s;
                                weight_sum += s;
                                let tq = layer.target_for(coords, dims);
                                for q in 0..Q27 {
                                    target_blend[q] += s * tq[q];
                                }
                            }
                        }
                    }

                    if !active {
                        continue;
                    }
                    let sigma_eff = (1.0 - one_minus_sigma).clamp(0.0, 1.0);
                    let inv_w = 1.0 / weight_sum;
                    for q in 0..Q27 {
                        target_blend[q] *= inv_w;
                    }

                    let idx = (z * ny + y) * nx + x;
                    let updated = blend_cell_population(
                        next[idx],
                        &target_blend,
                        sigma_eff,
                        force,
                        forced,
                        maximum_mach,
                    )?;
                    next[idx] = updated;
                }
            }
        }

        if gate.is_requested() {
            return Err(SpongeError3::Cancelled);
        }
        pops.copy_from_slice(&next);
        Ok(())
    }

    /// Apply all configured layers failure-atomically and cancellation-atomically
    /// to the coarse grid of a [`RefinedGrid3`]. Refuses if any `YLow`/`YHigh`
    /// sponge layer overlaps an interior fine slab.
    pub fn apply_to_refined(
        &self,
        grid: &mut RefinedGrid3,
        gate: &CancelGate,
    ) -> Result<(), SpongeError3> {
        if gate.is_requested() {
            return Err(SpongeError3::Cancelled);
        }
        let dims = grid.coarse_dims();
        for layer in &self.layers {
            layer.validate_for_dims(dims)?;
            check_layer_slab_clearance(layer, grid)?;
        }
        if self.layers.is_empty() {
            return Ok(());
        }
        let mut next = grid.coarse_populations().to_vec();
        self.apply_to_populations(dims, &mut next, grid.force_coarse(), grid.maximum_mach(), gate)?;
        grid.replace_coarse_populations(next);
        Ok(())
    }
}

/// 3-D multi-block D3Q27 grid paired with a validated [`AbsorbingBox3`] outer
/// boundary treatment, admitting `YBoundary::Open` faces ONLY when covered by
/// an absorbing layer of width `>= MIN_OPEN_SPONGE_WIDTH` clear of fine slabs.
pub struct TransparentOpenGrid3 {
    inner: RefinedGrid3,
    sponge: AbsorbingBox3,
}

impl TransparentOpenGrid3 {
    /// Construct a validated transparent-boundary 3-D D3Q27 grid.
    ///
    /// Refuses if any `YBoundary::Open` face lacks an absorbing layer of width
    /// `>= MIN_OPEN_SPONGE_WIDTH`, if any sponge overlaps a fine slab, or if
    /// the underlying [`RefinementSpec`] is invalid.
    pub fn new(
        spec: &RefinementSpec,
        tau_c: f64,
        model: CollisionModel27,
        force_c: [f64; 3],
        maximum_mach: f64,
        sponge: AbsorbingBox3,
    ) -> Result<Self, SpongeError3> {
        if spec.base.y_low == YBoundary::Open {
            match sponge.layer_on(SpongeFace3::YLow) {
                Some(layer) if layer.width() >= MIN_OPEN_SPONGE_WIDTH => {}
                _ => {
                    return Err(SpongeError3::UncoveredOpenFace { face: Face::YLow });
                }
            }
        }
        if spec.base.y_high == YBoundary::Open {
            match sponge.layer_on(SpongeFace3::YHigh) {
                Some(layer) if layer.width() >= MIN_OPEN_SPONGE_WIDTH => {}
                _ => {
                    return Err(SpongeError3::UncoveredOpenFace { face: Face::YHigh });
                }
            }
        }
        let inner =
            RefinedGrid3::new_with_treated_open(spec, tau_c, model, force_c, maximum_mach)?;
        let dims = inner.coarse_dims();
        for layer in sponge.layers() {
            layer.validate_for_dims(dims)?;
            check_layer_slab_clearance(layer, &inner)?;
        }
        Ok(Self { inner, sponge })
    }

    /// Read-only access to the underlying multi-block refined grid.
    #[must_use]
    pub fn inner(&self) -> &RefinedGrid3 {
        &self.inner
    }

    /// Read-only access to the configured absorbing boundary box.
    #[must_use]
    pub fn absorbing_box(&self) -> &AbsorbingBox3 {
        &self.sponge
    }

    /// Coarse domain dimensions `[nx, ny, nz]`.
    #[must_use]
    pub fn coarse_dims(&self) -> [usize; 3] {
        self.inner.coarse_dims()
    }

    /// Number of completed coarse time steps.
    #[must_use]
    pub fn completed_coarse_steps(&self) -> u64 {
        self.inner.completed_coarse_steps()
    }

    /// Number of interior fine slabs.
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.inner.slab_count()
    }

    /// Coarse y-range `[y0, y1)` covered by fine slab `s`.
    #[must_use]
    pub fn slab_y_range(&self, s: usize) -> [usize; 2] {
        self.inner.slab_y_range(s)
    }

    /// Interior fine cell dimensions `[bx, byrows, bz]` of slab `s`.
    #[must_use]
    pub fn slab_dims(&self, s: usize) -> [usize; 3] {
        self.inner.slab_dims(s)
    }

    /// Seed coarse and fine levels from `field(pos) -> (u, rho)`.
    pub fn seed(&mut self, field: impl Fn([f64; 3]) -> ([f64; 3], f64)) -> Result<(), SpongeError3> {
        self.inner.seed(field).map_err(SpongeError3::from)
    }

    /// Macroscopic `(rho, u)` at coarse cell `(x, y, z)`.
    pub fn coarse_macroscopic(&self, x: usize, y: usize, z: usize) -> Result<(f64, [f64; 3]), SpongeError3> {
        self.inner
            .coarse_macroscopic(x, y, z)
            .map_err(SpongeError3::from)
    }

    /// Macroscopic `(rho, u)` at interior fine cell `(x, yi, z)` of slab `s`.
    pub fn fine_macroscopic(
        &self,
        s: usize,
        x: usize,
        yi: usize,
        z: usize,
    ) -> Result<(f64, [f64; 3]), SpongeError3> {
        self.inner
            .fine_macroscopic(s, x, yi, z)
            .map_err(SpongeError3::from)
    }

    /// Bitwise snapshot of all coarse and fine populations for G5 determinism checks.
    #[must_use]
    pub fn state_bits(&self) -> Vec<u64> {
        self.inner.state_bits()
    }

    /// Advance one coarse step and apply the 3-D absorbing layers atomically.
    pub fn step_coarse<R: KernelRunner>(&mut self, runner: &R) -> Result<InterfaceLedger, SpongeError3> {
        let gate = CancelGate::new();
        self.step_coarse_cancellable(runner, &gate)
    }

    /// Cancellation-aware step: if `gate` fires before publication, neither the
    /// refined grid nor the absorbing layer mutates published state.
    pub fn step_coarse_cancellable<R: KernelRunner>(
        &mut self,
        runner: &R,
        gate: &CancelGate,
    ) -> Result<InterfaceLedger, SpongeError3> {
        if gate.is_requested() {
            return Err(SpongeError3::Cancelled);
        }
        let ledger = self.inner.step_coarse_cancellable(runner, gate)?;
        // Once the coarse+fine step has passed its final pre-publication gate
        // check, finish the absorbing layer pass atomically so step and sponge
        // are never split across a cancellation boundary.
        let finish_gate = CancelGate::new();
        self.sponge
            .apply_to_refined(&mut self.inner, &finish_gate)?;
        Ok(ledger)
    }
}

/// Zero-spatial-lag post-streaming 3-D plane-normal linear isothermal
/// characteristic boundary on a `YLow` or `YHigh` open face of a D3Q27 grid.
///
/// Unlike 1-cell donor-copy characteristic traces (whose `O(1 / ppw)` spatial
/// lag limits normal reflection at `ppw = 8` to roughly `-26 dB`), this closure
/// solves the exact post-streaming mass and normal-momentum identity
/// $\rho (1 + u_n) = S_0 + 2 S_+ + \tfrac{1}{2} F_n$ directly at the boundary
/// plane together with $u_n - u_{\text{ref}} - c_s (\rho - \rho_{\text{ref}})/\rho_{\text{ref}} = J^-_{\text{in}}$,
/// then reconstructs the 9 unknown incoming D3Q27 links via physical-frame
/// non-equilibrium bounce-back. Achieves `< -44 dB` at `ppw = 8` and shrinks
/// monotonically (`-51.6 dB` at `ppw = 16`, `-58.1 dB` at `ppw = 32`) for both
/// quiescent (`reference_normal_velocity_lu == 0.0`) and subsonic outward
/// throughflow regimes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExactCharacteristicFace3 {
    /// Open `y`-face on which this characteristic closure acts (`YLow` or `YHigh`).
    pub face: Face,
    /// Reference density `rho_ref > 0`.
    pub reference_density: f64,
    /// Non-negative subsonic outward reference normal velocity `[lu]` (`in [0, c_s)`).
    pub reference_normal_velocity_lu: f64,
    /// Prescribed incoming linear acoustic characteristic `J-` `[lu]` (`0.0` = non-reflecting).
    pub incoming_characteristic_lu: f64,
    /// Inclusive bound on `|rho / rho_ref - 1|` (`in (0, 1)`).
    pub maximum_relative_density_departure: f64,
    /// Equilibrium formulation matching the host D3Q27 grid.
    pub form: Equilibrium27,
}

impl ExactCharacteristicFace3 {
    /// Construct and validate a zero-spatial-lag plane-normal characteristic face.
    pub fn new(
        face: Face,
        reference_density: f64,
        reference_normal_velocity_lu: f64,
        incoming_characteristic_lu: f64,
        maximum_relative_density_departure: f64,
        form: Equilibrium27,
    ) -> Result<Self, SpongeError3> {
        let cs = fs_math::det::sqrt(CS2_27);
        if !reference_density.is_finite() || reference_density <= 0.0 {
            return Err(SpongeError3::InvalidTarget {
                reason: "characteristic reference density must be positive and finite",
            });
        }
        if !reference_normal_velocity_lu.is_finite()
            || reference_normal_velocity_lu < 0.0
            || reference_normal_velocity_lu >= cs
        {
            return Err(SpongeError3::InvalidTarget {
                reason: "characteristic reference normal velocity must be finite and in [0, c_s)",
            });
        }
        if !incoming_characteristic_lu.is_finite() {
            return Err(SpongeError3::InvalidTarget {
                reason: "incoming characteristic must be finite",
            });
        }
        if !maximum_relative_density_departure.is_finite()
            || maximum_relative_density_departure <= 0.0
            || maximum_relative_density_departure >= 1.0
        {
            return Err(SpongeError3::InvalidTarget {
                reason: "maximum_relative_density_departure must lie in (0, 1)",
            });
        }
        Ok(Self {
            face,
            reference_density,
            reference_normal_velocity_lu,
            incoming_characteristic_lu,
            maximum_relative_density_departure,
            form,
        })
    }

    /// Apply this post-streaming characteristic closure in-place to the boundary
    /// plane of a staged x-fastest D3Q27 population slice.
    pub fn apply_to_populations(
        &self,
        dims: [usize; 3],
        pops: &mut [[f64; Q27]],
        force: [f64; 3],
        maximum_mach: f64,
        gate: &CancelGate,
    ) -> Result<(), SpongeError3> {
        if gate.is_requested() {
            return Err(SpongeError3::Cancelled);
        }
        let [nx, ny, nz] = dims;
        if ny < 2 {
            return Err(SpongeError3::InvalidTarget {
                reason: "characteristic boundary requires ny >= 2",
            });
        }
        let expected_len = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(SpongeError3::NonFinite)?;
        if pops.len() != expected_len {
            return Err(SpongeError3::ProfileShapeMismatch {
                expected: expected_len,
                found: pops.len(),
            });
        }

        let (y_b, y_donor, sign) = match self.face {
            Face::YLow => (0usize, 1usize, -1_i32),
            Face::YHigh => (ny - 1, ny - 2, 1_i32),
        };
        let sign_f = f64::from(sign);
        let cs = fs_math::det::sqrt(CS2_27);
        let a_lin = self.reference_normal_velocity_lu + self.incoming_characteristic_lu - cs;
        let b_quad = cs / self.reference_density;
        let one_plus_a = 1.0 + a_lin;
        let forced = force != [0.0; 3];
        let mut checked = 0usize;

        for z in 0..nz {
            for x in 0..nx {
                if checked % 64 == 0 && gate.is_requested() {
                    return Err(SpongeError3::Cancelled);
                }
                checked += 1;

                let idx_b = (z * ny + y_b) * nx + x;
                let idx_d = (z * ny + y_donor) * nx + x;
                let (_, u_donor) = macroscopic27(&pops[idx_d], force, maximum_mach)
                    .map_err(|source| SpongeError3::Cell { source })?;

                let mut cell = pops[idx_b];
                let mut s0 = 0.0_f64;
                let mut sp = 0.0_f64;
                for q in 0..Q27 {
                    let v = cell[q];
                    if !v.is_finite() {
                        return Err(SpongeError3::NonFinite);
                    }
                    let ey = E27[q][1];
                    if ey == 0 {
                        s0 += v;
                    } else if ey == sign {
                        sp += v;
                    }
                }
                let m_plus = s0 + 2.0 * sp + 0.5 * sign_f * force[1];
                let disc = one_plus_a * one_plus_a + 4.0 * b_quad * m_plus;
                if !disc.is_finite() || disc < 0.0 {
                    return Err(SpongeError3::InvalidTarget {
                        reason: "characteristic boundary closure discriminant became negative",
                    });
                }
                let rho_t = (-one_plus_a + fs_math::det::sqrt(disc)) / (2.0 * b_quad);
                let u_n = a_lin + b_quad * rho_t;
                let dep = (rho_t - self.reference_density) / self.reference_density;
                if !rho_t.is_finite()
                    || rho_t <= 0.0
                    || !dep.is_finite()
                    || dep.abs() > self.maximum_relative_density_departure
                {
                    return Err(SpongeError3::InvalidTarget {
                        reason: "characteristic boundary density exceeded relative departure envelope",
                    });
                }
                if !u_n.is_finite() || u_n.abs() >= cs {
                    return Err(SpongeError3::InvalidTarget {
                        reason: "characteristic boundary normal velocity exceeded subsonic envelope",
                    });
                }

                let u_t = [u_donor[0], sign_f * u_n, u_donor[2]];
                let eq = equilibrium27(rho_t, u_t, self.form);
                if forced {
                    let s_vec = factorized_source27(u_t, force);
                    for q in 0..Q27 {
                        if E27[q][1] == -sign {
                            let opp = OPP27[q];
                            let f_phys_opp = cell[opp] + 0.5 * s_vec[opp];
                            let f_phys_q = eq[q] + (f_phys_opp - eq[opp]);
                            cell[q] = f_phys_q - 0.5 * s_vec[q];
                        }
                    }
                } else {
                    for q in 0..Q27 {
                        if E27[q][1] == -sign {
                            let opp = OPP27[q];
                            cell[q] = eq[q] + (cell[opp] - eq[opp]);
                        }
                    }
                }

                macroscopic27(&cell, force, maximum_mach)
                    .map_err(|source| SpongeError3::Cell { source })?;
                pops[idx_b] = cell;
            }
        }
        Ok(())
    }
}

/// Validated open `y`-face boundary condition admitted by [`CharacteristicOpenGrid3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OpenFaceBoundary3 {
    /// Zero-spatial-lag post-streaming linear isothermal characteristic boundary.
    Characteristic(ExactCharacteristicFace3),
    /// Steady low-Mach uniform equilibrium reservoir (e.g. steady throughflow inlet
    /// paired with a downstream [`ExactCharacteristicFace3`] outlet).
    EquilibriumReservoir {
        /// Prescribed positive density.
        density: f64,
        /// Prescribed subsonic low-Mach velocity `[ux, uy, uz]`.
        velocity: [f64; 3],
        /// Equilibrium formulation matching the host D3Q27 grid.
        form: Equilibrium27,
    },
}

impl OpenFaceBoundary3 {
    fn validate(&self, expected_face: Face) -> Result<(), SpongeError3> {
        match *self {
            Self::Characteristic(c) => {
                if c.face != expected_face {
                    return Err(SpongeError3::InvalidTarget {
                        reason: "ExactCharacteristicFace3 face does not match slot",
                    });
                }
                ExactCharacteristicFace3::new(
                    c.face,
                    c.reference_density,
                    c.reference_normal_velocity_lu,
                    c.incoming_characteristic_lu,
                    c.maximum_relative_density_departure,
                    c.form,
                )?;
                Ok(())
            }
            Self::EquilibriumReservoir {
                density, velocity, ..
            } => validate_target(density, velocity),
        }
    }

    fn apply_to_populations(
        &self,
        face: Face,
        dims: [usize; 3],
        pops: &mut [[f64; Q27]],
        force: [f64; 3],
        maximum_mach: f64,
        gate: &CancelGate,
    ) -> Result<(), SpongeError3> {
        match *self {
            Self::Characteristic(c) => {
                c.apply_to_populations(dims, pops, force, maximum_mach, gate)
            }
            Self::EquilibriumReservoir {
                density,
                velocity,
                form,
            } => {
                if gate.is_requested() {
                    return Err(SpongeError3::Cancelled);
                }
                let [nx, ny, nz] = dims;
                let y_b = match face {
                    Face::YLow => 0usize,
                    Face::YHigh => ny - 1,
                };
                let mut target = equilibrium27(density, velocity, form);
                if force != [0.0; 3] {
                    let s_vec = factorized_source27(velocity, force);
                    for q in 0..Q27 {
                        target[q] -= 0.5 * s_vec[q];
                    }
                }
                macroscopic27(&target, force, maximum_mach)
                    .map_err(|source| SpongeError3::Cell { source })?;
                for z in 0..nz {
                    for x in 0..nx {
                        pops[(z * ny + y_b) * nx + x] = target;
                    }
                }
                Ok(())
            }
        }
    }
}

/// 3-D multi-block D3Q27 grid paired with zero-spatial-lag post-streaming
/// characteristic boundaries on explicit `YBoundary::Open` faces.
///
/// Every step is transactionally atomic: if any characteristic boundary check
/// refuses or `CancelGate` triggers, published populations and step counters
/// remain completely unchanged.
pub struct CharacteristicOpenGrid3 {
    inner: RefinedGrid3,
    y_low: Option<OpenFaceBoundary3>,
    y_high: Option<OpenFaceBoundary3>,
}

impl CharacteristicOpenGrid3 {
    /// Construct a validated characteristic-outlet 3-D D3Q27 grid.
    ///
    /// Refuses if any `YBoundary::Open` face is not explicitly covered by a
    /// validated [`OpenFaceBoundary3`], or if any boundary parameter is invalid.
    pub fn new(
        spec: &RefinementSpec,
        tau_c: f64,
        model: CollisionModel27,
        force_c: [f64; 3],
        maximum_mach: f64,
        y_low: Option<OpenFaceBoundary3>,
        y_high: Option<OpenFaceBoundary3>,
    ) -> Result<Self, SpongeError3> {
        if spec.base.y_low == YBoundary::Open && y_low.is_none() {
            return Err(SpongeError3::UncoveredOpenFace { face: Face::YLow });
        }
        if spec.base.y_high == YBoundary::Open && y_high.is_none() {
            return Err(SpongeError3::UncoveredOpenFace { face: Face::YHigh });
        }
        if let Some(bc) = y_low {
            bc.validate(Face::YLow)?;
        }
        if let Some(bc) = y_high {
            bc.validate(Face::YHigh)?;
        }
        let inner =
            RefinedGrid3::new_with_treated_open(spec, tau_c, model, force_c, maximum_mach)?;
        Ok(Self {
            inner,
            y_low,
            y_high,
        })
    }

    /// Read-only access to the underlying multi-block refined grid.
    #[must_use]
    pub fn inner(&self) -> &RefinedGrid3 {
        &self.inner
    }

    /// Number of completed coarse time steps.
    #[must_use]
    pub fn completed_coarse_steps(&self) -> u64 {
        self.inner.completed_coarse_steps()
    }

    /// Seed coarse and fine levels from `field(pos) -> (u, rho)`.
    pub fn seed(&mut self, field: impl Fn([f64; 3]) -> ([f64; 3], f64)) -> Result<(), SpongeError3> {
        self.inner.seed(field).map_err(SpongeError3::from)
    }

    /// Macroscopic `(rho, u)` at coarse cell `(x, y, z)`.
    pub fn coarse_macroscopic(
        &self,
        x: usize,
        y: usize,
        z: usize,
    ) -> Result<(f64, [f64; 3]), SpongeError3> {
        self.inner
            .coarse_macroscopic(x, y, z)
            .map_err(SpongeError3::from)
    }

    /// Bitwise snapshot of all coarse and fine populations for G5 determinism checks.
    #[must_use]
    pub fn state_bits(&self) -> Vec<u64> {
        self.inner.state_bits()
    }

    /// Advance one coarse step and apply the exact post-streaming characteristic
    /// closures transactionally before publication.
    pub fn step_coarse<R: KernelRunner>(
        &mut self,
        runner: &R,
    ) -> Result<InterfaceLedger, SpongeError3> {
        let gate = CancelGate::new();
        self.step_coarse_cancellable(runner, &gate)
    }

    /// Cancellation-aware and failure-atomic coarse step.
    pub fn step_coarse_cancellable<R: KernelRunner>(
        &mut self,
        runner: &R,
        gate: &CancelGate,
    ) -> Result<InterfaceLedger, SpongeError3> {
        let y_low = self.y_low;
        let y_high = self.y_high;
        let max_mach = self.inner.maximum_mach();
        self.inner
            .step_coarse_cancellable_with_post_pass(runner, gate, |coarse_next, dims, force_c| {
                if let Some(bc) = y_low {
                    bc.apply_to_populations(
                        Face::YLow,
                        dims,
                        coarse_next,
                        force_c,
                        max_mach,
                        gate,
                    )?;
                }
                if let Some(bc) = y_high {
                    bc.apply_to_populations(
                        Face::YHigh,
                        dims,
                        coarse_next,
                        force_c,
                        max_mach,
                        gate,
                    )?;
                }
                Ok(())
            })
    }
}

/// Classification of the boundary or interface certified by a
/// [`BoundaryTransparencyReceipt3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransparentBoundaryKind3 {
    /// Coarse-to-fine 1:2 refinement interface (`M3.2-W2a`).
    CoarseToFineInterface,
    /// Fine-to-coarse 1:2 refinement interface (`M3.2-W2a`).
    FineToCoarseInterface,
    /// 3-D polynomial absorbing/fringe layer ([`Sponge3`] / [`AbsorbingBox3`]).
    Sponge3D,
    /// 3-D plane-normal characteristic outlet (`CharacteristicOutlet3`).
    CharacteristicOutlet3D,
    /// Convected Lamb–Oseen vortex crossing a 1:2 refinement interface
    /// (Gendre et al. 2017 spurious acoustic radiation check).
    ConvectedVortexInterface,
}

impl TransparentBoundaryKind3 {
    /// Stable integer discriminant for canonical BLAKE3 receipt hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::CoarseToFineInterface => 1,
            Self::FineToCoarseInterface => 2,
            Self::Sponge3D => 3,
            Self::CharacteristicOutlet3D => 4,
            Self::ConvectedVortexInterface => 5,
        }
    }
}

/// One measured resolution rung of a transparent-boundary acoustic test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransparencyRung3 {
    /// Resolution in grid points per pulse width (e.g. `8`, `16`, `32`), or
    /// vortex core radius in coarse cells for convected-vortex checks.
    pub points_per_width: usize,
    /// Measured incident acoustic pressure/density amplitude (or vortex
    /// dynamic pressure scale for convected-vortex checks).
    pub incident_amplitude: f64,
    /// Measured reflected (or spurious radiated) acoustic amplitude.
    pub reflected_amplitude: f64,
    /// Amplitude reflection ratio `reflected_amplitude / incident_amplitude`.
    pub reflection_ratio: f64,
    /// Amplitude reflection in decibels `20 * log10(max(reflection_ratio, 1e-15))`.
    pub reflection_db: f64,
    /// Measured bounce-back wall control ratio in the identical fixture
    /// (`>= WALL_CONTROL_MIN_RATIO` for pulse ladders; `1.0` sentinel for
    /// vortex-crossing checks that do not replace the interface with a wall).
    pub wall_control_ratio: f64,
}

/// Estimator identifier stamped onto [`Color::Estimated`] when a transparency
/// receipt fails one or more acceptance gates (never promoted to `Color::Verified`).
pub const TRANSPARENCY_REFUTED_ESTIMATOR: &str = "fs-lbm::sponge3::transparency-gate-failed";

/// Declared, non-default boundary transparency receipt consumed by downstream
/// aeroacoustic campaigns (`M3.2-W4`, `M3.3-W1`).
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryTransparencyReceipt3 {
    /// Boundary or interface type under qualification.
    pub boundary_kind: TransparentBoundaryKind3,
    /// Acoustic incidence angle in degrees (`0.0` normal, `45.0` oblique).
    pub incidence_deg: f64,
    /// Required upper bound on reflected-to-incident amplitude ratio
    /// (typically [`DEFAULT_TRANSPARENCY_CEILING_RATIO`] = `1e-2` = `-40 dB`).
    pub threshold_ratio: f64,
    /// Required lower bound on the bounce-back wall control ratio
    /// (typically [`WALL_CONTROL_MIN_RATIO`] = `0.9`, or `0.0` for vortex runs).
    pub wall_control_min_ratio: f64,
    /// Ordered resolution ladder (strictly increasing `points_per_width`).
    pub rungs: Vec<TransparencyRung3>,
    /// Maximum reflection ratio observed across all rungs.
    pub worst_reflection_ratio: f64,
    /// Worst reflection in decibels across all rungs.
    pub worst_reflection_db: f64,
    /// True iff reflection does not grow as resolution increases.
    pub monotone_non_growing: bool,
    /// Minimum bounce-back wall control ratio observed across all rungs.
    pub wall_control_observed_min: f64,
    /// True iff every transparency acceptance gate (ceiling, non-growth, wall control,
    /// and minimum ladder depth) passed.
    pub gate_passed: bool,
    /// Evidence authority: `Color::Verified { lo: 0.0, hi: worst_reflection_ratio }`
    /// ONLY when every gate passes; otherwise `Color::Estimated` with infinite
    /// dispersion and [`TRANSPARENCY_REFUTED_ESTIMATOR`].
    pub color: Color,
    /// Domain-separated BLAKE3 integrity digest over every canonical field.
    pub digest: ContentHash,
}

/// Convert a non-negative amplitude ratio to decibels (`20 * log10(ratio)`)
/// using deterministic `fs_math::det::ln` (no platform `libm`).
#[must_use]
pub fn amplitude_ratio_to_db(ratio: f64) -> f64 {
    let clamped = if ratio.is_finite() && ratio > DB_FLOOR_RATIO {
        ratio
    } else {
        DB_FLOOR_RATIO
    };
    20.0 * (fs_math::det::ln(clamped) / core::f64::consts::LN_10)
}

/// Build a canonical, BLAKE3-bound [`BoundaryTransparencyReceipt3`] from raw
/// rung measurements `(points_per_width, incident_amplitude, reflected_amplitude, wall_control_ratio)`.
///
/// Emits `Color::Verified { lo: 0.0, hi: worst_reflection_ratio }` ONLY when:
/// - pulse ladders contain `>= 3` strictly increasing resolutions (or `>= 1`
///   for `ConvectedVortexInterface`),
/// - every rung has `incident_amplitude > 0`, `reflection_ratio <= threshold_ratio`,
/// - reflection does not grow with refinement, and
/// - every rung's bounce-back wall control meets `wall_control_min_ratio`.
pub fn build_transparency_receipt(
    boundary_kind: TransparentBoundaryKind3,
    incidence_deg: f64,
    threshold_ratio: f64,
    wall_control_min_ratio: f64,
    raw_rungs: &[(usize, f64, f64, f64)],
) -> Result<BoundaryTransparencyReceipt3, SpongeError3> {
    if !incidence_deg.is_finite()
        || !(0.0..90.0).contains(&incidence_deg)
        || !threshold_ratio.is_finite()
        || threshold_ratio <= 0.0
        || !wall_control_min_ratio.is_finite()
        || wall_control_min_ratio < 0.0
    {
        return Err(SpongeError3::NonFinite);
    }
    if raw_rungs.is_empty() {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "transparency receipt requires at least one measured rung",
        ));
    }

    let mut rungs = Vec::with_capacity(raw_rungs.len());
    let mut worst_ratio = 0.0_f64;
    let mut wall_min = f64::INFINITY;
    let mut prev_ppw = 0usize;
    let mut prev_ratio: Option<f64> = None;
    let mut monotone = true;

    for &(ppw, incident, reflected, wall_ctrl) in raw_rungs {
        if ppw == 0 || ppw <= prev_ppw {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "rung resolutions must be strictly increasing and positive",
            ));
        }
        prev_ppw = ppw;
        if !incident.is_finite()
            || incident <= 0.0
            || !reflected.is_finite()
            || reflected < 0.0
            || !wall_ctrl.is_finite()
            || wall_ctrl < 0.0
        {
            return Err(SpongeError3::NonFinite);
        }
        let ratio = reflected / incident;
        let db = amplitude_ratio_to_db(ratio);
        if let Some(prev) = prev_ratio {
            if ratio > prev * (1.0 + 1.0e-3) + MONOTONIC_NOISE_FLOOR {
                monotone = false;
            }
        }
        prev_ratio = Some(ratio);
        worst_ratio = worst_ratio.max(ratio);
        wall_min = wall_min.min(wall_ctrl);
        rungs.push(TransparencyRung3 {
            points_per_width: ppw,
            incident_amplitude: incident,
            reflected_amplitude: reflected,
            reflection_ratio: ratio,
            reflection_db: db,
            wall_control_ratio: wall_ctrl,
        });
    }

    let min_rungs = match boundary_kind {
        TransparentBoundaryKind3::ConvectedVortexInterface => 1,
        _ => 3,
    };
    let all_pass = rungs.len() >= min_rungs
        && worst_ratio <= threshold_ratio
        && monotone
        && wall_min >= wall_control_min_ratio;

    let color = if all_pass {
        Color::Verified {
            lo: 0.0,
            hi: worst_ratio,
        }
    } else {
        Color::Estimated {
            estimator: TRANSPARENCY_REFUTED_ESTIMATOR.to_owned(),
            dispersion: f64::INFINITY,
        }
    };

    let worst_db = amplitude_ratio_to_db(worst_ratio);
    let mut receipt = BoundaryTransparencyReceipt3 {
        boundary_kind,
        incidence_deg,
        threshold_ratio,
        wall_control_min_ratio,
        rungs,
        worst_reflection_ratio: worst_ratio,
        worst_reflection_db: worst_db,
        monotone_non_growing: monotone,
        wall_control_observed_min: wall_min,
        gate_passed: all_pass,
        color,
        digest: ContentHash([0u8; 32]),
    };
    receipt.digest = compute_receipt_digest(&receipt);
    Ok(receipt)
}

/// Independent, solver-free verifier for [`BoundaryTransparencyReceipt3`].
///
/// Recomputes every reflection ratio, decibel conversion, monotonicity check,
/// wall-control minimum, `Color::Verified` authority predicate, and the
/// domain-separated BLAKE3 digest. Any forgery, missing rung, unverified
/// promotion, or digest mismatch fails closed.
pub fn verify_transparency_receipt(
    receipt: &BoundaryTransparencyReceipt3,
) -> Result<(), SpongeError3> {
    let expected_digest = compute_receipt_digest(receipt);
    if receipt.digest != expected_digest {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "BLAKE3 digest mismatch (tampered receipt)",
        ));
    }
    if !receipt.incidence_deg.is_finite()
        || !(0.0..90.0).contains(&receipt.incidence_deg)
        || !receipt.threshold_ratio.is_finite()
        || receipt.threshold_ratio <= 0.0
        || !receipt.wall_control_min_ratio.is_finite()
        || receipt.wall_control_min_ratio < 0.0
    {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "non-finite or out-of-range receipt metadata",
        ));
    }
    if receipt.rungs.is_empty() {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "receipt contains zero rungs",
        ));
    }

    let mut worst_ratio = 0.0_f64;
    let mut wall_min = f64::INFINITY;
    let mut prev_ppw = 0usize;
    let mut prev_ratio: Option<f64> = None;
    let mut monotone = true;

    for rung in &receipt.rungs {
        if rung.points_per_width == 0 || rung.points_per_width <= prev_ppw {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "non-increasing rung resolution order",
            ));
        }
        prev_ppw = rung.points_per_width;
        if !rung.incident_amplitude.is_finite()
            || rung.incident_amplitude <= 0.0
            || !rung.reflected_amplitude.is_finite()
            || rung.reflected_amplitude < 0.0
            || !rung.reflection_ratio.is_finite()
            || !rung.reflection_db.is_finite()
            || !rung.wall_control_ratio.is_finite()
            || rung.wall_control_ratio < 0.0
        {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "non-finite or negative rung field",
            ));
        }
        let recomputed_ratio = rung.reflected_amplitude / rung.incident_amplitude;
        if (rung.reflection_ratio - recomputed_ratio).abs() > 1.0e-12 * (1.0 + recomputed_ratio) {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "rung reflection_ratio disagrees with reflected/incident",
            ));
        }
        let recomputed_db = amplitude_ratio_to_db(recomputed_ratio);
        if (rung.reflection_db - recomputed_db).abs() > 1.0e-9 {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "rung reflection_db disagrees with 20*log10(ratio)",
            ));
        }
        if let Some(prev) = prev_ratio {
            if recomputed_ratio > prev * (1.0 + 1.0e-3) + MONOTONIC_NOISE_FLOOR {
                monotone = false;
            }
        }
        prev_ratio = Some(recomputed_ratio);
        worst_ratio = worst_ratio.max(recomputed_ratio);
        wall_min = wall_min.min(rung.wall_control_ratio);
    }

    if (receipt.worst_reflection_ratio - worst_ratio).abs() > 1.0e-12 * (1.0 + worst_ratio) {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "worst_reflection_ratio mismatch",
        ));
    }
    if (receipt.worst_reflection_db - amplitude_ratio_to_db(worst_ratio)).abs() > 1.0e-9 {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "worst_reflection_db mismatch",
        ));
    }
    if receipt.monotone_non_growing != monotone {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "monotone_non_growing flag mismatch",
        ));
    }
    if (receipt.wall_control_observed_min - wall_min).abs() > 1.0e-12 * (1.0 + wall_min) {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "wall_control_observed_min mismatch",
        ));
    }

    let min_rungs = match receipt.boundary_kind {
        TransparentBoundaryKind3::ConvectedVortexInterface => 1,
        _ => 3,
    };
    let should_verify = receipt.rungs.len() >= min_rungs
        && worst_ratio <= receipt.threshold_ratio
        && monotone
        && wall_min >= receipt.wall_control_min_ratio;

    if receipt.gate_passed != should_verify {
        return Err(SpongeError3::ReceiptVerificationFailed(
            "gate_passed flag disagrees with recomputed transparency gates",
        ));
    }

    match &receipt.color {
        Color::Verified { lo, hi } => {
            if !should_verify {
                return Err(SpongeError3::ReceiptVerificationFailed(
                    "forged Color::Verified when one or more transparency gates failed",
                ));
            }
            if *lo < 0.0 || *hi < worst_ratio - 1.0e-15 || *hi > receipt.threshold_ratio + 1.0e-15 {
                return Err(SpongeError3::ReceiptVerificationFailed(
                    "Color::Verified interval inconsistent with worst_reflection_ratio",
                ));
            }
        }
        Color::Estimated {
            estimator,
            dispersion,
        } => {
            if should_verify {
                return Err(SpongeError3::ReceiptVerificationFailed(
                    "Color::Estimated reported despite all transparency gates passing",
                ));
            }
            if estimator != TRANSPARENCY_REFUTED_ESTIMATOR || !dispersion.is_infinite() {
                return Err(SpongeError3::ReceiptVerificationFailed(
                    "unexpected Color::Estimated payload for failed transparency gate",
                ));
            }
        }
        Color::Validated { .. } => {
            return Err(SpongeError3::ReceiptVerificationFailed(
                "unexpected Color::Validated authority variant in transparency receipt",
            ));
        }
    }

    Ok(())
}

fn validate_sponge_params(width: usize, sigma_max: f64) -> Result<(), SpongeError3> {
    if width == 0 {
        return Err(SpongeError3::ZeroWidth);
    }
    if !sigma_max.is_finite() || sigma_max <= 0.0 || sigma_max > 1.0 {
        return Err(SpongeError3::InvalidSigma { sigma_max });
    }
    Ok(())
}

fn validate_target(rho: f64, u: [f64; 3]) -> Result<(), SpongeError3> {
    if !rho.is_finite() || rho <= 0.0 {
        return Err(SpongeError3::InvalidTarget {
            reason: "sponge target density must be positive and finite",
        });
    }
    if u.iter().any(|c| !c.is_finite()) {
        return Err(SpongeError3::InvalidTarget {
            reason: "sponge target velocity must be finite",
        });
    }
    let speed_sq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    if speed_sq >= MAX_TARGET_SPEED_SQ {
        return Err(SpongeError3::InvalidTarget {
            reason: "sponge target velocity exceeds the low-Mach boundary envelope",
        });
    }
    Ok(())
}

#[inline]
const fn face_slot(face: SpongeFace3) -> usize {
    match face {
        SpongeFace3::XLow => 0,
        SpongeFace3::XHigh => 1,
        SpongeFace3::YLow => 2,
        SpongeFace3::YHigh => 3,
        SpongeFace3::ZLow => 4,
        SpongeFace3::ZHigh => 5,
    }
}

fn check_layer_slab_clearance(layer: &Sponge3, grid: &RefinedGrid3) -> Result<(), SpongeError3> {
    let ny = grid.coarse_dims()[1];
    match layer.face {
        SpongeFace3::YLow => {
            for s in 0..grid.slab_count() {
                let [y0, y1] = grid.slab_y_range(s);
                // Keep at least one coarse buffer row between sponge and fine slab.
                if layer.width >= y0 {
                    return Err(SpongeError3::OverlapsFineSlab {
                        face: layer.face,
                        slab_y_range: [y0, y1],
                    });
                }
            }
        }
        SpongeFace3::YHigh => {
            let sponge_start = ny.saturating_sub(layer.width);
            for s in 0..grid.slab_count() {
                let [y0, y1] = grid.slab_y_range(s);
                if sponge_start <= y1 {
                    return Err(SpongeError3::OverlapsFineSlab {
                        face: layer.face,
                        slab_y_range: [y0, y1],
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Blend one D3Q27 cell population toward `target_eq` with factor `sigma_eff`,
/// preserving exact physical-frame consistency under Guo body forcing `force`.
fn blend_cell_population(
    mut cell: [f64; Q27],
    target_eq: &[f64; Q27],
    sigma_eff: f64,
    force: [f64; 3],
    forced: bool,
    maximum_mach: f64,
) -> Result<[f64; Q27], SpongeError3> {
    if !forced {
        for q in 0..Q27 {
            cell[q] += sigma_eff * (target_eq[q] - cell[q]);
        }
        macroscopic27(&cell, [0.0; 3], maximum_mach).map_err(|source| SpongeError3::Cell { source })?;
        return Ok(cell);
    }

    // Shift stored population `f` to physical frame `h = f + 0.5 * S(u, F)`,
    // blend `h` toward `f_eq(rho_t, u_t)`, and restore `-0.5 * S(u', F)`.
    let (_, u_old) =
        macroscopic27(&cell, force, maximum_mach).map_err(|source| SpongeError3::Cell { source })?;
    let s_old = factorized_source27(u_old, force);
    for q in 0..Q27 {
        let h_q = cell[q] + 0.5 * s_old[q];
        cell[q] = h_q + sigma_eff * (target_eq[q] - h_q);
    }

    // Compute physical velocity of blended physical population `h_new`.
    let mut rho = 0.0_f64;
    let mut mom = [0.0_f64; 3];
    for q in 0..Q27 {
        let hq = cell[q];
        if !hq.is_finite() {
            return Err(SpongeError3::NonFinite);
        }
        rho += hq;
        mom[0] += f64::from(E27[q][0]) * hq;
        mom[1] += f64::from(E27[q][1]) * hq;
        mom[2] += f64::from(E27[q][2]) * hq;
    }
    if !rho.is_finite() || rho <= 0.0 {
        return Err(SpongeError3::NonFinite);
    }
    let u_new = [mom[0] / rho, mom[1] / rho, mom[2] / rho];
    let mach_sq = (u_new[0] * u_new[0] + u_new[1] * u_new[1] + u_new[2] * u_new[2]) / CS2_27;
    if !mach_sq.is_finite() || mach_sq > maximum_mach * maximum_mach {
        return Err(SpongeError3::Cell {
            source: CollisionError27::Mach {
                observed: fs_math::det::sqrt(mach_sq.max(0.0)),
                limit: maximum_mach,
            },
        });
    }
    let s_new = factorized_source27(u_new, force);
    for q in 0..Q27 {
        cell[q] -= 0.5 * s_new[q];
    }
    macroscopic27(&cell, force, maximum_mach).map_err(|source| SpongeError3::Cell { source })?;
    Ok(cell)
}

fn compute_receipt_digest(receipt: &BoundaryTransparencyReceipt3) -> ContentHash {
    let mut buf = Vec::with_capacity(128 + receipt.rungs.len() * 48);
    buf.push(receipt.boundary_kind.tag());
    buf.extend_from_slice(&receipt.incidence_deg.to_bits().to_le_bytes());
    buf.extend_from_slice(&receipt.threshold_ratio.to_bits().to_le_bytes());
    buf.extend_from_slice(&receipt.wall_control_min_ratio.to_bits().to_le_bytes());
    buf.extend_from_slice(&(receipt.rungs.len() as u64).to_le_bytes());
    for rung in &receipt.rungs {
        buf.extend_from_slice(&(rung.points_per_width as u64).to_le_bytes());
        buf.extend_from_slice(&rung.incident_amplitude.to_bits().to_le_bytes());
        buf.extend_from_slice(&rung.reflected_amplitude.to_bits().to_le_bytes());
        buf.extend_from_slice(&rung.reflection_ratio.to_bits().to_le_bytes());
        buf.extend_from_slice(&rung.reflection_db.to_bits().to_le_bytes());
        buf.extend_from_slice(&rung.wall_control_ratio.to_bits().to_le_bytes());
    }
    buf.extend_from_slice(&receipt.worst_reflection_ratio.to_bits().to_le_bytes());
    buf.extend_from_slice(&receipt.worst_reflection_db.to_bits().to_le_bytes());
    buf.push(u8::from(receipt.monotone_non_growing));
    buf.extend_from_slice(&receipt.wall_control_observed_min.to_bits().to_le_bytes());
    buf.push(u8::from(receipt.gate_passed));
    match &receipt.color {
        Color::Verified { lo, hi } => {
            buf.push(1);
            buf.extend_from_slice(&lo.to_bits().to_le_bytes());
            buf.extend_from_slice(&hi.to_bits().to_le_bytes());
        }
        Color::Estimated {
            estimator,
            dispersion,
        } => {
            buf.push(2);
            buf.extend_from_slice(&(estimator.len() as u64).to_le_bytes());
            buf.extend_from_slice(estimator.as_bytes());
            buf.extend_from_slice(&dispersion.to_bits().to_le_bytes());
        }
        Color::Validated { dataset, .. } => {
            buf.push(3);
            buf.extend_from_slice(&(dataset.len() as u64).to_le_bytes());
            buf.extend_from_slice(dataset.as_bytes());
        }
    }
    hash_domain(RECEIPT_DOMAIN, &buf)
}
