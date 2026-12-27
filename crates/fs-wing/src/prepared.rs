//! Prepared, allocation-free lifting-surface lattice solver (`3gc12.11.20.2`).
//!
//! Replaces the per-solve allocations, private dense LU, Picard bottleneck,
//! freestream-coupled geometry hash, and Wright-only [`crate::SurfaceId`] enum
//! of the legacy entry points while keeping all legacy functions and golden
//! digests untouched.
//!
//! - Surfaces are generic (`surface_index` + human-readable label).
//! - The Weissinger-L influence matrix `A` is assembled into owned buffers and
//!   factored in place via [`fs_la::LuWorkspace`]; its 1-norm condition
//!   estimate is computed via [`fs_la::factor::lu`] (`Lu::condition_1`).
//! - The prepared factor and cached Biot–Savart kernels depend only on panel
//!   geometry, the unit wake direction, and an optional certified
//!   [`GroundPlane`]; speed, density, attitude/incident-flow changes at fixed
//!   wake direction, and Newton iterations reuse the factor with zero warm heap
//!   allocations. Changing the wake direction via [`PreparedLattice::reprepare_wake`]
//!   also reuses all owned buffers with zero heap allocations.
//! - Nonlinear strip circulation closure runs [`fs_solver::solve_fallible_newton_krylov_reuse`]
//!   over a caller-owned warm-start anchor (`&[f64]` per-panel circulation) with
//!   zero warm heap allocations and cooperative [`fs_exec::Cx`] cancellation.
//! - Forces evaluate Kutta–Joukowski `rho * Gamma_j * (V_loc_j x (b_j - a_j))`
//!   at every panel's bound midpoint **including** the full lattice-induced
//!   velocity (`horseshoe_velocity` plus optional ground image), so induced
//!   drag emerges directly from the vortex wake rather than an Oswald factor.

#![deny(unsafe_code)]

use crate::images::GroundPlane;
use crate::nonlinear::{GAMMA_TOL, StripRegime, StripSpec};
use crate::{MAX_CONDITION_EST, MAX_PANELS, Panel, Refusal, SurfaceId};
use fs_blake3::hash_domain;
use fs_exec::Cx;
use fs_la::LuWorkspace;
use fs_math::det;
use fs_solver::{
    FallibleNewtonError, FallibleNewtonWorkspace, FallibleNonlinearProblem, Globalization,
    LineSearchConfig, NewtonKrylovConfig, solve_fallible_newton_krylov_reuse,
};

const ROW_SUM_FLOOR: f64 = 1.0e-14;
const DEFAULT_SECTION_DIFF_RAD: f64 = 1.0e-6;
const DEFAULT_MAX_NEWTON_ITERS: usize = 32;

fn refuse(code: &'static str, message: String, repair: &str) -> Refusal {
    Refusal {
        code,
        message,
        ranked_repairs: vec![repair.into()],
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    let s01 = p0 + p1;
    s01 + p2
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let x1 = a[1] * b[2];
    let x2 = a[2] * b[1];
    let y1 = a[2] * b[0];
    let y2 = a[0] * b[2];
    let z1 = a[0] * b[1];
    let z2 = a[1] * b[0];
    [x1 - x2, y1 - y2, z1 - z2]
}

fn norm(a: [f64; 3]) -> f64 {
    det::sqrt(dot(a, a))
}

fn normalize_unit(v: [f64; 3], code: &'static str, what: &str) -> Result<([f64; 3], f64), Refusal> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(refuse(
            code,
            format!("{what} must be finite"),
            "supply finite velocity/direction components",
        ));
    }
    let mag = norm(v);
    if !(mag > 0.0 && mag.is_finite()) {
        return Err(refuse(
            code,
            format!("{what} must have positive finite norm"),
            "supply a non-zero velocity/direction vector",
        ));
    }
    Ok(([v[0] / mag, v[1] / mag, v[2] / mag], mag))
}

/// Generic lifting-surface descriptor (index + caller-supplied label).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenericSurface {
    /// Zero-based dense index matching `surfaces[index]`.
    pub index: usize,
    /// Human-readable surface label (non-empty).
    pub label: String,
}

impl GenericSurface {
    /// Construct a generic surface descriptor.
    #[must_use]
    pub fn new(index: usize, label: impl Into<String>) -> Self {
        Self {
            index,
            label: label.into(),
        }
    }
}

/// Generic horseshoe vortex panel independent of the Wright [`SurfaceId`] enum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenericPanel {
    /// Owning surface index into the lattice's [`GenericSurface`] table.
    pub surface_index: usize,
    /// Bound-vortex segment start `A` [m] (quarter chord).
    pub a: [f64; 3],
    /// Bound-vortex segment end `B` [m] (quarter chord).
    pub b: [f64; 3],
    /// Control (collocation) point [m] (three-quarter chord).
    pub ctrl: [f64; 3],
    /// Unit surface normal (frd convention).
    pub normal: [f64; 3],
    /// Panel span width [m].
    pub width_m: f64,
}

impl GenericPanel {
    /// Convert a legacy [`Panel`] using a dense surface index.
    #[must_use]
    pub const fn from_legacy(panel: &Panel, surface_index: usize) -> Self {
        Self {
            surface_index,
            a: panel.a,
            b: panel.b,
            ctrl: panel.ctrl,
            normal: panel.normal,
            width_m: panel.width_m,
        }
    }
}

/// Convert a slice of legacy [`Panel`] values into generic surfaces and panels,
/// preserving first-seen surface order.
#[must_use]
pub fn generic_from_legacy_panels(panels: &[Panel]) -> (Vec<GenericSurface>, Vec<GenericPanel>) {
    let mut seen: Vec<SurfaceId> = Vec::new();
    let mut surfaces: Vec<GenericSurface> = Vec::new();
    let mut out: Vec<GenericPanel> = Vec::with_capacity(panels.len());
    for panel in panels {
        let idx = if let Some(pos) = seen.iter().position(|s| *s == panel.surface) {
            pos
        } else {
            let pos = seen.len();
            seen.push(panel.surface);
            let label = match panel.surface {
                SurfaceId::WingLower => "wing_lower",
                SurfaceId::WingUpper => "wing_upper",
                SurfaceId::CanardLower => "canard_lower",
                SurfaceId::CanardUpper => "canard_upper",
                SurfaceId::Vertical => "vertical",
            };
            surfaces.push(GenericSurface::new(pos, label));
            pos
        };
        out.push(GenericPanel::from_legacy(panel, idx));
    }
    (surfaces, out)
}

/// Controls for [`PreparedLattice::solve_nonlinear_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedNewtonControls {
    /// Componentwise relative/scaled circulation tolerance (defaults to [`GAMMA_TOL`]).
    pub gamma_tol: f64,
    /// Maximum outer Newton iterations (defaults to 32).
    pub max_iterations: usize,
    /// Centered finite-difference step for `d(cl)/d(alpha_eff)` [rad] (defaults to `1e-6`).
    pub section_diff_rad: f64,
    /// Maximum Eisenstat–Walker inner FGMRES forcing term (defaults to `1e-8` for quadratic Newton).
    pub forcing_maximum: f64,
}

impl Default for PreparedNewtonControls {
    fn default() -> Self {
        Self {
            gamma_tol: GAMMA_TOL,
            max_iterations: DEFAULT_MAX_NEWTON_ITERS,
            section_diff_rad: DEFAULT_SECTION_DIFF_RAD,
            forcing_maximum: 1.0e-8,
        }
    }
}

impl PreparedNewtonControls {
    fn admit(self) -> Result<(), Refusal> {
        if !(self.gamma_tol.is_finite() && self.gamma_tol > 0.0)
            || self.max_iterations == 0
            || self.max_iterations > 256
            || !(self.section_diff_rad.is_finite()
                && self.section_diff_rad > 0.0
                && self.section_diff_rad <= 1.0e-2)
            || !(self.forcing_maximum.is_finite()
                && self.forcing_maximum > 0.0
                && self.forcing_maximum < 1.0)
        {
            return Err(refuse(
                "prepared-newton-controls-invalid",
                "invalid tolerance, iteration cap, stencil, or forcing bound".into(),
                "supply finite positive controls with max_iterations in 1..=256",
            ));
        }
        Ok(())
    }
}

/// Caller-owned reusable output buffer populated in place by [`PreparedLattice`]
/// with zero warm heap allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedSolution {
    /// Converged/solved circulation per panel [m^2/s].
    pub gamma: Vec<f64>,
    /// Effective incidence per strip [rad] (empty after linear-only solve if no strips declared).
    pub alpha_eff_rad: Vec<f64>,
    /// Section regime per strip (all `Attached` for linear solve).
    pub regimes: Vec<StripRegime>,
    /// Per-surface circulatory force `[Fx, Fy, Fz]` [N] including induced velocity at bound midpoints.
    pub surface_forces_n: Vec<[f64; 3]>,
    /// Per-surface negative body-z lift `-Fz` [N] using un-induced incident velocity (legacy parity).
    pub surface_freestream_lift_n: Vec<f64>,
    /// Total circulatory force `[Fx, Fy, Fz]` [N] in body frame, **including** bound-midpoint induced velocity.
    pub total_force_n: [f64; 3],
    /// Total circulatory force `[Fx, Fy, Fz]` [N] using un-induced incident velocity (legacy parity).
    pub freestream_force_n: [f64; 3],
    /// Negative body-z force `-total_force_n[2]` [N].
    pub total_lift_n: f64,
    /// Negative body-z force `-freestream_force_n[2]` [N] (matches legacy `SolveReport`/`NonlinearReport`).
    pub freestream_lift_n: f64,
    /// Wind-axis lift [N] perpendicular to `freestream` opposing `+z`.
    pub wind_lift_n: f64,
    /// Emergent induced drag `-dot(total_force_n, freestream_hat)` [N] (positive aft, opposing `stream`).
    pub induced_drag_n: f64,
    /// 1-norm condition estimate of the prepared influence matrix (from `fs_la::factor::Lu::condition_1`).
    pub condition_est: f64,
    /// Final nonlinear strip residual (0 for linear solve).
    pub residual: f64,
    /// Outer Newton iterations used (0 for linear solve).
    pub iterations: u32,
    /// BLAKE3 digest of per-strip regimes (zero-alloc branch identity).
    pub branch_digest: [u8; 32],
}

impl PreparedSolution {
    /// Pre-allocate all output buffers for `lattice` so even the first solve
    /// performs zero heap allocations.
    #[must_use]
    pub fn for_lattice(lattice: &PreparedLattice) -> Self {
        let n_panels = lattice.panel_count();
        let n_strips = lattice.strip_count();
        let n_surfaces = lattice.surface_count();
        Self {
            gamma: vec![0.0; n_panels],
            alpha_eff_rad: vec![0.0; n_strips],
            regimes: vec![StripRegime::Attached; n_strips],
            surface_forces_n: vec![[0.0; 3]; n_surfaces],
            surface_freestream_lift_n: vec![0.0; n_surfaces],
            ..Self::default()
        }
    }

    /// Lowercase hex spelling of [`Self::branch_digest`] matching legacy `branch_id`.
    #[must_use]
    pub fn branch_id_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.branch_digest {
            use core::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }
}

/// Reusable prepared Weissinger-L + nonlinear lifting-line lattice.
///
/// The geometry digest intentionally excludes the freestream velocity so
/// attitude, speed, and density updates do not invalidate geometry identity.
#[derive(Debug)]
pub struct PreparedLattice {
    surfaces: Vec<GenericSurface>,
    panels: Vec<GenericPanel>,
    /// Flat CSR strip -> panel ownership (`strip_offsets.len() == n_strips + 1`).
    strip_offsets: Vec<usize>,
    strip_panels: Vec<usize>,
    strip_chords_m: Vec<f64>,
    strip_twists_rad: Vec<f64>,
    /// Unit wake direction currently assembled into `influence`, `trailing_vel`, `midpoint_vel`.
    wake_dir: [f64; 3],
    /// Optional certified flat ground plane for exact mirror images.
    ground: Option<GroundPlane>,
    /// Geometry-only BLAKE3 identity (independent of freestream!).
    geometry_digest: [u8; 32],
    /// `n_panels * n_panels` row-major influence matrix `A`.
    influence: Vec<f64>,
    /// Owned dense partial-pivot LU workspace from `fs-la`.
    lu: LuWorkspace,
    /// 1-norm condition estimate computed by `fs_la::factor::Lu::condition_1`.
    condition_est: f64,
    /// `n_strips * n_panels` trailing-legs-only induced velocity at each strip's front midpoint.
    trailing_vel: Vec<[f64; 3]>,
    /// `n_panels * n_panels` full horseshoe induced velocity at each panel's bound midpoint.
    midpoint_vel: Vec<[f64; 3]>,
    /// Pre-allocated scratch buffers (never grown on warm solves).
    rhs: Vec<f64>,
    linear_gamma: Vec<f64>,
    row_ratios: Vec<f64>,
    strip_gamma_init: Vec<f64>,
    strip_downwash: Vec<f64>,
    strip_alpha_inc: Vec<f64>,
    strip_speed: Vec<f64>,
    strip_residual: Vec<f64>,
    regime_bytes: Vec<u8>,
    newton_ws: FallibleNewtonWorkspace,
    /// Pre-sized `FallibleNewtonWorkspace` max_iterations parameter.
    reserved_newton_iters: usize,
}

#[derive(Clone, Copy, Debug)]
struct StripError(&'static str, usize, f64);

impl core::fmt::Display for StripError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} at strip {} (alpha_eff={})", self.0, self.1, self.2)
    }
}

struct StripNewtonProblem<'a, F> {
    n_strips: usize,
    chords_m: &'a [f64],
    twists_rad: &'a [f64],
    alpha_inc: &'a [f64],
    speeds_mps: &'a [f64],
    /// Row-major `n_strips * n_strips` strip-to-strip trailing `w_z` per unit strip circulation.
    strip_downwash: &'a [f64],
    diff_rad: f64,
    closure: &'a F,
}

impl<F> StripNewtonProblem<'_, F>
where
    F: Fn(usize, f64) -> (f64, StripRegime),
{
    fn induced_z(&self, s: usize, x: &[f64]) -> f64 {
        let row = &self.strip_downwash[s * self.n_strips..(s + 1) * self.n_strips];
        let mut w = 0.0;
        for (k, &coeff) in row.iter().enumerate() {
            let term = x[k] * coeff;
            w += term;
        }
        w
    }

    fn eval_cl(&self, s: usize, alpha_eff: f64) -> Result<(f64, StripRegime), StripError> {
        let (cl, regime) = (self.closure)(s, alpha_eff);
        if !cl.is_finite() {
            return Err(StripError(
                "non-finite cl from section closure",
                s,
                alpha_eff,
            ));
        }
        Ok((cl, regime))
    }
}

impl<F> FallibleNonlinearProblem for StripNewtonProblem<'_, F>
where
    F: Fn(usize, f64) -> (f64, StripRegime),
{
    type Error = StripError;

    fn dimension(&self) -> usize {
        self.n_strips
    }

    fn residual(&self, x: &[f64], out: &mut [f64], cx: &Cx<'_>) -> Result<(), Self::Error> {
        cx.checkpoint()
            .map_err(|_| StripError("cancelled", 0, 0.0))?;
        for s in 0..self.n_strips {
            let v = self.speeds_mps[s];
            let w = self.induced_z(s, x);
            let alpha_eff = self.alpha_inc[s] + self.twists_rad[s] + (w / v);
            let (cl, _) = self.eval_cl(s, alpha_eff)?;
            let target = -0.5 * v * self.chords_m[s] * cl;
            let res = x[s] - target;
            if !res.is_finite() {
                return Err(StripError("non-finite strip residual", s, alpha_eff));
            }
            out[s] = res;
        }
        Ok(())
    }

    fn jacobian_apply(
        &self,
        x: &[f64],
        direction: &[f64],
        out: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        cx.checkpoint()
            .map_err(|_| StripError("cancelled", 0, 0.0))?;
        let h = self.diff_rad;
        let inv_2h = 0.5 / h;
        for s in 0..self.n_strips {
            let v = self.speeds_mps[s];
            let w = self.induced_z(s, x);
            let dw = self.induced_z(s, direction);
            let alpha_eff = self.alpha_inc[s] + self.twists_rad[s] + (w / v);
            let (cl_plus, _) = self.eval_cl(s, alpha_eff + h)?;
            let (cl_minus, _) = self.eval_cl(s, alpha_eff - h)?;
            let dcl_da = (cl_plus - cl_minus) * inv_2h;
            let factor = 0.5 * self.chords_m[s] * dcl_da;
            let val = direction[s] + factor * dw;
            if !val.is_finite() {
                return Err(StripError("non-finite Jacobian action", s, alpha_eff));
            }
            out[s] = val;
        }
        Ok(())
    }
}

fn compute_geometry_digest(
    panels: &[GenericPanel],
    strip_offsets: &[usize],
    strip_panels: &[usize],
    strip_chords_m: &[f64],
    strip_twists_rad: &[f64],
) -> [u8; 32] {
    let mut payload = Vec::with_capacity(panels.len() * 112 + strip_panels.len() * 8 + 64);
    payload.extend_from_slice(&(panels.len() as u64).to_le_bytes());
    for p in panels {
        payload.extend_from_slice(&(p.surface_index as u64).to_le_bytes());
        for v in
            p.a.iter()
                .chain(p.b.iter())
                .chain(p.ctrl.iter())
                .chain(p.normal.iter())
        {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        payload.extend_from_slice(&p.width_m.to_bits().to_le_bytes());
    }
    payload.extend_from_slice(&(strip_chords_m.len() as u64).to_le_bytes());
    for &off in strip_offsets {
        payload.extend_from_slice(&(off as u64).to_le_bytes());
    }
    for &idx in strip_panels {
        payload.extend_from_slice(&(idx as u64).to_le_bytes());
    }
    for &c in strip_chords_m {
        payload.extend_from_slice(&c.to_bits().to_le_bytes());
    }
    for &tw in strip_twists_rad {
        payload.extend_from_slice(&tw.to_bits().to_le_bytes());
    }
    hash_domain("org.frankensim.fs-wing.prepared-geometry.v1", &payload).0
}

pub(crate) fn admit_ground_generic(
    ground: &GroundPlane,
    panels: &[GenericPanel],
) -> Result<(), Refusal> {
    ground.admit()?;
    for (idx, p) in panels.iter().enumerate() {
        if ground.clearance_m(p.ctrl) <= 0.0
            || ground.clearance_m(p.a) <= 0.0
            || ground.clearance_m(p.b) <= 0.0
        {
            return Err(refuse(
                "aircraft-below-ground",
                format!(
                    "panel {idx} (surface {}) at/below the certified ground plane",
                    p.surface_index
                ),
                "ensure every panel endpoint and control point lies strictly above the ground plane",
            ));
        }
    }
    Ok(())
}

impl PreparedLattice {
    /// Prepare a generic multi-surface lattice, assembling and factoring its
    /// influence matrix on [`fs_la::LuWorkspace`] and evaluating `condition_1`
    /// via [`fs_la::factor::lu`].
    ///
    /// `strips` may be empty when only linear solves are needed; nonlinear
    /// closure requires a complete disjoint strip partition covering every panel.
    ///
    /// # Errors
    /// Refuses invalid surface/panel/strip layouts, panel count above
    /// [`MAX_PANELS`], invalid wake/ground geometry, singular pivots, or
    /// condition estimates above [`MAX_CONDITION_EST`].
    pub fn new(
        surfaces: Vec<GenericSurface>,
        panels: Vec<GenericPanel>,
        strips: &[StripSpec],
        wake_direction: [f64; 3],
        ground: Option<GroundPlane>,
    ) -> Result<Self, Refusal> {
        let n = panels.len();
        if n == 0 || n > MAX_PANELS {
            return Err(refuse(
                "panel-count-invalid",
                format!("{n} (must be in 1..={MAX_PANELS})"),
                "supply between 1 and MAX_PANELS panels",
            ));
        }
        if surfaces.is_empty() {
            return Err(refuse(
                "layout-invalid",
                "at least one surface descriptor is required".into(),
                "provide one GenericSurface per dense surface_index",
            ));
        }
        for (expected, surf) in surfaces.iter().enumerate() {
            if surf.index != expected || surf.label.trim().is_empty() {
                return Err(refuse(
                    "layout-invalid",
                    format!("surface index {} mismatch or empty label", surf.index),
                    "supply dense 0..n_surfaces GenericSurface descriptors with non-empty labels",
                ));
            }
        }
        for (idx, p) in panels.iter().enumerate() {
            let finite =
                p.a.iter()
                    .chain(p.b.iter())
                    .chain(p.ctrl.iter())
                    .chain(p.normal.iter())
                    .all(|x| x.is_finite())
                    && p.width_m.is_finite()
                    && p.width_m > 0.0;
            let nmag = norm(p.normal);
            if p.surface_index >= surfaces.len()
                || !finite
                || (nmag - 1.0).abs() > 1.0e-6
                || norm(sub(p.b, p.a)) == 0.0
            {
                return Err(refuse(
                    "panel-invalid",
                    format!("panel {idx} geometry, normal, width, or surface_index invalid"),
                    "finite geometry, unit normal, positive width, valid surface_index",
                ));
            }
        }
        let (wake_dir, _) = normalize_unit(wake_direction, "freestream-invalid", "wake direction")?;
        if let Some(g) = ground.as_ref() {
            admit_ground_generic(g, &panels)?;
        }

        let mut strip_offsets = Vec::with_capacity(strips.len() + 1);
        let mut strip_panels = Vec::with_capacity(if strips.is_empty() { 0 } else { n });
        let mut strip_chords_m = Vec::with_capacity(strips.len());
        let mut strip_twists_rad = Vec::with_capacity(strips.len());
        strip_offsets.push(0);
        if !strips.is_empty() {
            let mut owned = vec![false; n];
            for (s_idx, s) in strips.iter().enumerate() {
                if s.panel_indices.is_empty()
                    || !(s.chord_m.is_finite() && s.chord_m > 0.0)
                    || !s.twist_rad.is_finite()
                {
                    return Err(refuse(
                        "strips-invalid",
                        format!("strip {s_idx} empty or invalid chord/twist"),
                        "provide non-empty strips with finite positive chord and finite twist",
                    ));
                }
                for &p_idx in &s.panel_indices {
                    if p_idx >= n || owned[p_idx] {
                        return Err(refuse(
                            "strips-invalid",
                            format!("panel {p_idx} out of range or doubly owned"),
                            "every panel must belong to exactly one strip",
                        ));
                    }
                    owned[p_idx] = true;
                    strip_panels.push(p_idx);
                }
                strip_offsets.push(strip_panels.len());
                strip_chords_m.push(s.chord_m);
                strip_twists_rad.push(s.twist_rad);
            }
            if owned.iter().any(|&flag| !flag) {
                return Err(refuse(
                    "strips-invalid",
                    "every panel must belong to exactly one strip".into(),
                    "assign all panels to strips",
                ));
            }
        }

        let n_strips = strip_chords_m.len();
        let geometry_digest = compute_geometry_digest(
            &panels,
            &strip_offsets,
            &strip_panels,
            &strip_chords_m,
            &strip_twists_rad,
        );
        let lu = LuWorkspace::new(n).map_err(|e| {
            refuse(
                "influence-workspace",
                format!("failed to allocate LU workspace: {e}"),
                "reduce panel count",
            )
        })?;

        let n_strip_panels = strip_panels.len();
        let mut lattice = Self {
            surfaces,
            panels,
            strip_offsets,
            strip_panels,
            strip_chords_m,
            strip_twists_rad,
            wake_dir,
            ground,
            geometry_digest,
            influence: vec![0.0; n * n],
            lu,
            condition_est: 0.0,
            trailing_vel: vec![[0.0; 3]; n_strips * n],
            midpoint_vel: vec![[0.0; 3]; n * n],
            rhs: vec![0.0; n],
            linear_gamma: vec![0.0; n],
            row_ratios: vec![0.0; n_strip_panels],
            strip_gamma_init: vec![0.0; n_strips],
            strip_downwash: vec![0.0; n_strips * n_strips],
            strip_alpha_inc: vec![0.0; n_strips],
            strip_speed: vec![0.0; n_strips],
            strip_residual: vec![0.0; n_strips],
            regime_bytes: vec![0u8; n_strips],
            newton_ws: FallibleNewtonWorkspace::default(),
            reserved_newton_iters: 0,
        };
        lattice.assemble_and_factor(true)?;
        Ok(lattice)
    }

    /// Construct from legacy [`Panel`] slice (`SurfaceId` converted to dense generic indices).
    ///
    /// # Errors
    /// Same admission refusals as [`Self::new`].
    pub fn from_legacy(
        panels: &[Panel],
        strips: &[StripSpec],
        wake_direction: [f64; 3],
        ground: Option<GroundPlane>,
    ) -> Result<Self, Refusal> {
        let (surfaces, generic_panels) = generic_from_legacy_panels(panels);
        Self::new(surfaces, generic_panels, strips, wake_direction, ground)
    }

    /// Update the unit wake direction and/or ground plane in place, reusing all
    /// owned buffers and factoring in place on [`fs_la::LuWorkspace`] with
    /// **zero heap allocations**.
    ///
    /// Note: `compute_condition` invokes `fs_la::factor::lu(...).condition_1(...)`
    /// when `true` (cold check); pass `false` on real-time zero-allocation hot steps
    /// to retain the in-place `LuWorkspace::factor` check without temporary allocations.
    ///
    /// # Errors
    /// Refuses invalid wake direction, panels at/below the ground plane, singular
    /// pivots, or (when `compute_condition` is `true`) condition above [`MAX_CONDITION_EST`].
    pub fn reprepare_wake(
        &mut self,
        wake_direction: [f64; 3],
        ground: Option<GroundPlane>,
        compute_condition: bool,
    ) -> Result<(), Refusal> {
        let (wake_dir, _) = normalize_unit(wake_direction, "freestream-invalid", "wake direction")?;
        if let Some(g) = ground.as_ref() {
            admit_ground_generic(g, &self.panels)?;
        }
        self.wake_dir = wake_dir;
        self.ground = ground;
        self.assemble_and_factor(compute_condition)
    }

    /// Refresh the moving image operator, polling cancellation between rows.
    /// A refusal leaves only transient workspace partially prepared; callers
    /// must not reuse it until a complete refresh succeeds.
    #[cfg(feature = "component")]
    pub(crate) fn reprepare_ground(
        &mut self,
        wake_direction: [f64; 3],
        ground: GroundPlane,
        cx: &Cx<'_>,
    ) -> Result<(), Refusal> {
        let (wake_dir, _) = normalize_unit(wake_direction, "freestream-invalid", "wake direction")?;
        admit_ground_generic(&ground, &self.panels)?;
        self.wake_dir = wake_dir;
        self.ground = Some(ground);
        self.assemble_and_factor_checked(false, Some(cx))
    }

    fn assemble_and_factor(&mut self, compute_condition: bool) -> Result<(), Refusal> {
        self.assemble_and_factor_checked(compute_condition, None)
    }

    fn assemble_and_factor_checked(
        &mut self,
        compute_condition: bool,
        cx: Option<&Cx<'_>>,
    ) -> Result<(), Refusal> {
        let checkpoint = || {
            if let Some(cx) = cx {
                cx.checkpoint().map_err(|_| {
                    refuse("cancelled", "lattice refresh cancelled".into(), "retry")
                })?;
            }
            Ok::<(), Refusal>(())
        };
        let n = self.panels.len();
        let stream = self.wake_dir;
        let ground = self.ground;
        for i in 0..n {
            checkpoint()?;
            let pi = &self.panels[i];
            let mid_i = [
                0.5 * (pi.a[0] + pi.b[0]),
                0.5 * (pi.a[1] + pi.b[1]),
                0.5 * (pi.a[2] + pi.b[2]),
            ];
            for j in 0..n {
                let pj = &self.panels[j];
                let v_ctrl = match ground {
                    Some(g) => g.horseshoe_with_image(pi.ctrl, pj.a, pj.b, stream),
                    None => crate::horseshoe_velocity(pi.ctrl, pj.a, pj.b, stream),
                };
                self.influence[i * n + j] = dot(v_ctrl, pi.normal);

                let v_mid = match ground {
                    Some(g) => g.horseshoe_with_image(mid_i, pj.a, pj.b, stream),
                    None => crate::horseshoe_velocity(mid_i, pj.a, pj.b, stream),
                };
                self.midpoint_vel[i * n + j] = v_mid;
            }
        }
        let n_strips = self.strip_chords_m.len();
        for s in 0..n_strips {
            checkpoint()?;
            let front = &self.panels[self.strip_panels[self.strip_offsets[s]]];
            let mid_s = [
                0.5 * (front.a[0] + front.b[0]),
                0.5 * (front.a[1] + front.b[1]),
                0.5 * (front.a[2] + front.b[2]),
            ];
            for j in 0..n {
                let pj = &self.panels[j];
                let mut v_trail = crate::trailing_velocity_pub(mid_s, pj.a, pj.b, stream);
                if let Some(g) = ground {
                    let img = g.image_horseshoe_velocity(mid_s, pj.a, pj.b, stream);
                    v_trail = add(v_trail, img);
                }
                self.trailing_vel[s * n + j] = v_trail;
            }
        }
        checkpoint()?;
        self.lu.factor(&self.influence).map_err(|e| {
            refuse(
                "influence-singular",
                format!("fs_la::LuWorkspace factorization failed: {e}"),
                "degenerate panel geometry (coincident strips?)",
            )
        })?;
        if compute_condition {
            let cond = fs_la::factor::lu(&self.influence, n)
                .map_err(|e| {
                    refuse(
                        "influence-singular",
                        format!("fs_la::factor::lu failed: {e:?}"),
                        "degenerate panel geometry (coincident strips?)",
                    )
                })?
                .condition_1(&self.influence);
            if !cond.is_finite() || cond > MAX_CONDITION_EST {
                return Err(refuse(
                    "influence-ill-conditioned",
                    format!("fs-la condition_1 {cond:e} exceeds {MAX_CONDITION_EST:e}"),
                    "geometry near-degenerate; check gap/spacing",
                ));
            }
            self.condition_est = cond;
        }
        checkpoint()?;
        Ok(())
    }

    /// Number of declared generic lifting surfaces.
    #[must_use]
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    /// Borrow surface descriptors.
    #[must_use]
    pub fn surfaces(&self) -> &[GenericSurface] {
        &self.surfaces
    }

    /// Number of horseshoe panels.
    #[must_use]
    pub fn panel_count(&self) -> usize {
        self.panels.len()
    }

    /// Borrow generic panels.
    #[must_use]
    pub fn panels(&self) -> &[GenericPanel] {
        &self.panels
    }

    /// Number of spanwise strips (0 if prepared for linear-only use).
    #[must_use]
    pub fn strip_count(&self) -> usize {
        self.strip_chords_m.len()
    }

    /// Geometry-only BLAKE3 digest (independent of freestream velocity).
    #[must_use]
    pub const fn geometry_digest(&self) -> [u8; 32] {
        self.geometry_digest
    }

    /// Active unit wake direction.
    #[must_use]
    pub const fn wake_direction(&self) -> [f64; 3] {
        self.wake_dir
    }

    #[cfg(feature = "component")]
    pub(crate) fn strip_offsets(&self) -> &[usize] {
        &self.strip_offsets
    }

    #[cfg(feature = "component")]
    pub(crate) fn strip_panels(&self) -> &[usize] {
        &self.strip_panels
    }

    #[cfg(feature = "component")]
    pub(crate) fn strip_chords_m(&self) -> &[f64] {
        &self.strip_chords_m
    }

    #[cfg(feature = "component")]
    pub(crate) fn strip_twists_rad(&self) -> &[f64] {
        &self.strip_twists_rad
    }

    /// The three-quarter-chord point of strip `s`, for rows spaced evenly along the chord as
    /// [`crate::flat_surface`] lays them.
    #[cfg(feature = "component")]
    pub(crate) fn strip_aft_point(&self, s: usize) -> [f64; 3] {
        let (start, end) = (self.strip_offsets[s], self.strip_offsets[s + 1]);
        let front = &self.panels[self.strip_panels[start]];
        // Bound vortex and control point of the front row are half a row apart.
        let half_rows = 1.5 * (end - start) as f64 - 0.5;
        core::array::from_fn(|i| {
            let bound = 0.5 * (front.a[i] + front.b[i]);
            bound + (front.ctrl[i] - bound) * half_rows
        })
    }

    /// The velocity unit circulation on panel `j` adds to the stream that the section of strip `s` meets.
    ///
    /// The section's own polar already holds the flow its own bound vortex makes, so the strip's own surface
    /// counts with its trailing legs, at the bound vortex: the classical lifting line. Every other surface, and
    /// every image in the ground, is an outside flow that varies along the chord. A thin section answers to such
    /// a flow through its value at the three-quarter chord (Pistolesi), where the whole horseshoe counts, bound
    /// vortex included. Without that vortex the lift of a biplane of gap one chord rises about a fifth too
    /// steeply with angle.
    #[cfg(feature = "component")]
    pub(crate) fn section_wash(&self, s: usize, j: usize) -> [f64; 3] {
        let front = &self.panels[self.strip_panels[self.strip_offsets[s]]];
        let panel = &self.panels[j];
        let own = front.surface_index == panel.surface_index;
        if own && self.ground.is_none() {
            return self.trailing_vel[s * self.panels.len() + j];
        }
        let aft = self.strip_aft_point(s);
        let real = if own {
            let bound = core::array::from_fn(|i| 0.5 * (front.a[i] + front.b[i]));
            crate::trailing_velocity_pub(bound, panel.a, panel.b, self.wake_dir)
        } else {
            crate::horseshoe_velocity(aft, panel.a, panel.b, self.wake_dir)
        };
        match self.ground {
            Some(g) => add(
                real,
                g.image_horseshoe_velocity(aft, panel.a, panel.b, self.wake_dir),
            ),
            None => real,
        }
    }

    #[cfg(feature = "component")]
    pub(crate) fn midpoint_vel(&self) -> &[[f64; 3]] {
        &self.midpoint_vel
    }

    /// Solve unit normal inflow `A * gamma = 1` using the prepared LU factor and
    /// return normalized per-strip chordwise load ratios summing to `1.0`.
    #[cfg(feature = "component")]
    pub(crate) fn unit_normal_row_ratios(&mut self) -> Result<Vec<f64>, Refusal> {
        let mut ratios = vec![0.0_f64; self.panels.len()];
        self.unit_normal_row_ratios_into(&mut ratios)?;
        Ok(ratios)
    }

    /// Same unit-normal solve in caller-owned storage, including after a
    /// ground-image refresh. Slots follow the CSR strip-to-panel ordering.
    #[cfg(feature = "component")]
    pub(crate) fn unit_normal_row_ratios_into(
        &mut self,
        ratios: &mut [f64],
    ) -> Result<(), Refusal> {
        if ratios.len() != self.panels.len() {
            return Err(refuse(
                "strips-invalid",
                "row-ratio buffer must have one entry per panel".into(),
                "size the row-ratio buffer to panel_count()",
            ));
        }
        let n_strips = self.strip_chords_m.len();
        self.rhs.fill(1.0);
        self.lu
            .solve_factored_into(&self.rhs, &mut self.linear_gamma)
            .map_err(|e| {
                refuse(
                    "influence-solve-failed",
                    format!("prepared LU unit-normal solve failed: {e}"),
                    "check lattice conditioning",
                )
            })?;
        for s in 0..n_strips {
            let start = self.strip_offsets[s];
            let end = self.strip_offsets[s + 1];
            let count = end - start;
            let mut total = 0.0_f64;
            for &p_idx in &self.strip_panels[start..end] {
                total += self.linear_gamma[p_idx];
            }
            if total.abs() > ROW_SUM_FLOOR {
                for slot in start..end {
                    ratios[slot] = self.linear_gamma[self.strip_panels[slot]] / total;
                }
            } else {
                let share = 1.0 / (count as f64);
                for slot in start..end {
                    ratios[slot] = share;
                }
            }
        }
        Ok(())
    }

    /// Active optional ground plane.
    #[must_use]
    pub const fn ground(&self) -> Option<GroundPlane> {
        self.ground
    }

    /// 1-norm condition estimate of the prepared influence matrix (from `fs-la`).
    #[must_use]
    pub const fn condition_est(&self) -> f64 {
        self.condition_est
    }

    /// Solve the linear Weissinger-L system in place reusing the factored
    /// [`fs_la::LuWorkspace`], computing Kutta–Joukowski forces with bound-midpoint
    /// induced velocities (yielding emergent `induced_drag_n`). Performs **zero
    /// heap allocations** when `out` was constructed with [`PreparedSolution::for_lattice`].
    ///
    /// # Errors
    /// Refuses non-positive/non-finite density, zero/non-finite freestream, or
    /// mismatched pre-sized `out` buffer capacity on failure.
    pub fn solve_linear_into(
        &mut self,
        freestream_mps: [f64; 3],
        rho_kg_m3: f64,
        out: &mut PreparedSolution,
    ) -> Result<(), Refusal> {
        let (stream, _) = normalize_unit(freestream_mps, "freestream-invalid", "freestream")?;
        if !(rho_kg_m3.is_finite() && rho_kg_m3 > 0.0) {
            return Err(refuse(
                "freestream-invalid",
                format!("density {rho_kg_m3} must be positive and finite"),
                "supply positive air density in kg/m^3",
            ));
        }
        let n = self.panels.len();
        for (i, p) in self.panels.iter().enumerate() {
            self.rhs[i] = -dot(freestream_mps, p.normal);
        }
        self.lu
            .solve_factored_into(&self.rhs, &mut self.linear_gamma)
            .map_err(|e| {
                refuse(
                    "influence-solve-failed",
                    format!("prepared LU back-substitution failed: {e}"),
                    "re-factor influence matrix or check freestream magnitude",
                )
            })?;
        ensure_solution_len(out, n, self.strip_chords_m.len(), self.surfaces.len());
        out.gamma.copy_from_slice(&self.linear_gamma);
        out.alpha_eff_rad.fill(0.0);
        out.regimes.fill(StripRegime::Attached);
        self.accumulate_forces(freestream_mps, stream, rho_kg_m3, out)?;
        out.condition_est = self.condition_est;
        out.residual = 0.0;
        out.iterations = 0;
        self.regime_bytes.fill(0);
        out.branch_digest = hash_domain("org.frankensim.fs-wing.branch.v1", &self.regime_bytes).0;
        Ok(())
    }

    /// Solve the nonlinear strip section closure via [`fs_solver::solve_fallible_newton_krylov_reuse`],
    /// reusing the prepared [`fs_la::LuWorkspace`] factor for chordwise row-split
    /// ratios and reusing [`FallibleNewtonWorkspace`] across calls.
    ///
    /// Performs **zero heap allocations** on every warm solve (after one solve
    /// with at least `controls.max_iterations`). Passing `warm_start = Some(prev_gamma)`
    /// anchors Newton directly at the caller's previous panel circulation.
    ///
    /// # Errors
    /// Refuses lattices without strips, invalid controls/density/freestream,
    /// invalid `warm_start` length or finiteness, non-forward flow (`u <= 0`),
    /// non-finite closure outputs, cancellation via `cx`, or non-convergence.
    pub fn solve_nonlinear_into<F>(
        &mut self,
        freestream_mps: [f64; 3],
        rho_kg_m3: f64,
        closure: &F,
        warm_start: Option<&[f64]>,
        controls: PreparedNewtonControls,
        cx: &Cx<'_>,
        out: &mut PreparedSolution,
    ) -> Result<(), Refusal>
    where
        F: Fn(usize, f64) -> (f64, StripRegime),
    {
        cx.checkpoint()
            .map_err(|_| refuse("cancelled", "solve cancelled".into(), "retry"))?;
        controls.admit()?;
        let n_strips = self.strip_chords_m.len();
        if n_strips == 0 {
            return Err(refuse(
                "strips-invalid",
                "nonlinear closure requires declared strips".into(),
                "construct PreparedLattice with a complete strip partition",
            ));
        }
        let (stream, _) = normalize_unit(freestream_mps, "freestream-invalid", "freestream")?;
        if !(rho_kg_m3.is_finite() && rho_kg_m3 > 0.0) {
            return Err(refuse(
                "freestream-invalid",
                format!("density {rho_kg_m3} must be positive and finite"),
                "supply positive air density in kg/m^3",
            ));
        }
        let speed_xz = det::sqrt(
            freestream_mps[0] * freestream_mps[0] + freestream_mps[2] * freestream_mps[2],
        );
        if !(freestream_mps[0] > 0.0 && speed_xz > 0.0 && speed_xz.is_finite()) {
            return Err(refuse(
                "incident-flow-invalid",
                format!("invalid/reversed chordwise flow {freestream_mps:?}"),
                "supply positive finite forward velocity component",
            ));
        }
        let n = self.panels.len();
        if let Some(ws) = warm_start
            && (ws.len() != n || !ws.iter().all(|v| v.is_finite()))
        {
            return Err(refuse(
                "strips-invalid",
                "warm_start must have one finite circulation per panel".into(),
                "pass previous solution.gamma of length panel_count()",
            ));
        }

        // Reuse the prepared LU factor to obtain linear chordwise row-split ratios
        // and cold-start strip circulation (zero allocations).
        for (i, p) in self.panels.iter().enumerate() {
            self.rhs[i] = -dot(freestream_mps, p.normal);
        }
        self.lu
            .solve_factored_into(&self.rhs, &mut self.linear_gamma)
            .map_err(|e| {
                refuse(
                    "influence-solve-failed",
                    format!("prepared LU back-substitution failed: {e}"),
                    "re-factor influence matrix",
                )
            })?;

        let alpha_inc = det::atan2(freestream_mps[2], freestream_mps[0]);
        for s in 0..n_strips {
            let start = self.strip_offsets[s];
            let end = self.strip_offsets[s + 1];
            let count = end - start;
            let mut total = 0.0;
            for &p_idx in &self.strip_panels[start..end] {
                total += self.linear_gamma[p_idx];
            }
            if total.abs() > ROW_SUM_FLOOR {
                for slot in start..end {
                    self.row_ratios[slot] = self.linear_gamma[self.strip_panels[slot]] / total;
                }
            } else {
                let share = 1.0 / (count as f64);
                for slot in start..end {
                    self.row_ratios[slot] = share;
                }
            }
            self.strip_gamma_init[s] = match warm_start {
                Some(ws) => {
                    let mut sum = 0.0;
                    for &p_idx in &self.strip_panels[start..end] {
                        sum += ws[p_idx];
                    }
                    sum
                }
                None => total,
            };
            self.strip_alpha_inc[s] = alpha_inc;
            self.strip_speed[s] = speed_xz;
        }

        // Collapse panel trailing z-downwash matrix into n_strips x n_strips strip operator.
        for s in 0..n_strips {
            let trail_row = &self.trailing_vel[s * n..(s + 1) * n];
            for k in 0..n_strips {
                let start = self.strip_offsets[k];
                let end = self.strip_offsets[k + 1];
                let mut acc = 0.0;
                for slot in start..end {
                    let p_idx = self.strip_panels[slot];
                    let term = trail_row[p_idx][2] * self.row_ratios[slot];
                    acc += term;
                }
                self.strip_downwash[s * n_strips + k] = acc;
            }
        }

        let max_iters = controls.max_iterations.max(self.reserved_newton_iters);
        let config = NewtonKrylovConfig {
            absolute_tolerance: 0.25 * controls.gamma_tol,
            relative_tolerance: 0.0,
            linear_restart: n_strips.min(64).max(1),
            max_linear_cycles: 4,
            forcing_minimum: 1.0e-12_f64.min(controls.forcing_maximum),
            forcing_maximum: controls.forcing_maximum,
            globalization: Globalization::LineSearch(LineSearchConfig::default()),
            ..NewtonKrylovConfig::default()
        };

        let problem = StripNewtonProblem {
            n_strips,
            chords_m: &self.strip_chords_m,
            twists_rad: &self.strip_twists_rad,
            alpha_inc: &self.strip_alpha_inc,
            speeds_mps: &self.strip_speed,
            strip_downwash: &self.strip_downwash,
            diff_rad: controls.section_diff_rad,
            closure,
        };

        let sol = solve_fallible_newton_krylov_reuse(
            &problem,
            &self.strip_gamma_init,
            config,
            controls.max_iterations,
            &mut self.newton_ws,
            cx,
        )
        .map_err(|err| match err {
            FallibleNewtonError::Cancelled => {
                refuse("cancelled", "Newton solve cancelled".into(), "retry")
            }
            FallibleNewtonError::Problem(source) => refuse(
                "nonlinear-did-not-converge",
                format!("{source}"),
                "supply a finite smooth section closure over the reachable alpha domain",
            ),
            other => refuse(
                "nonlinear-did-not-converge",
                format!("fs-solver Newton error: {other}"),
                "supply a closer warm-start anchor or refine the layout",
            ),
        })?;
        self.reserved_newton_iters = max_iters;

        if !sol.report.converged {
            return Err(refuse(
                "nonlinear-did-not-converge",
                format!(
                    "Newton did not converge in {} iterations (residual {:e}, {:?})",
                    sol.report.iterations, sol.report.residual_norm, sol.report.diagnosis
                ),
                "supply a closer warm-start anchor or check stall/branch smoothness",
            ));
        }

        // Independently audit final componentwise relative strip residual (legacy GAMMA_TOL gate).
        problem
            .residual(&sol.x, &mut self.strip_residual, cx)
            .map_err(|e| {
                refuse(
                    "nonlinear-did-not-converge",
                    format!("{} at strip {}", e.0, e.1),
                    "check closure finiteness",
                )
            })?;
        let mut worst_rel = 0.0_f64;
        for s in 0..n_strips {
            let scale = sol.x[s].abs().max(1.0);
            let rel = self.strip_residual[s].abs() / scale;
            if rel > worst_rel {
                worst_rel = rel;
            }
        }
        if !worst_rel.is_finite() || worst_rel > controls.gamma_tol {
            return Err(refuse(
                "nonlinear-did-not-converge",
                format!(
                    "final relative strip residual {worst_rel:e} exceeds {:e}",
                    controls.gamma_tol
                ),
                "tighten forcing or increase max_iterations",
            ));
        }

        let iters = u32::try_from(sol.report.iterations).unwrap_or(u32::MAX);
        ensure_solution_len(out, n, n_strips, self.surfaces.len());
        for s in 0..n_strips {
            let g_strip = sol.x[s];
            let start = self.strip_offsets[s];
            let end = self.strip_offsets[s + 1];
            for slot in start..end {
                out.gamma[self.strip_panels[slot]] = g_strip * self.row_ratios[slot];
            }
            let w = problem.induced_z(s, &sol.x);
            let alpha_eff =
                self.strip_alpha_inc[s] + self.strip_twists_rad[s] + (w / self.strip_speed[s]);
            let (_, regime) = (closure)(s, alpha_eff);
            out.alpha_eff_rad[s] = alpha_eff;
            out.regimes[s] = regime;
            self.regime_bytes[s] = match regime {
                StripRegime::Attached => 0,
                StripRegime::Blended => 1,
                StripRegime::Separated => 2,
            };
        }
        self.accumulate_forces(freestream_mps, stream, rho_kg_m3, out)?;
        out.condition_est = self.condition_est;
        out.residual = worst_rel;
        out.iterations = iters;
        out.branch_digest = hash_domain("org.frankensim.fs-wing.branch.v1", &self.regime_bytes).0;
        Ok(())
    }

    fn accumulate_forces(
        &self,
        freestream_mps: [f64; 3],
        stream: [f64; 3],
        rho_kg_m3: f64,
        out: &mut PreparedSolution,
    ) -> Result<(), Refusal> {
        let n = self.panels.len();
        out.surface_forces_n.fill([0.0; 3]);
        out.surface_freestream_lift_n.fill(0.0);
        let mut total_force = [0.0; 3];
        let mut free_force = [0.0; 3];
        let mut free_lift_total = 0.0;
        for (i, pi) in self.panels.iter().enumerate() {
            let gamma_i = out.gamma[i];
            let seg = sub(pi.b, pi.a);
            let scale = rho_kg_m3 * gamma_i;

            // Un-induced force (legacy parity reference).
            let f_free = cross3(freestream_mps, seg);
            let lift_free = -scale * f_free[2];
            free_lift_total += lift_free;
            free_force[0] += scale * f_free[0];
            free_force[1] += scale * f_free[1];
            out.surface_freestream_lift_n[pi.surface_index] += lift_free;

            // Induced velocity at bound midpoint M_i from the entire lattice (+ optional image).
            let mid_row = &self.midpoint_vel[i * n..(i + 1) * n];
            let mut v_ind = [0.0; 3];
            for (j, coeff) in mid_row.iter().enumerate() {
                let gj = out.gamma[j];
                let tx = gj * coeff[0];
                let ty = gj * coeff[1];
                let tz = gj * coeff[2];
                v_ind[0] += tx;
                v_ind[1] += ty;
                v_ind[2] += tz;
            }
            let v_loc = add(freestream_mps, v_ind);
            let f_loc = cross3(v_loc, seg);
            let fx = scale * f_loc[0];
            let fy = scale * f_loc[1];
            let fz = scale * f_loc[2];
            total_force[0] += fx;
            total_force[1] += fy;
            total_force[2] += fz;
            let sf = &mut out.surface_forces_n[pi.surface_index];
            sf[0] += fx;
            sf[1] += fy;
            sf[2] += fz;
        }
        free_force[2] = -free_lift_total;
        if !total_force.iter().all(|v| v.is_finite()) || !free_force.iter().all(|v| v.is_finite()) {
            return Err(refuse(
                "aerodynamic-load-unrepresentable",
                "computed Kutta–Joukowski force is not finite".into(),
                "check air density, speed, and panel spacing",
            ));
        }
        // Wind-axis lift unit vector orthogonal to `stream`, opposing frd +z.
        let up_dot = -stream[2];
        let up_raw = [
            -up_dot * stream[0],
            -up_dot * stream[1],
            -1.0 - up_dot * stream[2],
        ];
        let up_mag = norm(up_raw);
        let wind_lift = if up_mag > 1.0e-12 {
            dot(
                total_force,
                [up_raw[0] / up_mag, up_raw[1] / up_mag, up_raw[2] / up_mag],
            )
        } else {
            -total_force[2]
        };
        let induced_drag = -dot(total_force, stream);
        out.total_force_n = total_force;
        out.freestream_force_n = free_force;
        out.total_lift_n = -total_force[2];
        out.freestream_lift_n = free_lift_total;
        out.wind_lift_n = wind_lift;
        out.induced_drag_n = induced_drag;
        Ok(())
    }
}

fn ensure_solution_len(
    out: &mut PreparedSolution,
    n_panels: usize,
    n_strips: usize,
    n_surfaces: usize,
) {
    if out.gamma.len() != n_panels {
        out.gamma.resize(n_panels, 0.0);
    }
    if out.alpha_eff_rad.len() != n_strips {
        out.alpha_eff_rad.resize(n_strips, 0.0);
    }
    if out.regimes.len() != n_strips {
        out.regimes.resize(n_strips, StripRegime::Attached);
    }
    if out.surface_forces_n.len() != n_surfaces {
        out.surface_forces_n.resize(n_surfaces, [0.0; 3]);
    }
    if out.surface_freestream_lift_n.len() != n_surfaces {
        out.surface_freestream_lift_n.resize(n_surfaces, 0.0);
    }
}
